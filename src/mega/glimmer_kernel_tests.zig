//! Unit tests for Muse-Glimmer-1.5-30B MSL 3.2 fast Q4 g=64 GEMVs, fused multi/SwiGLU,
//! MK_ADD_ONE mk_rmsnorm_vec, Metal BF16 KV cache store/attention, and MSL 4.0/4.1 MPP NAX Q4 g=64.
const std = @import("std");
const testing = std.testing;
const gpu = @import("gpu.zig");
const metal = @import("weights").metal;

fn bf16Round(v: f32) f32 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7f800000) == 0x7f800000) return v;
    const rounded = bits +% 0x7fff +% ((bits >> 16) & 1);
    return @bitCast(rounded & 0xffff0000);
}

fn bf16Bits(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(bf16Round(v))) >> 16);
}

fn bf16FromBits(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn randFloat(rng: std.Random, scale: f32) f32 {
    return (rng.float(f32) * 2.0 - 1.0) * scale;
}

const Q4Mat = struct {
    w_bytes: []u8,
    s_u16: []u16,
    b_u16: []u16,
    m: u32,
    n: u32,
};

fn makeQ4Mat(a: std.mem.Allocator, rng: std.Random, m: u32, n: u32) !Q4Mat {
    const ng = n / 64;
    const rb = n / 2;
    const w_bytes = try a.alloc(u8, @as(usize, m) * rb);
    const s_u16 = try a.alloc(u16, @as(usize, m) * ng);
    const b_u16 = try a.alloc(u16, @as(usize, m) * ng);
    for (w_bytes) |*byte| {
        const lo: u8 = rng.intRangeAtMost(u8, 0, 15);
        const hi: u8 = rng.intRangeAtMost(u8, 0, 15);
        byte.* = lo | (hi << 4);
    }
    for (s_u16) |*s| s.* = bf16Bits(randFloat(rng, 0.25));
    for (b_u16) |*b| b.* = bf16Bits(randFloat(rng, 0.5));
    return .{ .w_bytes = w_bytes, .s_u16 = s_u16, .b_u16 = b_u16, .m = m, .n = n };
}

fn cpuQ4Ref(x: []const f32, xs: u32, row: u32, mat: Q4Mat, col: u32, bf16_x: bool) f32 {
    const ng = mat.n / 64;
    const rb = mat.n / 2;
    var acc: f64 = 0.0;
    for (0..ng) |g| {
        const sw: f64 = @floatCast(bf16FromBits(mat.s_u16[@as(usize, col) * ng + g]));
        const bw: f64 = @floatCast(bf16FromBits(mat.b_u16[@as(usize, col) * ng + g]));
        for (0..64) |i| {
            const k = g * 64 + i;
            const byte = mat.w_bytes[@as(usize, col) * rb + k / 2];
            const nib: u8 = if ((k & 1) == 0) (byte & 0x0f) else (byte >> 4);
            const raw_x = x[@as(usize, row) * xs + k];
            const xv: f64 = @floatCast(if (bf16_x) bf16Round(raw_x) else raw_x);
            acc += (sw * @as(f64, @floatFromInt(nib)) + bw) * xv;
        }
    }
    return @floatCast(acc);
}

test "glimmer fast Q4 g=64 GEMV, multi, SwiGLU, add_one RMSNorm, and BF16 KV match CPU ref" {
    if (metal.is_cuda) return;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(20261221);
    const rng = prng.random();

    const ctx = try gpu.open();
    defer ctx.deinit();

    // 1. r4_al16, r4 (unaligned offset=3), r8_al16 with tail K=1088 and tail M=11.
    {
        const n: u32 = 1088;
        const m: u32 = 11;
        const q = try makeQ4Mat(a, rng, m, n);
        const x_vals = try a.alloc(f32, n);
        for (x_vals) |*v| v.* = randFloat(rng, 1.0);

        const pad: usize = 3;
        const wb_al = try ctx.allocBytes(q.w_bytes.len + 16);
        defer wb_al.deinit();
        @memcpy(std.mem.sliceAsBytes(wb_al.floats())[0..q.w_bytes.len], q.w_bytes);

        const wb_al8 = try ctx.allocBytes(8 + q.w_bytes.len + 16);
        defer wb_al8.deinit();
        @memcpy(std.mem.sliceAsBytes(wb_al8.floats())[8 .. 8 + q.w_bytes.len], q.w_bytes);

        const wb_un = try ctx.allocBytes(pad + q.w_bytes.len + 16);
        defer wb_un.deinit();
        @memcpy(std.mem.sliceAsBytes(wb_un.floats())[pad .. pad + q.w_bytes.len], q.w_bytes);

        const sb = try ctx.allocBytes(q.s_u16.len * 2 + 4);
        defer sb.deinit();
        @memcpy(std.mem.sliceAsBytes(sb.floats())[0 .. q.s_u16.len * 2], std.mem.sliceAsBytes(q.s_u16));

        const bb = try ctx.allocBytes(q.b_u16.len * 2 + 4);
        defer bb.deinit();
        @memcpy(std.mem.sliceAsBytes(bb.floats())[0 .. q.b_u16.len * 2], std.mem.sliceAsBytes(q.b_u16));

        const arena_buf = try ctx.alloc(n + m);
        defer arena_buf.deinit();
        @memcpy(arena_buf.floats()[0..n], x_vals);

        const cases = [_]struct { name: [:0]const u8, wbuf: metal.Buffer, woff: u64, r: usize }{
            .{ .name = "mk_gl_linear_q4_g64_r4_al8", .wbuf = wb_al, .woff = 0, .r = 4 },
            .{ .name = "mk_gl_linear_q4_g64_r4_al8", .wbuf = wb_al8, .woff = 8, .r = 4 },
            .{ .name = "mk_gl_linear_q4_g64_r4", .wbuf = wb_un, .woff = pad, .r = 4 },
            .{ .name = "mk_gl_linear_q4_g64_r8_al8", .wbuf = wb_al, .woff = 0, .r = 8 },
            .{ .name = "mk_gl_linear_q4_g64_r8_al8", .wbuf = wb_al8, .woff = 8, .r = 8 },
        };
        for (cases) |tc| {
            @memset(arena_buf.floats()[n .. n + m], 0.0);
            var p: gpu.Params = .{
                .w = tc.woff,
                .s = 0,
                .b = 0,
                .rows = 1,
                .x = 0,
                .xs = n,
                .y = n,
                .ys = m,
                .n = n,
                .m = m,
                .bits = 4,
                .group = 64,
                .sdtype = 2,
                .bdtype = 2,
            };
            const threads = ((@as(usize, m) + tc.r - 1) / tc.r) * 32;
            try gpu.dispatch(ctx, tc.name, &.{ tc.wbuf, sb, bb, arena_buf }, &p, threads, @min(threads, 128));
            try ctx.finish();
            for (0..m) |col| {
                const want = cpuQ4Ref(x_vals, n, 0, q, @intCast(col), false);
                const got = arena_buf.floats()[n + col];
                try testing.expectApproxEqAbs(want, got, 1e-3);
            }
        }
    }

    // 2. mk_gl_q4_g64_multi_r4_al8 (4 projections sharing one buffer and x, mod16==8 offsets).
    {
        const n: u32 = 192;
        const ms = [_]u32{ 13, 5, 7, 17 };
        var mats: [4]Q4Mat = undefined;
        var total_bytes: usize = 8;
        var w_offs: [4]u64 = undefined;
        var s_offs: [4]u64 = undefined;
        var b_offs: [4]u64 = undefined;
        var y_offs: [4]u32 = undefined;
        var y_cur: u32 = n;
        for (ms, 0..) |m, k| {
            mats[k] = try makeQ4Mat(a, rng, m, n);
            total_bytes = (total_bytes + 7) & ~@as(usize, 7);
            if ((total_bytes & 15) == 0) total_bytes += 8;
            w_offs[k] = total_bytes;
            total_bytes += mats[k].w_bytes.len;
            total_bytes = (total_bytes + 1) & ~@as(usize, 1);
            s_offs[k] = total_bytes;
            total_bytes += mats[k].s_u16.len * 2;
            total_bytes = (total_bytes + 1) & ~@as(usize, 1);
            b_offs[k] = total_bytes;
            total_bytes += mats[k].b_u16.len * 2;
            y_offs[k] = y_cur;
            y_cur += m;
        }
        const packed_buf = try ctx.allocBytes(total_bytes + 16);
        defer packed_buf.deinit();
        const pb = std.mem.sliceAsBytes(packed_buf.floats());
        for (mats, 0..) |mq, k| {
            @memcpy(pb[@intCast(w_offs[k])..][0..mq.w_bytes.len], mq.w_bytes);
            @memcpy(pb[@intCast(s_offs[k])..][0 .. mq.s_u16.len * 2], std.mem.sliceAsBytes(mq.s_u16));
            @memcpy(pb[@intCast(b_offs[k])..][0 .. mq.b_u16.len * 2], std.mem.sliceAsBytes(mq.b_u16));
        }
        const arena_buf = try ctx.alloc(y_cur);
        defer arena_buf.deinit();
        const x_vals = try a.alloc(f32, n);
        for (x_vals) |*v| v.* = randFloat(rng, 1.0);
        @memcpy(arena_buf.floats()[0..n], x_vals);

        var mx: gpu.ParamsX = .{ .p = .{ .rows = 1, .x = 0, .xs = n, .n = n, .bits = 4, .group = 64 }, .count = 4 };
        var simds: usize = 0;
        for (ms, 0..) |m, k| {
            mx.mat[k] = .{ .w = w_offs[k], .s = s_offs[k], .b = b_offs[k], .m = m, .y = y_offs[k], .ys = m, .sdtype = 2, .bdtype = 2 };
            simds += (@as(usize, m) + 3) / 4;
        }
        const threads = simds * 32;
        try gpu.dispatch(ctx, "mk_gl_q4_g64_multi_r4_al8", &.{ packed_buf, arena_buf }, &mx, threads, @min(threads, 128));
        try ctx.finish();
        for (mats, 0..) |mq, k| {
            for (0..mq.m) |col| {
                const want = cpuQ4Ref(x_vals, n, 0, mq, @intCast(col), false);
                try testing.expectApproxEqAbs(want, arena_buf.floats()[y_offs[k] + col], 1e-3);
            }
        }
    }

    // 3. mk_gl_q4_g64_gate_up_swiglu_r4_al8 (mod16==8 offsets).
    {
        const n: u32 = 192;
        const m: u32 = 13;
        const gq = try makeQ4Mat(a, rng, m, n);
        const uq = try makeQ4Mat(a, rng, m, n);
        var cur: usize = 8;
        const gw_off = cur;
        cur += gq.w_bytes.len;
        cur = (cur + 1) & ~@as(usize, 1);
        const gs_off = cur;
        cur += gq.s_u16.len * 2;
        cur = (cur + 1) & ~@as(usize, 1);
        const gb_off = cur;
        cur += gq.b_u16.len * 2;
        cur = (cur + 7) & ~@as(usize, 7);
        if ((cur & 15) == 0) cur += 8;
        const uw_off = cur;
        cur += uq.w_bytes.len;
        cur = (cur + 1) & ~@as(usize, 1);
        const us_off = cur;
        cur += uq.s_u16.len * 2;
        cur = (cur + 1) & ~@as(usize, 1);
        const ub_off = cur;
        cur += uq.b_u16.len * 2;
        const packed_buf = try ctx.allocBytes(cur + 16);
        defer packed_buf.deinit();
        const pb = std.mem.sliceAsBytes(packed_buf.floats());
        @memcpy(pb[gw_off..][0..gq.w_bytes.len], gq.w_bytes);
        @memcpy(pb[gs_off..][0 .. gq.s_u16.len * 2], std.mem.sliceAsBytes(gq.s_u16));
        @memcpy(pb[gb_off..][0 .. gq.b_u16.len * 2], std.mem.sliceAsBytes(gq.b_u16));
        @memcpy(pb[uw_off..][0..uq.w_bytes.len], uq.w_bytes);
        @memcpy(pb[us_off..][0 .. uq.s_u16.len * 2], std.mem.sliceAsBytes(uq.s_u16));
        @memcpy(pb[ub_off..][0 .. uq.b_u16.len * 2], std.mem.sliceAsBytes(uq.b_u16));
        const x_vals = try a.alloc(f32, n);
        for (x_vals) |*v| v.* = randFloat(rng, 1.0);
        const arena_buf = try ctx.alloc(n + m);
        defer arena_buf.deinit();
        @memcpy(arena_buf.floats()[0..n], x_vals);

        var mx: gpu.ParamsX = .{
            .p = .{ .rows = 1, .x = 0, .xs = n, .y = n, .ys = m, .n = n, .bits = 4, .group = 64 },
            .count = 2,
            .act_a = 1, // silu
            .act_b = 0, // identity
            .kind = 1, // mul
        };
        mx.mat[0] = .{ .w = gw_off, .s = gs_off, .b = gb_off, .m = m, .sdtype = 2, .bdtype = 2 };
        mx.mat[1] = .{ .w = uw_off, .s = us_off, .b = ub_off, .m = m, .sdtype = 2, .bdtype = 2 };
        const threads = ((@as(usize, m) + 3) / 4) * 32;
        try gpu.dispatch(ctx, "mk_gl_q4_g64_gate_up_swiglu_r4_al8", &.{ packed_buf, arena_buf }, &mx, threads, @min(threads, 128));
        try ctx.finish();
        for (0..m) |col| {
            const gv = cpuQ4Ref(x_vals, n, 0, gq, @intCast(col), false);
            const uv = cpuQ4Ref(x_vals, n, 0, uq, @intCast(col), false);
            try testing.expectApproxEqAbs(silu(gv) * uv, arena_buf.floats()[n + col], 2e-3);
        }
    }

    // 4. mk_rmsnorm_vec with MK_ADD_ONE.
    {
        const n: u32 = 256;
        const x_vals = try a.alloc(f32, n);
        const w_vals = try a.alloc(f32, n);
        var sq: f64 = 0.0;
        for (x_vals, w_vals) |*xv, *wv| {
            xv.* = randFloat(rng, 2.0);
            wv.* = randFloat(rng, 0.5);
            sq += @as(f64, xv.*) * @as(f64, xv.*);
        }
        const inv: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, n) + 1e-5));
        const wb = try ctx.alloc(n);
        defer wb.deinit();
        @memcpy(wb.floats()[0..n], w_vals);
        const ab = try ctx.alloc(n * 2);
        defer ab.deinit();
        @memcpy(ab.floats()[0..n], x_vals);
        var p: gpu.Params = .{
            .rows = 1,
            .heads = 1,
            .x = 0,
            .xs = n,
            .y = n,
            .ys = n,
            .n = n,
            .dtype = 0,
            .eps = 1e-5,
            .flags = gpu.flag_has_weight | gpu.flag_add_one,
        };
        const grp = gpu.normThreads(n);
        try gpu.dispatch(ctx, "mk_rmsnorm_vec", &.{ wb, ab }, &p, grp, grp);
        try ctx.finish();
        for (0..n) |i| {
            const want = (1.0 + w_vals[i]) * x_vals[i] * inv;
            try testing.expectApproxEqAbs(want, ab.floats()[n + i], 1e-5);
        }
    }

    // 5. mk_store_bf16 + mk_attention_bf16 + mk_attention_bf16_gated (wrapped ring).
    {
        const heads: u32 = 4;
        const kv_heads: u32 = 2;
        const dim: u32 = 64;
        const q_w = heads * dim;
        const kv_w = kv_heads * dim;
        const cap: u32 = 8;
        const window: u32 = 6;
        const total_t: u32 = 11;
        const ab = try ctx.alloc(q_w * 3 + kv_w * 2);
        defer ab.deinit();
        const k_buf = try ctx.allocBytes(@as(usize, cap) * kv_w * 2);
        defer k_buf.deinit();
        const v_buf = try ctx.allocBytes(@as(usize, cap) * kv_w * 2);
        defer v_buf.deinit();
        const k_ref = try a.alloc(f32, @as(usize, cap) * kv_w);
        const v_ref = try a.alloc(f32, @as(usize, cap) * kv_w);
        @memset(k_ref, 0.0);
        @memset(v_ref, 0.0);

        const q_off: u32 = 0;
        const g_off: u32 = q_w;
        const o_off: u32 = q_w * 2;
        const ks_off: u32 = q_w * 3;
        const vs_off: u32 = q_w * 3 + kv_w;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));

        for (0..total_t) |pos_u| {
            const pos: u32 = @intCast(pos_u);
            const af = ab.floats();
            for (0..q_w) |i| af[q_off + i] = randFloat(rng, 1.0);
            for (0..q_w) |i| af[g_off + i] = randFloat(rng, 1.5);
            for (0..kv_w) |i| {
                const kv = randFloat(rng, 1.0);
                const vv = randFloat(rng, 1.0);
                af[ks_off + i] = kv;
                af[vs_off + i] = vv;
                const slot = (pos % cap) * kv_w + i;
                k_ref[slot] = bf16Round(kv);
                v_ref[slot] = bf16Round(vv);
            }
            var sp_k: gpu.Params = .{ .rows = 1, .pos = pos, .capacity = cap, .x = ks_off, .xs = kv_w, .n = kv_w };
            var sp_v: gpu.Params = .{ .rows = 1, .pos = pos, .capacity = cap, .x = vs_off, .xs = kv_w, .n = kv_w };
            try gpu.dispatch(ctx, "mk_store_bf16", &.{ ab, k_buf }, &sp_k, kv_w, 64);
            try gpu.dispatch(ctx, "mk_store_bf16", &.{ ab, v_buf }, &sp_v, kv_w, 64);
            try ctx.finish();
            if (pos + 1 == total_t) {
                var ap: gpu.Params = .{
                    .rows = 1,
                    .pos = pos,
                    .capacity = cap,
                    .window = window,
                    .heads = heads,
                    .kv_heads = kv_heads,
                    .dim = dim,
                    .scale = scale,
                    .x = q_off,
                    .xs = q_w,
                    .y = o_off,
                    .ys = q_w,
                    .z = g_off,
                    .zs = q_w,
                    .act_b = 2, // sigmoid
                };
                try gpu.dispatch(ctx, "mk_attention_bf16_gated", &.{ ab, k_buf, v_buf }, &ap, heads * 256, 256);
                try ctx.finish();
                const start = if (pos + 1 > window) pos + 1 - window else 0;
                for (0..heads) |h| {
                    const kvh = h / (heads / kv_heads);
                    var max_s: f32 = -std.math.inf(f32);
                    var scores: [16]f32 = undefined;
                    for (start..pos + 1) |t| {
                        var d: f32 = 0.0;
                        for (0..dim) |di| d += af[q_off + h * dim + di] * k_ref[(t % cap) * kv_w + kvh * dim + di];
                        scores[t - start] = d * scale;
                        max_s = @max(max_s, scores[t - start]);
                    }
                    var denom: f32 = 0.0;
                    for (start..pos + 1) |t| denom += @exp(scores[t - start] - max_s);
                    for (0..dim) |di| {
                        var acc: f32 = 0.0;
                        for (start..pos + 1) |t| {
                            const w = @exp(scores[t - start] - max_s) / denom;
                            acc += w * v_ref[(t % cap) * kv_w + kvh * dim + di];
                        }
                        const gate_v = 1.0 / (1.0 + @exp(-af[g_off + h * dim + di]));
                        try testing.expectApproxEqAbs(acc * gate_v, af[o_off + h * dim + di], 1e-4);
                    }
                }
            }
        }
    }
}

test "glimmer wide RMSNorm/AddNorm (n=6656, add_one) and GQA-16 split-K decode attention match CPU ref" {
    if (metal.is_cuda) return;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(8887771);
    const rng = prng.random();
    const ctx = try gpu.open();
    defer ctx.deinit();

    // 1. mk_gl_rmsnorm_vec_wide & mk_gl_add_norm_vec_wide (n=6656, BF16 weight, add_one).
    {
        const n: u32 = 6656;
        const x_vals = try a.alloc(f32, n);
        const b_vals = try a.alloc(f32, n);
        const w_u16 = try a.alloc(u16, n);
        var sq_x: f64 = 0.0;
        var sq_r: f64 = 0.0;
        for (0..n) |i| {
            x_vals[i] = randFloat(rng, 1.5);
            b_vals[i] = randFloat(rng, 1.5);
            w_u16[i] = bf16Bits(randFloat(rng, 0.4));
            sq_x += @as(f64, x_vals[i]) * @as(f64, x_vals[i]);
            const rv = x_vals[i] + b_vals[i];
            sq_r += @as(f64, rv) * @as(f64, rv);
        }
        const inv_x: f32 = @floatCast(1.0 / @sqrt(sq_x / @as(f64, n) + 1e-5));
        const inv_r: f32 = @floatCast(1.0 / @sqrt(sq_r / @as(f64, n) + 1e-8));
        const wb = try ctx.allocBytes(n * 2);
        defer wb.deinit();
        @memcpy(std.mem.sliceAsBytes(wb.floats())[0 .. n * 2], std.mem.sliceAsBytes(w_u16));
        const ab = try ctx.alloc(n * 4);
        defer ab.deinit();
        @memcpy(ab.floats()[0..n], x_vals);
        @memcpy(ab.floats()[n .. 2 * n], b_vals);

        var rp: gpu.Params = .{
            .rows = 1,
            .heads = 1,
            .x = 0,
            .xs = n,
            .y = 2 * n,
            .ys = n,
            .n = n,
            .dtype = 2,
            .eps = 1e-5,
            .flags = gpu.flag_has_weight | gpu.flag_add_one,
        };
        try gpu.dispatch(ctx, "mk_gl_rmsnorm_vec_wide", &.{ wb, ab }, &rp, 1024, 1024);

        var ap: gpu.Params = .{
            .rows = 1,
            .x = 0,
            .xs = n,
            .y = n,
            .ys = n,
            .z = 2 * n,
            .zs = n,
            .every = 3 * n,
            .pad_k = n,
            .n = n,
            .dtype = 2,
            .eps = 1e-8,
            .flags = gpu.flag_has_weight | gpu.flag_add_one,
        };
        try gpu.dispatch(ctx, "mk_gl_add_norm_vec_wide", &.{ wb, ab }, &ap, 1024, 1024);
        try ctx.finish();
        // Verify add_norm (note rp wrote to 2*n, ap overwrote 2*n with res and 3*n with normed).
        for (0..n) |i| {
            const rv = x_vals[i] + b_vals[i];
            const wv = bf16FromBits(w_u16[i]) + 1.0;
            try testing.expectApproxEqAbs(rv, ab.floats()[2 * n + i], 1e-5);
            try testing.expectApproxEqAbs(rv * inv_r * wv, ab.floats()[3 * n + i], 1e-4);
        }
        // Also check rmsnorm_vec_wide separately.
        @memset(ab.floats()[2 * n .. 3 * n], 0.0);
        try gpu.dispatch(ctx, "mk_gl_rmsnorm_vec_wide", &.{ wb, ab }, &rp, 1024, 1024);
        try ctx.finish();
        for (0..n) |i| {
            const wv = bf16FromBits(w_u16[i]) + 1.0;
            try testing.expectApproxEqAbs(x_vals[i] * inv_x * wv, ab.floats()[2 * n + i], 1e-4);
        }
    }

    // 2. mk_gl_decode_attn_gqa16_part/reduce (span=40 single-launch & span=300 split-K, FP32 & BF16 KV, gated & ungated).
    {
        const heads: u32 = 32;
        const kv_heads: u32 = 2;
        const dim: u32 = 128;
        const q_w = heads * dim;
        const kv_w = kv_heads * dim;
        const cap: u32 = 320;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));
        const ab = try ctx.alloc(q_w * 3);
        defer ab.deinit();
        const k_f32 = try ctx.alloc(@as(usize, cap) * kv_w);
        defer k_f32.deinit();
        const v_f32 = try ctx.alloc(@as(usize, cap) * kv_w);
        defer v_f32.deinit();
        const k_bf16 = try ctx.allocBytes(@as(usize, cap) * kv_w * 2);
        defer k_bf16.deinit();
        const v_bf16 = try ctx.allocBytes(@as(usize, cap) * kv_w * 2);
        defer v_bf16.deinit();
        const parts = try ctx.alloc(@as(usize, heads) * 32 * 130);
        defer parts.deinit();

        const af = ab.floats();
        for (0..q_w) |i| af[i] = randFloat(rng, 0.8);
        for (0..q_w) |i| af[q_w + i] = randFloat(rng, 1.5);
        const kb_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(k_bf16.floats())));
        const vb_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(v_bf16.floats())));
        for (0..@as(usize, cap) * kv_w) |i| {
            const kv = randFloat(rng, 0.8);
            const vv = randFloat(rng, 0.8);
            k_f32.floats()[i] = kv;
            v_f32.floats()[i] = vv;
            kb_u16[i] = bf16Bits(kv);
            vb_u16[i] = bf16Bits(vv);
        }

        const cases = [_]struct { pos: u32, bf16: bool, gated: bool }{
            .{ .pos = 39, .bf16 = false, .gated = false },
            .{ .pos = 39, .bf16 = true, .gated = true },
            .{ .pos = 299, .bf16 = false, .gated = true },
            .{ .pos = 299, .bf16 = true, .gated = false },
        };
        for (cases) |tc| {
            const span = tc.pos + 1;
            const n_splits: u32 = @min(@as(u32, 32), @max(@as(u32, 1), (span + 63) / 64));
            var ap: gpu.Params = .{
                .rows = 1,
                .row0 = 0,
                .pos = tc.pos,
                .capacity = cap,
                .window = 0,
                .heads = heads,
                .kv_heads = kv_heads,
                .dim = dim,
                .scale = scale,
                .dtype = if (tc.bf16) 1 else 0,
                .taps = n_splits,
                .x = 0,
                .xs = q_w,
                .z = q_w,
                .zs = q_w,
                .y = q_w * 2,
                .ys = q_w,
                .act_b = 2,
                .flags = if (tc.gated) gpu.flag_has_weight else 0,
            };
            const kb = if (tc.bf16) k_bf16 else k_f32;
            const vb = if (tc.bf16) v_bf16 else v_f32;
            try gpu.dispatch(ctx, "mk_gl_decode_attn_gqa16_part", &.{ ab, kb, vb, parts }, &ap, @as(usize, kv_heads) * n_splits * 256, 256);
            if (n_splits > 1) {
                try gpu.dispatch(ctx, "mk_gl_decode_attn_gqa16_reduce", &.{ parts, ab }, &ap, @as(usize, heads) * 32, 32);
            }
            try ctx.finish();
            for ([_]usize{ 0, 1, 15, 16, 31 }) |h| {
                const kvh = h / 16;
                var max_s: f32 = -std.math.inf(f32);
                const scores = try a.alloc(f32, span);
                for (0..span) |t| {
                    var d: f32 = 0.0;
                    for (0..dim) |di| {
                        const kv = if (tc.bf16) bf16FromBits(kb_u16[t * kv_w + kvh * dim + di]) else k_f32.floats()[t * kv_w + kvh * dim + di];
                        d += af[h * dim + di] * kv;
                    }
                    scores[t] = d * scale;
                    max_s = @max(max_s, scores[t]);
                }
                var denom: f32 = 0.0;
                for (0..span) |t| denom += @exp(scores[t] - max_s);
                for (0..dim) |di| {
                    var acc: f32 = 0.0;
                    for (0..span) |t| {
                        const w = @exp(scores[t] - max_s) / denom;
                        const vv = if (tc.bf16) bf16FromBits(vb_u16[t * kv_w + kvh * dim + di]) else v_f32.floats()[t * kv_w + kvh * dim + di];
                        acc += w * vv;
                    }
                    var want = acc;
                    if (tc.gated) want *= 1.0 / (1.0 + @exp(-af[q_w + h * dim + di]));
                    try testing.expectApproxEqAbs(want, af[q_w * 2 + h * dim + di], 2e-4);
                }
            }
        }
    }
}

test "glimmer MPP NAX Q4 g=64 (16x128, tg_64x64, tg_128x64) match exact MLX BF16 ref across tails and alignments" {
    if (metal.is_cuda) return;
    const ctx = try gpu.openGlimmerMpp();
    defer ctx.deinit();
    try testing.expect(gpu.hasMpp(ctx));

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(5551212);
    const rng = prng.random();

    const n: u32 = 192;
    const m: u32 = 131;
    const q = try makeQ4Mat(a, rng, m, n);

    const ts = [_]u32{ 3, 15, 17, 33, 65, 131 };
    for (ts) |rows| {
        const x_vals = try a.alloc(f32, @as(usize, rows) * n);
        for (x_vals) |*v| v.* = randFloat(rng, 1.5);

        for ([_]usize{ 0, 8, 3 }) |wpad| {
            const spad: usize = if (wpad == 3) 1 else 0;
            const bpad: usize = if (wpad == 3) 1 else 0;
            const xpad: usize = if (wpad == 3) 1 else 0;

            const wb = try ctx.allocBytes(wpad + q.w_bytes.len + 16);
            defer wb.deinit();
            @memcpy(std.mem.sliceAsBytes(wb.floats())[wpad .. wpad + q.w_bytes.len], q.w_bytes);

            const sb = try ctx.allocBytes(spad + q.s_u16.len * 2 + 8);
            defer sb.deinit();
            @memcpy(std.mem.sliceAsBytes(sb.floats())[spad .. spad + q.s_u16.len * 2], std.mem.sliceAsBytes(q.s_u16));

            const bb = try ctx.allocBytes(bpad + q.b_u16.len * 2 + 8);
            defer bb.deinit();
            @memcpy(std.mem.sliceAsBytes(bb.floats())[bpad .. bpad + q.b_u16.len * 2], std.mem.sliceAsBytes(q.b_u16));

            const xbuf = try ctx.alloc(xpad + @as(usize, rows) * n + 4);
            defer xbuf.deinit();
            @memcpy(xbuf.floats()[xpad .. xpad + @as(usize, rows) * n], x_vals);

            const ybuf = try ctx.alloc(@as(usize, rows) * m);
            defer ybuf.deinit();

            var p: gpu.Params = .{
                .w = wpad,
                .s = spad,
                .b = bpad,
                .rows = rows,
                .row0 = 0,
                .x = @intCast(xpad),
                .xs = n,
                .y = 0,
                .ys = m,
                .n = n,
                .m = m,
                .bits = 4,
                .group = 64,
                .sdtype = 2,
                .bdtype = 2,
            };
            var bbuf: ?metal.Buffer = null;
            defer if (bbuf) |b| b.deinit();
            if (rows <= 16) {
                const tgs = ((@as(usize, rows) + 15) / 16) * ((@as(usize, m) + 127) / 128);
                try gpu.dispatch(ctx, "mk_gl_q4_bf16_nax_16x128", &.{ xbuf, wb, sb, bb, ybuf }, &p, tgs * 128, 128);
            } else {
                bbuf = try ctx.allocBytes(@as(usize, rows) * n * 2);
                var pp: gpu.Params = .{ .x = @intCast(xpad), .xs = n, .row0 = 0, .rows = rows, .n = n };
                const pack_n: usize = if (xpad % 4 == 0) @as(usize, rows) * (n / 4) else @as(usize, rows) * n;
                try gpu.dispatch(ctx, "mk_gl_f32_to_bf16", &.{ xbuf, bbuf.? }, &pp, pack_n, 256);
                const bm: usize = if (rows > 64) 128 else 64;
                const kn: [:0]const u8 = if (rows > 64) "mk_gl_q4_bf16_nax_tg_128x64" else "mk_gl_q4_bf16_nax_tg_64x64";
                const tgs = ((@as(usize, rows) + bm - 1) / bm) * ((@as(usize, m) + 63) / 64);
                try gpu.dispatch(ctx, kn, &.{ bbuf.?, wb, sb, bb, ybuf }, &p, tgs * 128, 128);
            }
            try ctx.finish();
            const ng = n / 64;
            const rb = n / 2;
            for (0..rows) |r| {
                for (0..m) |c| {
                    var ref: f64 = 0.0;
                    for (0..ng) |g| {
                        const sw = bf16FromBits(q.s_u16[c * ng + g]);
                        const bw = bf16FromBits(q.b_u16[c * ng + g]);
                        for (0..64) |i| {
                            const k = g * 64 + i;
                            const byte = q.w_bytes[c * rb + k / 2];
                            const nib: u8 = if ((k & 1) == 0) (byte & 0x0f) else (byte >> 4);
                            const wq = bf16Round(sw * @as(f32, @floatFromInt(nib)) + bw);
                            ref += @as(f64, wq) * @as(f64, bf16Round(x_vals[r * n + k]));
                        }
                    }
                    try testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), ybuf.floats()[r * m + c], 2e-3);
                }
            }
        }
    }
}

test "glimmer r2 GEMV, multi_r2, swiglu_r2, 16x16 split-K NAX, tiled BF16/elem-gated attn, and attn_prep_noscale" {
    if (metal.is_cuda) return;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(998877);
    const rng = prng.random();

    const ctx = try gpu.openGlimmerMpp();
    defer ctx.deinit();
    try testing.expect(gpu.hasMpp(ctx));

    // 1. r2_al8, r2 (unaligned), multi_r2_al8, swiglu_r2_al8
    {
        const n: u32 = 1088;
        const m0: u32 = 11;
        const m1: u32 = 11;
        const q0 = try makeQ4Mat(a, rng, m0, n);
        const q1 = try makeQ4Mat(a, rng, m1, n);
        const x_vals = try a.alloc(f32, n);
        for (x_vals) |*v| v.* = randFloat(rng, 1.0);

        const arena_buf = try ctx.alloc(n + m0 + m1);
        defer arena_buf.deinit();
        @memcpy(arena_buf.floats()[0..n], x_vals);

        const wb_al8 = try ctx.allocBytes(8 + q0.w_bytes.len + 16);
        defer wb_al8.deinit();
        @memcpy(std.mem.sliceAsBytes(wb_al8.floats())[8 .. 8 + q0.w_bytes.len], q0.w_bytes);
        const wb_un = try ctx.allocBytes(3 + q0.w_bytes.len + 16);
        defer wb_un.deinit();
        @memcpy(std.mem.sliceAsBytes(wb_un.floats())[3 .. 3 + q0.w_bytes.len], q0.w_bytes);
        const sb = try ctx.allocBytes(q0.s_u16.len * 2 + 8);
        defer sb.deinit();
        @memcpy(std.mem.sliceAsBytes(sb.floats())[0 .. q0.s_u16.len * 2], std.mem.sliceAsBytes(q0.s_u16));
        const bb = try ctx.allocBytes(q0.b_u16.len * 2 + 8);
        defer bb.deinit();
        @memcpy(std.mem.sliceAsBytes(bb.floats())[0 .. q0.b_u16.len * 2], std.mem.sliceAsBytes(q0.b_u16));

        for ([_]struct { kn: [:0]const u8, wbuf: metal.Buffer, woff: u64 }{
            .{ .kn = "mk_gl_linear_q4_g64_r2_al8", .wbuf = wb_al8, .woff = 8 },
            .{ .kn = "mk_gl_linear_q4_g64_r2", .wbuf = wb_un, .woff = 3 },
        }) |tc| {
            var p: gpu.Params = .{ .w = tc.woff, .s = 0, .b = 0, .rows = 1, .x = 0, .xs = n, .y = n, .ys = m0, .n = n, .m = m0, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2 };
            const thr = ((@as(usize, m0) + 1) / 2) * 32;
            try gpu.dispatch(ctx, tc.kn, &.{ tc.wbuf, sb, bb, arena_buf }, &p, thr, @min(thr, 128));
            try ctx.finish();
            for (0..m0) |c| {
                try testing.expectApproxEqAbs(cpuQ4Ref(x_vals, n, 0, q0, @intCast(c), false), arena_buf.floats()[n + c], 1e-3);
            }
        }

        // Combined buffer for multi_r2_al8 & swiglu_r2_al8 (all 8B aligned).
        const off_w0: usize = 8;
        const off_s0: usize = std.mem.alignForward(usize, off_w0 + q0.w_bytes.len, 8);
        const off_b0: usize = std.mem.alignForward(usize, off_s0 + q0.s_u16.len * 2, 8);
        const off_w1: usize = std.mem.alignForward(usize, off_b0 + q0.b_u16.len * 2, 8);
        const off_s1: usize = std.mem.alignForward(usize, off_w1 + q1.w_bytes.len, 8);
        const off_b1: usize = std.mem.alignForward(usize, off_s1 + q1.s_u16.len * 2, 8);
        const tot_b = off_b1 + q1.b_u16.len * 2 + 16;
        const packed_buf = try ctx.allocBytes(tot_b);
        defer packed_buf.deinit();
        const pb = std.mem.sliceAsBytes(packed_buf.floats());
        @memcpy(pb[off_w0 .. off_w0 + q0.w_bytes.len], q0.w_bytes);
        @memcpy(pb[off_s0 .. off_s0 + q0.s_u16.len * 2], std.mem.sliceAsBytes(q0.s_u16));
        @memcpy(pb[off_b0 .. off_b0 + q0.b_u16.len * 2], std.mem.sliceAsBytes(q0.b_u16));
        @memcpy(pb[off_w1 .. off_w1 + q1.w_bytes.len], q1.w_bytes);
        @memcpy(pb[off_s1 .. off_s1 + q1.s_u16.len * 2], std.mem.sliceAsBytes(q1.s_u16));
        @memcpy(pb[off_b1 .. off_b1 + q1.b_u16.len * 2], std.mem.sliceAsBytes(q1.b_u16));

        var mx: gpu.ParamsX = .{ .p = .{ .rows = 1, .x = 0, .xs = n, .y = n, .ys = m0, .n = n, .group = 64 }, .count = 2 };
        mx.mat[0] = .{ .w = off_w0, .s = off_s0, .b = off_b0, .m = m0, .y = n, .ys = m0, .sdtype = 2, .bdtype = 2 };
        mx.mat[1] = .{ .w = off_w1, .s = off_s1, .b = off_b1, .m = m1, .y = n + m0, .ys = m1, .sdtype = 2, .bdtype = 2 };
        const thr_m = (((@as(usize, m0) + 1) / 2) + ((@as(usize, m1) + 1) / 2)) * 32;
        try gpu.dispatch(ctx, "mk_gl_q4_g64_multi_r2_al8", &.{ packed_buf, arena_buf }, &mx, thr_m, @min(thr_m, 128));
        try ctx.finish();
        for (0..m0) |c| {
            try testing.expectApproxEqAbs(cpuQ4Ref(x_vals, n, 0, q0, @intCast(c), false), arena_buf.floats()[n + c], 1e-3);
            try testing.expectApproxEqAbs(cpuQ4Ref(x_vals, n, 0, q1, @intCast(c), false), arena_buf.floats()[n + m0 + c], 1e-3);
        }

        mx.act_a = 1; // silu
        mx.act_b = 0; // identity
        mx.kind = 1; // mul
        const thr_g = ((@as(usize, m0) + 1) / 2) * 32;
        try gpu.dispatch(ctx, "mk_gl_q4_g64_gate_up_swiglu_r2_al8", &.{ packed_buf, arena_buf }, &mx, thr_g, @min(thr_g, 128));
        try ctx.finish();
        for (0..m0) |c| {
            const want = silu(cpuQ4Ref(x_vals, n, 0, q0, @intCast(c), false)) * cpuQ4Ref(x_vals, n, 0, q1, @intCast(c), false);
            try testing.expectApproxEqAbs(want, arena_buf.floats()[n + c], 2e-3);
        }

        const thr_g1 = @as(usize, m0) * 32;
        try gpu.dispatch(ctx, "mk_gl_q4_g64_gate_up_swiglu_r1_al8", &.{ packed_buf, arena_buf }, &mx, thr_g1, @min(thr_g1, 128));
        try ctx.finish();
        for (0..m0) |c| {
            const want = silu(cpuQ4Ref(x_vals, n, 0, q0, @intCast(c), false)) * cpuQ4Ref(x_vals, n, 0, q1, @intCast(c), false);
            try testing.expectApproxEqAbs(want, arena_buf.floats()[n + c], 2e-3);
        }
    }

    // 2. 16x16_sk{4,8}_{bf16,f32} across tails & alignments (including odd DFlash2)
    {
        const n: u32 = 192;
        const m: u32 = 35;
        const q = try makeQ4Mat(a, rng, m, n);
        for ([_]u32{ 3, 16, 19 }) |rows| {
            const x_vals = try a.alloc(f32, @as(usize, rows) * n);
            for (x_vals) |*v| v.* = randFloat(rng, 1.2);
            for ([_]usize{ 0, 8, 3 }) |wpad| {
                const spad: usize = if (wpad == 3) 1 else 0;
                const bpad: usize = if (wpad == 3) 1 else 0;
                const xpad: usize = if (wpad == 3) 1 else 0;
                const wb = try ctx.allocBytes(wpad + q.w_bytes.len + 16);
                defer wb.deinit();
                @memcpy(std.mem.sliceAsBytes(wb.floats())[wpad .. wpad + q.w_bytes.len], q.w_bytes);
                const sb = try ctx.allocBytes(spad + q.s_u16.len * 2 + 8);
                defer sb.deinit();
                @memcpy(std.mem.sliceAsBytes(sb.floats())[spad .. spad + q.s_u16.len * 2], std.mem.sliceAsBytes(q.s_u16));
                const bb = try ctx.allocBytes(bpad + q.b_u16.len * 2 + 8);
                defer bb.deinit();
                @memcpy(std.mem.sliceAsBytes(bb.floats())[bpad .. bpad + q.b_u16.len * 2], std.mem.sliceAsBytes(q.b_u16));
                const xbuf = try ctx.alloc(xpad + @as(usize, rows) * n + 4);
                defer xbuf.deinit();
                @memcpy(xbuf.floats()[xpad .. xpad + @as(usize, rows) * n], x_vals);
                const bbuf = try ctx.allocBytes(@as(usize, rows) * n * 2 + 8);
                defer bbuf.deinit();
                const ybuf = try ctx.alloc(@as(usize, rows) * m);
                defer ybuf.deinit();

                var pp: gpu.Params = .{ .x = @intCast(xpad), .xs = n, .row0 = 0, .rows = rows, .n = n };
                const pack_n: usize = if (xpad % 4 == 0) @as(usize, rows) * (n / 4) else @as(usize, rows) * n;
                try gpu.dispatch(ctx, "mk_gl_f32_to_bf16", &.{ xbuf, bbuf }, &pp, pack_n, 256);
                try ctx.finish();

                const p: gpu.Params = .{ .w = wpad, .s = spad, .b = bpad, .rows = rows, .x = @intCast(xpad), .xs = n, .y = 0, .ys = m, .n = n, .m = m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2 };
                const tgs = ((@as(usize, rows) + 15) / 16) * ((@as(usize, m) + 15) / 16);
                const variants = [_]struct { kn: [:0]const u8, grp: usize, bf16: bool }{
                    .{ .kn = "mk_gl_q4_bf16_nax_16x16_sk4_bf16", .grp = 128, .bf16 = true },
                    .{ .kn = "mk_gl_q4_bf16_nax_16x16_sk8_bf16", .grp = 256, .bf16 = true },
                    .{ .kn = "mk_gl_q4_bf16_nax_16x16_sk4_f32", .grp = 128, .bf16 = false },
                    .{ .kn = "mk_gl_q4_bf16_nax_16x16_sk8_f32", .grp = 256, .bf16 = false },
                };
                for (variants) |v| {
                    try gpu.dispatch(ctx, v.kn, &.{ if (v.bf16) bbuf else xbuf, wb, sb, bb, ybuf }, &p, tgs * v.grp, v.grp);
                    try ctx.finish();
                    const ng = n / 64;
                    const rb = n / 2;
                    for (0..rows) |r| for (0..m) |c| {
                        var ref: f64 = 0.0;
                        for (0..ng) |g| {
                            const sw = bf16FromBits(q.s_u16[c * ng + g]);
                            const bw = bf16FromBits(q.b_u16[c * ng + g]);
                            for (0..64) |i| {
                                const k = g * 64 + i;
                                const byte = q.w_bytes[c * rb + k / 2];
                                const nib: u8 = if ((k & 1) == 0) (byte & 0x0f) else (byte >> 4);
                                const wq = bf16Round(sw * @as(f32, @floatFromInt(nib)) + bw);
                                ref += @as(f64, wq) * @as(f64, bf16Round(x_vals[r * n + k]));
                            }
                        }
                        try testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), ybuf.floats()[r * m + c], 2e-3);
                    };
                }
            }
        }
    }

    // 3. Tiled FlashAttention: bf16 ungated, bf16 elem-gated, f32 elem-gated
    {
        const rows: u32 = 37;
        const pos: u32 = 11;
        const heads: u32 = 4;
        const kv_heads: u32 = 2;
        const dim: u32 = 128;
        const cap: u32 = 24; // exercises ring wrap
        const window: u32 = 16;
        const total_kv: u32 = pos + rows;
        const q_w = heads * dim;
        const kv_w = kv_heads * dim;
        const scale: f32 = 0.125;

        const ab = try ctx.alloc(@as(usize, rows) * q_w * 3);
        defer ab.deinit();
        const k_f32 = try ctx.alloc(@as(usize, cap) * kv_w);
        defer k_f32.deinit();
        const v_f32 = try ctx.alloc(@as(usize, cap) * kv_w);
        defer v_f32.deinit();
        const k_bf16 = try ctx.allocBytes(@as(usize, cap) * kv_w * 2);
        defer k_bf16.deinit();
        const v_bf16 = try ctx.allocBytes(@as(usize, cap) * kv_w * 2);
        defer v_bf16.deinit();

        const af = ab.floats();
        for (0..@as(usize, rows) * q_w) |i| af[i] = randFloat(rng, 0.8);
        for (0..@as(usize, rows) * q_w) |i| af[@as(usize, rows) * q_w + i] = randFloat(rng, 1.5);
        const kb_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(k_bf16.floats()));
        const vb_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(v_bf16.floats()));
        for (0..total_kv) |t| {
            const slot = t % cap;
            for (0..kv_w) |d| {
                const kv = randFloat(rng, 0.8);
                const vv = randFloat(rng, 0.8);
                k_f32.floats()[slot * kv_w + d] = kv;
                v_f32.floats()[slot * kv_w + d] = vv;
                kb_u16[slot * kv_w + d] = bf16Bits(kv);
                vb_u16[slot * kv_w + d] = bf16Bits(vv);
            }
        }

        const g_off: u32 = rows * q_w;
        const y_off: u32 = rows * q_w * 2;
        const tgs = @as(usize, (rows + 31) / 32) * heads;
        const ap: gpu.Params = .{
            .rows = rows, .row0 = 0, .pos = pos, .heads = heads, .kv_heads = kv_heads, .dim = dim,
            .window = window, .capacity = cap, .scale = scale, .x = 0, .xs = q_w, .z = g_off, .zs = q_w,
            .y = y_off, .ys = q_w, .act_b = 2,
        };
        for ([_]struct { kn: [:0]const u8, bf16: bool, gated: bool }{
            .{ .kn = "mk_gl_mlx_attention_bf16", .bf16 = true, .gated = false },
            .{ .kn = "mk_gl_mlx_attention_bf16_gated_elem", .bf16 = true, .gated = true },
            .{ .kn = "mk_gl_mlx_attention_f32_gated_elem", .bf16 = false, .gated = true },
        }) |tc| {
            try gpu.dispatch(ctx, tc.kn, &.{ ab, if (tc.bf16) k_bf16 else k_f32, if (tc.bf16) v_bf16 else v_f32 }, &ap, tgs * 128, 128);
            try ctx.finish();
            for ([_]usize{ 0, 1, 31, 36 }) |r| for (0..heads) |h| {
                const kvh = h / (heads / kv_heads);
                const cur_pos = pos + r;
                const st = if (cur_pos + 1 > window) cur_pos + 1 - window else 0;
                var max_s: f32 = -std.math.inf(f32);
                const scores = try a.alloc(f32, cur_pos + 1 - st);
                for (st..cur_pos + 1) |t| {
                    const slot = t % cap;
                    var dotv: f32 = 0.0;
                    for (0..dim) |di| {
                        const kv = if (tc.bf16) bf16FromBits(kb_u16[slot * kv_w + kvh * dim + di]) else k_f32.floats()[slot * kv_w + kvh * dim + di];
                        dotv += af[r * q_w + h * dim + di] * kv;
                    }
                    scores[t - st] = dotv * scale;
                    max_s = @max(max_s, scores[t - st]);
                }
                var denom: f32 = 0.0;
                for (scores) |sv| denom += @exp(sv - max_s);
                for (0..dim) |di| {
                    var acc: f32 = 0.0;
                    for (st..cur_pos + 1) |t| {
                        const slot = t % cap;
                        const w = @exp(scores[t - st] - max_s) / denom;
                        const vv = if (tc.bf16) bf16FromBits(vb_u16[slot * kv_w + kvh * dim + di]) else v_f32.floats()[slot * kv_w + kvh * dim + di];
                        acc += w * vv;
                    }
                    const want = if (tc.gated) acc * (1.0 / (1.0 + @exp(-af[g_off + r * q_w + h * dim + di]))) else acc;
                    try testing.expectApproxEqAbs(want, af[y_off + r * q_w + h * dim + di], 5e-4);
                }
            };
        }
    }

    // 3b. Zero-barrier NAX FlashAttention BF16 (contiguous AND ring-wrapped with tail/seam blocks)
    {
        for ([_]struct { rows: u32, pos: u32, cap: u32, window: u32 }{
            .{ .rows = 71, .pos = 0, .cap = 96, .window = 0 },
            .{ .rows = 71, .pos = 19, .cap = 48, .window = 16 },
        }) |geo| {
            const heads: u32 = 4;
            const kv_heads: u32 = 2;
            const dim: u32 = 128;
            const total_kv: u32 = geo.pos + geo.rows;
            const q_w = heads * dim;
            const kv_w = kv_heads * dim;
            const scale: f32 = 0.125;

            const ab = try ctx.alloc(@as(usize, geo.rows) * q_w * 3);
            defer ab.deinit();
            const k_bf16 = try ctx.allocBytes(@as(usize, geo.cap) * kv_w * 2);
            defer k_bf16.deinit();
            const v_bf16 = try ctx.allocBytes(@as(usize, geo.cap) * kv_w * 2);
            defer v_bf16.deinit();

            const af = ab.floats();
            for (0..@as(usize, geo.rows) * q_w) |i| af[i] = randFloat(rng, 0.8);
            for (0..@as(usize, geo.rows) * q_w) |i| af[@as(usize, geo.rows) * q_w + i] = randFloat(rng, 1.5);
            const kb_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(k_bf16.floats()));
            const vb_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(v_bf16.floats()));
            for (0..total_kv) |t| {
                const slot = t % geo.cap;
                for (0..kv_w) |d| {
                    kb_u16[slot * kv_w + d] = bf16Bits(randFloat(rng, 0.8));
                    vb_u16[slot * kv_w + d] = bf16Bits(randFloat(rng, 0.8));
                }
            }

            const g_off: u32 = geo.rows * q_w;
            const y_off: u32 = geo.rows * q_w * 2;
            const tgs = @as(usize, (geo.rows + 63) / 64) * heads;
            const ap: gpu.Params = .{
                .rows = geo.rows, .row0 = 0, .pos = geo.pos, .heads = heads, .kv_heads = kv_heads, .dim = dim,
                .window = geo.window, .capacity = geo.cap, .scale = scale, .x = 0, .xs = q_w, .z = g_off, .zs = q_w,
                .y = y_off, .ys = q_w, .act_b = 2,
            };
            for ([_]struct { kn: [:0]const u8, gated: bool }{
                .{ .kn = "mk_gl_nax_attention_bf16", .gated = false },
                .{ .kn = "mk_gl_nax_attention_bf16_gated_elem", .gated = true },
            }) |tc| {
                try gpu.dispatch(ctx, tc.kn, &.{ ab, k_bf16, v_bf16 }, &ap, tgs * 128, 128);
                try ctx.finish();
                for ([_]usize{ 0, 1, 31, 32, 63, 70 }) |r| for (0..heads) |h| {
                    const kvh = h / (heads / kv_heads);
                    const cur_pos = geo.pos + r;
                    const st = if (geo.window != 0 and cur_pos + 1 > geo.window) cur_pos + 1 - geo.window else 0;
                    var max_s: f32 = -std.math.inf(f32);
                    const scores = try a.alloc(f32, cur_pos + 1 - st);
                    for (st..cur_pos + 1) |t| {
                        const slot = t % geo.cap;
                        var dotv: f32 = 0.0;
                        for (0..dim) |di| {
                            const kv = bf16FromBits(kb_u16[slot * kv_w + kvh * dim + di]);
                            dotv += bf16Round(af[r * q_w + h * dim + di]) * kv;
                        }
                        scores[t - st] = dotv * scale;
                        max_s = @max(max_s, scores[t - st]);
                    }
                    var denom: f32 = 0.0;
                    for (scores) |sv| denom += @exp(sv - max_s);
                    for (0..dim) |di| {
                        var acc: f32 = 0.0;
                        for (st..cur_pos + 1) |t| {
                            const slot = t % geo.cap;
                            const w = @exp(scores[t - st] - max_s) / denom;
                            const vv = bf16FromBits(vb_u16[slot * kv_w + kvh * dim + di]);
                            acc += w * vv;
                        }
                        const want = if (tc.gated) acc * (1.0 / (1.0 + @exp(-af[g_off + r * q_w + h * dim + di]))) else acc;
                        try testing.expectApproxEqAbs(want, af[y_off + r * q_w + h * dim + di], 2e-3);
                    }
                };
            }
        }
    }

    // 4. Zero-TG mk_gl_attn_prep_noscale (RoPE + NoPE, FP32 + BF16 KV)
    {
        const rows: u32 = 3;
        const pos: u32 = 9;
        const heads: u32 = 4;
        const kv_heads: u32 = 2;
        const dim: u32 = 128;
        const cap: u32 = 8;
        const q_w = heads * dim;
        const kv_w = kv_heads * dim;
        const eps: f32 = 1e-5;

        const freqs = try ctx.alloc(64);
        defer freqs.deinit();
        for (0..64) |j| freqs.floats()[j] = @floatCast(1.0 / std.math.pow(f64, 500000.0, @as(f64, @floatFromInt(2 * j)) / 128.0));

        const q_in = try a.alloc(f32, rows * q_w);
        const k_in = try a.alloc(f32, rows * kv_w);
        const v_in = try a.alloc(f32, rows * kv_w);
        for (q_in) |*v| v.* = randFloat(rng, 1.5);
        for (k_in) |*v| v.* = randFloat(rng, 1.5);
        for (v_in) |*v| v.* = randFloat(rng, 1.5);

        for ([_]bool{ false, true }) |bf16_kv| {
            for ([_]u32{ 0, 128 }) |rot| {
                const ab = try ctx.alloc(rows * (q_w + 2 * kv_w));
                defer ab.deinit();
                const af = ab.floats();
                @memcpy(af[0 .. rows * q_w], q_in);
                @memcpy(af[rows * q_w .. rows * (q_w + kv_w)], k_in);
                @memcpy(af[rows * (q_w + kv_w) ..], v_in);
                const kc = try ctx.allocBytes(cap * kv_w * (if (bf16_kv) @as(usize, 2) else 4));
                defer kc.deinit();
                const vc = try ctx.allocBytes(cap * kv_w * (if (bf16_kv) @as(usize, 2) else 4));
                defer vc.deinit();

                const pp: gpu.Params = .{
                    .rows = rows, .row0 = 0, .pos = pos, .x = 0, .xs = q_w, .y = rows * q_w, .ys = kv_w,
                    .z = rows * (q_w + kv_w), .zs = kv_w, .heads = heads, .kv_heads = kv_heads, .dim = dim,
                    .rot = rot, .n = 0, .eps = eps, .dtype = if (bf16_kv) 1 else 0, .capacity = cap,
                };
                const units: usize = heads + 2 * kv_heads;
                try gpu.dispatch(ctx, "mk_gl_attn_prep_noscale", &.{ ab, freqs, kc, vc }, &pp, @as(usize, rows) * units * 32, 32);
                try ctx.finish();

                const kb_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(kc.floats()));
                const vb_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(vc.floats()));
                for (0..rows) |r| {
                    const slot = (pos + r) % cap;
                    const pf: f32 = @floatFromInt(pos + r);
                    for (0..heads) |h| {
                        var ss: f32 = 0.0;
                        for (0..dim) |d| { const x = q_in[r * q_w + h * dim + d]; ss += x * x; }
                        const inv = 1.0 / @sqrt(ss / 128.0 + eps);
                        for (0..64) |j| {
                            var a0 = q_in[r * q_w + h * dim + j] * inv;
                            var b0 = q_in[r * q_w + h * dim + j + 64] * inv;
                            if (rot == 128) {
                                const th = pf * freqs.floats()[j];
                                const c = @cos(th);
                                const s = @sin(th);
                                const na = a0 * c - b0 * s;
                                const nb = a0 * s + b0 * c;
                                a0 = na; b0 = nb;
                            }
                            try testing.expectApproxEqAbs(a0, af[r * q_w + h * dim + j], 1e-4);
                            try testing.expectApproxEqAbs(b0, af[r * q_w + h * dim + j + 64], 1e-4);
                        }
                    }
                    for (0..kv_heads) |h| {
                        var ss: f32 = 0.0;
                        for (0..dim) |d| { const x = k_in[r * kv_w + h * dim + d]; ss += x * x; }
                        const inv = 1.0 / @sqrt(ss / 128.0 + eps);
                        for (0..64) |j| {
                            var a0 = k_in[r * kv_w + h * dim + j] * inv;
                            var b0 = k_in[r * kv_w + h * dim + j + 64] * inv;
                            if (rot == 128) {
                                const th = pf * freqs.floats()[j];
                                const c = @cos(th);
                                const s = @sin(th);
                                const na = a0 * c - b0 * s;
                                const nb = a0 * s + b0 * c;
                                a0 = na; b0 = nb;
                            }
                            const kidx0 = slot * kv_w + h * dim + j;
                            const kidx1 = slot * kv_w + h * dim + j + 64;
                            const got_k0 = if (bf16_kv) bf16FromBits(kb_u16[kidx0]) else kc.floats()[kidx0];
                            const got_k1 = if (bf16_kv) bf16FromBits(kb_u16[kidx1]) else kc.floats()[kidx1];
                            const ktol: f32 = if (bf16_kv) 1e-2 else 1e-4;
                            try testing.expectApproxEqAbs(a0, got_k0, ktol);
                            try testing.expectApproxEqAbs(b0, got_k1, ktol);
                        }
                        for (0..dim) |d| {
                            const vidx = slot * kv_w + h * dim + d;
                            const want_v = v_in[r * kv_w + h * dim + d];
                            const got_v = if (bf16_kv) bf16FromBits(vb_u16[vidx]) else vc.floats()[vidx];
                            const vtol: f32 = if (bf16_kv) 1e-2 else 1e-4;
                            try testing.expectApproxEqAbs(want_v, got_v, vtol);
                        }
                    }
                }
            }
        }
    }
}

test "glimmer smartResize matches reference candidate search and tie-break" {
    const gv = @import("glimmer_vision.zig");
    const cfg: gv.Config = .{
        .use_ij_pos_encoding = true,
        .layer_types = &.{},
    };
    const cases = [_]struct { w: u32, h: u32, gh: u32, gw: u32 }{
        .{ .w = 336, .h = 224, .gh = 16, .gw = 24 },
        .{ .w = 512, .h = 512, .gh = 38, .gw = 38 },
        .{ .w = 800, .h = 600, .gh = 42, .gw = 56 },
        .{ .w = 1000, .h = 1000, .gh = 72, .gw = 72 },
        .{ .w = 1024, .h = 768, .gh = 54, .gw = 72 },
        .{ .w = 4032, .h = 3024, .gh = 110, .gw = 146 },
    };
    for (cases) |tc| {
        const d = gv.smartResize(tc.w, tc.h, cfg, 4096);
        try testing.expectEqual(tc.gh, d.grid_h);
        try testing.expectEqual(tc.gw, d.grid_w);
        try testing.expect(d.visual_tokens <= 4096);
    }
}
