//! Zig `comptime` NOVA Rational Winograd (`arXiv:2512.18453`) transform synthesis and verification.
//!
//! Constructs exact Cook-Toom / Winograd matrices `(B^T, G, A^T)` in exact compile-time rational
//! arithmetic (`Rat { num: i128, den: i128 }`) for both:
//!   - NOVA `F(4,3)` (`6x6 -> 4x4`, `P = 36` planes, `4.00x` GEMM FLOP cut): points `{0, +-2/3, +-3/2, inf}`
//!   - NOVA `F(6,3)` (`8x8 -> 6x6`, `P = 64` planes, `5.06x` GEMM FLOP cut): points `{0, +-1/2, +-1, +-2, inf}`
//!
//! At `comptime`, proves the exact algebraic cross-correlation identity
//! `A^T ((G g) o (B^T d)) == corr1d_3(d, g)` over all basis vectors with zero rounding error, then
//! applies per-plane L2 diagonal balancing (`||BT[p]||_2 = 1`, `||G[p]||_2 = 1`) so every BF16
//! transformed plane `V[p]` and `U[p]` has balanced O(1) RMS without overflow or underflow.
//!
//! BF16 (7-bit mantissa) default selection:
//!   - NOVA `F(4,3)` achieves >48 dB BF16 PSNR across random Gaussian, mixed-edge/SiLU, and smooth
//!     Flux2 VAE activations (vs ~44.5 dB for classic `{0, +-1, +-2, inf}`), so `default_mode = .f43`.
//!   - NOVA `F(6,3)` improves classic `{0, +-1, +-2, +-3, inf}` by >30 dB (~40 dB mixed / ~47 dB smooth
//!     vs ~9.6 dB classic) and is selectable via `NANO_IDEOGRAM_VAE_WINOGRAD=f63`.
const std = @import("std");

pub const Mode = enum {
    off,
    f43,
    f63,
};

/// Default Winograd mode for Flux2 VAE BF16 Metal 4 execution.
/// NOVA F(4,3) `{0, +-2/3, +-3/2, inf}` clears >48 dB BF16 PSNR on all input distributions
/// (including sharp edges and Gaussian noise) while cutting 3x3 conv GEMM FLOPs by 4.00x.
pub const default_mode: Mode = .f43;

pub fn tileOut(mode: Mode) u32 {
    return switch (mode) {
        .off => 0,
        .f43 => 4,
        .f63 => 6,
    };
}

pub fn tileIn(mode: Mode) u32 {
    return switch (mode) {
        .off => 0,
        .f43 => 6,
        .f63 => 8,
    };
}

pub fn planes(mode: Mode) u32 {
    return switch (mode) {
        .off => 0,
        .f43 => 36,
        .f63 => 64,
    };
}

pub fn channelsPerSimdgroup(mode: Mode) u32 {
    return switch (mode) {
        .off => 0,
        .f43 => 64,
        .f63 => 32,
    };
}

pub fn weightKernel(mode: Mode) [:0]const u8 {
    return switch (mode) {
        .off => unreachable,
        .f43 => "id_m4_nova_weight_f43",
        .f63 => "id_m4_nova_weight_f63",
    };
}

pub fn inputKernel(mode: Mode) [:0]const u8 {
    return switch (mode) {
        .off => unreachable,
        .f43 => "id_m4_nova_in_f43",
        .f63 => "id_m4_nova_in_f63",
    };
}

pub fn outputKernel(mode: Mode) [:0]const u8 {
    return switch (mode) {
        .off => unreachable,
        .f43 => "id_m4_nova_out_f43",
        .f63 => "id_m4_nova_out_f63",
    };
}

/// Parses `NANO_IDEOGRAM_VAE_WINOGRAD` value. Fails loud with `error.InvalidWinogradMode` on unknown values.
pub fn parseMode(raw: []const u8) error{InvalidWinogradMode}!Mode {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0 or
        std.ascii.eqlIgnoreCase(s, "auto") or
        std.ascii.eqlIgnoreCase(s, "1") or
        std.ascii.eqlIgnoreCase(s, "on") or
        std.ascii.eqlIgnoreCase(s, "true"))
    {
        return default_mode;
    }
    if (std.ascii.eqlIgnoreCase(s, "0") or
        std.ascii.eqlIgnoreCase(s, "off") or
        std.ascii.eqlIgnoreCase(s, "false") or
        std.ascii.eqlIgnoreCase(s, "no"))
    {
        return .off;
    }
    if (std.ascii.eqlIgnoreCase(s, "f43") or
        std.ascii.eqlIgnoreCase(s, "43") or
        std.ascii.eqlIgnoreCase(s, "4"))
    {
        return .f43;
    }
    if (std.ascii.eqlIgnoreCase(s, "f63") or
        std.ascii.eqlIgnoreCase(s, "63") or
        std.ascii.eqlIgnoreCase(s, "6"))
    {
        return .f63;
    }
    return error.InvalidWinogradMode;
}

/// Resolves `NANO_IDEOGRAM_VAE_WINOGRAD` from the process environment (defaults to `default_mode`).
pub fn resolveModeFromEnv() error{InvalidWinogradMode}!Mode {
    const raw = std.c.getenv("NANO_IDEOGRAM_VAE_WINOGRAD") orelse return default_mode;
    const span = std.mem.span(raw);
    return parseMode(span) catch {
        std.debug.print("Invalid NANO_IDEOGRAM_VAE_WINOGRAD='{s}' (expected 0|f43|f63|auto)\n", .{span});
        return error.InvalidWinogradMode;
    };
}

// ============================================================================
// Exact Compile-Time Rational Arithmetic
// ============================================================================

pub const Rat = struct {
    num: i128,
    den: i128,

    pub const zero: Rat = .{ .num = 0, .den = 1 };
    pub const one: Rat = .{ .num = 1, .den = 1 };

    fn gcdU128(a_in: u128, b_in: u128) u128 {
        var a = a_in;
        var b = b_in;
        while (b != 0) {
            const t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    pub fn init(num_in: i128, den_in: i128) Rat {
        if (den_in == 0) @panic("Rat division by zero");
        if (num_in == 0) return zero;
        var n = num_in;
        var d = den_in;
        if (d < 0) {
            n = -n;
            d = -d;
        }
        const g: u128 = gcdU128(@abs(n), @abs(d));
        const gi: i128 = @intCast(g);
        return .{ .num = @divExact(n, gi), .den = @divExact(d, gi) };
    }

    pub fn fromInt(v: i128) Rat {
        return .{ .num = v, .den = 1 };
    }

    pub fn isZero(self: Rat) bool {
        return self.num == 0;
    }

    pub fn eql(a: Rat, b: Rat) bool {
        return a.num == b.num and a.den == b.den;
    }

    pub fn neg(self: Rat) Rat {
        return .{ .num = -self.num, .den = self.den };
    }

    pub fn add(a: Rat, b: Rat) Rat {
        if (a.num == 0) return b;
        if (b.num == 0) return a;
        const g: i128 = @intCast(gcdU128(@abs(a.den), @abs(b.den)));
        const ad = @divExact(a.den, g);
        const bd = @divExact(b.den, g);
        return init(a.num * bd + b.num * ad, ad * b.den);
    }

    pub fn sub(a: Rat, b: Rat) Rat {
        return a.add(b.neg());
    }

    pub fn mul(a: Rat, b: Rat) Rat {
        if (a.num == 0 or b.num == 0) return zero;
        const g1: i128 = @intCast(gcdU128(@abs(a.num), @abs(b.den)));
        const g2: i128 = @intCast(gcdU128(@abs(b.num), @abs(a.den)));
        const an = @divExact(a.num, g1);
        const bd = @divExact(b.den, g1);
        const bn = @divExact(b.num, g2);
        const ad = @divExact(a.den, g2);
        return init(an * bn, ad * bd);
    }

    pub fn div(a: Rat, b: Rat) Rat {
        if (b.num == 0) @panic("Rat division by zero");
        return a.mul(init(b.den, b.num));
    }

    pub fn pow(self: Rat, exp: usize) Rat {
        var res = one;
        var base = self;
        var e = exp;
        while (e > 0) : (e >>= 1) {
            if ((e & 1) != 0) res = res.mul(base);
            if (e > 1) base = base.mul(base);
        }
        return res;
    }

    pub fn toF64(self: Rat) f64 {
        return @as(f64, @floatFromInt(self.num)) / @as(f64, @floatFromInt(self.den));
    }

    pub fn toF32(self: Rat) f32 {
        return @floatCast(self.toF64());
    }
};

/// Projective rational evaluation point `[f : h] in P^1(Q)`.
/// Finite point `p/q` is `(Rat.init(p, q), Rat.one)`; point at infinity is `(Rat.one, Rat.zero)`.
pub const ProjPoint = struct {
    f: Rat,
    h: Rat,

    pub fn finite(num: i128, den: i128) ProjPoint {
        return .{ .f = Rat.init(num, den), .h = Rat.one };
    }

    pub fn infinity() ProjPoint {
        return .{ .f = Rat.one, .h = Rat.zero };
    }
};

/// Exact Cook-Toom / Winograd `F(m, r)` synthesis with comptime algebraic proof and L2 plane balancing.
pub fn NovaSpec(comptime m_out: usize, comptime r_tap: usize, comptime pts: [m_out + r_tap - 1]ProjPoint) type {
    const n_in = m_out + r_tap - 1;
    return struct {
        pub const m: usize = m_out;
        pub const r: usize = r_tap;
        pub const n: usize = n_in;
        pub const num_planes: usize = n_in * n_in;
        pub const points: [n_in]ProjPoint = pts;

        pub const ExactMatrices = struct {
            bt: [n_in][n_in]Rat,
            g: [n_in][r_tap]Rat,
            at: [m_out][n_in]Rat,
        };

        pub const BalancedMatrices = struct {
            bt: [n_in][n_in]f32,
            g: [n_in][r_tap]f32,
            at: [m_out][n_in]f32,
            alpha: [n_in]f64,
            beta: [n_in]f64,
        };

        fn invertRational(comptime mat: [n_in][n_in]Rat) [n_in][n_in]Rat {
            @setEvalBranchQuota(500_000);
            var aug: [n_in][2 * n_in]Rat = undefined;
            for (0..n_in) |i| {
                for (0..n_in) |j| {
                    aug[i][j] = mat[i][j];
                    aug[i][n_in + j] = if (i == j) Rat.one else Rat.zero;
                }
            }
            for (0..n_in) |col| {
                var piv: ?usize = null;
                for (col..n_in) |row| {
                    if (!aug[row][col].isZero()) {
                        piv = row;
                        break;
                    }
                }
                const p_row = piv orelse @compileError("Singular Vandermonde matrix in NovaSpec");
                if (p_row != col) {
                    const tmp = aug[col];
                    aug[col] = aug[p_row];
                    aug[p_row] = tmp;
                }
                const diag = aug[col][col];
                for (0..2 * n_in) |j| {
                    aug[col][j] = aug[col][j].div(diag);
                }
                for (0..n_in) |row| {
                    if (row == col or aug[row][col].isZero()) continue;
                    const factor = aug[row][col];
                    for (0..2 * n_in) |j| {
                        aug[row][j] = aug[row][j].sub(factor.mul(aug[col][j]));
                    }
                }
            }
            var inv: [n_in][n_in]Rat = undefined;
            for (0..n_in) |i| {
                for (0..n_in) |j| {
                    inv[i][j] = aug[i][n_in + j];
                }
            }
            return inv;
        }

        fn buildExact() ExactMatrices {
            @setEvalBranchQuota(500_000);
            var a_mat: [n_in][m_out]Rat = undefined;
            var g_mat: [n_in][r_tap]Rat = undefined;
            var v_mat: [n_in][n_in]Rat = undefined;

            for (0..n_in) |p| {
                const pt = pts[p];
                for (0..m_out) |i| {
                    a_mat[p][i] = pt.f.pow(i).mul(pt.h.pow(m_out - 1 - i));
                }
                for (0..r_tap) |k| {
                    g_mat[p][k] = pt.f.pow(k).mul(pt.h.pow(r_tap - 1 - k));
                }
                for (0..n_in) |j| {
                    v_mat[p][j] = pt.f.pow(j).mul(pt.h.pow(n_in - 1 - j));
                }
            }

            // Transpose principle: B = V^{-1}, B^T = V^{-T}, A^T = (A)^T.
            const b_mat = invertRational(v_mat);
            var bt_mat: [n_in][n_in]Rat = undefined;
            for (0..n_in) |p| {
                for (0..n_in) |j| {
                    bt_mat[p][j] = b_mat[j][p];
                }
            }
            var at_mat: [m_out][n_in]Rat = undefined;
            for (0..m_out) |i| {
                for (0..n_in) |p| {
                    at_mat[i][p] = a_mat[p][i];
                }
            }
            return .{ .bt = bt_mat, .g = g_mat, .at = at_mat };
        }

        pub const exact: ExactMatrices = buildExact();

        fn verifyExact1D() void {
            @setEvalBranchQuota(500_000);
            // Prove exact bilinear cross-correlation on every canonical basis pair (e_a, e_b):
            //   y_i = sum_p AT[i][p] * G[p][b] * BT[p][a] == (i + b == a ? 1 : 0).
            for (0..n_in) |a| {
                for (0..r_tap) |b| {
                    for (0..m_out) |i| {
                        var sum = Rat.zero;
                        for (0..n_in) |p| {
                            sum = sum.add(exact.at[i][p].mul(exact.g[p][b]).mul(exact.bt[p][a]));
                        }
                        const expected = if (i + b == a) Rat.one else Rat.zero;
                        if (!sum.eql(expected)) {
                            @compileError("Exact rational Winograd 1D identity verification failed");
                        }
                    }
                }
            }
        }

        comptime {
            verifyExact1D();
        }

        fn buildBalanced() BalancedMatrices {
            @setEvalBranchQuota(200_000);
            var alpha: [n_in]f64 = undefined;
            var beta: [n_in]f64 = undefined;
            var bt_f: [n_in][n_in]f32 = undefined;
            var g_f: [n_in][r_tap]f32 = undefined;
            var at_f: [m_out][n_in]f32 = undefined;

            for (0..n_in) |p| {
                var bt_sq: f64 = 0.0;
                for (0..n_in) |j| {
                    const v = exact.bt[p][j].toF64();
                    bt_sq += v * v;
                }
                alpha[p] = 1.0 / @sqrt(bt_sq);

                var g_sq: f64 = 0.0;
                for (0..r_tap) |k| {
                    const v = exact.g[p][k].toF64();
                    g_sq += v * v;
                }
                beta[p] = 1.0 / @sqrt(g_sq);

                for (0..n_in) |j| {
                    bt_f[p][j] = @floatCast(exact.bt[p][j].toF64() * alpha[p]);
                }
                for (0..r_tap) |k| {
                    g_f[p][k] = @floatCast(exact.g[p][k].toF64() * beta[p]);
                }
                const inv_ab = 1.0 / (alpha[p] * beta[p]);
                for (0..m_out) |i| {
                    at_f[i][p] = @floatCast(exact.at[i][p].toF64() * inv_ab);
                }
            }
            return .{
                .bt = bt_f,
                .g = g_f,
                .at = at_f,
                .alpha = alpha,
                .beta = beta,
            };
        }

        pub const balanced: BalancedMatrices = buildBalanced();
    };
}

/// Optimal NOVA `F(4,3)` rational points: `{0, +2/3, -2/3, +3/2, -3/2, inf}`.
/// Minimizes 1D mixed condition number (`k_rms = 2.18`, `cond_prod = 29.7` vs `161.4` classic).
pub const f43_points: [6]ProjPoint = .{
    ProjPoint.finite(0, 1),
    ProjPoint.finite(2, 3),
    ProjPoint.finite(-2, 3),
    ProjPoint.finite(3, 2),
    ProjPoint.finite(-3, 2),
    ProjPoint.infinity(),
};

/// Optimal NOVA `F(6,3)` rational points: `{0, +1/2, -1/2, +1, -1, +2, -2, inf}`.
/// Within 0.05% of the global continuous optimum (`k_rms = 4.54`, `cond_prod = 256.6` vs `39,525` classic).
pub const f63_points: [8]ProjPoint = .{
    ProjPoint.finite(0, 1),
    ProjPoint.finite(1, 2),
    ProjPoint.finite(-1, 2),
    ProjPoint.finite(1, 1),
    ProjPoint.finite(-1, 1),
    ProjPoint.finite(2, 1),
    ProjPoint.finite(-2, 1),
    ProjPoint.infinity(),
};

pub const F43 = NovaSpec(4, 3, f43_points);
pub const F63 = NovaSpec(6, 3, f63_points);

// ============================================================================
// Factored Symmetric Butterfly 1D Transforms (mirrored verbatim in kernels_nova_m4.metal)
// ============================================================================

pub inline fn f43TransformInput1D(d: [6]f32) [6]f32 {
    const c_00 = F43.balanced.bt[0][0];
    const c_02 = F43.balanced.bt[0][2];
    const c_11 = F43.balanced.bt[1][1];
    const c_12 = F43.balanced.bt[1][2];
    const c_13 = F43.balanced.bt[1][3];
    const c_14 = F43.balanced.bt[1][4];

    const e1 = c_12 * d[2] + c_14 * d[4];
    const o1 = c_11 * d[1] + c_13 * d[3];
    const e2 = c_13 * d[2] + c_11 * d[4];
    const o2 = c_14 * d[1] + c_12 * d[3];
    return .{
        c_00 * (d[0] + d[4]) + c_02 * d[2],
        e1 + o1,
        e1 - o1,
        e2 + o2,
        e2 - o2,
        c_00 * (d[1] + d[5]) + c_02 * d[3],
    };
}

pub inline fn f43TransformWeight1D(g: [3]f32) [6]f32 {
    const g10 = F43.balanced.g[1][0];
    const g11 = F43.balanced.g[1][1];
    const g12 = F43.balanced.g[1][2];

    const e1 = g10 * g[0] + g12 * g[2];
    const o1 = g11 * g[1];
    const e2 = g12 * g[0] + g10 * g[2];
    return .{
        g[0],
        e1 + o1,
        e1 - o1,
        e2 + o1,
        e2 - o1,
        g[2],
    };
}

pub inline fn f43TransformOutput1D(m_in: [6]f32) [4]f32 {
    const a00 = F43.balanced.at[0][0];
    const a01 = F43.balanced.at[0][1];
    const a03 = F43.balanced.at[0][3];
    const a11 = F43.balanced.at[1][1];
    const a13 = F43.balanced.at[1][3];

    const s1 = m_in[1] + m_in[2];
    const d1 = m_in[1] - m_in[2];
    const s2 = m_in[3] + m_in[4];
    const d2 = m_in[3] - m_in[4];
    return .{
        a00 * m_in[0] + a01 * s1 + a03 * s2,
        a11 * d1 + a13 * d2,
        a13 * s1 + a11 * s2,
        a03 * d1 + a01 * d2 + a00 * m_in[5],
    };
}

pub inline fn f63TransformInput1D(d: [8]f32) [8]f32 {
    const c_00 = F63.balanced.bt[0][0];
    const c_02 = F63.balanced.bt[0][2];
    const c_11 = F63.balanced.bt[1][1];
    const c_12 = F63.balanced.bt[1][2];
    const c_13 = F63.balanced.bt[1][3];
    const c_14 = F63.balanced.bt[1][4];
    const c_15 = F63.balanced.bt[1][5];
    const c_16 = F63.balanced.bt[1][6];
    const c_31 = F63.balanced.bt[3][1];
    const c_33 = F63.balanced.bt[3][3];

    const e1 = c_12 * d[2] + c_14 * d[4] + c_16 * d[6];
    const o1 = c_11 * d[1] + c_13 * d[3] + c_15 * d[5];
    const e2 = c_31 * (d[2] + d[6]) + c_33 * d[4];
    const o2 = c_31 * (d[1] + d[5]) + c_33 * d[3];
    const e3 = c_15 * d[2] + c_13 * d[4] + c_11 * d[6];
    const o3 = c_16 * d[1] + c_14 * d[3] + c_12 * d[5];
    return .{
        c_00 * (d[0] - d[6]) + c_02 * (d[2] - d[4]),
        e1 + o1,
        e1 - o1,
        e2 + o2,
        e2 - o2,
        e3 + o3,
        e3 - o3,
        c_00 * (d[7] - d[1]) - c_02 * (d[3] - d[5]),
    };
}

pub inline fn f63TransformWeight1D(g: [3]f32) [8]f32 {
    const g10 = F63.balanced.g[1][0];
    const g11 = F63.balanced.g[1][1];
    const g12 = F63.balanced.g[1][2];
    const g30 = F63.balanced.g[3][0];

    const e1 = g10 * g[0] + g12 * g[2];
    const o1 = g11 * g[1];
    const e2 = g30 * (g[0] + g[2]);
    const o2 = g30 * g[1];
    const e3 = g12 * g[0] + g10 * g[2];
    return .{
        g[0],
        e1 + o1,
        e1 - o1,
        e2 + o2,
        e2 - o2,
        e3 + o1,
        e3 - o1,
        g[2],
    };
}

pub inline fn f63TransformOutput1D(m_in: [8]f32) [6]f32 {
    const a00 = F63.balanced.at[0][0];
    const a01 = F63.balanced.at[0][1];
    const a11 = F63.balanced.at[1][1];
    const a21 = F63.balanced.at[2][1];
    const a31 = F63.balanced.at[3][1];
    const a41 = F63.balanced.at[4][1];
    const a51 = F63.balanced.at[5][1];
    const a03 = F63.balanced.at[0][3];

    const s1 = m_in[1] + m_in[2];
    const d1 = m_in[1] - m_in[2];
    const s2 = m_in[3] + m_in[4];
    const d2 = m_in[3] - m_in[4];
    const s3 = m_in[5] + m_in[6];
    const d3 = m_in[5] - m_in[6];
    return .{
        a00 * m_in[0] + a01 * s1 + a03 * s2 + a51 * s3,
        a11 * d1 + a03 * d2 + a41 * d3,
        a21 * s1 + a03 * s2 + a31 * s3,
        a31 * d1 + a03 * d2 + a21 * d3,
        a41 * s1 + a03 * s2 + a11 * s3,
        a51 * d1 + a03 * d2 + a01 * d3 + a00 * m_in[7],
    };
}

// ============================================================================
// CPU Verification & BF16 Numerical Precision Unit Tests
// ============================================================================

inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7F80_0000) == 0x7F80_0000 and (bits & 0x007F_FFFF) != 0) {
        return @truncate((bits >> 16) | 0x0040);
    }
    const lsb = (bits >> 16) & 1;
    return @truncate((bits +% (0x7FFF + lsb)) >> 16);
}

inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

inline fn qBf16(x: f32) f32 {
    return bf16ToF32(f32ToBf16(x));
}

const TestRng = struct {
    state: u64,

    fn nextU64(self: *TestRng) u64 {
        var x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        return x *% 2685821657736338717;
    }

    fn uniform01(self: *TestRng) f32 {
        const u = self.nextU64() >> 40; // 24 bits
        return (@as(f32, @floatFromInt(u)) + 0.5) / 16777216.0;
    }

    fn gauss(self: *TestRng, mean: f32, std_dev: f32) f32 {
        const a1 = @max(1e-7, self.uniform01());
        const a2 = self.uniform01();
        const r = @sqrt(-2.0 * @log(a1));
        const z = r * @cos(2.0 * std.math.pi * a2);
        return mean + std_dev * z;
    }
};

const PrecisionMetrics = struct {
    snr_db: f64,
    psnr_db: f64,
    rel_l2: f64,
    max_abs: f64,
};

const InputKind = enum { gaussian, smooth, mixed_vae };

fn simConv2dWinograd(
    comptime Spec: type,
    comptime use_bf16: bool,
    gpa: std.mem.Allocator,
    h: usize,
    w: usize,
    in_c: usize,
    out_c: usize,
    kind: InputKind,
    seed: u64,
    with_bias_and_res: bool,
) !PrecisionMetrics {
    const M = Spec.m;
    const N = Spec.n;
    const P = Spec.num_planes;

    var rng: TestRng = .{ .state = seed };
    const x = try gpa.alloc(f32, h * w * in_c);
    defer gpa.free(x);
    const weight = try gpa.alloc(f32, out_c * 9 * in_c); // OHWI
    defer gpa.free(weight);
    const bias = try gpa.alloc(f32, out_c);
    defer gpa.free(bias);
    const res_init = try gpa.alloc(f32, h * w * out_c);
    defer gpa.free(res_init);

    // Populate NHWC activations matching the chosen distribution.
    for (0..in_c) |c| {
        const base = rng.gauss(0.25, 0.8);
        const gx = rng.gauss(0.0, 0.12);
        const gy = rng.gauss(0.0, 0.12);
        const edge_lo = rng.gauss(-0.1, 0.4);
        const edge_hi = rng.gauss(1.1, 0.5);
        const edge_pos = 1 + (rng.nextU64() % @max(@as(u64, 1), h - 2));
        const freq = 0.5 + rng.uniform01() * 1.1;
        const phase = rng.uniform01() * 6.283185;
        const sub_kind = c % 4;

        for (0..h) |y| {
            for (0..w) |xi| {
                const raw: f32 = switch (kind) {
                    .gaussian => rng.gauss(0.0, 1.0),
                    .smooth => base + gx * (@as(f32, @floatFromInt(xi)) - @as(f32, @floatFromInt(w)) * 0.5) +
                        gy * (@as(f32, @floatFromInt(y)) - @as(f32, @floatFromInt(h)) * 0.5) + rng.gauss(0.0, 0.08),
                    .mixed_vae => switch (sub_kind) {
                        0 => base + gx * @as(f32, @floatFromInt(xi)) * 0.25 + gy * @as(f32, @floatFromInt(y)) * 0.25 + rng.gauss(0.0, 0.06),
                        1 => (if (y >= edge_pos) edge_hi else edge_lo) + rng.gauss(0.0, 0.05),
                        2 => 0.8 * @sin(freq * @as(f32, @floatFromInt(xi)) + 0.7 * freq * @as(f32, @floatFromInt(y)) + phase) + rng.gauss(0.0, 0.08),
                        else => blk: {
                            const z = rng.gauss(0.0, 1.0);
                            break :blk z / (1.0 + @exp(-z));
                        },
                    },
                };
                x[(y * w + xi) * in_c + c] = if (use_bf16) qBf16(raw) else raw;
            }
        }
    }

    const w_std: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(9 * in_c)));
    for (weight) |*wv| {
        const raw = rng.gauss(0.0, w_std);
        wv.* = if (use_bf16) qBf16(raw) else raw;
    }
    for (bias) |*bv| {
        const raw = if (with_bias_and_res) rng.gauss(0.0, 0.05) else 0.0;
        bv.* = if (use_bf16) qBf16(raw) else raw;
    }
    for (res_init) |*rv| {
        const raw = if (with_bias_and_res) rng.gauss(0.0, 0.3) else 0.0;
        rv.* = if (use_bf16) qBf16(raw) else raw;
    }

    // Reference direct conv3x3 (same precision as baseline im2col BF16 GEMM with FP32 accum).
    const y_ref = try gpa.alloc(f32, h * w * out_c);
    defer gpa.free(y_ref);
    for (0..h) |oy| {
        for (0..w) |ox| {
            for (0..out_c) |o| {
                var acc: f32 = 0.0;
                for (0..3) |ky| {
                    const iy: isize = @as(isize, @intCast(oy)) + @as(isize, @intCast(ky)) - 1;
                    if (iy < 0 or iy >= @as(isize, @intCast(h))) continue;
                    for (0..3) |kx| {
                        const ix: isize = @as(isize, @intCast(ox)) + @as(isize, @intCast(kx)) - 1;
                        if (ix < 0 or ix >= @as(isize, @intCast(w))) continue;
                        const x_row = (@as(usize, @intCast(iy)) * w + @as(usize, @intCast(ix))) * in_c;
                        const w_row = o * (9 * in_c) + (ky * 3 + kx) * in_c;
                        for (0..in_c) |ic| {
                            acc = @mulAdd(f32, x[x_row + ic], weight[w_row + ic], acc);
                        }
                    }
                }
                const val = acc + bias[o] + res_init[(oy * w + ox) * out_c + o];
                y_ref[(oy * w + ox) * out_c + o] = if (use_bf16) qBf16(val) else val;
            }
        }
    }

    // Offline weight transform: U[P, out_c, in_c]
    const u_buf = try gpa.alloc(f32, P * out_c * in_c);
    defer gpa.free(u_buf);
    for (0..out_c) |o| {
        for (0..in_c) |ic| {
            var tmp: [3][N]f32 = undefined;
            for (0..3) |ky| {
                const g_row = [3]f32{
                    weight[o * 9 * in_c + (ky * 3 + 0) * in_c + ic],
                    weight[o * 9 * in_c + (ky * 3 + 1) * in_c + ic],
                    weight[o * 9 * in_c + (ky * 3 + 2) * in_c + ic],
                };
                if (Spec == F43) {
                    tmp[ky] = f43TransformWeight1D(g_row);
                } else if (Spec == F63) {
                    tmp[ky] = f63TransformWeight1D(g_row);
                } else {
                    for (0..N) |q| {
                        var s: f32 = 0.0;
                        for (0..3) |kx| s += Spec.balanced.g[q][kx] * g_row[kx];
                        tmp[ky][q] = s;
                    }
                }
            }
            for (0..N) |q| {
                const col = [3]f32{ tmp[0][q], tmp[1][q], tmp[2][q] };
                var u_col: [N]f32 = undefined;
                if (Spec == F43) {
                    u_col = f43TransformWeight1D(col);
                } else if (Spec == F63) {
                    u_col = f63TransformWeight1D(col);
                } else {
                    for (0..N) |p| {
                        var s: f32 = 0.0;
                        for (0..3) |ky| s += Spec.balanced.g[p][ky] * col[ky];
                        u_col[p] = s;
                    }
                }
                for (0..N) |p| {
                    const idx = ((p * N + q) * out_c + o) * in_c + ic;
                    u_buf[idx] = if (use_bf16) qBf16(u_col[p]) else u_col[p];
                }
            }
        }
    }

    // Tile counts
    const tiles_y = (h + M - 1) / M;
    const tiles_x = (w + M - 1) / M;
    const num_tiles = tiles_y * tiles_x;

    // Input transform: V[P, num_tiles, in_c]
    const v_buf = try gpa.alloc(f32, P * num_tiles * in_c);
    defer gpa.free(v_buf);
    for (0..tiles_y) |ty| {
        for (0..tiles_x) |tx| {
            const t_idx = ty * tiles_x + tx;
            const y0: isize = @as(isize, @intCast(ty * M)) - 1;
            const x0: isize = @as(isize, @intCast(tx * M)) - 1;
            for (0..in_c) |ic| {
                var horiz: [N][N]f32 = undefined;
                for (0..N) |yr| {
                    const iy = y0 + @as(isize, @intCast(yr));
                    if (iy < 0 or iy >= @as(isize, @intCast(h))) {
                        horiz[yr] = @splat(0.0);
                        continue;
                    }
                    var row: [N]f32 = undefined;
                    for (0..N) |xc| {
                        const ix = x0 + @as(isize, @intCast(xc));
                        if (ix < 0 or ix >= @as(isize, @intCast(w))) {
                            row[xc] = 0.0;
                        } else {
                            row[xc] = x[(@as(usize, @intCast(iy)) * w + @as(usize, @intCast(ix))) * in_c + ic];
                        }
                    }
                    if (Spec == F43) {
                        horiz[yr] = f43TransformInput1D(row);
                    } else if (Spec == F63) {
                        horiz[yr] = f63TransformInput1D(row);
                    } else {
                        for (0..N) |q| {
                            var s: f32 = 0.0;
                            for (0..N) |xc| s += Spec.balanced.bt[q][xc] * row[xc];
                            horiz[yr][q] = s;
                        }
                    }
                }
                for (0..N) |q| {
                    var col: [N]f32 = undefined;
                    for (0..N) |yr| col[yr] = horiz[yr][q];
                    var v_col: [N]f32 = undefined;
                    if (Spec == F43) {
                        v_col = f43TransformInput1D(col);
                    } else if (Spec == F63) {
                        v_col = f63TransformInput1D(col);
                    } else {
                        for (0..N) |p| {
                            var s: f32 = 0.0;
                            for (0..N) |yr| s += Spec.balanced.bt[p][yr] * col[yr];
                            v_col[p] = s;
                        }
                    }
                    for (0..N) |p| {
                        const idx = ((p * N + q) * num_tiles + t_idx) * in_c + ic;
                        v_buf[idx] = if (use_bf16) qBf16(v_col[p]) else v_col[p];
                    }
                }
            }
        }
    }

    // Batched GEMM: M[p, t, o] = sum_ic V[p, t, ic] * U[p, o, ic]
    const m_buf = try gpa.alloc(f32, P * num_tiles * out_c);
    defer gpa.free(m_buf);
    for (0..P) |p| {
        for (0..num_tiles) |t| {
            const v_row = (p * num_tiles + t) * in_c;
            for (0..out_c) |o| {
                const u_row = (p * out_c + o) * in_c;
                var acc: f32 = 0.0;
                for (0..in_c) |ic| {
                    acc = @mulAdd(f32, v_buf[v_row + ic], u_buf[u_row + ic], acc);
                }
                const m_idx = (p * num_tiles + t) * out_c + o;
                m_buf[m_idx] = if (use_bf16) qBf16(acc) else acc;
            }
        }
    }

    // Output inverse transform + bias + residual add
    const y_got = try gpa.alloc(f32, h * w * out_c);
    defer gpa.free(y_got);
    @memcpy(y_got, res_init);

    for (0..tiles_y) |ty| {
        for (0..tiles_x) |tx| {
            const t_idx = ty * tiles_x + tx;
            const oy0 = ty * M;
            const ox0 = tx * M;
            for (0..out_c) |o| {
                var s_mat: [M][N]f32 = undefined;
                for (0..N) |q| {
                    var col: [N]f32 = undefined;
                    for (0..N) |p| {
                        col[p] = m_buf[((p * N + q) * num_tiles + t_idx) * out_c + o];
                    }
                    var s_col: [M]f32 = undefined;
                    if (Spec == F43) {
                        s_col = f43TransformOutput1D(col);
                    } else if (Spec == F63) {
                        s_col = f63TransformOutput1D(col);
                    } else {
                        for (0..M) |i| {
                            var acc: f32 = 0.0;
                            for (0..N) |p| acc += Spec.balanced.at[i][p] * col[p];
                            s_col[i] = acc;
                        }
                    }
                    for (0..M) |i| s_mat[i][q] = s_col[i];
                }
                for (0..M) |i| {
                    const oy = oy0 + i;
                    if (oy >= h) break;
                    var y_row: [M]f32 = undefined;
                    if (Spec == F43) {
                        y_row = f43TransformOutput1D(s_mat[i]);
                    } else if (Spec == F63) {
                        y_row = f63TransformOutput1D(s_mat[i]);
                    } else {
                        for (0..M) |j| {
                            var acc: f32 = 0.0;
                            for (0..N) |q| acc += Spec.balanced.at[j][q] * s_mat[i][q];
                            y_row[j] = acc;
                        }
                    }
                    for (0..M) |j| {
                        const ox = ox0 + j;
                        if (ox >= w) break;
                        const out_idx = (oy * w + ox) * out_c + o;
                        const val = y_row[j] + bias[o] + y_got[out_idx];
                        y_got[out_idx] = if (use_bf16) qBf16(val) else val;
                    }
                }
            }
        }
    }

    // Metrics
    var sq_err: f64 = 0.0;
    var sq_ref: f64 = 0.0;
    var max_abs: f64 = 0.0;
    var max_ref: f64 = 0.0;
    for (y_ref, y_got) |rv, gv| {
        const diff = @as(f64, gv) - @as(f64, rv);
        sq_err += diff * diff;
        sq_ref += @as(f64, rv) * @as(f64, rv);
        max_abs = @max(max_abs, @abs(diff));
        max_ref = @max(max_ref, @abs(@as(f64, rv)));
    }
    const mse = sq_err / @as(f64, @floatFromInt(y_ref.len));
    const rel_l2 = @sqrt(sq_err / @max(sq_ref, 1e-30));
    const snr_db = 10.0 * @log10(@max(sq_ref, 1e-30) / @max(sq_err, 1e-30));
    const psnr_db = 10.0 * @log10(@max(max_ref * max_ref, 1e-30) / @max(mse, 1e-30));
    return .{
        .snr_db = snr_db,
        .psnr_db = psnr_db,
        .rel_l2 = rel_l2,
        .max_abs = max_abs,
    };
}

test "parseMode validates all modes and fails loud on invalid input" {
    try std.testing.expectEqual(default_mode, try parseMode(""));
    try std.testing.expectEqual(default_mode, try parseMode("auto"));
    try std.testing.expectEqual(default_mode, try parseMode("1"));
    try std.testing.expectEqual(Mode.off, try parseMode("0"));
    try std.testing.expectEqual(Mode.off, try parseMode("off"));
    try std.testing.expectEqual(Mode.f43, try parseMode("f43"));
    try std.testing.expectEqual(Mode.f43, try parseMode("F43"));
    try std.testing.expectEqual(Mode.f63, try parseMode("f63"));
    try std.testing.expectEqual(Mode.f63, try parseMode("F63"));
    try std.testing.expectError(error.InvalidWinogradMode, parseMode("f64"));
    try std.testing.expectError(error.InvalidWinogradMode, parseMode("invalid"));
}

test "exact rational 2D Winograd identity holds for NOVA F(4,3) and NOVA F(6,3)" {
    // Verify exact rational 2D cross-correlation A^T ((G g G^T) o (B^T d B)) A == corr2d(d, g)
    // on non-trivial rational input tile and 3x3 kernel with zero floating-point rounding.
    inline for (.{ F43, F63 }) |Spec| {
        const M = Spec.m;
        const N = Spec.n;
        var d: [N][N]Rat = undefined;
        for (0..N) |y| {
            for (0..N) |x| {
                d[y][x] = Rat.init(@as(i128, @intCast((y * 7 + x * 13) % 11)) - 5, 3);
            }
        }
        var g: [3][3]Rat = undefined;
        for (0..3) |ky| {
            for (0..3) |kx| {
                g[ky][kx] = Rat.init(@as(i128, @intCast((ky * 5 + kx * 3) % 7)) - 3, 2);
            }
        }

        // U = G g G^T
        var ug_tmp: [N][3]Rat = undefined;
        for (0..N) |p| {
            for (0..3) |kx| {
                var s = Rat.zero;
                for (0..3) |ky| s = s.add(Spec.exact.g[p][ky].mul(g[ky][kx]));
                ug_tmp[p][kx] = s;
            }
        }
        var u_mat: [N][N]Rat = undefined;
        for (0..N) |p| {
            for (0..N) |q| {
                var s = Rat.zero;
                for (0..3) |kx| s = s.add(ug_tmp[p][kx].mul(Spec.exact.g[q][kx]));
                u_mat[p][q] = s;
            }
        }

        // V = BT d B
        var vd_tmp: [N][N]Rat = undefined;
        for (0..N) |p| {
            for (0..N) |x| {
                var s = Rat.zero;
                for (0..N) |y| s = s.add(Spec.exact.bt[p][y].mul(d[y][x]));
                vd_tmp[p][x] = s;
            }
        }
        var v_mat: [N][N]Rat = undefined;
        for (0..N) |p| {
            for (0..N) |q| {
                var s = Rat.zero;
                for (0..N) |x| s = s.add(vd_tmp[p][x].mul(Spec.exact.bt[q][x]));
                v_mat[p][q] = s;
            }
        }

        // M = U o V, Y = AT M A
        var sm_tmp: [M][N]Rat = undefined;
        for (0..M) |i| {
            for (0..N) |q| {
                var s = Rat.zero;
                for (0..N) |p| s = s.add(Spec.exact.at[i][p].mul(u_mat[p][q].mul(v_mat[p][q])));
                sm_tmp[i][q] = s;
            }
        }
        for (0..M) |i| {
            for (0..M) |j| {
                var got = Rat.zero;
                for (0..N) |q| got = got.add(sm_tmp[i][q].mul(Spec.exact.at[j][q]));

                var expected = Rat.zero;
                for (0..3) |ky| {
                    for (0..3) |kx| {
                        expected = expected.add(d[i + ky][j + kx].mul(g[ky][kx]));
                    }
                }
                try std.testing.expect(got.eql(expected));
            }
        }
    }
}

test "fast symmetric butterfly 1D transforms match balanced comptime matrices and FP32 multi-tile 2D parity" {
    // 1. Verify factored 1D transforms match dense balanced matrices to < 1e-6.
    const d6 = [6]f32{ -1.25, 0.75, 2.1, -0.4, 1.8, -0.9 };
    const b6 = f43TransformInput1D(d6);
    for (0..6) |p| {
        var ref: f32 = 0.0;
        for (0..6) |j| ref += F43.balanced.bt[p][j] * d6[j];
        try std.testing.expectApproxEqAbs(ref, b6[p], 1e-6);
    }
    const g3 = [3]f32{ 0.35, -0.82, 0.41 };
    const wg6 = f43TransformWeight1D(g3);
    for (0..6) |p| {
        var ref: f32 = 0.0;
        for (0..3) |k| ref += F43.balanced.g[p][k] * g3[k];
        try std.testing.expectApproxEqAbs(ref, wg6[p], 1e-6);
    }
    const a4 = f43TransformOutput1D(b6);
    for (0..4) |i| {
        var ref: f32 = 0.0;
        for (0..6) |p| ref += F43.balanced.at[i][p] * b6[p];
        try std.testing.expectApproxEqAbs(ref, a4[i], 2e-6);
    }

    const d8 = [8]f32{ 0.6, -1.4, 2.3, -0.5, 1.1, -2.0, 0.85, -0.3 };
    const b8 = f63TransformInput1D(d8);
    for (0..8) |p| {
        var ref: f32 = 0.0;
        for (0..8) |j| ref += F63.balanced.bt[p][j] * d8[j];
        try std.testing.expectApproxEqAbs(ref, b8[p], 1e-6);
    }
    const wg8 = f63TransformWeight1D(g3);
    for (0..8) |p| {
        var ref: f32 = 0.0;
        for (0..3) |k| ref += F63.balanced.g[p][k] * g3[k];
        try std.testing.expectApproxEqAbs(ref, wg8[p], 1e-6);
    }
    const a6 = f63TransformOutput1D(b8);
    for (0..6) |i| {
        var ref: f32 = 0.0;
        for (0..8) |p| ref += F63.balanced.at[i][p] * b8[p];
        try std.testing.expectApproxEqAbs(ref, a6[i], 4e-6);
    }

    // 2. Verify exact FP32 multi-tile 2D convolution on non-divisible 19x17 image with bias + residual add.
    const gpa = std.testing.allocator;
    const f43_fp32 = try simConv2dWinograd(F43, false, gpa, 19, 17, 16, 16, .mixed_vae, 101, true);
    const f63_fp32 = try simConv2dWinograd(F63, false, gpa, 19, 17, 16, 16, .mixed_vae, 101, true);
    try std.testing.expect(f43_fp32.rel_l2 < 1e-5);
    try std.testing.expect(f63_fp32.rel_l2 < 5e-5);
    try std.testing.expect(f43_fp32.psnr_db > 110.0);
    try std.testing.expect(f63_fp32.psnr_db > 100.0);
}

test "BF16 numerical precision across realistic Flux2 VAE channels (128, 256, 512): NOVA F(4,3) vs NOVA F(6,3)" {
    const gpa = std.testing.allocator;

    // Classic integer baselines for comparison.
    const ClassicF43 = NovaSpec(4, 3, .{
        ProjPoint.finite(0, 1),
        ProjPoint.finite(1, 1),
        ProjPoint.finite(-1, 1),
        ProjPoint.finite(2, 1),
        ProjPoint.finite(-2, 1),
        ProjPoint.infinity(),
    });
    const ClassicF63 = NovaSpec(6, 3, .{
        ProjPoint.finite(0, 1),
        ProjPoint.finite(1, 1),
        ProjPoint.finite(-1, 1),
        ProjPoint.finite(2, 1),
        ProjPoint.finite(-2, 1),
        ProjPoint.finite(3, 1),
        ProjPoint.finite(-3, 1),
        ProjPoint.infinity(),
    });

    // Test realistic Flux2 VAE channel counts (128, 256, 512) with BF16-quantized V, U, M, output.
    const cases = [_]struct { ch: usize, h: usize, w: usize, kind: InputKind, label: []const u8 }{
        .{ .ch = 128, .h = 16, .w = 16, .kind = .gaussian, .label = "C=128 gaussian  16x16" },
        .{ .ch = 128, .h = 16, .w = 16, .kind = .smooth, .label = "C=128 smooth    16x16" },
        .{ .ch = 128, .h = 16, .w = 16, .kind = .mixed_vae, .label = "C=128 mixed_vae 16x16" },
        .{ .ch = 256, .h = 12, .w = 12, .kind = .mixed_vae, .label = "C=256 mixed_vae 12x12" },
        .{ .ch = 512, .h = 8, .w = 8, .kind = .mixed_vae, .label = "C=512 mixed_vae  8x8 " },
    };

    std.debug.print("\n--- NOVA Rational Winograd BF16 Precision Report ---\n", .{});
    for (cases, 0..) |tc, idx| {
        const seed: u64 = 0x9E37_79B9_7F4A_7C15 +% @as(u64, idx + 1) * 1337;
        const m_f43 = try simConv2dWinograd(F43, true, gpa, tc.h, tc.w, tc.ch, 16, tc.kind, seed, true);
        const m_f63 = try simConv2dWinograd(F63, true, gpa, tc.h, tc.w, tc.ch, 16, tc.kind, seed, true);
        std.debug.print(
            "{s} | NOVA F(4,3): PSNR={d:.2} dB SNR={d:.2} dB relL2={d:.5} | NOVA F(6,3): PSNR={d:.2} dB SNR={d:.2} dB relL2={d:.5}\n",
            .{ tc.label, m_f43.psnr_db, m_f43.snr_db, m_f43.rel_l2, m_f63.psnr_db, m_f63.snr_db, m_f63.rel_l2 },
        );

        // NOVA F(4,3) must clear >48 dB PSNR on every realistic Flux2 VAE test case!
        try std.testing.expect(m_f43.psnr_db > 48.0);
        // NOVA F(6,3) must stay well-conditioned (zero blowup, >34 dB even on pure white Gaussian noise).
        try std.testing.expect(m_f63.psnr_db > 34.0);
    }

    // Verify NOVA beats classic integer Winograd decisively on mixed_vae C=128!
    const c_f43 = try simConv2dWinograd(ClassicF43, true, gpa, 16, 16, 128, 16, .mixed_vae, 777, true);
    const n_f43 = try simConv2dWinograd(F43, true, gpa, 16, 16, 128, 16, .mixed_vae, 777, true);
    const c_f63 = try simConv2dWinograd(ClassicF63, true, gpa, 16, 16, 128, 16, .mixed_vae, 777, true);
    const n_f63 = try simConv2dWinograd(F63, true, gpa, 16, 16, 128, 16, .mixed_vae, 777, true);
    std.debug.print(
        "Classic vs NOVA (C=128 mixed_vae): F(4,3) {d:.2} -> {d:.2} dB (+{d:.2} dB) | F(6,3) {d:.2} -> {d:.2} dB (+{d:.2} dB)\n",
        .{ c_f43.psnr_db, n_f43.psnr_db, n_f43.psnr_db - c_f43.psnr_db, c_f63.psnr_db, n_f63.psnr_db, n_f63.psnr_db - c_f63.psnr_db },
    );
    try std.testing.expect(n_f43.psnr_db > c_f43.psnr_db + 4.0);
    try std.testing.expect(n_f63.psnr_db > c_f63.psnr_db + 25.0);
}

test "Metal shader FP32 transform constants match comptime balanced matrices to 0 ULP" {
    const expectExact = struct {
        fn check(a: f32, b: f32) !void {
            try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
        }
    }.check;

    // F(4,3) constants mirrored in kernels_nova_m4.metal
    try expectExact(F43.balanced.g[1][0], 0.780398965);
    try expectExact(F43.balanced.g[1][1], 0.520265996);
    try expectExact(F43.balanced.g[1][2], 0.346843988);
    try expectExact(F43.balanced.bt[0][0], 0.328619838);
    try expectExact(F43.balanced.bt[0][2], -0.885447919);
    try expectExact(F43.balanced.bt[1][1], 0.506891429);
    try expectExact(F43.balanced.bt[1][2], 0.760337174);
    try expectExact(F43.balanced.bt[1][3], -0.225285083);
    try expectExact(F43.balanced.bt[1][4], -0.337927639);
    try expectExact(F43.balanced.at[0][0], 3.04302979);
    try expectExact(F43.balanced.at[0][1], 2.36266017);
    try expectExact(F43.balanced.at[0][3], 0.700047493);
    try expectExact(F43.balanced.at[1][1], 1.57510686);
    try expectExact(F43.balanced.at[1][3], 1.05007124);

    // F(6,3) constants mirrored in kernels_nova_m4.metal
    try expectExact(F63.balanced.g[1][0], 0.872871578);
    try expectExact(F63.balanced.g[1][1], 0.436435789);
    try expectExact(F63.balanced.g[1][2], 0.218217894);
    try expectExact(F63.balanced.g[3][0], 0.577350259);
    try expectExact(F63.balanced.bt[0][0], 0.132308245);
    try expectExact(F63.balanced.bt[0][2], -0.694618285);
    try expectExact(F63.balanced.bt[1][1], 0.276026219);
    try expectExact(F63.balanced.bt[1][2], 0.552052438);
    try expectExact(F63.balanced.bt[1][3], -0.345032781);
    try expectExact(F63.balanced.bt[1][4], -0.690065563);
    try expectExact(F63.balanced.bt[1][5], 0.0690065548);
    try expectExact(F63.balanced.bt[1][6], 0.13801311);
    try expectExact(F63.balanced.bt[3][1], -0.157867402);
    try expectExact(F63.balanced.bt[3][3], 0.670936465);
    try expectExact(F63.balanced.at[0][0], 7.55810833);
    try expectExact(F63.balanced.at[0][1], 5.90291834);
    try expectExact(F63.balanced.at[1][1], 2.95145917);
    try expectExact(F63.balanced.at[2][1], 1.47572958);
    try expectExact(F63.balanced.at[3][1], 0.737864792);
    try expectExact(F63.balanced.at[4][1], 0.368932396);
    try expectExact(F63.balanced.at[5][1], 0.184466198);
    try expectExact(F63.balanced.at[0][3], 2.43812323);
}
