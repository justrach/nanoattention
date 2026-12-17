//! The log-mel front end NeMo trains Parakeet on (`FilterbankFeatures`),
//! on the host in float64: pre-emphasis, a 512-point STFT of zero-centred
//! frames under a symmetric 400-sample Hann window, 128 Slaney mel filters,
//! natural log with a 2^-24 guard, then per-feature normalisation over the
//! valid frames (unbiased deviation, eps added to it). The extra frame the
//! centred STFT emits is dropped, as NeMo's length mask hides it: a clip of
//! n samples gives floor(n / hop) frames. Output is time-major: frame t's
//! bins are `out[t * mels ..][0..mels]`.
const std = @import("std");
const Config = @import("config.zig").Config;

const n_fft = 512;
const half_fft = n_fft / 2;
const bins = half_fft + 1;
const HalfIndex = std.math.IntFittingRange(0, half_fft - 1);

pub const Frontend = struct {
    gpa: std.mem.Allocator,
    mels: usize,
    hop: usize,
    pre_emphasis: f64,
    /// The window, centred in the FFT frame.
    window: [n_fft]f64,
    /// [mels][bins] triangular weights, and the bins [from, to) where each
    /// filter is not zero: a triangle covers a few of the 257.
    filters: []f64,
    spans: [][2]u16,
    /// Stage with half-length h uses contiguous twiddles [h, 2*h).
    cos_table: [n_fft]f64,
    sin_table: [n_fft]f64,

    pub fn init(gpa: std.mem.Allocator, c: *const Config) !Frontend {
        var f: Frontend = .{
            .gpa = gpa,
            .mels = c.mels,
            .hop = c.hop,
            .pre_emphasis = c.pre_emphasis,
            .window = @splat(0),
            .filters = try gpa.alloc(f64, c.mels * bins),
            .spans = try gpa.alloc([2]u16, c.mels),
            .cos_table = undefined,
            .sin_table = undefined,
        };
        const win = c.win_length;
        const lead = (n_fft - win) / 2;
        for (0..win) |i| f.window[lead + i] = 0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(win - 1)));
        var half: usize = 1;
        while (half < n_fft) : (half *= 2) {
            const step = n_fft / (2 * half);
            for (0..half) |i| {
                const angle = -2.0 * std.math.pi * @as(f64, @floatFromInt(i * step)) / n_fft;
                f.cos_table[half + i] = @cos(angle);
                f.sin_table[half + i] = @sin(angle);
            }
        }
        slaney(f.filters, c.mels, @floatFromInt(c.sample_rate), c.f_min, c.f_max);
        for (f.spans, 0..) |*span, m| {
            const row = f.filters[m * bins ..][0..bins];
            var from: u16 = 0;
            while (from < bins and row[from] == 0) from += 1;
            var to: u16 = bins;
            while (to > from and row[to - 1] == 0) to -= 1;
            span.* = .{ from, to };
        }
        return f;
    }

    pub fn deinit(f: *Frontend) void {
        f.gpa.free(f.spans);
        f.gpa.free(f.filters);
    }

    /// Frames a clip of `samples` gives.
    pub fn frames(f: *const Frontend, samples: usize) usize {
        return samples / f.hop;
    }

    /// The normalised log-mel features of `pcm` (16 kHz, one channel):
    /// `frames(pcm.len) * mels` values, the caller's to free. At least two
    /// frames are needed for a deviation.
    pub fn compute(f: *const Frontend, gpa: std.mem.Allocator, pcm: []const f32) ![]f32 {
        const count = f.frames(pcm.len);
        if (count < 2) return error.AudioTooShort;
        const out = try gpa.alloc(f32, count * f.mels);
        errdefer gpa.free(out);
        // Pre-emphasised and centre-padded with n_fft/2 zeros each side.
        const padded = try gpa.alloc(f64, pcm.len + n_fft);
        defer gpa.free(padded);
        @memset(padded[0 .. n_fft / 2], 0);
        @memset(padded[n_fft / 2 + pcm.len ..], 0);
        for (pcm, 0..) |s, i| padded[n_fft / 2 + i] = @as(f64, s) - (if (i == 0) 0 else f.pre_emphasis * @as(f64, pcm[i - 1]));

        var power: [bins]f64 = undefined;
        for (0..count) |t| {
            f.powerSpectrum(padded[t * f.hop ..][0..n_fft], &power);
            for (0..f.mels) |m| {
                var sum: f64 = 0;
                const span = f.spans[m];
                for (f.filters[m * bins ..][span[0]..span[1]], power[span[0]..span[1]]) |w, p| sum += w * p;
                out[t * f.mels + m] = @floatCast(@log(@as(f64, @as(f32, @floatCast(sum))) + 0x1p-24));
            }
        }
        // Per mel bin over the clip: zero mean, unit (unbiased) deviation.
        const stats = try gpa.alloc(f64, 2 * f.mels);
        defer gpa.free(stats);
        @memset(stats, 0);
        const means = stats[0..f.mels];
        const deviations = stats[f.mels..];
        const V8f = @Vector(8, f32);
        const V8d = @Vector(8, f64);
        // Accumulate each bin in time order, scanning consecutive samples across SIMD lanes.
        for (0..count) |t| {
            const row = out[t * f.mels ..][0..f.mels];
            var m: usize = 0;
            while (m + 8 <= f.mels) : (m += 8) {
                const v: V8d = @floatCast(@as(V8f, row[m..][0..8].*));
                means[m..][0..8].* = @as(V8d, means[m..][0..8].*) + v;
            }
            while (m < f.mels) : (m += 1) means[m] += row[m];
        }
        const count_f: f64 = @floatFromInt(count);
        for (means) |*mean| mean.* /= count_f;
        for (0..count) |t| {
            const row = out[t * f.mels ..][0..f.mels];
            var m: usize = 0;
            while (m + 8 <= f.mels) : (m += 8) {
                const v: V8d = @floatCast(@as(V8f, row[m..][0..8].*));
                const delta = v - @as(V8d, means[m..][0..8].*);
                deviations[m..][0..8].* = @mulAdd(V8d, delta, delta, deviations[m..][0..8].*);
            }
            while (m < f.mels) : (m += 1) {
                const delta = @as(f64, row[m]) - means[m];
                deviations[m] += delta * delta;
            }
        }
        for (deviations) |*sq| sq.* = @sqrt(sq.* / @as(f64, @floatFromInt(count - 1))) + 1e-5;
        for (0..count) |t| {
            const row = out[t * f.mels ..][0..f.mels];
            var m: usize = 0;
            while (m + 8 <= f.mels) : (m += 8) {
                const v: V8d = @floatCast(@as(V8f, row[m..][0..8].*));
                const normed = (v - @as(V8d, means[m..][0..8].*)) / @as(V8d, deviations[m..][0..8].*);
                row[m..][0..8].* = @as(V8f, @floatCast(normed));
            }
            while (m < f.mels) : (m += 1) {
                row[m] = @floatCast((@as(f64, row[m]) - means[m]) / deviations[m]);
            }
        }
        return out;
    }

    /// Pack the even/odd samples into one half-size complex FFT. Its mirrored
    /// bins recover the two real transforms; the last radix-2 step gives the
    /// full real spectrum. NeMo rounds power to float32 before mel filtering.
    fn powerSpectrum(f: *const Frontend, frame: *const [n_fft]f64, power: *[bins]f64) void {
        var re: [half_fft]f64 = undefined;
        var im: [half_fft]f64 = undefined;
        for (0..half_fft) |i| {
            const j: usize = @bitReverse(@as(HalfIndex, @intCast(i)));
            re[j] = frame[2 * i] * f.window[2 * i];
            im[j] = frame[2 * i + 1] * f.window[2 * i + 1];
        }
        f.fftButterflies(&re, &im);
        // Split even and odd transforms, then finish one radix-2 stage.
        const dc = re[0] + im[0];
        const nyquist = re[0] - im[0];
        power[0] = @as(f32, @floatCast(dc * dc));
        power[half_fft] = @as(f32, @floatCast(nyquist * nyquist));
        const mid = half_fft / 2;
        power[mid] = @as(f32, @floatCast(re[mid] * re[mid] + im[mid] * im[mid]));
        for (1..mid) |k| {
            const mirror = half_fft - k;
            const even_re = (re[k] + re[mirror]) * 0.5;
            const even_im = (im[k] - im[mirror]) * 0.5;
            const odd_re = (im[k] + im[mirror]) * 0.5;
            const odd_im = (re[mirror] - re[k]) * 0.5;
            const wr = f.cos_table[half_fft + k];
            const wi = f.sin_table[half_fft + k];
            const tr = odd_re * wr - odd_im * wi;
            const ti = odd_im * wr + odd_re * wi;
            const low_re = even_re + tr;
            const low_im = even_im + ti;
            const high_re = even_re - tr;
            const high_im = even_im - ti;
            power[k] = @as(f32, @floatCast(low_re * low_re + low_im * low_im));
            power[mirror] = @as(f32, @floatCast(high_re * high_re + high_im * high_im));
        }
    }

    fn fftButterflies(f: *const Frontend, re: *[half_fft]f64, im: *[half_fft]f64) void {
        inline for (1..@bitSizeOf(HalfIndex) + 1) |level| {
            const len = 1 << level;
            var start: usize = 0;
            while (start < half_fft) : (start += len) {
                for (0..len / 2) |k| {
                    const wr = f.cos_table[len / 2 + k];
                    const wi = f.sin_table[len / 2 + k];
                    const a = start + k;
                    const b = a + len / 2;
                    const tr = re[b] * wr - im[b] * wi;
                    const ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
        }
    }
};

/// librosa's `filters.mel(norm="slaney")` on the Slaney (non-HTK) scale:
/// linear below 1 kHz, logarithmic above, each triangle scaled to unit area.
fn slaney(out: []f64, mels: usize, rate: f64, f_min: f64, f_max: f64) void {
    const lo = hzToMel(f_min);
    const hi = hzToMel(f_max);
    for (0..mels) |m| {
        const left = melToHz(lo + (hi - lo) * @as(f64, @floatFromInt(m)) / @as(f64, @floatFromInt(mels + 1)));
        const peak = melToHz(lo + (hi - lo) * @as(f64, @floatFromInt(m + 1)) / @as(f64, @floatFromInt(mels + 1)));
        const right = melToHz(lo + (hi - lo) * @as(f64, @floatFromInt(m + 2)) / @as(f64, @floatFromInt(mels + 1)));
        const area = 2.0 / (right - left);
        for (0..bins) |k| {
            const hz = @as(f64, @floatFromInt(k)) * rate / n_fft;
            const up = (hz - left) / (peak - left);
            const down = (right - hz) / (right - peak);
            // As float32, where librosa hands the filters over.
            out[m * bins + k] = @as(f32, @floatCast(@max(0, @min(up, down)) * area));
        }
    }
}

const mel_step = 200.0 / 3.0;
const log_from_hz = 1000.0;
const log_from_mel = log_from_hz / mel_step;
const log_step = @log(6.4) / 27.0;

fn hzToMel(hz: f64) f64 {
    return if (hz < log_from_hz) hz / mel_step else log_from_mel + @log(hz / log_from_hz) / log_step;
}

fn melToHz(mel: f64) f64 {
    return if (mel < log_from_mel) mel * mel_step else log_from_hz * @exp(log_step * (mel - log_from_mel));
}

const testing = std.testing;

fn testFrontend() !struct { Frontend, Config } {
    var c = try Config.parse(testing.allocator, @import("config.zig").test_json);
    errdefer c.deinit();
    return .{ try Frontend.init(testing.allocator, &c), c };
}

test "real FFT power includes mirrored tones, DC and Nyquist" {
    var pair = try testFrontend();
    defer pair[1].deinit();
    defer pair[0].deinit();
    pair[0].window = @splat(1);
    var frame: [n_fft]f64 = undefined;
    for (&frame, 0..) |*value, i| {
        const phase = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / n_fft;
        const sign: f64 = if (i % 2 == 0) 1 else -1;
        value.* = 0.25 + 0.125 * sign + @cos(37 * phase) + 0.5 * @sin(219 * phase) + @sin(128 * phase);
    }
    var power: [bins]f64 = undefined;
    pair[0].powerSpectrum(&frame, &power);
    for (power, 0..) |value, k| {
        const expected: f64 = switch (k) {
            0, 219 => 128 * 128,
            37, 128 => 256 * 256,
            256 => 64 * 64,
            else => 0,
        };
        try testing.expectApproxEqAbs(expected, value, 1e-10);
    }
}

test "Slaney filters: unit area triangles that tile the band" {
    var pair = try testFrontend();
    defer pair[1].deinit();
    defer pair[0].deinit();
    const f = &pair[0];
    try testing.expectApproxEqAbs(@as(f64, 15), hzToMel(1000), 1e-12);
    try testing.expectApproxEqRel(@as(f64, 4000), melToHz(hzToMel(4000)), 1e-12);
    // The first filter peaks at one mel step (about 46 Hz): bins 1 and 2 only.
    try testing.expect(f.filters[0] == 0 and f.filters[1] > 0 and f.filters[3] == 0);
    // Every filter is non-negative and none is empty.
    for (0..f.mels) |m| {
        var sum: f64 = 0;
        for (f.filters[m * bins ..][0..bins]) |w| {
            try testing.expect(w >= 0);
            sum += w;
        }
        try testing.expect(sum > 0);
    }
}

test "features are normalised per mel bin, and a clip gives floor(n / hop) frames" {
    const gpa = testing.allocator;
    var pair = try testFrontend();
    defer pair[1].deinit();
    defer pair[0].deinit();
    const f = &pair[0];
    var pcm: [16000 + 79]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(7);
    for (&pcm, 0..) |*s, i| s.* = 0.3 * @sin(@as(f32, @floatFromInt(i)) * 0.05) + 0.05 * (prng.random().float(f32) - 0.5);
    const mel = try f.compute(gpa, &pcm);
    defer gpa.free(mel);
    try testing.expectEqual(@as(usize, 100 * 128), mel.len);
    for ([_]usize{ 0, 17, 127 }) |m| {
        var mean: f64 = 0;
        var sq: f64 = 0;
        for (0..100) |t| mean += mel[t * 128 + m];
        mean /= 100;
        for (0..100) |t| sq += (mel[t * 128 + m] - mean) * (mel[t * 128 + m] - mean);
        try testing.expectApproxEqAbs(@as(f64, 0), mean, 1e-4);
        try testing.expectApproxEqAbs(@as(f64, 1), @sqrt(sq / 99), 1e-3);
    }
    try testing.expectError(error.AudioTooShort, f.compute(gpa, pcm[0..200]));
}
