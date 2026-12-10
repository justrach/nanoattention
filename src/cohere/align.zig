//! Word timestamps from the alignment heads' logits: CTC forced alignment of each word's
//! labels on the word timestamp head's frames (80 ms), then each word's start and end
//! refined on the spectrogram frames (10 ms) with the word boundary head's scores.
//!
//! A port of `CohereAsrV2Processor.align_word_timestamps` (transformers, `cohere_asr_v2`):
//! `_align_row`, `_align_text_across_chunks`, `_align_labels_across_chunks`,
//! `_spectrogram_spans`, `_time_words`, `_place_word_boundaries`, and of torchaudio's
//! `forced_align` (CPU) and `merge_tokens`, with the same tie-breaking. The one deliberate
//! difference: a frame's time comes from the start of its own chunk in the whole audio
//! (`Chunk.start_s`), not from the sum of the earlier chunks' spectrogram frames.
//!
//! Pure functions over plain slices; no GPU, no model.
const std = @import("std");

pub const Span = struct { start: usize, end: usize };

/// The processor's settings (`processor_config.json`).
pub const Settings = struct {
    /// Spectrogram frames per frame of the word timestamp head.
    subsampling: usize = 8,
    /// How far, in spectrogram frames, a boundary may move from the CTC head's.
    window: f64 = 48,
    /// Score subtracted per spectrogram frame a boundary is moved.
    penalty: f64 = 0.05,
    /// Shortest word, in spectrogram frames.
    min_duration: i64 = 6,
    /// Seconds per spectrogram frame (hop 160 at 16 kHz).
    hop_s: f64 = 0.01,
};

/// One chunk of audio as the encoder saw it.
pub const Chunk = struct {
    /// Log-probabilities (log-softmax over the whole CTC vocabulary) of the word timestamp
    /// head, `ceil(mel_frames / subsampling)` rows of `K` columns: the classes the labels
    /// index (any subset of the vocabulary that holds them and the blank).
    log_probs: []const f32,
    /// Spectrogram frames of the chunk (the processor's `attention_mask.sum()`).
    mel_frames: usize,
    /// Word boundary head logits, `mel_frames` rows of (start, end). Null: CTC times only.
    boundary: ?[]const f32,
    /// Start of the chunk in the whole audio, in seconds.
    start_s: f64,
};

pub const Timed = struct {
    /// Index into the `words` given to `alignWords`.
    word: usize,
    start: f64,
    end: f64,
};

pub const Alignment = struct {
    timed: []Timed,
    /// Indices into `words` of the words with labels that could not be timed.
    unaligned: []usize,
    /// What went wrong (the processor's `alignment_error`), or null.
    err: ?[]u8,

    pub fn deinit(a: Alignment, gpa: std.mem.Allocator) void {
        gpa.free(a.timed);
        gpa.free(a.unaligned);
        if (a.err) |e| gpa.free(e);
    }
};

/// torchaudio `forced_align` (CPU, batch 1): the Viterbi path of `targets` (no blank among them)
/// over `lp` (`T` rows of `K` log-probabilities), one class per frame. Needs
/// `T >= targets.len + repeats`. Bit-for-bit the same choices as torchaudio, ties included
/// (float32 sums, strict comparisons, latest-state preference as in its C++ kernel).
pub fn forcedAlign(gpa: std.mem.Allocator, lp: []const f32, T: usize, K: usize, targets: []const u32, blank: u32) ![]u32 {
    const L = targets.len;
    if (L == 0 or T == 0 or lp.len < T * K) return error.InvalidAlignmentInput;
    for (targets) |t| if (t == blank or t >= K) return error.InvalidAlignmentInput;
    if (blank >= K) return error.InvalidAlignmentInput;
    const S = 2 * L + 1;
    var R: usize = 0;
    for (1..L) |i| {
        if (targets[i] == targets[i - 1]) R += 1;
    }
    if (T < L + R) return error.TooFewFrames;

    const ninf = -std.math.inf(f32);
    const alphas = try gpa.alloc(f32, 2 * S);
    defer gpa.free(alphas);
    @memset(alphas, ninf);
    const back = try gpa.alloc(i8, T * S);
    defer gpa.free(back);
    @memset(back, -1);

    const label = struct {
        fn of(tg: []const u32, b: u32, i: usize) u32 {
            return if (i % 2 == 0) b else tg[i / 2];
        }
    }.of;

    var start: usize = if (T - (L + R) > 0) 0 else 1;
    var end: usize = if (S == 1) 1 else 2;
    for (start..end) |i| alphas[i] = lp[label(targets, blank, i)];
    for (1..T) |t| {
        if (T - t <= L + R) {
            // torchaudio reads targets[start / 2 + 1] here; past the end it compares garbage
            if (start % 2 == 1 and (start / 2 + 1 >= L or targets[start / 2] != targets[start / 2 + 1])) start += 1;
            start += 1;
        }
        if (t <= L + R) {
            if (end % 2 == 0 and end < 2 * L and targets[end / 2 - 1] != targets[end / 2]) end += 1;
            end += 1;
        }
        var loop_start = start;
        const cur = alphas[(t % 2) * S ..][0..S];
        const prev = alphas[((t - 1) % 2) * S ..][0..S];
        const row = lp[t * K ..][0..K];
        @memset(cur, ninf);
        if (start == 0) {
            cur[0] = prev[0] + row[blank];
            back[t * S] = 0;
            loop_start += 1;
        }
        var i = loop_start;
        while (i < end) : (i += 1) {
            const x0 = prev[i];
            const x1 = prev[i - 1];
            var x2 = ninf;
            if (i % 2 != 0 and i != 1 and targets[i / 2] != targets[i / 2 - 1]) x2 = prev[i - 2];
            var result: f32 = undefined;
            if (x2 > x1 and x2 > x0) {
                result = x2;
                back[t * S + i] = 2;
            } else if (x1 > x0 and x1 > x2) {
                result = x1;
                back[t * S + i] = 1;
            } else {
                result = x0;
                back[t * S + i] = 0;
            }
            cur[i] = result + row[label(targets, blank, i)];
        }
    }
    const last = alphas[((T - 1) % 2) * S ..][0..S];
    var state: usize = if (S >= 2 and last[S - 1] > last[S - 2]) S - 1 else S - 2;
    const path = try gpa.alloc(u32, T);
    errdefer gpa.free(path);
    var t = T;
    while (t > 0) {
        t -= 1;
        path[t] = label(targets, blank, state);
        const step = back[t * S + state];
        if (step < 0) {
            if (t == 0) break;
            return error.AlignmentFailed;
        }
        state -= @intCast(step);
    }
    return path;
}

/// torchaudio `merge_tokens`: the spans `[start, end)` of the runs of equal non-blank classes.
pub fn mergeTokens(gpa: std.mem.Allocator, path: []const u32, blank: u32) ![]Span {
    var spans: std.ArrayList(Span) = .empty;
    errdefer spans.deinit(gpa);
    var t: usize = 0;
    while (t < path.len) {
        var e = t + 1;
        while (e < path.len and path[e] == path[t]) e += 1;
        if (path[t] != blank) try spans.append(gpa, .{ .start = t, .end = e });
        t = e;
    }
    return spans.toOwnedSlice(gpa);
}

/// torch `logsigmoid` in float32.
pub fn logSigmoid(x: f32) f32 {
    return @min(x, 0) - std.math.log1p(@exp(-@abs(x)));
}

/// `_place_word_boundaries`: places every word's start and end, `start_1 < end_1 <= start_2 < ...`,
/// each word at least `min_duration` frames, each boundary within `window` frames of its anchor,
/// maximizing the sum of the boundary scores minus `penalty` per frame away from the anchors.
/// Returns the frames, or null if no placement satisfies the constraints. float64, numpy's
/// tie-breaking (latest among equal running maxima, first `argmax`).
pub fn placeWordBoundaries(
    gpa: std.mem.Allocator,
    start_scores: []const f64,
    end_scores: []const f64,
    anchors: []const [2]i64,
    window: f64,
    penalty: f64,
    min_duration: i64,
) !?[][2]usize {
    const out = try gpa.alloc([2]usize, anchors.len);
    errdefer gpa.free(out);
    if (anchors.len == 0) return out;
    const n: i64 = @intCast(start_scores.len);
    const unreachable_score: f64 = -1e18;
    const B = 2 * anchors.len;

    const Back = struct { start: i64, index: []i64 };
    var backs = try gpa.alloc(Back, B);
    var backs_len: usize = 0;
    defer {
        for (backs[0..backs_len]) |b| gpa.free(b.index);
        gpa.free(backs);
    }
    var prev_start: i64 = 0;
    var prev_values: []f64 = &.{};
    var prev_best: []f64 = &.{};
    var prev_best_index: []i64 = &.{};
    defer {
        gpa.free(prev_values);
        gpa.free(prev_best);
        gpa.free(prev_best_index);
    }

    for (0..B) |boundary| {
        const anchor_i = anchors[boundary / 2][boundary % 2];
        const anchor: f64 = @floatFromInt(anchor_i);
        const low: i64 = @intFromFloat(@max(0, @floor(anchor - window)));
        const high: i64 = @intFromFloat(@min(@as(f64, @floatFromInt(n - 1)), @ceil(anchor + window)));
        if (low > high) {
            gpa.free(out);
            return null;
        }
        const width: usize = @intCast(high - low + 1);
        const src = if (boundary % 2 == 0) start_scores else end_scores;
        const index = try gpa.alloc(i64, width);
        backs[backs_len] = .{ .start = prev_start, .index = index };
        backs_len += 1;
        const values = try gpa.alloc(f64, width);
        var values_owned = true;
        defer if (values_owned) gpa.free(values);
        var max_value = -std.math.inf(f64);
        for (0..width) |j| {
            const pos = low + @as(i64, @intCast(j));
            const dist: f64 = @floatFromInt(@abs(pos - anchor_i));
            const score = src[@intCast(pos)] - penalty * dist;
            if (boundary == 0) {
                values[j] = score;
                index[j] = 0;
            } else {
                const gap: i64 = if (boundary % 2 == 1) min_duration else 0;
                const latest = @min(pos - gap, prev_start + @as(i64, @intCast(prev_values.len)) - 1) - prev_start;
                const reachable = latest >= 0;
                const lc: usize = @intCast(@max(latest, 0));
                const best = if (reachable) prev_best[lc] else unreachable_score;
                values[j] = if (best > unreachable_score / 2) score + best else unreachable_score;
                index[j] = if (reachable) prev_best_index[lc] else 0;
            }
            max_value = @max(max_value, values[j]);
        }
        if (max_value < unreachable_score / 2) {
            gpa.free(out);
            return null;
        }
        gpa.free(prev_values);
        gpa.free(prev_best);
        gpa.free(prev_best_index);
        prev_values = values;
        values_owned = false;
        prev_best = &.{};
        prev_best_index = &.{};
        prev_best = try gpa.alloc(f64, width);
        prev_best_index = try gpa.alloc(i64, width);
        var run = -std.math.inf(f64);
        var run_index: i64 = 0;
        for (values, 0..) |v, j| {
            run = @max(run, v);
            prev_best[j] = run;
            // among equal running maxima, the latest position
            const cand: i64 = if (v >= run) @intCast(j) else 0;
            run_index = @max(run_index, cand);
            prev_best_index[j] = run_index;
        }
        prev_start = low;
    }

    var arg: usize = 0;
    for (prev_values, 0..) |v, j| {
        if (v > prev_values[arg]) arg = j;
    }
    var position: i64 = prev_start + @as(i64, @intCast(arg));
    var window_start = prev_start;
    out[(B - 1) / 2][(B - 1) % 2] = @intCast(position);
    var boundary = B - 1;
    while (boundary > 0) : (boundary -= 1) {
        const b = backs[boundary];
        position = b.start + b.index[@intCast(position - window_start)];
        window_start = b.start;
        out[(boundary - 1) / 2][(boundary - 1) % 2] = @intCast(position);
    }
    return out;
}

/// Times the words of a transcript over the chunks of one audio. `words[i]` holds the class
/// indices (into the `K` columns of `Chunk.log_probs`) of word `i`'s CTC labels, empty for
/// words without labels (punctuation only), which are not timed. `blank` is the blank's column.
/// One chunk: `_align_row`; more: `_align_text_across_chunks`.
pub fn alignWords(gpa: std.mem.Allocator, words: []const []const u32, chunks: []const Chunk, K: usize, blank: u32, s: Settings) !Alignment {
    if (chunks.len == 0) return error.InvalidAlignmentInput;
    for (chunks) |c| {
        if (c.log_probs.len != numFrames(c.mel_frames, s) * K) return error.InvalidAlignmentInput;
        if (c.boundary) |b| if (b.len != c.mel_frames * 2) return error.InvalidAlignmentInput;
    }
    var labels: std.ArrayList(u32) = .empty;
    defer labels.deinit(gpa);
    for (words) |w| try labels.appendSlice(gpa, w);
    const repeats = countRepeats(labels.items);

    if (chunks.len == 1) {
        const c = chunks[0];
        if (labels.items.len == 0) return .{ .timed = try gpa.alloc(Timed, 0), .unaligned = try gpa.alloc(usize, 0), .err = null };
        const T = numFrames(c.mel_frames, s);
        const L = labels.items.len;
        // a frame per label, and one between repeated labels; for faster speech, each frame is split in two
        const split: usize = if (T >= L + repeats) 1 else if (2 * T >= L + repeats) 2 else {
            const err = try std.fmt.allocPrint(gpa, "{d} frames are too few for {d} CTC labels with {d} adjacent repeats, even with each frame split in two.", .{ T, L, repeats });
            errdefer gpa.free(err);
            return .{ .timed = try gpa.alloc(Timed, 0), .unaligned = try unalignedFrom(gpa, words, 0), .err = err };
        };
        var lp = c.log_probs;
        var owned: ?[]f32 = null;
        defer if (owned) |o| gpa.free(o);
        if (split > 1) {
            const rep = try gpa.alloc(f32, T * split * K);
            for (0..T) |t| for (0..split) |r| @memcpy(rep[(t * split + r) * K ..][0..K], c.log_probs[t * K ..][0..K]);
            owned = rep;
            lp = rep;
        }
        const path = try forcedAlign(gpa, lp, T * split, K, labels.items, blank);
        defer gpa.free(path);
        const spans = try mergeTokens(gpa, path, blank);
        defer gpa.free(spans);
        const step = s.subsampling / split;
        for (spans) |*sp| sp.* = .{ .start = sp.start * step, .end = sp.end * step };
        const tw = try timeWords(gpa, words, words.len, spans, chunks, s);
        return .{ .timed = tw.timed, .unaligned = try gpa.alloc(usize, 0), .err = tw.err };
    }

    const num_frames = try gpa.alloc(usize, chunks.len);
    defer gpa.free(num_frames);
    for (num_frames, chunks) |*nf, c| nf.* = numFrames(c.mel_frames, s);
    const spans = try alignLabelsAcrossChunks(gpa, labels.items, chunks, num_frames, K, blank);
    defer gpa.free(spans);

    // words with all their labels kept are timed; the rest run past the audio and are unaligned
    var kept_words: usize = 0;
    var kept_labels: usize = 0;
    var kept_timeable: usize = 0;
    for (words) |w| {
        if (kept_labels + w.len > spans.len) break;
        kept_words += 1;
        kept_labels += w.len;
        if (w.len > 0) kept_timeable += 1;
    }
    const unaligned = try unalignedFrom(gpa, words, kept_timeable);
    errdefer gpa.free(unaligned);
    const label_spans = try spectrogramSpans(gpa, spans[0..kept_labels], chunks, num_frames, s);
    defer gpa.free(label_spans);
    var tw = try timeWords(gpa, words, kept_words, label_spans, chunks, s);
    if (unaligned.len > 0) {
        const leftover = try std.fmt.allocPrint(gpa, "The last {d} words of the text could not be aligned; it may not match the audio.", .{unaligned.len});
        if (tw.err) |e| {
            defer gpa.free(e);
            defer gpa.free(leftover);
            tw.err = try std.fmt.allocPrint(gpa, "{s} {s}", .{ leftover, e });
        } else tw.err = leftover;
    }
    return .{ .timed = tw.timed, .unaligned = unaligned, .err = tw.err };
}

fn numFrames(mel_frames: usize, s: Settings) usize {
    return (mel_frames + s.subsampling - 1) / s.subsampling;
}

fn countRepeats(labels: []const u32) usize {
    var r: usize = 0;
    if (labels.len > 1) for (labels[0 .. labels.len - 1], labels[1..]) |a, b| {
        if (a == b) r += 1;
    };
    return r;
}

/// Indices of the words with labels, from the `first` of them (counted among those) on.
fn unalignedFrom(gpa: std.mem.Allocator, words: []const []const u32, first: usize) ![]usize {
    var out: std.ArrayList(usize) = .empty;
    errdefer out.deinit(gpa);
    var timeable: usize = 0;
    for (words, 0..) |w, i| {
        if (w.len == 0) continue;
        if (timeable >= first) try out.append(gpa, i);
        timeable += 1;
    }
    return out.toOwnedSlice(gpa);
}

/// `_align_labels_across_chunks`: each label's `(start, end)` frame of the head over the frames
/// of all chunks taken as one sequence, for as many labels as the audio holds. The labels left
/// are aligned over the chunks not aligned yet and the next two; where that alignment is on a
/// blank on both sides of its first cut it is kept up to it, otherwise the next alignment starts
/// from the same chunk. Free frames (every class at probability 1) let the text end anywhere.
fn alignLabelsAcrossChunks(gpa: std.mem.Allocator, labels: []const u32, chunks: []const Chunk, num_frames: []const usize, K: usize, blank: u32) ![]Span {
    var spans: std.ArrayList(Span) = .empty;
    errdefer spans.deinit(gpa);
    var window: std.ArrayList(f32) = .empty;
    defer window.deinit(gpa);
    const n = chunks.len;
    var first_chunk: usize = 0;
    var first_label: usize = 0;
    var cut: usize = 1;
    while (cut <= n) : (cut += 1) {
        if (first_label == labels.len) break;
        const stop = @min(cut + 2, n);
        const reaches_end = stop == n;
        var frames_in: usize = 0;
        for (num_frames[first_chunk..stop]) |f| frames_in += f;
        const end_label = if (reaches_end) labels.len else @min(labels.len, first_label + frames_in);
        const piece = labels[first_label..end_label];
        const piece_repeats = countRepeats(piece);
        window.clearRetainingCapacity();
        for (chunks[first_chunk..stop]) |c| try window.appendSlice(gpa, c.log_probs);
        var T = frames_in;
        if (!reaches_end or T < piece.len + piece_repeats) {
            const free = piece.len + piece_repeats;
            try window.appendNTimes(gpa, 0, free * K);
            T += free;
        }
        const path = try forcedAlign(gpa, window.items, T, K, piece, blank);
        defer gpa.free(path);
        var end: usize = 0;
        for (num_frames[first_chunk..cut]) |f| end += f;
        if (cut < n and !(path[end - 1] == blank and path[end] == blank)) continue;
        var offset: usize = 0;
        for (num_frames[0..first_chunk]) |f| offset += f;
        const kept = try mergeTokens(gpa, path[0..end], blank);
        defer gpa.free(kept);
        for (kept) |sp| try spans.append(gpa, .{ .start = sp.start + offset, .end = sp.end + offset });
        first_chunk = cut;
        first_label += kept.len;
    }
    return spans.toOwnedSlice(gpa);
}

/// `_spectrogram_spans`: spans of head frames over the chunks taken as one sequence, on the
/// spectrogram frames of all the chunks (concatenated), each frame from its own chunk's start.
/// A chunk's last head frame can pass the chunk's end, so a label ending on it ends with the chunk.
fn spectrogramSpans(gpa: std.mem.Allocator, spans: []const Span, chunks: []const Chunk, num_frames: []const usize, s: Settings) ![]Span {
    var total: usize = 0;
    for (num_frames) |f| total += f;
    const frame_starts = try gpa.alloc(usize, total);
    defer gpa.free(frame_starts);
    const chunk_ends = try gpa.alloc(usize, total);
    defer gpa.free(chunk_ends);
    var at: usize = 0;
    var chunk_start: usize = 0;
    for (chunks, num_frames) |c, nf| {
        for (0..nf) |i| {
            frame_starts[at] = chunk_start + s.subsampling * i;
            chunk_ends[at] = chunk_start + c.mel_frames;
            at += 1;
        }
        chunk_start += c.mel_frames;
    }
    const out = try gpa.alloc(Span, spans.len);
    for (spans, out) |sp, *o| o.* = .{
        .start = frame_starts[sp.start],
        .end = @min(frame_starts[sp.end - 1] + s.subsampling, chunk_ends[sp.end - 1]),
    };
    return out;
}

const TimedWords = struct { timed: []Timed, err: ?[]u8 };

/// `_time_words`: each of the first `count` words' start and end, from the spans of its labels on
/// the spectrogram frames of the chunks (concatenated): its first label's start and its last
/// label's end, or, with the boundary logits, where `placeWordBoundaries` puts them near those.
fn timeWords(gpa: std.mem.Allocator, words: []const []const u32, count: usize, label_spans: []const Span, chunks: []const Chunk, s: Settings) !TimedWords {
    var total: usize = 0;
    for (chunks) |c| total += c.mel_frames;
    var timed: std.ArrayList(Timed) = .empty;
    errdefer timed.deinit(gpa);
    var anchors: std.ArrayList([2]i64) = .empty;
    defer anchors.deinit(gpa);
    var next: usize = 0;
    for (words[0..count], 0..) |w, i| {
        if (w.len == 0) continue;
        if (next + w.len > label_spans.len) return error.InvalidAlignmentInput;
        const first = label_spans[next];
        const last = label_spans[next + w.len - 1];
        next += w.len;
        try anchors.append(gpa, .{ @intCast(first.start), @intCast(last.end) });
        // the head's last frame can pass the end of the audio
        try timed.append(gpa, .{ .word = i, .start = startTime(chunks, first.start, s), .end = endTime(chunks, @min(last.end, total), s) });
    }
    var have_boundary = true;
    for (chunks) |c| {
        if (c.boundary == null) have_boundary = false;
    }
    if (!have_boundary or timed.items.len == 0) return .{ .timed = try timed.toOwnedSlice(gpa), .err = null };

    // log-sigmoid scores of a word starting and ending at each spectrogram frame, plus a repeated
    // last position where the last word can end
    const starts = try gpa.alloc(f64, total + 1);
    defer gpa.free(starts);
    const ends = try gpa.alloc(f64, total + 1);
    defer gpa.free(ends);
    var at: usize = 0;
    for (chunks) |c| {
        const b = c.boundary.?;
        for (0..c.mel_frames) |f| {
            starts[at] = logSigmoid(b[2 * f]);
            ends[at] = logSigmoid(b[2 * f + 1]);
            at += 1;
        }
    }
    starts[total] = starts[total - 1];
    ends[total] = ends[total - 1];
    const placed = try placeWordBoundaries(gpa, starts, ends, anchors.items, s.window, s.penalty, s.min_duration) orelse {
        const err = try std.fmt.allocPrint(gpa, "Infeasible word boundary placement: {d} words in {d} spectrogram frames with `word_boundary_min_duration_frames={d}` and `word_boundary_window_frames={d}`; the words keep the word timestamp head's times.", .{ anchors.items.len, total, s.min_duration, s.window });
        return .{ .timed = try timed.toOwnedSlice(gpa), .err = err };
    };
    defer gpa.free(placed);
    for (timed.items, placed) |*t, p| {
        t.start = startTime(chunks, p[0], s);
        t.end = endTime(chunks, p[1], s);
    }
    return .{ .timed = try timed.toOwnedSlice(gpa), .err = null };
}

/// Seconds of the start of concatenated spectrogram frame `idx`, from its own chunk's start.
fn startTime(chunks: []const Chunk, idx: usize, s: Settings) f64 {
    var base: usize = 0;
    for (chunks, 0..) |c, ci| {
        if (idx < base + c.mel_frames or ci == chunks.len - 1)
            return c.start_s + @as(f64, @floatFromInt(idx - base)) * s.hop_s;
        base += c.mel_frames;
    }
    unreachable;
}

/// Seconds of an exclusive end at concatenated spectrogram frame `idx`: the end of frame `idx - 1`.
fn endTime(chunks: []const Chunk, idx: usize, s: Settings) f64 {
    if (idx == 0) return chunks[0].start_s;
    var base: usize = 0;
    for (chunks, 0..) |c, ci| {
        if (idx - 1 < base + c.mel_frames or ci == chunks.len - 1)
            return c.start_s + @as(f64, @floatFromInt(idx - base)) * s.hop_s;
        base += c.mel_frames;
    }
    unreachable;
}

const fixtures = @import("align_fixtures.zig");

test "forcedAlign and mergeTokens match torchaudio, ties included" {
    const gpa = std.testing.allocator;
    for (fixtures.forced_align) |c| {
        const path = try forcedAlign(gpa, c.lp, c.T, c.K, c.targets, c.blank);
        defer gpa.free(path);
        try std.testing.expectEqualSlices(u32, c.path, path);
        // one span per target, in order
        const spans = try mergeTokens(gpa, path, c.blank);
        defer gpa.free(spans);
        try std.testing.expectEqual(c.targets.len, spans.len);
        for (spans, c.targets) |sp, t| try std.testing.expectEqual(t, path[sp.start]);
    }
    try std.testing.expectError(error.TooFewFrames, forcedAlign(gpa, &.{ 0, 0, 0, 0 }, 2, 2, &.{ 1, 1 }, 0));
}

test "placeWordBoundaries matches the processor's dynamic program" {
    const gpa = std.testing.allocator;
    for (fixtures.place) |c| {
        const got = try placeWordBoundaries(gpa, c.starts, c.ends, c.anchors, c.window, c.penalty, c.min_duration);
        defer if (got) |g| gpa.free(g);
        if (c.placed) |want| {
            try std.testing.expect(got != null);
            try std.testing.expectEqualSlices([2]usize, want, got.?);
        } else try std.testing.expect(got == null);
    }
}

test "alignWords matches _align_row and _align_text_across_chunks" {
    const gpa = std.testing.allocator;
    for (fixtures.align_cases) |c| {
        const chunks = try gpa.alloc(Chunk, c.mel_frames.len);
        defer gpa.free(chunks);
        var start: usize = 0;
        for (chunks, c.mel_frames, c.log_probs, c.boundary) |*ch, F, lp, b| {
            // the processor times a frame from the sum of the earlier chunks' frames
            ch.* = .{ .log_probs = lp, .mel_frames = F, .boundary = b, .start_s = @as(f64, @floatFromInt(start)) * 0.01 };
            start += F;
        }
        const got = try alignWords(gpa, c.words, chunks, c.K, c.blank, .{});
        defer got.deinit(gpa);
        try std.testing.expectEqual(c.timed.len, got.timed.len);
        for (c.timed, got.timed) |want, t| {
            try std.testing.expectEqual(@as(usize, @intFromFloat(want[0])), t.word);
            try std.testing.expectApproxEqAbs(want[1], t.start, 1e-9);
            try std.testing.expectApproxEqAbs(want[2], t.end, 1e-9);
        }
        try std.testing.expectEqual(c.unaligned, got.unaligned.len);
        try std.testing.expectEqual(c.has_error, got.err != null);
    }
}

test "frame times follow each chunk's own start" {
    const chunks = [_]Chunk{
        .{ .log_probs = &.{}, .mel_frames = 100, .boundary = null, .start_s = 0 },
        .{ .log_probs = &.{}, .mel_frames = 50, .boundary = null, .start_s = 1.005 },
    };
    try std.testing.expectApproxEqAbs(@as(f64, 0.99), startTime(&chunks, 99, .{}), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.005), startTime(&chunks, 100, .{}), 1e-12);
    // an end on the cut is the end of the first chunk's last frame
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), endTime(&chunks, 100, .{}), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.015), endTime(&chunks, 101, .{}), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.505), endTime(&chunks, 150, .{}), 1e-12);
}
