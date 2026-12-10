//! C ABI for embedding Cohere Transcribe 2.0 Nano in macOS & iOS apps.
const std = @import("std");
const builtin = @import("builtin");
const asr = @import("asr.zig");
const gpu = @import("gpu.zig");
const ios_io = @import("io.zig");
const metal = @import("weights").metal;

pub const std_options_debug_threaded_io: ?*std.Io.Threaded = if (builtin.os.tag == .ios) null else std.Io.Threaded.global_single_threaded;
pub const std_options_debug_io: std.Io = if (builtin.os.tag == .ios) ios_io.ios_debug_io else std.Io.Threaded.global_single_threaded.io();

const CohereAsrOptions = extern struct {
    language: ?[*:0]const u8 = null,
    mode: ?[*:0]const u8 = null,
    punctuation: c_int = 1,
};

const CohereAsrWord = extern struct {
    text: ?[*:0]u8 = null,
    start_s: f64 = 0,
    end_s: f64 = 0,
};

const CohereAsrTranscript = extern struct {
    text: ?[*:0]u8 = null,
    words: ?[*]CohereAsrWord = null,
    word_count: usize = 0,
    unaligned_words: usize = 0,
    alignment_error: ?[*:0]u8 = null,
    mel_s: f64 = 0,
    encode_s: f64 = 0,
    decode_s: f64 = 0,
    heads_s: f64 = 0,
    heads_wait_s: f64 = 0,
    align_s: f64 = 0,
};

const Handle = struct {
    model: *asr.Model,
    dev_name: [:0]u8,
    backend_name: [:0]u8,
};

threadlocal var last_err: [1024]u8 = @splat(0);

fn setErr(msg: []const u8) void {
    const n = @min(msg.len, last_err.len - 1);
    @memcpy(last_err[0..n], msg[0..n]);
    last_err[n] = 0;
}

fn setErrFmt(comptime fmt: []const u8, args: anytype) void {
    const s = std.fmt.bufPrint(last_err[0 .. last_err.len - 1], fmt, args) catch last_err[0 .. last_err.len - 1];
    last_err[s.len] = 0;
}

pub export fn cohere_asr_version() callconv(.c) [*:0]const u8 {
    return "0.3.84";
}

pub export fn cohere_asr_last_error() callconv(.c) [*:0]const u8 {
    return @ptrCast(&last_err);
}

pub export fn cohere_asr_open(checkpoint_dir: ?[*:0]const u8) callconv(.c) ?*anyopaque {
    last_err[0] = 0;
    const dir_ptr = checkpoint_dir orelse {
        setErr("checkpoint_dir is null");
        return null;
    };
    const gpa = std.heap.c_allocator;
    const h = gpa.create(Handle) catch {
        setErr("OutOfMemory");
        return null;
    };
    errdefer gpa.destroy(h);
    h.model = asr.Model.load(gpa, std.mem.span(dir_ptr)) catch |err| {
        if (err == error.MetalFailure) {
            setErrFmt("load failed: MetalFailure ({s})", .{gpu.lastError()});
        } else {
            setErrFmt("load failed: {s}", .{@errorName(err)});
        }
        return null;
    };
    errdefer h.model.deinit();
    h.dev_name = gpa.dupeSentinel(u8, h.model.ctx.deviceName(), 0) catch {
        setErr("OutOfMemory");
        return null;
    };
    errdefer gpa.free(h.dev_name);
    h.backend_name = gpa.dupeSentinel(u8, h.model.backendName(), 0) catch {
        setErr("OutOfMemory");
        return null;
    };
    return h;
}

pub export fn cohere_asr_close(ptr: ?*anyopaque) callconv(.c) void {
    const raw = ptr orelse return;
    const h: *Handle = @ptrCast(@alignCast(raw));
    const gpa = std.heap.c_allocator;
    gpa.free(h.backend_name);
    gpa.free(h.dev_name);
    h.model.deinit();
    gpa.destroy(h);
}

pub export fn cohere_asr_device_name(ptr: ?*const anyopaque) callconv(.c) [*:0]const u8 {
    const raw = ptr orelse return "";
    const h: *const Handle = @ptrCast(@alignCast(raw));
    return h.dev_name.ptr;
}

pub export fn cohere_asr_backend_name(ptr: ?*const anyopaque) callconv(.c) [*:0]const u8 {
    const raw = ptr orelse return "";
    const h: *const Handle = @ptrCast(@alignCast(raw));
    return h.backend_name.ptr;
}

pub export fn cohere_asr_working_set_bytes(ptr: ?*const anyopaque) callconv(.c) u64 {
    const raw = ptr orelse return 0;
    const h: *const Handle = @ptrCast(@alignCast(raw));
    return h.model.ctx.recommendedWorkingSetSize();
}

pub export fn cohere_asr_available_memory_bytes(ptr: ?*const anyopaque) callconv(.c) u64 {
    const raw = ptr orelse return 0;
    const h: *const Handle = @ptrCast(@alignCast(raw));
    return h.model.ctx.availableMemoryBytes();
}

pub export fn cohere_asr_supports_timestamps(ptr: ?*anyopaque) callconv(.c) c_int {
    const raw = ptr orelse return 0;
    const h: *Handle = @ptrCast(@alignCast(raw));
    return if (h.model.supportsTimestamps()) 1 else 0;
}

pub export fn cohere_asr_free_text(text: ?[*:0]u8) callconv(.c) void {
    const p = text orelse return;
    const span = std.mem.span(p);
    std.heap.c_allocator.free(p[0 .. span.len + 1]);
}

pub export fn cohere_asr_free_transcript(out_ptr: ?*CohereAsrTranscript) callconv(.c) void {
    const r = out_ptr orelse return;
    const gpa = std.heap.c_allocator;
    cohere_asr_free_text(r.text);
    cohere_asr_free_text(r.alignment_error);
    if (r.words) |ws| {
        for (ws[0..r.word_count]) |w| cohere_asr_free_text(w.text);
        gpa.free(ws[0..r.word_count]);
    }
    r.* = .{};
}

fn parseOpts(options: ?*const CohereAsrOptions, timestamps: bool) !asr.Options {
    var o: asr.Options = .{ .timestamps = timestamps };
    if (options) |opt| {
        if (opt.language) |l| o.language = asr.Language.fromCode(std.mem.span(l)) orelse return error.UnsupportedLanguage;
        if (opt.mode) |m| o.mode = asr.TranscriptMode.fromStr(std.mem.span(m)) orelse return error.UnsupportedMode;
        o.punctuation = opt.punctuation != 0;
    }
    return o;
}

fn setTranscribeErr(err: anyerror) void {
    switch (err) {
        error.MetalFailure => setErrFmt("MetalFailure ({s})", .{gpu.lastError()}),
        error.CheckpointLacksAlignmentHeads, error.CheckpointLacksAlignmentTokenizer => setErr(
            "timestamps require a checkpoint converted with alignment heads and tokenizer",
        ),
        else => setErr(@errorName(err)),
    }
}

pub export fn cohere_asr_transcribe_detailed(
    ptr: ?*anyopaque,
    pcm: ?[*]const f32,
    sample_count: usize,
    options: ?*const CohereAsrOptions,
    timestamps: c_int,
    out_result: ?*CohereAsrTranscript,
) callconv(.c) c_int {
    last_err[0] = 0;
    const dst = out_result orelse {
        setErr("out_result is null");
        return 1;
    };
    dst.* = .{};
    const raw = ptr orelse {
        setErr("model is null");
        return 1;
    };
    const h: *Handle = @ptrCast(@alignCast(raw));
    const gpa = std.heap.c_allocator;
    const opts = parseOpts(options, timestamps != 0) catch |err| {
        setErr(@errorName(err));
        return 2;
    };
    const samples: []const f32 = if (sample_count == 0) &.{} else (pcm orelse {
        setErr("pcm is null");
        return 1;
    })[0..sample_count];
    const res = h.model.transcribe(gpa, samples, opts) catch |err| {
        setTranscribeErr(err);
        return 3;
    };
    defer res.deinit(gpa);

    var out: CohereAsrTranscript = .{
        .unaligned_words = res.unaligned_words,
        .mel_s = res.mel_s,
        .encode_s = res.encode_s,
        .decode_s = res.decode_s,
        .heads_s = res.heads_s,
        .heads_wait_s = res.heads_wait_s,
        .align_s = res.align_s,
    };
    errdefer cohere_asr_free_transcript(&out);

    out.text = (gpa.dupeSentinel(u8, res.text, 0) catch {
        setErr("OutOfMemory");
        return 4;
    }).ptr;
    if (res.alignment_error) |msg| {
        out.alignment_error = (gpa.dupeSentinel(u8, msg, 0) catch {
            setErr("OutOfMemory");
            return 4;
        }).ptr;
    }
    if (res.words.len > 0) {
        const ws = gpa.alloc(CohereAsrWord, res.words.len) catch {
            setErr("OutOfMemory");
            return 4;
        };
        @memset(ws, .{});
        out.words = ws.ptr;
        out.word_count = ws.len;
        for (res.words, ws) |src_w, *dst_w| {
            const wt = gpa.dupeSentinel(u8, src_w.text, 0) catch {
                setErr("OutOfMemory");
                return 4;
            };
            dst_w.* = .{
                .text = wt.ptr,
                .start_s = src_w.start,
                .end_s = src_w.end,
            };
        }
    }
    dst.* = out;
    return 0;
}

fn decodeWavFile(wav_path: [*:0]const u8) ![]f32 {
    const gpa = std.heap.c_allocator;
    const map = try metal.Mapping.open(gpa, std.mem.span(wav_path));
    defer map.deinit();
    return asr.wav.decode(gpa, map.bytes);
}

pub export fn cohere_asr_transcribe_wav_detailed(
    ptr: ?*anyopaque,
    wav_path: ?[*:0]const u8,
    options: ?*const CohereAsrOptions,
    timestamps: c_int,
    out_result: ?*CohereAsrTranscript,
) callconv(.c) c_int {
    last_err[0] = 0;
    if (out_result) |dst| dst.* = .{};
    if (ptr == null) {
        setErr("model is null");
        return 1;
    }
    const wp = wav_path orelse {
        setErr("wav_path is null");
        return 1;
    };
    if (out_result == null) {
        setErr("out_result is null");
        return 1;
    }
    const pcm = decodeWavFile(wp) catch |err| {
        setErr(@errorName(err));
        return 2;
    };
    defer std.heap.c_allocator.free(pcm);
    return cohere_asr_transcribe_detailed(ptr, pcm.ptr, pcm.len, options, timestamps, out_result);
}

pub export fn cohere_asr_transcribe(
    ptr: ?*anyopaque,
    pcm: ?[*]const f32,
    sample_count: usize,
    options: ?*const CohereAsrOptions,
    out_text: ?*[*:0]u8,
) callconv(.c) c_int {
    const out_ptr = out_text orelse {
        last_err[0] = 0;
        setErr("out_text is null");
        return 1;
    };
    var tr: CohereAsrTranscript = .{};
    const rc = cohere_asr_transcribe_detailed(ptr, pcm, sample_count, options, 0, &tr);
    if (rc != 0) {
        cohere_asr_free_transcript(&tr);
        return rc;
    }
    out_ptr.* = tr.text.?;
    tr.text = null;
    cohere_asr_free_transcript(&tr);
    return 0;
}

pub export fn cohere_asr_transcribe_wav(
    ptr: ?*anyopaque,
    wav_path: ?[*:0]const u8,
    options: ?*const CohereAsrOptions,
    out_text: ?*[*:0]u8,
) callconv(.c) c_int {
    const out_ptr = out_text orelse {
        last_err[0] = 0;
        setErr("out_text is null");
        return 1;
    };
    var tr: CohereAsrTranscript = .{};
    const rc = cohere_asr_transcribe_wav_detailed(ptr, wav_path, options, 0, &tr);
    if (rc != 0) {
        cohere_asr_free_transcript(&tr);
        return rc;
    }
    out_ptr.* = tr.text.?;
    tr.text = null;
    cohere_asr_free_transcript(&tr);
    return 0;
}
