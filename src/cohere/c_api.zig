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
    return "0.3.81";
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

pub export fn cohere_asr_free_text(text: ?[*:0]u8) callconv(.c) void {
    const p = text orelse return;
    const span = std.mem.span(p);
    std.heap.c_allocator.free(p[0 .. span.len + 1]);
}

fn parseOpts(options: ?*const CohereAsrOptions) !asr.Options {
    var o: asr.Options = .{};
    if (options) |opt| {
        if (opt.language) |l| o.language = asr.Language.fromCode(std.mem.span(l)) orelse return error.UnsupportedLanguage;
        if (opt.mode) |m| o.mode = asr.TranscriptMode.fromStr(std.mem.span(m)) orelse return error.UnsupportedMode;
        o.punctuation = opt.punctuation != 0;
    }
    return o;
}

pub export fn cohere_asr_transcribe(
    ptr: ?*anyopaque,
    pcm: ?[*]const f32,
    sample_count: usize,
    options: ?*const CohereAsrOptions,
    out_text: ?*[*:0]u8,
) callconv(.c) c_int {
    last_err[0] = 0;
    const raw = ptr orelse {
        setErr("model is null");
        return 1;
    };
    const out_ptr = out_text orelse {
        setErr("out_text is null");
        return 1;
    };
    const h: *Handle = @ptrCast(@alignCast(raw));
    const gpa = std.heap.c_allocator;
    const opts = parseOpts(options) catch |err| {
        setErr(@errorName(err));
        return 2;
    };
    const samples: []const f32 = if (sample_count == 0) &.{} else (pcm orelse {
        setErr("pcm is null");
        return 1;
    })[0..sample_count];
    const res = h.model.transcribe(gpa, samples, opts) catch |err| {
        if (err == error.MetalFailure) {
            setErrFmt("MetalFailure ({s})", .{gpu.lastError()});
        } else {
            setErr(@errorName(err));
        }
        return 3;
    };
    defer res.deinit(gpa);
    const z = gpa.dupeSentinel(u8, res.text, 0) catch {
        setErr("OutOfMemory");
        return 4;
    };
    out_ptr.* = z.ptr;
    return 0;
}

pub export fn cohere_asr_transcribe_wav(
    ptr: ?*anyopaque,
    wav_path: ?[*:0]const u8,
    options: ?*const CohereAsrOptions,
    out_text: ?*[*:0]u8,
) callconv(.c) c_int {
    last_err[0] = 0;
    const raw = ptr orelse {
        setErr("model is null");
        return 1;
    };
    const wp = wav_path orelse {
        setErr("wav_path is null");
        return 1;
    };
    const h: *Handle = @ptrCast(@alignCast(raw));
    _ = h;
    const gpa = std.heap.c_allocator;
    const map = metal.Mapping.open(gpa, std.mem.span(wp)) catch |err| {
        setErr(@errorName(err));
        return 2;
    };
    defer map.deinit();
    const pcm = asr.wav.decode(gpa, map.bytes) catch |err| {
        setErr(@errorName(err));
        return 2;
    };
    defer gpa.free(pcm);
    return cohere_asr_transcribe(ptr, pcm.ptr, pcm.len, options, out_text);
}
