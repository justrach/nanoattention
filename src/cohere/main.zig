//! `cohere`: Cohere Transcribe 2.0 Nano speech-to-text CLI (14 languages + auto LID).
//!
//!   cohere transcribe CHECKPOINT FILE.wav [--lang=auto|en|...] [--mode=clean|verbatim] [--no-pnc] [--timestamps] [--reference] [--compare] [--repeats=N] [--json]
//!   cohere inspect CHECKPOINT
//!   cohere convert HF_DIR OUT_DIR [--group-size=64|32] [--revision=SHA]
const std = @import("std");
const builtin = @import("builtin");
const asr = @import("asr.zig");
const ios_io = @import("io.zig");

extern "c" fn read(c_int, [*]u8, usize) isize;
extern "c" fn write(c_int, [*]const u8, usize) isize;

const transcribe_options =
    \\
    \\  --lang=CODE      auto (default), ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh
    \\  --mode=MODE      clean (default) or verbatim
    \\  --no-pnc         disable automatic punctuation
    \\  --timestamps     time each word: adds "words":[{"text","start","end"},...] (seconds) to --json,
    \\                   or one "start end word" line per word after the text (needs a checkpoint
    \\                   converted with the alignment heads: re-convert older ones)
    \\  --word-labels=FILE.json
    \\                   debug: align these words and CTC labels ([{"text":"..","labels":[..]},..],
    \\                   the processor's _alignment_targets) instead of the alignment tokenizer's
    \\  --stdin          read audio from stdin (WAV or raw 16 kHz mono PCM; or pass `-` as the audio arg)
    \\  --stream         live VAD-segmented streaming transcription over raw 16 kHz mono PCM
    \\  --pcm-format=FMT raw PCM sample format for --stdin/--stream: s16le (default) or f32le
    \\  --partials       show live in-progress partial updates on stderr in plain-text --stream mode
    \\  --finals-only    suppress partial events in --stream --json mode (also skips partial inference)
    \\  --end-silence=S  seconds of silence to finalize an utterance in --stream (default 1.0)
    \\  --min-speech=S   minimum speech seconds to emit an utterance in --stream (default 0.25)
    \\  --partial-interval=S
    \\                   seconds of new speech between --stream partials (default 0.3)
    \\  --max-segment=S  maximum seconds before forced commit in --stream (default 20.0)
    \\  --commit-holdback=S
    \\                   trailing seconds held back on --stream forced commit (default 2.0)
    \\  --vad-threshold=RMS
    \\                   minimum RMS floor for --stream VAD (default 0.006)
    \\  --reference      run on host CPU in float32
    \\  --compare        compare Metal encoder against host reference (outputs JSON)
    \\  --batch=N        decoder steps per GPU sync (default 8)
    \\  --sync-encode    synchronize after encoder to separate encode_s/decode_s
    \\  --use-8x32       use 8x32 encoder GEMM
    \\  --use-16x32      use 16x32 encoder GEMM (default)
    \\  --use-32x32      use 32x32 encoder GEMM
    \\  --use-32x64      use 32x64 shared-X encoder GEMM
    \\  --use-hx         use native-half 0-barrier 16x32 encoder GEMM (default)
    \\  --use-xs         use shared-half-X 16x32 encoder GEMM
    \\  --use-8x32-hx    use native-half 0-barrier 8x32 encoder GEMM
    \\  --use-tg-auto    use adaptive xs/8x32/16x32 encoder schedule
    \\  --no-gemv-multi  use single-row decoder GEMV
    \\  --no-split-attn  use single-simdgroup decoder attention
    \\  --no-fast-dec    disable 256-thread rmsnorm_1d and fused decoder QKV
    \\  --repeats=N      transcribe N times and report the last run in JSON (N >= 1)
    \\  --json           one JSON line with text, tokens, frames and timings (NDJSON with --stream)
    \\  --help           show this help
    \\
;

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    return dispatch(init, if (args.len == 0) args else args[1..], "cohere");
}

pub fn compatibility(init: std.process.Init, args: []const []const u8) !void {
    return dispatch(init, args, "nano cohere");
}

pub fn transcribeFromNano(init: std.process.Init, args: []const []const u8) !void {
    return runTranscribe(init, args, "nano transcribe");
}

pub fn isCohereCheckpoint(gpa: std.mem.Allocator, dir: []const u8) bool {
    const cfg_path = std.fs.path.join(gpa, &.{ dir, "config.json" }) catch return false;
    defer gpa.free(cfg_path);
    const map = @import("weights").metal.Mapping.open(gpa, cfg_path) catch return false;
    defer map.deinit();
    return std.mem.indexOf(u8, map.bytes, "\"cohere_asr_v2\"") != null;
}

fn dispatch(init: std.process.Init, args: []const []const u8, comptime program: []const u8) !void {
    const usage = "usage: " ++ program ++ " transcribe CHECKPOINT FILE.wav [options]\n" ++
        "       " ++ program ++ " inspect CHECKPOINT\n" ++
        "       " ++ program ++ " convert HF_DIR OUT_DIR [--group-size=64|32]\n";
    if (args.len == 0) return fail("{s}", .{usage});
    if (args.len == 1 and isHelp(args[0])) return print(init.io, "{s}{s}", .{ usage, transcribe_options });
    const command = args[0];
    const rest = args[1..];
    if (std.mem.eql(u8, command, "inspect")) return inspect(init, rest, program);
    if (std.mem.eql(u8, command, "convert")) return runConvert(init, rest, program);
    if (std.mem.eql(u8, command, "transcribe")) return runTranscribe(init, rest, program);
    return fail("{s}", .{usage});
}

fn inspect(init: std.process.Init, args: []const []const u8, comptime program: []const u8) !void {
    const help = "usage: " ++ program ++ " inspect CHECKPOINT\n";
    if (args.len == 1 and isHelp(args[0])) return print(init.io, "{s}", .{help});
    if (args.len != 1) return fail("{s}", .{help});
    const model = asr.Model.load(init.gpa, args[0]) catch |err|
        return fail(program ++ ": {s}: {s}\n", .{ args[0], @errorName(err) });
    defer model.deinit();
    const c = &model.config;
    try print(init.io, "cohere_asr_v2: enc {d}x{d} ({d}h/{d}d, ff {d}, k {d}), dec {d}x{d} ({d}q/{d}kv, ff {d}), vocab {d}, q{d}_g{d}, {d} MB, backend={s}\n", .{
        c.enc_layers, c.enc_hidden, c.enc_heads, c.enc_head_dim, c.enc_ff, c.conv_kernel,
        c.dec_layers, c.dec_hidden, c.dec_heads, c.dec_kv_heads, c.dec_ff,
        c.vocab_size, c.bits, c.group_size, model.store.bytes >> 20, model.backendName(),
    });
}

fn runConvert(init: std.process.Init, args: []const []const u8, comptime program: []const u8) !void {
    const help = "usage: " ++ program ++ " convert HF_DIR OUT_DIR [--group-size=64|32] [--revision=SHA] [--source=URL]\n";
    for (args) |arg| if (isHelp(arg)) return print(init.io, "{s}", .{help});
    var paths: [2][]const u8 = undefined;
    var path_count: usize = 0;
    var conv_opts: asr.ConvertOptions = .{};
    for (args) |arg| {
        if (std.mem.startsWith(u8, arg, "--group-size=")) {
            conv_opts.group_size = std.fmt.parseInt(u32, arg["--group-size=".len..], 10) catch
                return fail("{s}: invalid --group-size\n", .{program});
        } else if (std.mem.startsWith(u8, arg, "--revision=")) {
            conv_opts.source_revision = arg["--revision=".len..];
        } else if (std.mem.startsWith(u8, arg, "--source=")) {
            conv_opts.source_url = arg["--source=".len..];
        } else if (std.mem.startsWith(u8, arg, "-") or path_count == paths.len) {
            return fail("{s}", .{help});
        } else {
            paths[path_count] = arg;
            path_count += 1;
        }
    }
    if (path_count != 2) return fail("{s}", .{help});

    // Try reading HF_DIR/.hf_revision if --revision= not passed
    var rev_buf: [128]u8 = undefined;
    if (conv_opts.source_revision.len == 0) {
        if (std.fs.path.join(init.gpa, &.{ paths[0], ".hf_revision" })) |rev_path| {
            defer init.gpa.free(rev_path);
            if (std.Io.Dir.cwd().readFileAlloc(init.io, rev_path, init.gpa, .limited(256))) |rev| {
                defer init.gpa.free(rev);
                const trimmed = std.mem.trim(u8, rev, " \r\n\t");
                if (trimmed.len <= rev_buf.len) {
                    @memcpy(rev_buf[0..trimmed.len], trimmed);
                    conv_opts.source_revision = rev_buf[0..trimmed.len];
                }
            } else |_| {}
        } else |_| {}
    }

    asr.convert(init.gpa, init.io, paths[0], paths[1], conv_opts) catch |err|
        return fail(program ++ ": {s}: {s}\n", .{ paths[0], @errorName(err) });
}

fn runTranscribe(init: std.process.Init, args: []const []const u8, comptime program: []const u8) !void {
    const help = "usage: " ++ program ++ " transcribe CHECKPOINT FILE.wav|--stdin|- [options]\n";
    for (args) |arg| if (isHelp(arg)) return print(init.io, "{s}{s}", .{ help, transcribe_options });

    const gpa = init.gpa;
    const io = init.io;
    var paths: [2][]const u8 = undefined;
    var path_count: usize = 0;
    var opts: asr.Options = .{};
    var json = false;
    var repeats: usize = 1;
    var word_labels_path: ?[]const u8 = null;
    var use_stdin = false;
    var streaming = false;
    var pcm_format: asr.stream.PcmFormat = .s16le;
    var show_partials = false;
    var finals_only = false;
    var stream_cfg: asr.stream.StreamConfig = .{};
    for (args) |arg| {
        if (std.mem.startsWith(u8, arg, "--lang=")) {
            opts.language = asr.Language.fromCode(arg["--lang=".len..]) orelse
                return fail("{s}: unsupported --lang\n", .{program});
        } else if (std.mem.startsWith(u8, arg, "--mode=")) {
            opts.mode = asr.TranscriptMode.fromStr(arg["--mode=".len..]) orelse
                return fail("{s}: --mode must be clean or verbatim\n", .{program});
        } else if (std.mem.eql(u8, arg, "--no-pnc")) {
            opts.punctuation = false;
        } else if (std.mem.eql(u8, arg, "--timestamps")) {
            opts.timestamps = true;
        } else if (std.mem.startsWith(u8, arg, "--word-labels=")) {
            word_labels_path = arg["--word-labels=".len..];
            opts.timestamps = true;
        } else if (std.mem.eql(u8, arg, "--stdin")) {
            use_stdin = true;
        } else if (std.mem.eql(u8, arg, "--stream")) {
            streaming = true;
        } else if (std.mem.startsWith(u8, arg, "--pcm-format=")) {
            pcm_format = asr.stream.PcmFormat.parse(arg["--pcm-format=".len..]) orelse
                return fail("{s}: --pcm-format must be s16le or f32le\n", .{program});
        } else if (std.mem.eql(u8, arg, "--partials")) {
            show_partials = true;
        } else if (std.mem.eql(u8, arg, "--finals-only")) {
            finals_only = true;
        } else if (std.mem.startsWith(u8, arg, "--end-silence=")) {
            stream_cfg.end_silence_s = parseNonNegFloat(arg["--end-silence=".len..]) orelse
                return fail("{s}: invalid --end-silence\n", .{program});
        } else if (std.mem.startsWith(u8, arg, "--min-speech=")) {
            stream_cfg.min_speech_s = parseNonNegFloat(arg["--min-speech=".len..]) orelse
                return fail("{s}: invalid --min-speech\n", .{program});
        } else if (std.mem.startsWith(u8, arg, "--partial-interval=")) {
            stream_cfg.partial_interval_s = parsePosFloat(arg["--partial-interval=".len..]) orelse
                return fail("{s}: invalid --partial-interval\n", .{program});
        } else if (std.mem.startsWith(u8, arg, "--max-segment=")) {
            stream_cfg.max_segment_s = parsePosFloat(arg["--max-segment=".len..]) orelse
                return fail("{s}: invalid --max-segment\n", .{program});
        } else if (std.mem.startsWith(u8, arg, "--commit-holdback=")) {
            stream_cfg.commit_holdback_s = parsePosFloat(arg["--commit-holdback=".len..]) orelse
                return fail("{s}: invalid --commit-holdback\n", .{program});
        } else if (std.mem.startsWith(u8, arg, "--vad-threshold=")) {
            stream_cfg.vad_min_rms = parseNonNegFloat(arg["--vad-threshold=".len..]) orelse
                return fail("{s}: invalid --vad-threshold\n", .{program});
        } else if (std.mem.startsWith(u8, arg, "--repeats=")) {
            repeats = std.fmt.parseInt(usize, arg["--repeats=".len..], 10) catch
                return fail("{s}: --repeats requires a positive integer\n", .{program});
            if (repeats == 0) return fail("{s}: --repeats requires a positive integer\n", .{program});
            json = true;
        } else if (std.mem.startsWith(u8, arg, "--batch=")) {
            opts.decode_batch = std.fmt.parseInt(usize, arg["--batch=".len..], 10) catch
                return fail("{s}: invalid --batch\n", .{program});
            if (opts.decode_batch == 0) return fail("{s}: --batch must be >= 1\n", .{program});
        } else if (std.mem.eql(u8, arg, "--sync-encode")) {
            opts.sync_encode = true;
        } else if (std.mem.eql(u8, arg, "--use-8x32")) {
            opts.tile_mode = .t8x32;
        } else if (std.mem.eql(u8, arg, "--use-16x32")) {
            opts.tile_mode = .t16x32;
        } else if (std.mem.eql(u8, arg, "--use-32x32")) {
            opts.tile_mode = .t32x32;
        } else if (std.mem.eql(u8, arg, "--use-32x64")) {
            opts.tile_mode = .t32x64;
        } else if (std.mem.eql(u8, arg, "--use-32x64h")) {
            opts.tile_mode = .t32x64h;
        } else if (std.mem.eql(u8, arg, "--use-16x32h")) {
            opts.tile_mode = .t16x32h;
        } else if (std.mem.eql(u8, arg, "--use-hx")) {
            opts.tile_mode = .t16x32hx;
        } else if (std.mem.eql(u8, arg, "--use-tg-auto")) {
            opts.tile_mode = .t_tg_auto;
        } else if (std.mem.eql(u8, arg, "--use-xs")) {
            opts.tile_mode = .t_xs_16x32;
        } else if (std.mem.eql(u8, arg, "--use-8x32-hx")) {
            opts.tile_mode = .t_hx_8x32;
        } else if (std.mem.eql(u8, arg, "--no-gemv-multi")) {
            opts.use_gemv_multi = false;
        } else if (std.mem.eql(u8, arg, "--no-split-attn")) {
            opts.use_split_attn = false;
        } else if (std.mem.eql(u8, arg, "--no-fast-dec")) {
            opts.use_fast_norm_qkv = false;
        } else if (std.mem.eql(u8, arg, "--reference")) {
            opts.reference = true;
        } else if (std.mem.eql(u8, arg, "--compare")) {
            opts.compare = true;
            json = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            json = true;
        } else if (std.mem.eql(u8, arg, "-")) {
            if (use_stdin or path_count == paths.len) return fail("{s}{s}", .{ help, transcribe_options });
            paths[path_count] = arg;
            path_count += 1;
            use_stdin = true;
        } else if (std.mem.startsWith(u8, arg, "-") or path_count == paths.len) {
            return fail("{s}{s}", .{ help, transcribe_options });
        } else {
            paths[path_count] = arg;
            path_count += 1;
        }
    }
    const stdin_via_dash = path_count == 2 and std.mem.eql(u8, paths[1], "-");
    if (use_stdin and !stdin_via_dash and path_count != 1) return fail("{s}{s}", .{ help, transcribe_options });
    if (!use_stdin and path_count != 2) return fail("{s}{s}", .{ help, transcribe_options });
    const checkpoint = paths[0];
    const wav_path: ?[]const u8 = if (use_stdin) null else paths[1];
    if (streaming and (repeats > 1 or opts.compare)) {
        return fail("{s}: --stream cannot be combined with --repeats or --compare\n", .{program});
    }

    var word_labels: ?std.json.Parsed([]asr.align_text.Word) = null;
    defer if (word_labels) |*wl| wl.deinit();
    if (word_labels_path) |path| {
        const wl_bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch |err|
            return fail(program ++ ": {s}: {s}\n", .{ path, @errorName(err) });
        defer gpa.free(wl_bytes);
        word_labels = std.json.parseFromSlice([]asr.align_text.Word, gpa, wl_bytes, .{ .allocate = .alloc_always, .ignore_unknown_fields = true }) catch |err|
            return fail(program ++ ": {s}: {s} (want [{{\"text\":\"...\",\"labels\":[...]}},...])\n", .{ path, @errorName(err) });
        opts.word_labels = word_labels.?.value;
    }

    if (streaming) {
        const t0 = ios_io.now() catch 0;
        const model = asr.Model.load(gpa, checkpoint) catch |err|
            return fail(program ++ ": {s}: {s}\n", .{ checkpoint, @errorName(err) });
        defer model.deinit();
        _ = t0;
        if (opts.timestamps) {
            model.prepareTimestamps(opts) catch |err| return transcribeFailed(program, err);
        }
        stream_cfg.emit_partials = (json and !finals_only) or (!json and show_partials);
        try runStream(gpa, io, model, wav_path, pcm_format, opts, stream_cfg, json, show_partials, finals_only, program);
        return;
    }

    const pcm = if (wav_path) |path| blk: {
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 30)) catch |err|
            return fail(program ++ ": {s}: {s}\n", .{ path, @errorName(err) });
        defer gpa.free(bytes);
        break :blk asr.wav.decode(gpa, bytes) catch |err|
            return fail(program ++ ": {s}: {s}\n", .{ path, @errorName(err) });
    } else blk: {
        const bytes = readFdAll(gpa, 0, 1 << 30) catch |err|
            return fail(program ++ ": stdin: {s}\n", .{@errorName(err)});
        defer gpa.free(bytes);
        if (bytes.len >= 12 and std.mem.eql(u8, bytes[0..4], "RIFF") and std.mem.eql(u8, bytes[8..12], "WAVE")) {
            break :blk asr.wav.decode(gpa, bytes) catch |err|
                return fail(program ++ ": stdin: {s}\n", .{@errorName(err)});
        }
        break :blk asr.stream.decodeAllPcm(gpa, pcm_format, bytes) catch |err|
            return fail(program ++ ": stdin: {s}\n", .{@errorName(err)});
    };
    defer gpa.free(pcm);

    const t0 = ios_io.now() catch 0;
    const model = asr.Model.load(gpa, checkpoint) catch |err|
        return fail(program ++ ": {s}: {s}\n", .{ checkpoint, @errorName(err) });
    defer model.deinit();
    const load_s = @max(0, (ios_io.now() catch t0) - t0);

    for (1..repeats) |_| (model.transcribe(gpa, pcm, opts) catch |err| return transcribeFailed(program, err)).deinit(gpa);
    const result = model.transcribe(gpa, pcm, opts) catch |err| return transcribeFailed(program, err);
    defer result.deinit(gpa);
    if (!json) {
        try print(io, "{s}\n", .{result.text});
        if (opts.timestamps) for (result.words) |w| try print(io, "{d:.2} {d:.2} {s}\n", .{ w.start, w.end, w.text });
        if (result.alignment_error) |e| std.debug.print(program ++ ": word timestamps: {s}\n", .{e});
        return;
    }
    const JsonWord = struct { text: []const u8, start: f64, end: f64 };
    const json_words: ?[]JsonWord = if (opts.timestamps) blk: {
        const jw = try gpa.alloc(JsonWord, result.words.len);
        for (result.words, jw) |w, *o| o.* = .{ .text = w.text, .start = centi(w.start), .end = centi(w.end) };
        break :blk jw;
    } else null;
    defer if (json_words) |jw| gpa.free(jw);
    const audio_s = @as(f64, @floatFromInt(pcm.len)) / asr.sample_rate;
    // with --timestamps the wait for the heads (beyond the decode they overlap) and the alignment count too
    const total = result.mel_s + result.encode_s + result.decode_s + result.heads_wait_s + result.align_s;
    try print(io, "{f}\n", .{std.json.fmt(.{
        .backend = model.backendName(),
        .text = result.text,
        .tokens = result.tokens,
        .frames = result.frames,
        .audio_s = audio_s,
        .load_s = load_s,
        .mel_s = result.mel_s,
        .encode_s = result.encode_s,
        .decode_s = result.decode_s,
        .total_s = total,
        .realtime_factor = if (total > 0) audio_s / total else 0,
        .reference = opts.reference,
        .encoder_error = result.encoder_error,
        .encoder_peak = result.encoder_peak,
        .heads_s = if (opts.timestamps) @as(?f64, result.heads_s) else null,
        .heads_wait_s = if (opts.timestamps) @as(?f64, result.heads_wait_s) else null,
        .align_s = if (opts.timestamps) @as(?f64, result.align_s) else null,
        .words = json_words,
        .unaligned_words = if (opts.timestamps) @as(?usize, result.unaligned_words) else null,
        .alignment_error = result.alignment_error,
    }, .{ .emit_null_optional_fields = false })});
}

var stream_stop = std.atomic.Value(bool).init(false);

fn onStreamStop(_: std.posix.SIG) callconv(.c) void {
    stream_stop.store(true, .seq_cst);
}

fn installStreamSignals() void {
    stream_stop.store(false, .seq_cst);
    var act: std.posix.Sigaction = .{
        .handler = .{ .handler = onStreamStop },
        .mask = std.posix.sigemptyset(),
        .flags = 0, // no SA_RESTART so blocking read() returns EINTR immediately
    };
    std.posix.sigaction(.INT, &act, null);
    std.posix.sigaction(.TERM, &act, null);
}

fn restoreDefaultSignals() void {
    var act: std.posix.Sigaction = .{
        .handler = .{ .handler = std.posix.SIG.DFL },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    std.posix.sigaction(.INT, &act, null);
    std.posix.sigaction(.TERM, &act, null);
}

fn runStream(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *asr.Model,
    audio_path: ?[]const u8,
    pcm_format: asr.stream.PcmFormat,
    opts: asr.Options,
    stream_cfg: asr.stream.StreamConfig,
    json: bool,
    show_partials: bool,
    finals_only: bool,
    comptime program: []const u8,
) !void {
    var fd: c_int = 0;
    var opened_file: ?std.Io.File = null;
    defer if (opened_file) |f| f.close(io);
    if (audio_path) |path| {
        const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch |err|
            return fail(program ++ ": {s}: {s}\n", .{ path, @errorName(err) });
        opened_file = f;
        fd = f.handle;
    }

    var adapter: asr.stream.ModelTranscriber = .{ .model = model, .opts = opts };
    var session = asr.stream.Session.init(gpa, adapter.transcriber(), stream_cfg, opts.timestamps) catch |err|
        return fail(program ++ ": stream init failed: {s}\n", .{@errorName(err)});
    defer session.deinit();

    var events: std.ArrayList(asr.stream.Event) = .empty;
    defer {
        asr.stream.freeEvents(gpa, &events);
        events.deinit(gpa);
    }

    var out_buf: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writerStreaming(io, &out_buf);
    var stderr_has_partial = false;

    installStreamSignals();
    defer restoreDefaultSignals();

    var chunk: [4096]u8 = undefined;
    while (!stream_stop.load(.seq_cst)) {
        const n = read(fd, &chunk, chunk.len);
        if (n < 0) {
            if (std.posix.errno(n) == .INTR) {
                if (stream_stop.load(.seq_cst)) break;
                continue;
            }
            return fail(program ++ ": stream read failed\n", .{});
        }
        if (n == 0) break;
        try session.feedBytes(pcm_format, chunk[0..@intCast(n)]);
        session.step(&events) catch |err| return transcribeFailed(program, err);
        try emitStreamEvents(gpa, &out, &events, json, show_partials, finals_only, &stderr_has_partial);
        asr.stream.freeEvents(gpa, &events);
    }

    session.finish(&events) catch |err| return transcribeFailed(program, err);
    try emitStreamEvents(gpa, &out, &events, json, show_partials, finals_only, &stderr_has_partial);
    if (!json and show_partials and stderr_has_partial) {
        writeAllFd(2, "\r\x1b[2K\n");
    }
}

fn emitStreamEvents(
    gpa: std.mem.Allocator,
    out: *std.Io.File.Writer,
    events: *const std.ArrayList(asr.stream.Event),
    json: bool,
    show_partials: bool,
    finals_only: bool,
    stderr_has_partial: *bool,
) !void {
    const JsonWord = struct { text: []const u8, start: f64, end: f64 };
    for (events.items) |ev| {
        if (ev.kind == .partial and finals_only) continue;
        if (!json) {
            if (ev.kind == .partial) {
                if (show_partials) {
                    writeAllFd(2, "\r\x1b[2K");
                    writeAllFd(2, ev.text);
                    stderr_has_partial.* = true;
                }
            } else {
                if (show_partials and stderr_has_partial.*) {
                    writeAllFd(2, "\r\x1b[2K");
                    stderr_has_partial.* = false;
                }
                try out.interface.print("{s}\n", .{ev.text});
                try out.interface.flush();
            }
            continue;
        }
        const json_words: ?[]JsonWord = if (ev.kind == .final and ev.words.len > 0) blk: {
            const jw = try gpa.alloc(JsonWord, ev.words.len);
            for (ev.words, jw) |w, *o| o.* = .{ .text = w.text, .start = centi(w.start), .end = centi(w.end) };
            break :blk jw;
        } else null;
        defer if (json_words) |jw| gpa.free(jw);
        try out.interface.print("{f}\n", .{std.json.fmt(.{
            .type = @tagName(ev.kind),
            .text = ev.text,
            .start_s = ev.start_s,
            .end_s = ev.end_s,
            .elapsed_s = ev.elapsed_s,
            .words = json_words,
        }, .{ .emit_null_optional_fields = false })});
        try out.interface.flush();
    }
}

fn readFdAll(gpa: std.mem.Allocator, fd: c_int, max_bytes: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var chunk: [65536]u8 = undefined;
    while (true) {
        const n = read(fd, &chunk, chunk.len);
        if (n < 0) {
            if (std.posix.errno(n) == .INTR) continue;
            return error.InputFailed;
        }
        if (n == 0) break;
        const count: usize = @intCast(n);
        if (out.items.len + count > max_bytes) return error.StreamTooLong;
        try out.appendSlice(gpa, chunk[0..count]);
    }
    return out.toOwnedSlice(gpa);
}

fn writeAllFd(fd: c_int, bytes: []const u8) void {
    var off: usize = 0;
    while (off < bytes.len) {
        const n = write(fd, bytes[off..].ptr, bytes.len - off);
        if (n < 0) {
            if (std.posix.errno(n) == .INTR) continue;
            return;
        }
        if (n == 0) return;
        off += @intCast(n);
    }
}

fn parsePosFloat(s: []const u8) ?f64 {
    const v = std.fmt.parseFloat(f64, s) catch return null;
    return if (std.math.isFinite(v) and v > 0) v else null;
}

fn parseNonNegFloat(s: []const u8) ?f64 {
    const v = std.fmt.parseFloat(f64, s) catch return null;
    return if (std.math.isFinite(v) and v >= 0) v else null;
}

/// Seconds rounded to 10 ms, as the processor reports them.
fn centi(seconds: f64) f64 {
    return @round(seconds * 100) / 100;
}

fn transcribeFailed(comptime program: []const u8, err: anyerror) void {
    switch (err) {
        error.CheckpointLacksAlignmentHeads, error.CheckpointLacksAlignmentTokenizer => fail(program ++
            ": --timestamps: this checkpoint has no word-timestamp heads or alignment tokenizer (converted by an older nanoattention); re-convert it from the Hugging Face snapshot with `cohere convert HF_DIR OUT_DIR` (or `nano cohere convert HF_DIR OUT_DIR`)\n", .{}),
        else => fail(program ++ ": transcription failed: {s}\n", .{@errorName(err)}),
    }
}

fn isHelp(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h");
}

fn print(io: std.Io, comptime fmt: []const u8, args: anytype) !void {
    var buf: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writerStreaming(io, &buf);
    try out.interface.print(fmt, args);
    try out.interface.flush();
}

fn fail(comptime fmt: []const u8, args: anytype) void {
    std.debug.print(fmt, args);
    std.process.exit(2);
}

test {
    _ = asr;
    _ = @import("align_text.zig");
}
