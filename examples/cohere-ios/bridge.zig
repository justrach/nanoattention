const std = @import("std");
const asr = @import("cohere");
pub const std_options_debug_threaded_io: ?*std.Io.Threaded = null;
pub const std_options_debug_io: std.Io = asr.io.ios_debug_io;

fn transcribe(dir: []const u8, wave: []const u8, lang: []const u8, mode: []const u8, output: []u8) !void {
    const alloc = std.heap.c_allocator;
    const model = try asr.Model.load(alloc, dir);
    defer model.deinit();
    const map = try @import("weights").metal.Mapping.open(alloc, wave);
    defer map.deinit();
    const pcm = try asr.wav.decode(alloc, map.bytes);
    defer alloc.free(pcm);
    const result = try model.transcribe(alloc, pcm, .{
        .language = asr.Language.fromCode(lang) orelse return error.UnsupportedLanguage,
        .mode = asr.TranscriptMode.fromStr(mode) orelse return error.UnsupportedMode,
    });
    defer result.deinit(alloc);
    _ = try std.fmt.bufPrintSentinel(output, "{f}", .{std.json.fmt(.{
        .text = result.text,
        .frames = result.frames,
        .tokens = result.tokens,
        .mel_s = result.mel_s,
        .encode_s = result.encode_s,
        .decode_s = result.decode_s,
        .audio_s = @as(f64, @floatFromInt(pcm.len)) / asr.sample_rate,
        .gpu = model.ctx.deviceName(),
    }, .{})}, 0);
}

export fn cohere_demo(dir: [*:0]const u8, wave: [*:0]const u8, lang: [*:0]const u8, mode: [*:0]const u8, output: [*]u8, cap: usize) c_int {
    transcribe(std.mem.span(dir), std.mem.span(wave), std.mem.span(lang), std.mem.span(mode), output[0..cap]) catch |err| {
        _ = std.fmt.bufPrintSentinel(output[0..cap], "{s}", .{@errorName(err)}, 0) catch {};
        return 1;
    };
    return 0;
}
