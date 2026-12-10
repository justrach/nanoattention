//! `cohere-align-text MODEL_DIR [--timing] [--repeat=N]`: reads lines `language<TAB>text`
//! (language `-` for none) from stdin and prints one JSON array per line of
//! `{"text": ..., "labels": [...]}` (src/cohere/align_text.zig), formatted as Python's
//! json.dumps(..., ensure_ascii=False) so it diffs against the reference.
//! In the text, `\\`, `\t`, `\n` and `\r` stand for a backslash, tab, newline and CR
//! (any other backslash is literal). MODEL_DIR holds tokenizer.json and
//! alignment_tokenizer/tokenizer.json. --timing reports load and per-line times on stderr
//! (--repeat=N: each N times, the load's fastest and the lines' mean reported).
const std = @import("std");
const align_text = @import("align_text.zig");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print("usage: cohere-align-text MODEL_DIR [--timing] [--repeat=N] < lines.tsv\n", .{});
        std.process.exit(2);
    }
    var timing = false;
    var repeat: usize = 1;
    for (args[2..]) |a| {
        if (std.mem.eql(u8, a, "--timing")) timing = true else if (std.mem.startsWith(u8, a, "--repeat=")) {
            repeat = try std.fmt.parseInt(usize, a["--repeat=".len..], 10);
        } else {
            std.debug.print("unknown option {s}\n", .{a});
            std.process.exit(2);
        }
    }
    const dir = args[1];
    const p1 = try std.fs.path.join(gpa, &.{ dir, "tokenizer.json" });
    defer gpa.free(p1);
    const p2 = try std.fs.path.join(gpa, &.{ dir, "alignment_tokenizer", "tokenizer.json" });
    defer gpa.free(p2);

    const t0 = std.Io.Clock.awake.now(io);
    const j1 = try std.Io.Dir.cwd().readFileAlloc(io, p1, gpa, .limited(64 << 20));
    defer gpa.free(j1);
    const j2 = try std.Io.Dir.cwd().readFileAlloc(io, p2, gpa, .limited(64 << 20));
    defer gpa.free(j2);
    const t1 = std.Io.Clock.awake.now(io);
    var tok = try align_text.Tokenizer.load(gpa, j1, j2);
    defer tok.deinit();
    const t2 = std.Io.Clock.awake.now(io);
    if (timing) {
        // the first load, then the fastest of `repeat` more
        var best = ms(t1, t2, io);
        for (1..repeat) |_| {
            const a = std.Io.Clock.awake.now(io);
            var again = try align_text.Tokenizer.load(gpa, j1, j2);
            again.deinit();
            best = @min(best, ms(a, std.Io.Clock.awake.now(io), io));
        }
        std.debug.print("read {d:.2} ms, first load {d:.2} ms, fastest load {d:.2} ms\n", .{ ms(t0, t1, io), ms(t1, t2, io), best });
    }

    var in_buf: [1 << 16]u8 = undefined;
    var reader = std.Io.File.stdin().readerStreaming(io, &in_buf);
    const input = try reader.interface.allocRemaining(gpa, .unlimited);
    defer gpa.free(input);
    var out_buf: [1 << 16]u8 = undefined;
    var writer = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const w = &writer.interface;

    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    var lines = std.mem.splitScalar(u8, input, '\n');
    while (lines.next()) |line| {
        if (line.len == 0 and lines.peek() == null) break;
        const tab = std.mem.indexOfScalar(u8, line, '\t') orelse line.len;
        const lang = line[0..tab];
        const raw = if (tab < line.len) line[tab + 1 ..] else "";
        text.clearRetainingCapacity();
        var i: usize = 0;
        while (i < raw.len) : (i += 1) {
            if (raw[i] == '\\' and i + 1 < raw.len) {
                const r: ?u8 = switch (raw[i + 1]) {
                    '\\' => '\\',
                    't' => '\t',
                    'n' => '\n',
                    'r' => '\r',
                    else => null,
                };
                if (r) |c| {
                    try text.append(gpa, c);
                    i += 1;
                    continue;
                }
            }
            try text.append(gpa, raw[i]);
        }
        const language: ?[]const u8 = if (std.mem.eql(u8, lang, "-")) null else lang;
        const s0 = std.Io.Clock.awake.now(io);
        for (1..repeat) |_| align_text.Tokenizer.freeWords(gpa, try tok.words(gpa, text.items, language));
        const ws = tok.words(gpa, text.items, language) catch |err| {
            try w.print("{{\"error\": \"{s}\"}}\n", .{@errorName(err)});
            continue;
        };
        defer align_text.Tokenizer.freeWords(gpa, ws);
        if (timing) std.debug.print("{d} bytes: {d:.3} ms per call\n", .{ text.items.len, ms(s0, std.Io.Clock.awake.now(io), io) / @as(f64, @floatFromInt(repeat)) });
        try w.writeByte('[');
        for (ws, 0..) |word, k| {
            if (k > 0) try w.writeAll(", ");
            try w.writeAll("{\"text\": ");
            try writeJsonString(w, word.text);
            try w.writeAll(", \"labels\": [");
            for (word.labels, 0..) |l, n| {
                if (n > 0) try w.writeAll(", ");
                try w.print("{d}", .{l});
            }
            try w.writeAll("]}");
        }
        try w.writeAll("]\n");
    }
    try w.flush();
}

fn ms(a: std.Io.Timestamp, b: std.Io.Timestamp, io: std.Io) f64 {
    _ = io;
    return @as(f64, @floatFromInt(a.durationTo(b).toNanoseconds())) / 1e6;
}

fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| switch (c) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        0x08 => try w.writeAll("\\b"),
        0x0C => try w.writeAll("\\f"),
        0...0x07, 0x0B, 0x0E...0x1F => try w.print("\\u{x:0>4}", .{c}),
        else => try w.writeByte(c),
    };
    try w.writeByte('"');
}
