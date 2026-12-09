//! Cohere Transcribe 2.0 Nano prompt formatting & BPE/byte-fallback detokenizer.
const std = @import("std");

pub const Language = enum {
    auto,
    ar,
    de,
    el,
    en,
    es,
    fr,
    it,
    ja,
    ko,
    nl,
    pl,
    pt,
    vi,
    zh,

    pub fn fromCode(s: []const u8) ?Language {
        if (std.mem.eql(u8, s, "auto") or std.mem.eql(u8, s, "unklang")) return .auto;
        return std.meta.stringToEnum(Language, s);
    }

    pub fn code(l: Language) []const u8 {
        return @tagName(l);
    }

    pub fn tokenId(l: Language) u32 {
        return switch (l) {
            .auto => 21,
            .ar => 28,
            .de => 76,
            .el => 77,
            .en => 62,
            .es => 169,
            .fr => 69,
            .it => 97,
            .ja => 98,
            .ko => 110,
            .nl => 60,
            .pl => 148,
            .pt => 149,
            .vi => 194,
            .zh => 50,
        };
    }

    pub fn isNoSpace(l: Language) bool {
        return l == .ja or l == .zh;
    }
};

pub const TranscriptMode = enum {
    clean,
    verbatim,

    pub fn fromStr(s: []const u8) ?TranscriptMode {
        return std.meta.stringToEnum(TranscriptMode, s);
    }

    pub fn tokenId(m: TranscriptMode) u32 {
        return switch (m) {
            .verbatim => 221,
            .clean => 222,
        };
    }
};

pub const tok_unk: u32 = 0;
pub const tok_nospeech: u32 = 1;
pub const tok_pad: u32 = 2;
pub const tok_eos: u32 = 3;
pub const tok_bos: u32 = 4;
pub const tok_pnc: u32 = 5;
pub const tok_nopnc: u32 = 6;
pub const tok_startofcontext: u32 = 7;
pub const tok_decoder_start: u32 = 13764;
pub const special_token_limit: u32 = 255;
pub const byte_token_start: u32 = 255;
pub const byte_token_end: u32 = 510;

/// Returns the fixed 6-token decoder prompt matching `chat_template.jinja`.
pub fn promptTokens(mode: TranscriptMode, lang: Language, punctuation: bool) [6]u32 {
    return .{
        tok_decoder_start,
        tok_startofcontext,
        tok_bos,
        if (punctuation) tok_pnc else tok_nopnc,
        mode.tokenId(),
        lang.tokenId(),
    };
}

/// Decodes generated token IDs (excluding the prompt) into UTF-8 text:
/// skips special tokens (< 255) and EOS, maps SentencePiece `▁` -> ' ',
/// emits raw bytes for `<0x00>..<0xFF>` (255..510), and trims leading/trailing spaces.
pub fn decode(gpa: std.mem.Allocator, vocab: []const []const u8, tokens: []const u32) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    const sp_marker = "\xe2\x96\x81";
    for (tokens) |id| {
        if (id < special_token_limit) continue;
        if (id >= byte_token_start and id <= byte_token_end) {
            try out.append(gpa, @intCast(id - byte_token_start));
            continue;
        }
        if (id >= vocab.len) return error.InvalidTokenId;
        const piece = vocab[id];
        var i: usize = 0;
        while (i < piece.len) {
            if (i + sp_marker.len <= piece.len and std.mem.eql(u8, piece[i..][0..sp_marker.len], sp_marker)) {
                try out.append(gpa, ' ');
                i += sp_marker.len;
            } else {
                try out.append(gpa, piece[i]);
                i += 1;
            }
        }
    }
    const trimmed = std.mem.trim(u8, out.items, " \t\r\n");
    if (trimmed.len == out.items.len) return out.toOwnedSlice(gpa);
    const copy = try gpa.dupe(u8, trimmed);
    out.deinit(gpa);
    return copy;
}

/// Joins decoded chunk strings for audio > 30s, without spaces for Japanese/Chinese
/// (or when auto-detected text is predominantly CJK/kana script).
pub fn joinChunks(gpa: std.mem.Allocator, lang: Language, chunks: []const []const u8) ![]u8 {
    if (chunks.len == 0) return gpa.dupe(u8, "");
    if (chunks.len == 1) return gpa.dupe(u8, chunks[0]);

    var no_space = lang.isNoSpace();
    if (lang == .auto) {
        var total_letters: usize = 0;
        var cjk_letters: usize = 0;
        for (chunks) |ch| {
            var it = (std.unicode.Utf8View.init(ch) catch continue).iterator();
            while (it.nextCodepoint()) |cp| {
                if (isCjkOrKana(cp)) {
                    cjk_letters += 1;
                    total_letters += 1;
                } else if ((cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z') or cp >= 0xC0) {
                    total_letters += 1;
                }
            }
        }
        if (total_letters > 0 and 2 * cjk_letters > total_letters) no_space = true;
    }

    const sep: []const u8 = if (no_space) "" else " ";
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (chunks) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len == 0) continue;
        if (out.items.len > 0 and sep.len > 0) try out.appendSlice(gpa, sep);
        try out.appendSlice(gpa, s);
    }
    return out.toOwnedSlice(gpa);
}

fn isCjkOrKana(cp: u21) bool {
    return (cp >= 0x4E00 and cp <= 0x9FFF) or
        (cp >= 0x3400 and cp <= 0x4DBF) or
        (cp >= 0x20000 and cp <= 0x2A6DF) or
        (cp >= 0x2A700 and cp <= 0x2B73F) or
        (cp >= 0x2B740 and cp <= 0x2B81F) or
        (cp >= 0x2B820 and cp <= 0x2CEAF) or
        (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0x2F800 and cp <= 0x2FA1F) or
        (cp >= 0x3040 and cp <= 0x30FF) or
        (cp >= 0x31F0 and cp <= 0x31FF) or
        (cp >= 0xFF66 and cp <= 0xFF9F);
}

test "prompt tokens and detokenizer match Cohere specification" {
    const gpa = std.testing.allocator;
    const p = promptTokens(.verbatim, .en, true);
    try std.testing.expectEqual([6]u32{ 13764, 7, 4, 5, 221, 62 }, p);

    var vocab: [600][]const u8 = undefined;
    for (&vocab) |*v| v.* = "";
    vocab[550] = "▁Hello";
    vocab[551] = ",";
    vocab[552] = "▁world";
    // '<0x21>' (255 + 33 = 288) = '!'
    const decoded = try decode(gpa, &vocab, &.{ 5, 550, 551, 552, 288, tok_eos });
    defer gpa.free(decoded);
    try std.testing.expectEqualStrings("Hello, world!", decoded);

    const en_joined = try joinChunks(gpa, .en, &.{ "Hello world.", "Next part." });
    defer gpa.free(en_joined);
    try std.testing.expectEqualStrings("Hello world. Next part.", en_joined);

    const ja_joined = try joinChunks(gpa, .auto, &.{ "こんにちは", "世界" });
    defer gpa.free(ja_joined);
    try std.testing.expectEqualStrings("こんにちは世界", ja_joined);
}
