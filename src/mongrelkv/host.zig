//! Pure host-side MongrelKV CLI/API launch config (`--enable-mongrel-kv-dir`,
//! `--mongrel-kv-hmac-key-file`, `--mongrel-kv-system-prompt-sha256`,
//! `--mongrel-kv-base-fingerprint`, `--enable-mongrel-kv-inline`) for NanoAttention.
//! Zero Metal, CUDA, or model-config dependencies.

const std = @import("std");
const builtin = @import("builtin");
const security = @import("security.zig");
const request = @import("request.zig");

pub const LaunchConfig = request.LaunchConfig;
pub const Rejection = request.Rejection;
pub const PreparedRequest = request.PreparedRequest;

pub const LaunchFlags = struct {
    dirs: []const []const u8 = &.{},
    hmac_key_file: ?[]const u8 = null,
    system_prompt_sha256: ?[]const u8 = null,
    base_fingerprint: ?[]const u8 = null,
    allow_inline: bool = false,
    immutable_page_cache: bool = false,
    strict_disk_reverify: bool = false,
};

const max_key_file_bytes: usize = 4096;

pub const KeyReadError = error{
    NotRegular,
    NotOwner,
    GroupOrOtherAccess,
    TooLong,
    Empty,
    Unreadable,
    Unsupported,
    OutOfMemory,
};

pub const LaunchError = KeyReadError || error{
    InvalidDirectory,
    InvalidSystemPromptSha256,
    InvalidBaseFingerprint,
};

pub fn keyReadReason(err: KeyReadError) []const u8 {
    return switch (err) {
        error.NotRegular => "not a regular file (symlinks are not followed)",
        error.NotOwner => "not owned by the current user",
        error.GroupOrOtherAccess => "mode must be 0600 (no group or other access)",
        error.TooLong => "key file exceeds 4095 bytes",
        error.Empty => "key file is empty after trimming",
        error.Unreadable => "unreadable",
        error.Unsupported => "requires a POSIX host",
        error.OutOfMemory => "out of memory",
    };
}

/// Read raw trimmed HMAC key bytes via one `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` open,
/// verifying `S_ISREG`, current user ownership, and `0600` permissions on the open fd.
pub fn readHmacKeyFile(allocator: std.mem.Allocator, path: []const u8) KeyReadError![]u8 {
    if (builtin.os.tag == .windows) return error.Unsupported;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (path.len == 0 or path.len >= path_buf.len or std.mem.indexOfScalar(u8, path, 0) != null) return error.Unreadable;
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    const path_z: [*:0]const u8 = @ptrCast(&path_buf);

    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return if (std.c._errno().* == @backingInt(std.c.E.LOOP)) error.NotRegular else error.Unreadable;
    defer _ = std.c.close(fd);

    var mode: u32 = 0;
    var uid: u32 = 0;
    var size: u64 = 0;
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        if (std.c.statx(fd, "", std.os.linux.AT.EMPTY_PATH, .{ .TYPE = true, .MODE = true, .UID = true, .SIZE = true }, &stx) != 0) {
            return error.Unreadable;
        }
        mode = @intCast(stx.mode);
        uid = @intCast(stx.uid);
        size = stx.size;
    } else {
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.Unreadable;
        if (st.size < 0) return error.Unreadable;
        mode = @intCast(st.mode);
        uid = @intCast(st.uid);
        size = @intCast(st.size);
    }
    if (mode & std.posix.S.IFMT != std.posix.S.IFREG) return error.NotRegular;
    if (uid != std.c.getuid()) return error.NotOwner;
    if (mode & 0o7777 != 0o600) return error.GroupOrOtherAccess;
    if (size >= max_key_file_bytes) return error.TooLong;

    var buf: [max_key_file_bytes]u8 = undefined;
    defer std.crypto.secureZero(u8, &buf);
    var len: usize = 0;
    while (len < buf.len) {
        const n = std.c.read(fd, buf[len..].ptr, buf.len - len);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.Unreadable;
        }
        if (n == 0) break;
        len += @intCast(n);
    }
    if (len == buf.len) return error.TooLong;
    const trimmed = std.mem.trim(u8, buf[0..len], " \t\r\n");
    if (trimmed.len == 0) return error.Empty;
    return try allocator.dupe(u8, trimmed);
}

/// Resolve CLI/API launch flags into an immutable `LaunchConfig`.
/// Returns `null` when disabled (zero overhead on standard paths), or an explicit error on refused flags.
pub fn buildLaunchConfig(gpa: std.mem.Allocator, flags: LaunchFlags) LaunchError!?LaunchConfig {
    const any_set = flags.dirs.len > 0 or flags.hmac_key_file != null or
        flags.system_prompt_sha256 != null or flags.base_fingerprint != null or flags.allow_inline or
        flags.immutable_page_cache or flags.strict_disk_reverify;
    if (!any_set) return null;

    var cfg: LaunchConfig = .{
        .arena = .init(gpa),
        .allow_inline_pages = flags.allow_inline,
        .immutable_page_cache = flags.immutable_page_cache,
        .strict_disk_reverify = flags.strict_disk_reverify,
    };
    errdefer cfg.deinit();
    const a = cfg.arena.allocator();

    if (flags.dirs.len > 0) {
        const duped = try a.alloc([]const u8, flags.dirs.len);
        for (flags.dirs, 0..) |d, i| {
            if (d.len == 0 or std.mem.indexOfScalar(u8, d, 0) != null) return error.InvalidDirectory;
            duped[i] = try a.dupe(u8, d);
        }
        cfg.allowed_dirs = duped;
    }

    if (flags.hmac_key_file) |kf| {
        cfg.hmac_key = try readHmacKeyFile(a, kf);
    }

    if (flags.system_prompt_sha256) |s| {
        const norm = security.normalizeHex64(s) catch return error.InvalidSystemPromptSha256;
        cfg.expected_system_prompt_sha256 = try a.dupe(u8, &norm);
    }

    if (flags.base_fingerprint) |b| {
        const norm = security.normalizeHex64(b) catch return error.InvalidBaseFingerprint;
        cfg.expected_base_fingerprint = try a.dupe(u8, &norm);
    }

    return cfg;
}
