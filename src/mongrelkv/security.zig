//! Fail-closed MongrelKV security, manifest provenance, confined POSIX loading,
//! RFC 2104 HMAC-SHA256 verification, and prefix-cache isolation (`spec/SECURITY.md`).
//! Consumes the canonical C11 `mongrelkv.h` library directly (zero duplicated wire codec).

const std = @import("std");
const builtin = @import("builtin");
const mk = @import("mongrelkv_c");

extern "c" fn realpath([*:0]const u8, ?[*]u8) ?[*:0]u8;
extern "c" fn free(?*anyopaque) void;

pub const MAX_PAGE_BYTES: usize = 1024 * 1024 * 1024;
pub const MAX_MANIFEST_BYTES: usize = 4 * 1024 * 1024;
pub const MONGRELKV_SALT_PREFIX = "mongrelkv:";
pub const STANDARD_ESCAPE_PREFIX = "standard:";
pub const BASE_FINGERPRINT_SCHEMA_V1 = "mindfall.base_vo_fingerprint.v1";
pub const BASE_FINGERPRINT_SCHEMA_V2 = "mindfall.base_vo_fingerprint.v2";
pub const BASE_FINGERPRINT_FILENAME = "mindfall_base_fingerprint.json";

pub const SecurityError = error{
    DiskLoadingDisabled,
    InlineLoadingDisabled,
    InvalidPath,
    PathEscapesAllowlist,
    FileReadFailed,
    SizeLimitExceeded,
    InvalidManifestJson,
    InvalidHmacKey,
    ManifestHmacMismatch,
    UnsignedClientManifest,
    EnableThinkingForbidden,
    InvalidBaseFingerprint,
    MissingRawSidecar,
    ContentHashMismatch,
    CombinedChecksumMismatch,
    Crc32Mismatch,
    PageSha256Mismatch,
    MissingManifestProvenance,
    SystemPromptSha256Mismatch,
    BaseFingerprintMismatch,
    OscarFoldedMismatch,
    HybridFingerprintMismatch,
    InvalidHexDigest,
    InvalidBase64,
    OutOfMemory,
};

pub const Policy = struct {
    allowed_dirs: []const []const u8 = &.{},
    allow_inline_pages: bool = false,
    max_page_bytes: usize = MAX_PAGE_BYTES,
    max_manifest_bytes: usize = MAX_MANIFEST_BYTES,
    max_inline_bytes: usize = MAX_PAGE_BYTES,
    hmac_key: ?[]const u8 = null,
    require_hmac: bool = false,
    expected_crc32: ?u32 = null,
    expected_sha256_hex: ?[]const u8 = null,
    expected_system_prompt_sha256: ?[]const u8 = null,
    require_system_prompt_sha256: bool = false,
    expected_base_fingerprint: ?[]const u8 = null,
    require_base_fingerprint: bool = false,
    expected_is_oscar_rv_folded: ?bool = null,
    expected_model_fingerprint: ?[]const u8 = null,
    expected_tokenizer_fingerprint: ?[]const u8 = null,
    expected_adapter_fingerprint: ?[]const u8 = null,
    expected_prefix_token_sha256: ?[]const u8 = null,
};

pub const BaseFingerprint = struct {
    schema: ?[]const u8 = null,
    base_model_name_or_path: ?[]const u8 = null,
    vo_basis_sha256: ?[]const u8 = null,
    is_oscar_rv_folded: ?bool = null,
    rotation_kind: ?[]const u8 = null,
    rotation_sha256: ?[]const u8 = null,
};

pub const ManifestInfo = struct {
    content_hash: ?[]const u8 = null,
    checksum: ?[]const u8 = null,
    payload_reference: ?[]const u8 = null,
    manifest_hmac_hex: ?[]const u8 = null,
    system_prompt_sha256: ?[]const u8 = null,
    model_fingerprint: ?[]const u8 = null,
    tokenizer_fingerprint: ?[]const u8 = null,
    adapter_fingerprint: ?[]const u8 = null,
    prefix_token_sha256: ?[]const u8 = null,
    captured_token_origin: ?u32 = null,
    enable_thinking: ?bool = null,
    base_fingerprint: ?BaseFingerprint = null,
};

pub const CachedBaseFingerprint = struct {
    present: bool = false,
    vo_basis_sha256: ?[64]u8 = null,
    is_oscar_rv_folded: ?bool = null,
};

pub const FileStatIdentity = struct {
    dev: u64 = 0,
    ino: u64 = 0,
    size: u64 = 0,
    mtime_sec: i64 = 0,
    mtime_nsec: i64 = 0,
    ctime_sec: i64 = 0,
    ctime_nsec: i64 = 0,

    pub fn eql(a: FileStatIdentity, b: FileStatIdentity) bool {
        return a.dev == b.dev and
            a.ino == b.ino and
            a.size == b.size and
            a.mtime_sec == b.mtime_sec and
            a.mtime_nsec == b.mtime_nsec and
            a.ctime_sec == b.ctime_sec and
            a.ctime_nsec == b.ctime_nsec;
    }
};

pub const BundleStatIdentity = struct {
    page: FileStatIdentity,
    has_manifest: bool = false,
    manifest: FileStatIdentity = .{},
    has_raw: bool = false,
    raw: FileStatIdentity = .{},

    pub fn eql(a: BundleStatIdentity, b: BundleStatIdentity) bool {
        if (!a.page.eql(b.page)) return false;
        if (a.has_manifest != b.has_manifest) return false;
        if (a.has_manifest and !a.manifest.eql(b.manifest)) return false;
        if (a.has_raw != b.has_raw) return false;
        if (a.has_raw and !a.raw.eql(b.raw)) return false;
        return true;
    }
};

pub const ConfinedBundleRaw = struct {
    page_bytes: []u8,
    page_crc32: u32,
    page_sha256: [64]u8,
    manifest_json: ?[]u8 = null,
    manifest_sha256: ?[64]u8 = null,
    raw_bytes: ?[]u8 = null,
    raw_sha256: ?[64]u8 = null,
    /// Present ONLY when EVERY file in the bundle passed pre-read == post-read `fstat(fd)`
    /// identity verification (so torn mid-read writes can never poison path metadata).
    stable_bundle_id: ?BundleStatIdentity = null,

    pub fn deinit(self: *ConfinedBundleRaw, allocator: std.mem.Allocator) void {
        if (self.page_bytes.len > 0) allocator.free(self.page_bytes);
        if (self.manifest_json) |m| allocator.free(m);
        if (self.raw_bytes) |r| allocator.free(r);
        self.* = .{ .page_bytes = &.{}, .page_crc32 = 0, .page_sha256 = @splat(0) };
    }
};

/// Compute a collision-free SHA-256 digest of security policy parameters that govern manifest
/// verification and path confinement, so digest/immutable caches never leak across policies.
pub fn computePolicyDigest(policy: Policy) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("mk-policy-v1");
    var u64_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &u64_buf, policy.max_page_bytes, .little);
    h.update(&u64_buf);
    std.mem.writeInt(u64, &u64_buf, policy.max_manifest_bytes, .little);
    h.update(&u64_buf);
    std.mem.writeInt(u64, &u64_buf, policy.max_inline_bytes, .little);
    h.update(&u64_buf);
    const flags_byte: [1]u8 = .{
        (@as(u8, @intFromBool(policy.allow_inline_pages)) << 0) |
            (@as(u8, @intFromBool(policy.require_hmac)) << 1) |
            (@as(u8, @intFromBool(policy.hmac_key != null)) << 2),
    };
    h.update(&flags_byte);
    if (policy.hmac_key) |k| {
        const kh = computeSha256Bytes(k);
        h.update(&kh);
    } else {
        const z: [32]u8 = @splat(0);
        h.update(&z);
    }
    std.mem.writeInt(u64, &u64_buf, policy.allowed_dirs.len, .little);
    h.update(&u64_buf);
    for (policy.allowed_dirs) |d| {
        std.mem.writeInt(u64, &u64_buf, d.len, .little);
        h.update(&u64_buf);
        h.update(d);
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

pub const VerifiedPage = struct {
    bytes: []u8,
    crc32: u32,
    sha256_hex: [64]u8,
    has_manifest: bool = false,
    system_prompt_sha256: ?[64]u8 = null,
    vo_basis_sha256: ?[64]u8 = null,
    is_oscar_rv_folded: ?bool = null,
    captured_token_origin: u32 = 0,

    pub fn deinit(self: *VerifiedPage, allocator: std.mem.Allocator) void {
        allocator.free(self.bytes);
        self.* = undefined;
    }
};

const crc32_slicing8: [8][256]u32 = blk: {
    @setEvalBranchQuota(16000);
    var t: [8][256]u32 = undefined;
    for (0..256) |i| {
        var crc: u32 = @intCast(i);
        for (0..8) |_| {
            crc = (crc >> 1) ^ ((crc & 1) * 0xEDB88320);
        }
        t[0][i] = crc;
    }
    for (1..8) |k| {
        for (0..256) |i| {
            const prev = t[k - 1][i];
            t[k][i] = (prev >> 8) ^ t[0][prev & 0xFF];
        }
    }
    break :blk t;
};

fn hexNibble(ch: u8) ?u8 {
    if (ch >= '0' and ch <= '9') return ch - '0';
    if (ch >= 'a' and ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' and ch <= 'F') return ch - 'A' + 10;
    return null;
}

fn decodeHex64(input: []const u8) SecurityError![32]u8 {
    const trimmed = std.mem.trim(u8, input, " \t\r\n");
    if (trimmed.len != 64) return error.InvalidHexDigest;
    var out: [32]u8 = undefined;
    for (0..32) |i| {
        const hi = hexNibble(trimmed[i * 2]) orelse return error.InvalidHexDigest;
        const lo = hexNibble(trimmed[i * 2 + 1]) orelse return error.InvalidHexDigest;
        out[i] = (hi << 4) | lo;
    }
    return out;
}

pub fn computeCrc32(data: []const u8) u32 {
    if (data.len < 64) return std.hash.Crc32.hash(data);
    var crc: u32 = 0xFFFF_FFFF;
    var i: usize = 0;
    while (i + 8 <= data.len) : (i += 8) {
        const one = crc ^ std.mem.readInt(u32, data[i..][0..4], .little);
        const two = std.mem.readInt(u32, data[i + 4 ..][0..4], .little);
        crc = crc32_slicing8[7][one & 0xFF] ^
            crc32_slicing8[6][(one >> 8) & 0xFF] ^
            crc32_slicing8[5][(one >> 16) & 0xFF] ^
            crc32_slicing8[4][(one >> 24) & 0xFF] ^
            crc32_slicing8[3][two & 0xFF] ^
            crc32_slicing8[2][(two >> 8) & 0xFF] ^
            crc32_slicing8[1][(two >> 16) & 0xFF] ^
            crc32_slicing8[0][(two >> 24) & 0xFF];
    }
    while (i < data.len) : (i += 1) {
        crc = crc32_slicing8[0][(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    }
    return crc ^ 0xFFFF_FFFF;
}

pub fn computeSha256Bytes(data: []const u8) [32]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
    return digest;
}

pub fn computeSha256Hex(data: []const u8) [64]u8 {
    return std.fmt.bytesToHex(computeSha256Bytes(data), .lower);
}

pub fn computeSha256AndCrc32(data: []const u8) struct { sha256: [64]u8, crc32: u32 } {
    if (data.len < 1024 * 1024 or @import("builtin").single_threaded) {
        return .{ .sha256 = computeSha256Hex(data), .crc32 = computeCrc32(data) };
    }
    const CrcJob = struct {
        data: []const u8,
        out: u32 = 0,
        fn run(self: *@This()) void {
            self.out = computeCrc32(self.data);
        }
    };
    var job: CrcJob = .{ .data = data };
    if (std.Thread.spawn(.{}, CrcJob.run, .{&job})) |t| {
        const sha = computeSha256Hex(data);
        t.join();
        return .{ .sha256 = sha, .crc32 = job.out };
    } else |_| {
        return .{ .sha256 = computeSha256Hex(data), .crc32 = computeCrc32(data) };
    }
}

pub fn computeCombinedChecksumBytes(raw: []const u8, page: ?[]const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    if (raw.len > 0) h.update(raw);
    const sep: [1]u8 = .{if (page != null) 0x01 else 0x00};
    h.update(&sep);
    if (page) |p| if (p.len > 0) h.update(p);
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return digest;
}

pub fn computeCombinedChecksumHex(raw: []const u8, page: ?[]const u8) SecurityError![64]u8 {
    return std.fmt.bytesToHex(computeCombinedChecksumBytes(raw, page), .lower);
}

pub fn ctEqHex32(a: []const u8, b: []const u8) SecurityError!bool {
    const da = try decodeHex64(a);
    const db = try decodeHex64(b);
    return std.crypto.timing_safe.eql([32]u8, da, db);
}

pub fn normalizeHex64(input: []const u8) SecurityError![64]u8 {
    const raw = try decodeHex64(input);
    return std.fmt.bytesToHex(raw, .lower);
}

/// Syntax-level path validation before handing off to `mk_read_file_confined`.
pub fn validatePathSyntax(path: []const u8) SecurityError!void {
    if (path.len == 0) return error.InvalidPath;
    if (std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidPath;
    if (path[0] == '~') return error.InvalidPath;
    var it = std.mem.splitAny(u8, path, "/\\");
    while (it.next()) |comp| {
        if (std.mem.eql(u8, comp, "..")) return error.PathEscapesAllowlist;
    }
}

pub const ConfinedRead = struct {
    bytes: []u8,
    root_dir: []const u8,
};

/// Confined POSIX regular-file reader backed directly by `mk_read_file_confined` in `mongrelkv.h`.
/// Enforces opt-in allowlist, component-wise symlink rejection, `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`,
/// `fstat` `S_ISREG` verification (rejecting FIFOs without hanging), and `max_bytes`.
pub fn readFileConfined(
    allocator: std.mem.Allocator,
    allowed_dirs: []const []const u8,
    req_path: []const u8,
    max_bytes: usize,
) SecurityError!ConfinedRead {
    if (allowed_dirs.len == 0) return error.DiskLoadingDisabled;
    try validatePathSyntax(req_path);

    const req_z = allocator.dupeSentinel(u8, req_path, 0) catch return error.OutOfMemory;
    defer allocator.free(req_z);

    var last_err: ?SecurityError = null;
    for (allowed_dirs) |root| {
        if (root.len == 0 or std.mem.indexOfScalar(u8, root, 0) != null) continue;
        const root_z = allocator.dupeSentinel(u8, root, 0) catch return error.OutOfMemory;
        defer allocator.free(root_z);

        var out_buf: [*c]u8 = null;
        var out_len: usize = 0;
        const st = mk.mk_read_file_confined(root_z.ptr, req_z.ptr, max_bytes, &out_buf, &out_len);
        if (st == mk.MK_OK) {
            defer mk.mk_free(out_buf);
            const copy = allocator.alloc(u8, out_len) catch return error.OutOfMemory;
            if (out_len > 0) @memcpy(copy, out_buf[0..out_len]);
            return .{ .bytes = copy, .root_dir = root };
        }
        switch (st) {
            mk.MK_ERR_SIZE_LIMIT => return error.SizeLimitExceeded,
            mk.MK_ERR_SECURITY => return error.PathEscapesAllowlist,
            mk.MK_ERR_IO => {
                if (last_err == null) last_err = error.FileReadFailed;
            },
            else => last_err = error.FileReadFailed,
        }
    }
    return last_err orelse error.FileReadFailed;
}

fn tryReadConfinedSibling(
    allocator: std.mem.Allocator,
    root_dir: []const u8,
    sibling_rel: []const u8,
    max_bytes: usize,
) SecurityError!?[]u8 {
    try validatePathSyntax(sibling_rel);
    const root_z = allocator.dupeSentinel(u8, root_dir, 0) catch return error.OutOfMemory;
    defer allocator.free(root_z);
    const sib_z = allocator.dupeSentinel(u8, sibling_rel, 0) catch return error.OutOfMemory;
    defer allocator.free(sib_z);

    var out_buf: [*c]u8 = null;
    var out_len: usize = 0;
    const st = mk.mk_read_file_confined(root_z.ptr, sib_z.ptr, max_bytes, &out_buf, &out_len);
    if (st == mk.MK_OK) {
        defer mk.mk_free(out_buf);
        const copy = allocator.alloc(u8, out_len) catch return error.OutOfMemory;
        if (out_len > 0) @memcpy(copy, out_buf[0..out_len]);
        return copy;
    }
    if (st == mk.MK_ERR_IO) return null;
    if (st == mk.MK_ERR_SIZE_LIMIT) return error.SizeLimitExceeded;
    return error.PathEscapesAllowlist;
}

/// Strictly parse `base_fingerprint` JSON object (`spec/SECURITY.md` §2.2).
/// Rejects non-boolean `is_oscar_rv_folded` (e.g. `"false"` string) and unknown schemas.
pub fn parseBaseFingerprintObject(obj: std.json.ObjectMap) SecurityError!BaseFingerprint {
    var out: BaseFingerprint = .{};
    if (obj.get("schema")) |v| switch (v) {
        .null => {},
        .string => |s| {
            if (!std.mem.eql(u8, s, BASE_FINGERPRINT_SCHEMA_V1) and !std.mem.eql(u8, s, BASE_FINGERPRINT_SCHEMA_V2)) {
                return error.InvalidBaseFingerprint;
            }
            out.schema = s;
        },
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("base_model_name_or_path")) |v| switch (v) {
        .null => {},
        .string => |s| out.base_model_name_or_path = s,
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("vo_basis_sha256")) |v| switch (v) {
        .null => {},
        .string => |s| {
            _ = try normalizeHex64(s);
            out.vo_basis_sha256 = s;
        },
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("is_oscar_rv_folded")) |v| switch (v) {
        .null => {},
        .bool => |b| out.is_oscar_rv_folded = b,
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("rotation_kind")) |v| switch (v) {
        .null => {},
        .string => |s| out.rotation_kind = s,
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("rotation_sha256")) |v| switch (v) {
        .null => {},
        .string => |s| {
            _ = try normalizeHex64(s);
            out.rotation_sha256 = s;
        },
        else => return error.InvalidBaseFingerprint,
    };
    return out;
}

/// Parse a standalone `mindfall_base_fingerprint.json` file from a directory using confined POSIX I/O.
pub fn readBaseFingerprintFromDir(allocator: std.mem.Allocator, dir: []const u8) SecurityError!?struct {
    vo_basis_sha256: ?[64]u8,
    is_oscar_rv_folded: ?bool,
} {
    const raw = (try tryReadConfinedSibling(allocator, dir, BASE_FINGERPRINT_FILENAME, MAX_MANIFEST_BYTES)) orelse return null;
    defer allocator.free(raw);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{ .duplicate_field_behavior = .@"error" }) catch return error.InvalidBaseFingerprint;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidBaseFingerprint;
    const fp = try parseBaseFingerprintObject(parsed.value.object);
    return .{
        .vo_basis_sha256 = if (fp.vo_basis_sha256) |s| try normalizeHex64(s) else null,
        .is_oscar_rv_folded = fp.is_oscar_rv_folded,
    };
}

/// Parse a standalone `mindfall_base_fingerprint.json` file from a directory using confined POSIX I/O,
/// returning a cacheable `CachedBaseFingerprint` (missing file -> `present = false`, malformed -> error).
pub fn readBaseFingerprintCached(allocator: std.mem.Allocator, dir: []const u8) SecurityError!CachedBaseFingerprint {
    const fp = (try readBaseFingerprintFromDir(allocator, dir)) orelse return .{ .present = false };
    return .{
        .present = true,
        .vo_basis_sha256 = fp.vo_basis_sha256,
        .is_oscar_rv_folded = fp.is_oscar_rv_folded,
    };
}

/// Strictly parse manifest JSON bytes via canonical `mk_manifest_parse` in `<mongrelkv.h>`.
/// Enforces the full 42-key closed `MemoryPageManifest` schema, duplicate-key rejection,
/// strict JSON booleans (`enable_thinking`, `is_oscar_rv_folded`), and base_fingerprint schema.
pub fn parseManifestJson(allocator: std.mem.Allocator, json_bytes: []const u8) SecurityError!void {
    _ = allocator;
    if (json_bytes.len == 0 or json_bytes.len > MAX_MANIFEST_BYTES) return error.InvalidManifestJson;
    var mf: mk.mk_manifest_t = std.mem.zeroes(mk.mk_manifest_t);
    const st = mk.mk_manifest_parse(json_bytes.ptr, json_bytes.len, &mf);
    if (st != mk.MK_OK) return error.InvalidManifestJson;
    defer mk.mk_manifest_free(&mf);
    if (mf.has_enable_thinking != 0 and mf.enable_thinking != 0) return error.EnableThinkingForbidden;
}

fn verifyParsedManifestHmac(m: *const mk.mk_manifest_t, hmac_key: []const u8) SecurityError!void {
    if (hmac_key.len == 0) return error.InvalidHmacKey;
    if (m.has_manifest_hmac_hex == 0) return error.ManifestHmacMismatch;
    var tag_d = decodeHex64(mkStrSlice(m.manifest_hmac_hex)) catch return error.ManifestHmacMismatch;
    defer std.crypto.secureZero(u8, &tag_d);

    var canon_ptr: [*c]u8 = null;
    var canon_len: usize = 0;
    const cst = mk.mk_manifest_canonical_signing_json(m, &canon_ptr, &canon_len);
    if (cst != mk.MK_OK or canon_ptr == null) {
        if (canon_ptr != null) mk.mk_free(canon_ptr);
        return if (cst == mk.MK_ERR_ALLOC) error.OutOfMemory else error.InvalidManifestJson;
    }
    defer mk.mk_free(canon_ptr);

    var act_mac: [32]u8 = undefined;
    defer std.crypto.secureZero(u8, &act_mac);
    std.crypto.auth.hmac.sha2.HmacSha256.create(&act_mac, canon_ptr[0..canon_len], hmac_key);
    if (!std.crypto.timing_safe.eql([32]u8, act_mac, tag_d)) return error.ManifestHmacMismatch;
}

/// Verify canonical RFC 2104 HMAC-SHA256 signature on manifest JSON using canonical signing JSON + Zig HmacSha256.
pub fn verifyManifestHmac(manifest_json: []const u8, hmac_key: []const u8) SecurityError!void {
    if (hmac_key.len == 0) return error.InvalidHmacKey;
    if (manifest_json.len == 0 or manifest_json.len > MAX_MANIFEST_BYTES) return error.ManifestHmacMismatch;
    var m: mk.mk_manifest_t = std.mem.zeroes(mk.mk_manifest_t);
    const st = mk.mk_manifest_parse(manifest_json.ptr, manifest_json.len, &m);
    if (st != mk.MK_OK) return error.ManifestHmacMismatch;
    defer mk.mk_manifest_free(&m);
    return verifyParsedManifestHmac(&m, hmac_key);
}

fn mkStrSlice(s: mk.mk_str_t) []const u8 {
    if (s.ptr == null or s.len == 0) return "";
    return s.ptr[0..s.len];
}

/// Verify page bytes + optional manifest JSON + optional `.raw` sidecar bytes under `policy`.
/// Single-pass hardware-accelerated SHA-256 + slicing-by-8 CRC32 + single manifest parse + single Zig HMAC-SHA256
/// (eliminates duplicate `verifyManifestHmac`, duplicate `mk_verify_manifest_bundle` re-hash, and scalar C SHA-256).
/// Caller retains ownership of `page_bytes` on error; on success ownership transfers into `VerifiedPage`.
pub fn verifyPageAndManifest(
    allocator: std.mem.Allocator,
    page_bytes: []u8,
    manifest_json: ?[]const u8,
    raw_bytes: ?[]const u8,
    policy: Policy,
) SecurityError!VerifiedPage {
    if (page_bytes.len == 0 or page_bytes.len > policy.max_page_bytes or page_bytes.len > MAX_PAGE_BYTES) {
        return error.SizeLimitExceeded;
    }
    const digests = computeSha256AndCrc32(page_bytes);
    return verifyPageAndManifestPrehashed(allocator, page_bytes, digests.sha256, digests.crc32, manifest_json, raw_bytes, policy);
}

/// Same as `verifyPageAndManifest`, reusing caller-precomputed `page_sha256` and `page_crc32`
/// to avoid double-hashing on cache misses.
pub fn verifyPageAndManifestPrehashed(
    allocator: std.mem.Allocator,
    page_bytes: []u8,
    sha_hex: [64]u8,
    crc: u32,
    manifest_json: ?[]const u8,
    raw_bytes: ?[]const u8,
    policy: Policy,
) SecurityError!VerifiedPage {
    _ = allocator;
    if (page_bytes.len == 0 or page_bytes.len > policy.max_page_bytes or page_bytes.len > MAX_PAGE_BYTES) {
        return error.SizeLimitExceeded;
    }

    if (policy.expected_crc32) |exp_crc| {
        if (crc != exp_crc) return error.Crc32Mismatch;
    }

    if (policy.expected_sha256_hex) |exp_sha| {
        const norm = try normalizeHex64(exp_sha);
        if (!try ctEqHex32(&sha_hex, &norm)) return error.PageSha256Mismatch;
    }

    const det_fmt = mk.mk_detect_format(page_bytes.ptr, page_bytes.len);
    const is_hybrid = det_fmt == mk.MK_FORMAT_MHSP or det_fmt == mk.MK_FORMAT_CHSP;

    var hyb_env: mk.mk_hybrid_envelope_t = std.mem.zeroes(mk.mk_hybrid_envelope_t);
    var have_hyb_env = false;
    if (is_hybrid) {
        if (mk.mk_hybrid_envelope_decode(page_bytes.ptr, page_bytes.len, &hyb_env) == mk.MK_OK) {
            have_hyb_env = true;
            if (policy.expected_model_fingerprint) |exp| {
                const ed = decodeHex64(exp) catch return error.HybridFingerprintMismatch;
                if (!std.crypto.timing_safe.eql([32]u8, hyb_env.model_fingerprint, ed)) return error.HybridFingerprintMismatch;
            }
            if (policy.expected_tokenizer_fingerprint) |exp| {
                const ed = decodeHex64(exp) catch return error.HybridFingerprintMismatch;
                if (!std.crypto.timing_safe.eql([32]u8, hyb_env.tokenizer_fingerprint, ed)) return error.HybridFingerprintMismatch;
            }
            if (policy.expected_adapter_fingerprint) |exp| {
                const ed = decodeHex64(exp) catch return error.HybridFingerprintMismatch;
                if (!std.crypto.timing_safe.eql([32]u8, hyb_env.adapter_fingerprint, ed)) return error.HybridFingerprintMismatch;
            }
            if (policy.expected_prefix_token_sha256) |exp| {
                const ed = decodeHex64(exp) catch return error.HybridFingerprintMismatch;
                if (!std.crypto.timing_safe.eql([32]u8, hyb_env.prefix_token_sha256, ed)) return error.HybridFingerprintMismatch;
            }
        }
    }

    const needs_hmac = policy.require_hmac or policy.hmac_key != null;
    const needs_sys_prov = policy.require_system_prompt_sha256 or policy.expected_system_prompt_sha256 != null;
    const needs_base_prov = policy.require_base_fingerprint or policy.expected_base_fingerprint != null or policy.expected_is_oscar_rv_folded != null;
    const needs_manifest = needs_hmac or needs_sys_prov or needs_base_prov or
        policy.expected_model_fingerprint != null or policy.expected_tokenizer_fingerprint != null or
        policy.expected_adapter_fingerprint != null or policy.expected_prefix_token_sha256 != null;

    var out: VerifiedPage = .{
        .bytes = page_bytes,
        .crc32 = crc,
        .sha256_hex = sha_hex,
    };

    const mjson = manifest_json orelse {
        if (needs_manifest) return error.MissingManifestProvenance;
        return out;
    };

    if (mjson.len == 0 or mjson.len > policy.max_manifest_bytes or mjson.len > MAX_MANIFEST_BYTES) {
        return error.SizeLimitExceeded;
    }
    out.has_manifest = true;

    if (policy.hmac_key == null and policy.require_hmac) {
        return error.InvalidHmacKey;
    }

    // Parse manifest JSON ONCE via canonical 42-key closed-schema parser in `<mongrelkv.h>`.
    var mf: mk.mk_manifest_t = std.mem.zeroes(mk.mk_manifest_t);
    const pst = mk.mk_manifest_parse(mjson.ptr, mjson.len, &mf);
    if (pst != mk.MK_OK) {
        return if (pst == mk.MK_ERR_ALLOC) error.OutOfMemory else error.InvalidManifestJson;
    }
    defer mk.mk_manifest_free(&mf);

    if (mf.has_enable_thinking != 0 and mf.enable_thinking != 0) return error.EnableThinkingForbidden;
    if (is_hybrid and mf.has_captured_token_origin != 0 and mf.captured_token_origin != 0) return error.HybridFingerprintMismatch;

    // Verify manifest HMAC ONCE (no duplicate parse or scalar C SHA-256).
    if (policy.hmac_key) |key| {
        try verifyParsedManifestHmac(&mf, key);
    }

    // Verify `.raw` sidecar content_hash and combined checksum via hardware-accelerated Zig SHA-256.
    const ch_str = mkStrSlice(mf.content_hash);
    const cs_str = mkStrSlice(mf.checksum);
    if (needs_hmac) {
        if (ch_str.len == 0 or cs_str.len == 0) return error.MissingManifestProvenance;
        const exp_ch = decodeHex64(ch_str) catch return error.MissingManifestProvenance;
        const exp_cs = decodeHex64(cs_str) catch return error.MissingManifestProvenance;
        const rbytes = raw_bytes orelse return error.MissingRawSidecar;
        const act_raw = computeSha256Bytes(rbytes);
        if (!std.crypto.timing_safe.eql([32]u8, act_raw, exp_ch)) return error.CombinedChecksumMismatch;
        const act_comb = computeCombinedChecksumBytes(rbytes, page_bytes);
        if (!std.crypto.timing_safe.eql([32]u8, act_comb, exp_cs)) return error.CombinedChecksumMismatch;
    } else if (ch_str.len > 0 or cs_str.len > 0) {
        const rbytes = raw_bytes orelse return error.MissingManifestProvenance;
        if (ch_str.len > 0) {
            const exp_ch = decodeHex64(ch_str) catch return error.CombinedChecksumMismatch;
            const act_raw = computeSha256Bytes(rbytes);
            if (!std.crypto.timing_safe.eql([32]u8, act_raw, exp_ch)) return error.CombinedChecksumMismatch;
        }
        if (cs_str.len > 0) {
            const exp_cs = decodeHex64(cs_str) catch return error.CombinedChecksumMismatch;
            const act_comb = computeCombinedChecksumBytes(rbytes, page_bytes);
            if (!std.crypto.timing_safe.eql([32]u8, act_comb, exp_cs)) return error.CombinedChecksumMismatch;
        }
    }

    // Authenticated manifest `system_prompt_sha256` provenance.
    if (needs_sys_prov) {
        if (mf.has_system_prompt_sha256 == 0) return error.MissingManifestProvenance;
        const sp_str = mkStrSlice(mf.system_prompt_sha256);
        _ = decodeHex64(sp_str) catch return error.MissingManifestProvenance;
        if (policy.expected_system_prompt_sha256) |exp_sys| {
            const norm_exp = try normalizeHex64(exp_sys);
            if (!(ctEqHex32(sp_str, &norm_exp) catch false)) return error.SystemPromptSha256Mismatch;
        }
    }

    // Authenticated manifest `base_fingerprint` provenance.
    if (policy.require_base_fingerprint or policy.expected_base_fingerprint != null) {
        if (mf.has_base_fingerprint == 0 or mf.base_fingerprint.has_vo_basis_sha256 == 0) return error.MissingManifestProvenance;
        const vo_str = mkStrSlice(mf.base_fingerprint.vo_basis_sha256);
        _ = decodeHex64(vo_str) catch return error.MissingManifestProvenance;
        if (policy.expected_base_fingerprint) |exp_vo| {
            const norm_exp = try normalizeHex64(exp_vo);
            if (!(ctEqHex32(vo_str, &norm_exp) catch false)) return error.BaseFingerprintMismatch;
        }
    }
    if (policy.expected_is_oscar_rv_folded) |exp_f| {
        if (mf.has_base_fingerprint == 0 or mf.base_fingerprint.has_is_oscar_rv_folded == 0) return error.MissingManifestProvenance;
        if ((mf.base_fingerprint.is_oscar_rv_folded != 0) != exp_f) return error.OscarFoldedMismatch;
    }

    // Cross-check manifest fields against binary hybrid envelope.
    if (have_hyb_env) {
        if (mf.has_n_pos != 0 and mf.n_pos != hyb_env.n_pos) return error.HybridFingerprintMismatch;
        if (mf.has_tmax != 0 and mf.tmax != hyb_env.tmax) return error.HybridFingerprintMismatch;
        if (mf.has_family != 0) {
            const exp_fam: []const u8 = if (std.mem.eql(u8, &hyb_env.magic, "MHSP")) "qwen4" else "cascade";
            if (!std.mem.eql(u8, mkStrSlice(mf.family), exp_fam)) return error.HybridFingerprintMismatch;
        }
        const mfp = mkStrSlice(mf.model_fingerprint);
        if (mfp.len > 0) {
            const md = decodeHex64(mfp) catch return error.HybridFingerprintMismatch;
            if (!std.crypto.timing_safe.eql([32]u8, hyb_env.model_fingerprint, md)) return error.HybridFingerprintMismatch;
        }
        const tfp = mkStrSlice(mf.tokenizer_fingerprint);
        if (tfp.len > 0) {
            const md = decodeHex64(tfp) catch return error.HybridFingerprintMismatch;
            if (!std.crypto.timing_safe.eql([32]u8, hyb_env.tokenizer_fingerprint, md)) return error.HybridFingerprintMismatch;
        }
        if (mf.has_adapter_fingerprint != 0) {
            const afp = mkStrSlice(mf.adapter_fingerprint);
            if (afp.len > 0) {
                const md = decodeHex64(afp) catch return error.HybridFingerprintMismatch;
                if (!std.crypto.timing_safe.eql([32]u8, hyb_env.adapter_fingerprint, md)) return error.HybridFingerprintMismatch;
            }
        }
        if (mf.has_prefix_token_sha256 != 0) {
            const psha = mkStrSlice(mf.prefix_token_sha256);
            const md = decodeHex64(psha) catch return error.HybridFingerprintMismatch;
            if (!std.crypto.timing_safe.eql([32]u8, hyb_env.prefix_token_sha256, md)) return error.HybridFingerprintMismatch;
        }
    }

    // Model / tokenizer / adapter / prefix identities on manifest.
    if (policy.expected_model_fingerprint) |exp_m| {
        if (!ctEqBytes(mkStrSlice(mf.model_fingerprint), exp_m)) return error.HybridFingerprintMismatch;
    }
    if (policy.expected_tokenizer_fingerprint) |exp_t| {
        if (!ctEqBytes(mkStrSlice(mf.tokenizer_fingerprint), exp_t)) return error.HybridFingerprintMismatch;
    }
    if (policy.expected_adapter_fingerprint) |exp_a| {
        if (mf.has_adapter_fingerprint == 0 or !ctEqBytes(mkStrSlice(mf.adapter_fingerprint), exp_a)) return error.HybridFingerprintMismatch;
    }
    if (policy.expected_prefix_token_sha256) |exp_p| {
        if (mf.has_prefix_token_sha256 == 0) return error.MissingManifestProvenance;
        const norm_p = try normalizeHex64(exp_p);
        if (!(ctEqHex32(mkStrSlice(mf.prefix_token_sha256), &norm_p) catch false)) return error.HybridFingerprintMismatch;
    }

    out.captured_token_origin = if (mf.has_captured_token_origin != 0) mf.captured_token_origin else 0;
    if (mf.has_system_prompt_sha256 != 0 and mf.system_prompt_sha256.len > 0) {
        out.system_prompt_sha256 = try normalizeHex64(mkStrSlice(mf.system_prompt_sha256));
    }
    if (mf.has_base_fingerprint != 0) {
        if (mf.base_fingerprint.has_vo_basis_sha256 != 0 and mf.base_fingerprint.vo_basis_sha256.len > 0) {
            out.vo_basis_sha256 = try normalizeHex64(mkStrSlice(mf.base_fingerprint.vo_basis_sha256));
        }
        if (mf.base_fingerprint.has_is_oscar_rv_folded != 0) {
            out.is_oscar_rv_folded = mf.base_fingerprint.is_oscar_rv_folded != 0;
        }
    }
    return out;
}

fn ctEqBytes(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    return mk.mk_ct_eq(if (a.len == 0) null else a.ptr, if (b.len == 0) null else b.ptr, a.len) != 0;
}

const ConfinedParent = struct {
    dir_fd: std.c.fd_t,
    leaf: [256]u8,
    leaf_len: usize,

    fn leafSlice(self: *const ConfinedParent) []const u8 {
        return self.leaf[0..self.leaf_len];
    }

    fn close(self: *ConfinedParent) void {
        if (self.dir_fd >= 0) {
            _ = std.c.close(self.dir_fd);
            self.dir_fd = -1;
        }
    }
};

fn statFdIdentity(fd: std.c.fd_t, max_bytes: usize) SecurityError!FileStatIdentity {
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const rc = std.c.statx(
            fd,
            "",
            std.os.linux.AT.EMPTY_PATH,
            .{ .TYPE = true, .MODE = true, .INO = true, .SIZE = true, .MTIME = true, .CTIME = true },
            &stx,
        );
        if (rc != 0) return error.FileReadFailed;
        if ((@as(u32, stx.mode) & std.posix.S.IFMT) != std.posix.S.IFREG) return error.PathEscapesAllowlist;
        if (stx.size > max_bytes) return error.SizeLimitExceeded;
        return .{
            .dev = (@as(u64, stx.dev_major) << 32) | @as(u64, stx.dev_minor),
            .ino = stx.ino,
            .size = stx.size,
            .mtime_sec = stx.mtime.sec,
            .mtime_nsec = stx.mtime.nsec,
            .ctime_sec = stx.ctime.sec,
            .ctime_nsec = stx.ctime.nsec,
        };
    } else {
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.FileReadFailed;
        if ((@as(u32, @intCast(st.mode)) & std.posix.S.IFMT) != std.posix.S.IFREG) return error.PathEscapesAllowlist;
        if (st.size < 0 or @as(u64, @intCast(st.size)) > max_bytes) return error.SizeLimitExceeded;
        const mt = st.mtime();
        const ct = st.ctime();
        return .{
            .dev = @intCast(st.dev),
            .ino = @intCast(st.ino),
            .size = @intCast(st.size),
            .mtime_sec = @intCast(mt.sec),
            .mtime_nsec = @intCast(mt.nsec),
            .ctime_sec = @intCast(ct.sec),
            .ctime_nsec = @intCast(ct.nsec),
        };
    }
}

fn statLeafInDirFd(dir_fd: std.c.fd_t, leaf: []const u8, max_bytes: usize, optional: bool) SecurityError!?FileStatIdentity {
    if (leaf.len == 0 or leaf.len >= 256 or std.mem.indexOfScalar(u8, leaf, 0) != null) return error.InvalidPath;
    var leaf_buf: [256]u8 = undefined;
    @memcpy(leaf_buf[0..leaf.len], leaf);
    leaf_buf[leaf.len] = 0;
    const leaf_z: [*:0]const u8 = @ptrCast(&leaf_buf);

    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const rc = std.c.statx(
            dir_fd,
            leaf_z,
            std.os.linux.AT.SYMLINK_NOFOLLOW,
            .{ .TYPE = true, .MODE = true, .INO = true, .SIZE = true, .MTIME = true, .CTIME = true },
            &stx,
        );
        if (rc != 0) {
            const err_no = std.c._errno().*;
            if (optional and err_no == @backingInt(std.c.E.NOENT)) return null;
            if (err_no == @backingInt(std.c.E.LOOP) or err_no == @backingInt(std.c.E.ACCES) or err_no == @backingInt(std.c.E.NOTDIR)) {
                return error.PathEscapesAllowlist;
            }
            return error.FileReadFailed;
        }
        if ((@as(u32, stx.mode) & std.posix.S.IFMT) != std.posix.S.IFREG) return error.PathEscapesAllowlist;
        if (stx.size > max_bytes) return error.SizeLimitExceeded;
        return .{
            .dev = (@as(u64, stx.dev_major) << 32) | @as(u64, stx.dev_minor),
            .ino = stx.ino,
            .size = stx.size,
            .mtime_sec = stx.mtime.sec,
            .mtime_nsec = stx.mtime.nsec,
            .ctime_sec = stx.ctime.sec,
            .ctime_nsec = stx.ctime.nsec,
        };
    } else {
        var st: std.c.Stat = undefined;
        const rc = std.c.fstatat(dir_fd, leaf_z, &st, std.posix.AT.SYMLINK_NOFOLLOW);
        if (rc != 0) {
            const err_no = std.c._errno().*;
            if (optional and err_no == @backingInt(std.c.E.NOENT)) return null;
            if (err_no == @backingInt(std.c.E.LOOP) or err_no == @backingInt(std.c.E.ACCES) or err_no == @backingInt(std.c.E.NOTDIR)) {
                return error.PathEscapesAllowlist;
            }
            return error.FileReadFailed;
        }
        if ((@as(u32, @intCast(st.mode)) & std.posix.S.IFMT) != std.posix.S.IFREG) return error.PathEscapesAllowlist;
        if (st.size < 0 or @as(u64, @intCast(st.size)) > max_bytes) return error.SizeLimitExceeded;
        const mt = st.mtime();
        const ct = st.ctime();
        return .{
            .dev = @intCast(st.dev),
            .ino = @intCast(st.ino),
            .size = @intCast(st.size),
            .mtime_sec = @intCast(mt.sec),
            .mtime_nsec = @intCast(mt.nsec),
            .ctime_sec = @intCast(ct.sec),
            .ctime_nsec = @intCast(ct.nsec),
        };
    }
}

fn openConfinedParentDirFd(
    allocator: std.mem.Allocator,
    allowed_dir: []const u8,
    req_path: []const u8,
) SecurityError!ConfinedParent {
    if (allowed_dir.len == 0 or req_path.len == 0) return error.InvalidPath;
    if (std.mem.indexOfScalar(u8, allowed_dir, 0) != null or std.mem.indexOfScalar(u8, req_path, 0) != null) {
        return error.InvalidPath;
    }
    if (req_path[0] == '~' or std.mem.indexOfScalar(u8, req_path, '\\') != null or req_path[req_path.len - 1] == '/') {
        return error.PathEscapesAllowlist;
    }

    const root_z = allocator.dupeSentinel(u8, allowed_dir, 0) catch return error.OutOfMemory;
    defer allocator.free(root_z);

    var dir_fd = std.c.open(root_z.ptr, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, @as(std.c.mode_t, 0));
    if (dir_fd < 0) {
        const err_no = std.c._errno().*;
        if (err_no == @backingInt(std.c.E.NOTDIR) or err_no == @backingInt(std.c.E.ACCES) or err_no == @backingInt(std.c.E.LOOP)) {
            return error.PathEscapesAllowlist;
        }
        return error.FileReadFailed;
    }
    errdefer if (dir_fd >= 0) {
        _ = std.c.close(dir_fd);
    };

    var rel: ?[]const u8 = null;
    if (req_path[0] == '/') {
        var raw_root_len = allowed_dir.len;
        while (raw_root_len > 1 and allowed_dir[raw_root_len - 1] == '/') raw_root_len -= 1;
        if (raw_root_len == 1 and allowed_dir[0] == '/') {
            rel = req_path[1..];
        } else if (allowed_dir[0] == '/' and
            req_path.len > raw_root_len and
            std.mem.eql(u8, req_path[0..raw_root_len], allowed_dir[0..raw_root_len]) and
            req_path[raw_root_len] == '/')
        {
            rel = req_path[raw_root_len + 1 ..];
        } else {
            if (realpath(root_z.ptr, null)) |canon_ptr| {
                defer free(canon_ptr);
                const canon_full = std.mem.span(canon_ptr);
                var canon_len = canon_full.len;
                while (canon_len > 1 and canon_full[canon_len - 1] == '/') canon_len -= 1;
                if (canon_len == 1 and canon_full[0] == '/') {
                    rel = req_path[1..];
                } else if (req_path.len > canon_len and
                    std.mem.eql(u8, req_path[0..canon_len], canon_full[0..canon_len]) and
                    req_path[canon_len] == '/')
                {
                    rel = req_path[canon_len + 1 ..];
                }
            }
        }
        if (rel == null or rel.?.len == 0) return error.PathEscapesAllowlist;
    } else {
        rel = req_path;
    }

    var rest = rel.?;
    while (rest.len > 0) {
        const slash_idx = std.mem.indexOfScalar(u8, rest, '/');
        const comp = if (slash_idx) |si| rest[0..si] else rest;
        const is_last = (slash_idx == null);
        if (comp.len == 0 or comp.len >= 256) return error.PathEscapesAllowlist;
        if (std.mem.eql(u8, comp, ".") or std.mem.eql(u8, comp, "..")) return error.PathEscapesAllowlist;

        if (!is_last) {
            var comp_buf: [256]u8 = undefined;
            @memcpy(comp_buf[0..comp.len], comp);
            comp_buf[comp.len] = 0;
            const comp_z: [*:0]const u8 = @ptrCast(&comp_buf);
            const next_fd = std.c.openat(
                dir_fd,
                comp_z,
                .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true },
                @as(std.c.mode_t, 0),
            );
            if (next_fd < 0) {
                const err_no = std.c._errno().*;
                if (err_no == @backingInt(std.c.E.LOOP) or err_no == @backingInt(std.c.E.NOTDIR) or err_no == @backingInt(std.c.E.ACCES)) {
                    return error.PathEscapesAllowlist;
                }
                return error.FileReadFailed;
            }
            _ = std.c.close(dir_fd);
            dir_fd = next_fd;
            rest = rest[slash_idx.? + 1 ..];
            if (rest.len == 0) return error.PathEscapesAllowlist;
        } else {
            var out: ConfinedParent = .{
                .dir_fd = dir_fd,
                .leaf = undefined,
                .leaf_len = comp.len,
            };
            @memcpy(out.leaf[0..comp.len], comp);
            dir_fd = -1;
            return out;
        }
    }
    return error.PathEscapesAllowlist;
}

const LeafReadWithId = struct {
    bytes: []u8,
    stable_id: ?FileStatIdentity,
};

fn readLeafInDirFdWithId(
    allocator: std.mem.Allocator,
    dir_fd: std.c.fd_t,
    leaf: []const u8,
    max_bytes: usize,
    optional: bool,
) SecurityError!?LeafReadWithId {
    if (leaf.len == 0 or leaf.len >= 256 or std.mem.indexOfScalar(u8, leaf, 0) != null) return error.InvalidPath;
    var leaf_buf: [256]u8 = undefined;
    @memcpy(leaf_buf[0..leaf.len], leaf);
    leaf_buf[leaf.len] = 0;
    const leaf_z: [*:0]const u8 = @ptrCast(&leaf_buf);

    const leaf_fd = std.c.openat(
        dir_fd,
        leaf_z,
        .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true },
        @as(std.c.mode_t, 0),
    );
    if (leaf_fd < 0) {
        const err_no = std.c._errno().*;
        if (optional and err_no == @backingInt(std.c.E.NOENT)) return null;
        if (err_no == @backingInt(std.c.E.LOOP) or err_no == @backingInt(std.c.E.ACCES) or err_no == @backingInt(std.c.E.ISDIR)) {
            return error.PathEscapesAllowlist;
        }
        return error.FileReadFailed;
    }
    defer _ = std.c.close(leaf_fd);

    const id_pre = try statFdIdentity(leaf_fd, max_bytes);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    if (id_pre.size > 0) {
        out.ensureTotalCapacity(allocator, @intCast(id_pre.size)) catch return error.OutOfMemory;
    }

    var chunk: [16384]u8 = undefined;
    while (true) {
        const n = std.c.read(leaf_fd, &chunk, chunk.len);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.FileReadFailed;
        }
        if (n == 0) break;
        const nu: usize = @intCast(n);
        if (nu > max_bytes - out.items.len) return error.SizeLimitExceeded;
        out.appendSlice(allocator, chunk[0..nu]) catch return error.OutOfMemory;
    }

    const id_post_opt: ?FileStatIdentity = statFdIdentity(leaf_fd, max_bytes) catch null;
    const bytes = out.toOwnedSlice(allocator) catch return error.OutOfMemory;
    const stable_id: ?FileStatIdentity = if (id_post_opt) |id_post|
        if (id_pre.eql(id_post) and bytes.len == id_post.size) id_post else null
    else
        null;
    return .{ .bytes = bytes, .stable_id = stable_id };
}

fn stemLenOfLeaf(leaf: []const u8) usize {
    if (std.mem.lastIndexOfScalar(u8, leaf, '.')) |dot| {
        if (dot > 0) return dot;
    }
    return leaf.len;
}

/// Confine and stat a MongrelKV page bundle (`page`, optional sibling `.manifest.json`,
/// optional sibling `.raw`) via component-wise `O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC`
/// and `AT_SYMLINK_NOFOLLOW`, enforcing `S_ISREG` and size bounds WITHOUT reading page bytes.
pub fn statConfinedBundle(
    allocator: std.mem.Allocator,
    req_path: []const u8,
    policy: Policy,
) SecurityError!BundleStatIdentity {
    if (policy.allowed_dirs.len == 0) return error.DiskLoadingDisabled;
    try validatePathSyntax(req_path);
    const max_page_bytes = @min(policy.max_page_bytes, MAX_PAGE_BYTES);
    const max_manifest_bytes = @min(policy.max_manifest_bytes, MAX_MANIFEST_BYTES);

    var last_err: ?SecurityError = null;
    for (policy.allowed_dirs) |root| {
        if (root.len == 0 or std.mem.indexOfScalar(u8, root, 0) != null) continue;
        var parent = openConfinedParentDirFd(allocator, root, req_path) catch |err| {
            switch (err) {
                error.SizeLimitExceeded => return err,
                error.PathEscapesAllowlist, error.InvalidPath => {
                    last_err = err;
                    continue;
                },
                else => {
                    if (last_err == null) last_err = err;
                    continue;
                },
            }
        };
        defer parent.close();

        const leaf = parent.leafSlice();
        const page_id = (statLeafInDirFd(parent.dir_fd, leaf, max_page_bytes, false) catch |err| {
            switch (err) {
                error.SizeLimitExceeded, error.PathEscapesAllowlist => return err,
                else => {
                    if (last_err == null) last_err = err;
                    continue;
                },
            }
        }) orelse continue;

        if (page_id.size == 0) return error.SizeLimitExceeded;

        var out: BundleStatIdentity = .{ .page = page_id };
        const stem_len = stemLenOfLeaf(leaf);
        var sidecar_buf: [300]u8 = undefined;

        if (stem_len + 4 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..stem_len], leaf[0..stem_len]);
            @memcpy(sidecar_buf[stem_len..][0..4], ".raw");
            if (try statLeafInDirFd(parent.dir_fd, sidecar_buf[0 .. stem_len + 4], max_page_bytes, true)) |rid| {
                out.has_raw = true;
                out.raw = rid;
            }
        }

        if (stem_len + 14 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..stem_len], leaf[0..stem_len]);
            @memcpy(sidecar_buf[stem_len..][0..14], ".manifest.json");
            if (try statLeafInDirFd(parent.dir_fd, sidecar_buf[0 .. stem_len + 14], max_manifest_bytes, true)) |mid| {
                out.has_manifest = true;
                out.manifest = mid;
            }
        }
        if (!out.has_manifest and leaf.len + 14 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..leaf.len], leaf);
            @memcpy(sidecar_buf[leaf.len..][0..14], ".manifest.json");
            if (try statLeafInDirFd(parent.dir_fd, sidecar_buf[0 .. leaf.len + 14], max_manifest_bytes, true)) |mid| {
                out.has_manifest = true;
                out.manifest = mid;
            }
        }

        return out;
    }
    return last_err orelse error.FileReadFailed;
}

/// Read a confined bundle (`page`, optional `.manifest.json`, optional `.raw`) via single pinned `dirfd`
/// with pre/post `fstat(fd)` stability checks and compute hardware SHA-256 + IEEE CRC32 once before
/// manifest/HMAC/metadata validation.
/// Allows TOCTOU-safe digest & stat-verified caches to verify fresh disk digests without poisoning on torn writes.
pub fn readConfinedBundleRaw(
    allocator: std.mem.Allocator,
    req_path: []const u8,
    policy: Policy,
) SecurityError!ConfinedBundleRaw {
    if (policy.allowed_dirs.len == 0) return error.DiskLoadingDisabled;
    try validatePathSyntax(req_path);
    const max_page_bytes = @min(policy.max_page_bytes, MAX_PAGE_BYTES);
    const max_manifest_bytes = @min(policy.max_manifest_bytes, MAX_MANIFEST_BYTES);

    var last_err: ?SecurityError = null;
    for (policy.allowed_dirs) |root| {
        if (root.len == 0 or std.mem.indexOfScalar(u8, root, 0) != null) continue;
        var parent = openConfinedParentDirFd(allocator, root, req_path) catch |err| {
            switch (err) {
                error.SizeLimitExceeded => return err,
                error.PathEscapesAllowlist, error.InvalidPath => {
                    last_err = err;
                    continue;
                },
                else => {
                    if (last_err == null) last_err = err;
                    continue;
                },
            }
        };
        defer parent.close();

        const leaf = parent.leafSlice();
        const page_res = (readLeafInDirFdWithId(allocator, parent.dir_fd, leaf, max_page_bytes, false) catch |err| {
            switch (err) {
                error.SizeLimitExceeded, error.PathEscapesAllowlist => return err,
                else => {
                    if (last_err == null) last_err = err;
                    continue;
                },
            }
        }) orelse continue;

        var page_bytes = page_res.bytes;
        errdefer allocator.free(page_bytes);
        if (page_bytes.len == 0 or page_bytes.len > max_page_bytes) return error.SizeLimitExceeded;

        var all_stable = page_res.stable_id != null;
        var bundle_id: BundleStatIdentity = .{
            .page = page_res.stable_id orelse .{},
        };

        const stem_len = stemLenOfLeaf(leaf);
        var sidecar_buf: [300]u8 = undefined;

        var raw_copy: ?[]u8 = null;
        errdefer if (raw_copy) |r| allocator.free(r);
        var raw_sha: ?[64]u8 = null;
        if (stem_len + 4 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..stem_len], leaf[0..stem_len]);
            @memcpy(sidecar_buf[stem_len..][0..4], ".raw");
            if (try readLeafInDirFdWithId(allocator, parent.dir_fd, sidecar_buf[0 .. stem_len + 4], max_page_bytes, true)) |rres| {
                raw_copy = rres.bytes;
                raw_sha = computeSha256Hex(rres.bytes);
                if (rres.stable_id) |rid| {
                    bundle_id.has_raw = true;
                    bundle_id.raw = rid;
                } else {
                    all_stable = false;
                }
            }
        }

        var manifest_copy: ?[]u8 = null;
        errdefer if (manifest_copy) |m| allocator.free(m);
        var manifest_sha: ?[64]u8 = null;
        if (stem_len + 14 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..stem_len], leaf[0..stem_len]);
            @memcpy(sidecar_buf[stem_len..][0..14], ".manifest.json");
            if (try readLeafInDirFdWithId(allocator, parent.dir_fd, sidecar_buf[0 .. stem_len + 14], max_manifest_bytes, true)) |mres| {
                manifest_copy = mres.bytes;
                manifest_sha = computeSha256Hex(mres.bytes);
                if (mres.stable_id) |mid| {
                    bundle_id.has_manifest = true;
                    bundle_id.manifest = mid;
                } else {
                    all_stable = false;
                }
            }
        }
        if (manifest_copy == null and leaf.len + 14 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..leaf.len], leaf);
            @memcpy(sidecar_buf[leaf.len..][0..14], ".manifest.json");
            if (try readLeafInDirFdWithId(allocator, parent.dir_fd, sidecar_buf[0 .. leaf.len + 14], max_manifest_bytes, true)) |mres| {
                manifest_copy = mres.bytes;
                manifest_sha = computeSha256Hex(mres.bytes);
                if (mres.stable_id) |mid| {
                    bundle_id.has_manifest = true;
                    bundle_id.manifest = mid;
                } else {
                    all_stable = false;
                }
            }
        }

        const digests = computeSha256AndCrc32(page_bytes);
        const out_page = page_bytes;
        page_bytes = &.{};
        return .{
            .page_bytes = out_page,
            .page_crc32 = digests.crc32,
            .page_sha256 = digests.sha256,
            .manifest_json = manifest_copy,
            .manifest_sha256 = manifest_sha,
            .raw_bytes = raw_copy,
            .raw_sha256 = raw_sha,
            .stable_bundle_id = if (all_stable) bundle_id else null,
        };
    }
    return last_err orelse error.FileReadFailed;
}

/// Load a MongrelKV page from an allowlisted directory via canonical single-pinned-dirfd
/// `mk_read_confined_bundle`, automatically discovering and verifying its confined companion
/// `.manifest.json` and `.raw` sidecars without multi-open TOCTOU.
pub fn loadConfinedPage(
    allocator: std.mem.Allocator,
    req_path: []const u8,
    policy: Policy,
) SecurityError!VerifiedPage {
    var raw_bundle = try readConfinedBundleRaw(allocator, req_path, policy);
    errdefer raw_bundle.deinit(allocator);
    const verified = try verifyPageAndManifestPrehashed(
        allocator,
        raw_bundle.page_bytes,
        raw_bundle.page_sha256,
        raw_bundle.page_crc32,
        raw_bundle.manifest_json,
        raw_bundle.raw_bytes,
        policy,
    );
    // Ownership of `page_bytes` transferred to `verified`; free only sidecar buffers.
    if (raw_bundle.manifest_json) |m| allocator.free(m);
    if (raw_bundle.raw_bytes) |r| allocator.free(r);
    return verified;
}

/// Decode and verify an opt-in inline base64 MongrelKV payload (`spec/SECURITY.md` §4).
/// Client-supplied `manifest_json` requires `policy.hmac_key != null` so unsigned caller JSON
/// can never satisfy provenance requirements (`spec/SECURITY.md` §2.1-2.2).
pub fn loadInlinePageBase64(
    allocator: std.mem.Allocator,
    b64_payload: []const u8,
    manifest_json: ?[]const u8,
    raw_bytes: ?[]const u8,
    policy: Policy,
) SecurityError!VerifiedPage {
    if (!policy.allow_inline_pages) return error.InlineLoadingDisabled;
    if (manifest_json) |mjson| {
        if (mjson.len > policy.max_manifest_bytes or mjson.len > MAX_MANIFEST_BYTES) {
            return error.SizeLimitExceeded;
        }
        if (policy.hmac_key == null) return error.UnsignedClientManifest;
    }
    const trimmed = std.mem.trim(u8, b64_payload, " \t\r\n");
    const decoder = std.base64.standard.Decoder;
    const dec_len = decoder.calcSizeForSlice(trimmed) catch return error.InvalidBase64;
    if (dec_len == 0 or dec_len > policy.max_inline_bytes or dec_len > policy.max_page_bytes or dec_len > MAX_PAGE_BYTES) {
        return error.SizeLimitExceeded;
    }
    const buf = allocator.alloc(u8, dec_len) catch return error.OutOfMemory;
    errdefer allocator.free(buf);
    decoder.decode(buf, trimmed) catch return error.InvalidBase64;
    return verifyPageAndManifest(allocator, buf, manifest_json, raw_bytes, policy);
}

fn stripKnownPageExt(path: []const u8) []const u8 {
    for ([_][]const u8{ ".mkkv", ".mhsp", ".chsp" }) |ext| {
        if (std.mem.endsWith(u8, path, ext)) return path[0 .. path.len - ext.len];
    }
    return path;
}

fn dupZ(alloc: std.mem.Allocator, s: []const u8) [*:0]const u8 {
    const z = alloc.dupeSentinel(u8, s, 0) catch @panic("OOM deriving MongrelKV isolation salt");
    return z.ptr;
}

/// Compute normative multi-tenant prefix-cache isolation salt (`spec/SECURITY.md` §5)
/// via canonical `mk_derive_cache_salt` in `<mongrelkv.h>`.
pub fn computePrefixCacheIsolationSalt(
    tenant_id: []const u8,
    page_sha256s: []const []const u8,
    system_prompt_sha256: ?[]const u8,
    base_fingerprint: ?[]const u8,
    pos_offset: u32,
) [MONGRELKV_SALT_PREFIX.len + 64]u8 {
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const tenant_z: [*:0]const u8 = if (tenant_id.len > 0) dupZ(alloc, tenant_id) else "";
    const sys_z: ?[*:0]const u8 = if (system_prompt_sha256) |s| dupZ(alloc, s) else null;
    const bf_z: ?[*:0]const u8 = if (base_fingerprint) |b| dupZ(alloc, b) else null;

    var ptrs_buf: [64][*c]const u8 = undefined;
    const n_pages = @min(page_sha256s.len, ptrs_buf.len);
    for (page_sha256s[0..n_pages], 0..) |p, idx| {
        ptrs_buf[idx] = dupZ(alloc, p);
    }

    var out_buf: [mk.MK_CACHE_SALT_BUF_LEN]u8 = @splat(0);
    const st = mk.mk_derive_cache_salt(
        tenant_z,
        pos_offset,
        sys_z,
        bf_z,
        if (n_pages > 0) &ptrs_buf[0] else null,
        n_pages,
        &out_buf,
    );
    std.debug.assert(st == mk.MK_OK);
    var out: [MONGRELKV_SALT_PREFIX.len + 64]u8 = undefined;
    @memcpy(&out, out_buf[0 .. MONGRELKV_SALT_PREFIX.len + 64]);
    return out;
}

/// Escape standard-request caller `cache_salt` beginning with `"mongrelkv:"` (`spec/SECURITY.md` §5)
/// via canonical `mk_escape_standard_cache_salt` in `<mongrelkv.h>`.
pub fn escapeStandardCacheSalt(allocator: std.mem.Allocator, salt: []const u8) ![]u8 {
    const raw_z = try allocator.dupeSentinel(u8, salt, 0);
    defer allocator.free(raw_z);
    const cap = salt.len + STANDARD_ESCAPE_PREFIX.len + 1;
    const buf = try allocator.alloc(u8, cap);
    errdefer allocator.free(buf);
    var out_len: usize = 0;
    const st = mk.mk_escape_standard_cache_salt(raw_z.ptr, buf.ptr, cap, &out_len);
    if (st != mk.MK_OK) return error.InvalidPath;
    const res = try allocator.dupe(u8, buf[0..out_len]);
    allocator.free(buf);
    return res;
}

/// Allocation-free Wyhash of a standard-request `cache_salt` / `prompt_cache_key` with `"mongrelkv:"` escaping.
pub fn hashEscapedStandardCacheSalt(seed: u64, salt: []const u8) u64 {
    var h = std.hash.Wyhash.init(seed);
    if (std.mem.startsWith(u8, salt, MONGRELKV_SALT_PREFIX)) {
        h.update(STANDARD_ESCAPE_PREFIX);
    }
    h.update(salt);
    return h.final();
}

/// Fold a MongrelKV isolation salt into a non-zero 64-bit cache isolation variant.
pub fn variantFromIsolationSalt(salt: []const u8) u64 {
    const h = std.hash.Wyhash.hash(0x4d4b4b56_53414c54, salt);
    return if (h == 0) 1 else h;
}
