//! Fail-closed MongrelKV security, manifest provenance, confined POSIX loading,
//! RFC 2104 HMAC-SHA256 verification, and prefix-cache isolation (`spec/SECURITY.md`).
//! Consumes the canonical C11 `mongrelkv.h` library directly (zero duplicated wire codec).

const std = @import("std");
const mk = @import("mongrelkv_c");

pub const MAX_PAGE_BYTES: usize = 256 * 1024 * 1024;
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

pub fn computeCrc32(data: []const u8) u32 {
    return mk.mk_crc32(if (data.len == 0) null else data.ptr, data.len);
}

pub fn computeSha256Hex(data: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    mk.mk_sha256(if (data.len == 0) null else data.ptr, data.len, &digest);
    var hex_buf: [65]u8 = undefined;
    mk.mk_hex_encode(&digest, 32, &hex_buf);
    var out: [64]u8 = undefined;
    @memcpy(&out, hex_buf[0..64]);
    return out;
}

pub fn computeCombinedChecksumHex(raw: []const u8, page: ?[]const u8) SecurityError![64]u8 {
    var digest: [32]u8 = undefined;
    const p_ptr: ?[*]const u8 = if (page) |p| (if (p.len == 0) null else p.ptr) else null;
    const p_len: usize = if (page) |p| p.len else 0;
    const st = mk.mk_combined_page_checksum(
        if (raw.len == 0) null else raw.ptr,
        raw.len,
        p_ptr,
        p_len,
        &digest,
    );
    if (st != mk.MK_OK) return error.CombinedChecksumMismatch;
    var hex_buf: [65]u8 = undefined;
    mk.mk_hex_encode(&digest, 32, &hex_buf);
    var out: [64]u8 = undefined;
    @memcpy(&out, hex_buf[0..64]);
    return out;
}

pub fn ctEqHex32(a: []const u8, b: []const u8) SecurityError!bool {
    const trimmed_a = std.mem.trim(u8, a, " \t\r\n");
    const trimmed_b = std.mem.trim(u8, b, " \t\r\n");
    if (trimmed_a.len != 64 or trimmed_b.len != 64) return error.InvalidHexDigest;
    var da: [32]u8 = undefined;
    var db: [32]u8 = undefined;
    var ha: [65]u8 = undefined;
    var hb: [65]u8 = undefined;
    @memcpy(ha[0..64], trimmed_a);
    ha[64] = 0;
    @memcpy(hb[0..64], trimmed_b);
    hb[64] = 0;
    if (mk.mk_hex_decode_32(&ha, &da) != mk.MK_OK) return error.InvalidHexDigest;
    if (mk.mk_hex_decode_32(&hb, &db) != mk.MK_OK) return error.InvalidHexDigest;
    return mk.mk_ct_eq(&da, &db, 32) != 0;
}

pub fn normalizeHex64(input: []const u8) SecurityError![64]u8 {
    const trimmed = std.mem.trim(u8, input, " \t\r\n");
    if (trimmed.len != 64) return error.InvalidHexDigest;
    var raw: [32]u8 = undefined;
    var z: [65]u8 = undefined;
    @memcpy(z[0..64], trimmed);
    z[64] = 0;
    if (mk.mk_hex_decode_32(&z, &raw) != mk.MK_OK) return error.InvalidHexDigest;
    var hex_buf: [65]u8 = undefined;
    mk.mk_hex_encode(&raw, 32, &hex_buf);
    var out: [64]u8 = undefined;
    @memcpy(&out, hex_buf[0..64]);
    return out;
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

    var last_err: SecurityError = error.PathEscapesAllowlist;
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
            mk.MK_ERR_SECURITY => last_err = error.PathEscapesAllowlist,
            mk.MK_ERR_IO => {
                if (last_err != error.PathEscapesAllowlist) last_err = error.FileReadFailed;
            },
            else => last_err = error.FileReadFailed,
        }
    }
    return last_err;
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

/// Strictly parse manifest JSON bytes according to `spec/SECURITY.md`.
pub fn parseManifestJson(allocator: std.mem.Allocator, json_bytes: []const u8) SecurityError!struct {
    parsed: std.json.Parsed(std.json.Value),
    info: ManifestInfo,
} {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{ .duplicate_field_behavior = .@"error" }) catch return error.InvalidManifestJson;
    errdefer parsed.deinit();
    if (parsed.value != .object) return error.InvalidManifestJson;
    const obj = parsed.value.object;

    // Closed schema (`spec/SECURITY.md` §1.2): reject any unknown top-level key or unsigned alias.
    var it = obj.iterator();
    while (it.next()) |kv| {
        const k = kv.key_ptr.*;
        var ok = false;
        inline for (.{
            "memory_id",              "revision_id",           "parent_id",
            "lineage_id",             "principal_scope",       "policy_generation",
            "transaction_generation", "valid_from_ts",         "valid_to_ts",
            "content_hash",           "source_byte_ranges",    "tokenizer_fingerprint",
            "token_ids",              "byte_token_map",        "embedder_fingerprint",
            "representation_kind",    "model_fingerprint",     "adapter_fingerprint",
            "layer_set",              "shape",                 "dtype",
            "quantization",           "position_contract",     "payload_reference",
            "checksum",               "manifest_hmac_hex",     "enable_thinking",
            "system_prompt_sha256",   "prefix_token_sha256",   "captured_token_origin",
            "ordered_revision",       "chunk_layout_unknown",  "chunk_spans",
            "base_fingerprint",
        }) |allowed| {
            if (std.mem.eql(u8, k, allowed)) {
                ok = true;
                break;
            }
        }
        if (!ok) return error.InvalidManifestJson;
    }

    var info: ManifestInfo = .{};
    if (obj.get("enable_thinking")) |v| switch (v) {
        .null => info.enable_thinking = null,
        .bool => |b| {
            if (b) return error.EnableThinkingForbidden;
            info.enable_thinking = false;
        },
        else => return error.EnableThinkingForbidden,
    };
    if (obj.get("content_hash")) |v| switch (v) {
        .null => {},
        .string => |s| info.content_hash = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("checksum")) |v| switch (v) {
        .null => {},
        .string => |s| info.checksum = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("payload_reference")) |v| switch (v) {
        .null => {},
        .string => |s| info.payload_reference = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("manifest_hmac_hex")) |v| switch (v) {
        .null => {},
        .string => |s| info.manifest_hmac_hex = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("system_prompt_sha256")) |v| switch (v) {
        .null => {},
        .string => |s| {
            _ = try normalizeHex64(s);
            info.system_prompt_sha256 = s;
        },
        else => return error.InvalidManifestJson,
    };
    if (obj.get("model_fingerprint")) |v| switch (v) {
        .null => {},
        .string => |s| info.model_fingerprint = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("tokenizer_fingerprint")) |v| switch (v) {
        .null => {},
        .string => |s| info.tokenizer_fingerprint = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("adapter_fingerprint")) |v| switch (v) {
        .null => {},
        .string => |s| info.adapter_fingerprint = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("prefix_token_sha256")) |v| switch (v) {
        .null => {},
        .string => |s| info.prefix_token_sha256 = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("captured_token_origin")) |v| switch (v) {
        .null => {},
        .integer => |i| {
            info.captured_token_origin = std.math.cast(u32, i) orelse return error.InvalidManifestJson;
        },
        else => return error.InvalidManifestJson,
    };
    if (obj.get("base_fingerprint")) |v| switch (v) {
        .null => {},
        .object => |bobj| info.base_fingerprint = try parseBaseFingerprintObject(bobj),
        else => return error.InvalidBaseFingerprint,
    };

    return .{ .parsed = parsed, .info = info };
}

/// Verify canonical RFC 2104 HMAC-SHA256 signature on manifest JSON using `mk_verify_manifest_json_hmac`.
pub fn verifyManifestHmac(manifest_json: []const u8, hmac_key: []const u8) SecurityError!void {
    if (hmac_key.len == 0) return error.InvalidHmacKey;
    const st = mk.mk_verify_manifest_json_hmac(
        if (manifest_json.len == 0) null else manifest_json.ptr,
        manifest_json.len,
        hmac_key.ptr,
        hmac_key.len,
    );
    if (st != mk.MK_OK) return error.ManifestHmacMismatch;
}

/// Verify page bytes + optional manifest JSON + optional `.raw` sidecar bytes under `policy`.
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

    const crc = computeCrc32(page_bytes);
    if (policy.expected_crc32) |exp_crc| {
        if (crc != exp_crc) return error.Crc32Mismatch;
    }

    const sha_hex = computeSha256Hex(page_bytes);
    if (policy.expected_sha256_hex) |exp_sha| {
        if (!try ctEqHex32(&sha_hex, exp_sha)) return error.PageSha256Mismatch;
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

    if (mjson.len > policy.max_manifest_bytes) return error.SizeLimitExceeded;
    out.has_manifest = true;

    if (policy.hmac_key) |key| {
        try verifyManifestHmac(mjson, key);
    } else if (policy.require_hmac) {
        return error.InvalidHmacKey;
    }

    const parsed_m = try parseManifestJson(allocator, mjson);
    defer parsed_m.parsed.deinit();
    const info = parsed_m.info;

    out.captured_token_origin = info.captured_token_origin orelse 0;

    // Verify `.raw` sidecar `content_hash` + combined `checksum` whenever declared or HMAC-authenticated (`spec/SECURITY.md` §1.2).
    const has_content_hash = info.content_hash != null and info.content_hash.?.len > 0;
    const has_checksum = info.checksum != null and info.checksum.?.len > 0;
    if (needs_hmac and !(has_content_hash and has_checksum)) {
        return error.MissingManifestProvenance;
    }
    if (has_content_hash or has_checksum) {
        if (!(has_content_hash and has_checksum)) return error.CombinedChecksumMismatch;
        const raw = raw_bytes orelse return error.MissingRawSidecar;
        const actual_raw_sha = computeSha256Hex(raw);
        if (!try ctEqHex32(&actual_raw_sha, info.content_hash.?)) return error.ContentHashMismatch;
        const combined = try computeCombinedChecksumHex(raw, page_bytes);
        if (!try ctEqHex32(&combined, info.checksum.?)) return error.CombinedChecksumMismatch;
    }

    // `system_prompt_sha256` provenance (`spec/SECURITY.md` §2.1).
    if (info.system_prompt_sha256) |sys_sha| {
        out.system_prompt_sha256 = try normalizeHex64(sys_sha);
    }
    if (needs_sys_prov) {
        const obs = out.system_prompt_sha256 orelse return error.MissingManifestProvenance;
        if (policy.expected_system_prompt_sha256) |exp| {
            if (!try ctEqHex32(&obs, exp)) return error.SystemPromptSha256Mismatch;
        }
    }

    // `base_fingerprint` / `vo_basis_sha256` & `is_oscar_rv_folded` (`spec/SECURITY.md` §2.2).
    if (info.base_fingerprint) |bf| {
        if (bf.vo_basis_sha256) |vo| out.vo_basis_sha256 = try normalizeHex64(vo);
        out.is_oscar_rv_folded = bf.is_oscar_rv_folded;
    }
    if (needs_base_prov) {
        if (policy.expected_base_fingerprint != null or policy.require_base_fingerprint) {
            const obs_vo = out.vo_basis_sha256 orelse return error.MissingManifestProvenance;
            if (policy.expected_base_fingerprint) |exp_vo| {
                if (!try ctEqHex32(&obs_vo, exp_vo)) return error.BaseFingerprintMismatch;
            }
        }
        if (policy.expected_is_oscar_rv_folded) |exp_folded| {
            const obs_folded = out.is_oscar_rv_folded orelse return error.MissingManifestProvenance;
            if (obs_folded != exp_folded) return error.OscarFoldedMismatch;
        }
    }

    // Optional manifest-level model/tokenizer/adapter/prefix fingerprints.
    if (policy.expected_model_fingerprint) |exp| {
        const obs = info.model_fingerprint orelse return error.MissingManifestProvenance;
        if (obs.len == 0 or !ctEqBytes(obs, exp)) return error.HybridFingerprintMismatch;
    }
    if (policy.expected_tokenizer_fingerprint) |exp| {
        const obs = info.tokenizer_fingerprint orelse return error.MissingManifestProvenance;
        if (obs.len == 0 or !ctEqBytes(obs, exp)) return error.HybridFingerprintMismatch;
    }
    if (policy.expected_adapter_fingerprint) |exp| {
        const obs = info.adapter_fingerprint orelse return error.MissingManifestProvenance;
        if (obs.len == 0 or !ctEqBytes(obs, exp)) return error.HybridFingerprintMismatch;
    }
    if (policy.expected_prefix_token_sha256) |exp| {
        const obs = info.prefix_token_sha256 orelse return error.MissingManifestProvenance;
        if (!try ctEqHex32(obs, exp)) return error.HybridFingerprintMismatch;
    }

    return out;
}

fn ctEqBytes(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    return mk.mk_ct_eq(if (a.len == 0) null else a.ptr, if (b.len == 0) null else b.ptr, a.len) != 0;
}

/// Load a MongrelKV page from an allowlisted directory, automatically discovering and verifying
/// its confined companion `.manifest.json` and `.raw` sidecars under `policy`.
pub fn loadConfinedPage(
    allocator: std.mem.Allocator,
    req_path: []const u8,
    policy: Policy,
) SecurityError!VerifiedPage {
    const read = try readFileConfined(allocator, policy.allowed_dirs, req_path, policy.max_page_bytes);
    errdefer allocator.free(read.bytes);

    const stem = stripKnownPageExt(req_path);
    const manifest_rel = std.fmt.allocPrint(allocator, "{s}.manifest.json", .{stem}) catch return error.OutOfMemory;
    defer allocator.free(manifest_rel);
    const raw_rel = std.fmt.allocPrint(allocator, "{s}.raw", .{stem}) catch return error.OutOfMemory;
    defer allocator.free(raw_rel);

    const manifest_bytes = try tryReadConfinedSibling(allocator, read.root_dir, manifest_rel, policy.max_manifest_bytes);
    defer if (manifest_bytes) |m| allocator.free(m);

    const raw_bytes = if (manifest_bytes != null)
        try tryReadConfinedSibling(allocator, read.root_dir, raw_rel, policy.max_page_bytes)
    else
        null;
    defer if (raw_bytes) |r| allocator.free(r);

    return verifyPageAndManifest(allocator, read.bytes, manifest_bytes, raw_bytes, policy);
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

/// Compute normative multi-tenant prefix-cache isolation salt (`spec/SECURITY.md` §5):
/// `mongrelkv:<SHA256("mongrelkv:salt_v1:" || tenant_id || "\0" || le32(pos_offset) || "\0" || system_prompt_sha256 || "\0" || base_fingerprint || ("\0" || page_sha256)*)>`
pub fn computePrefixCacheIsolationSalt(
    tenant_id: []const u8,
    page_sha256s: []const []const u8,
    system_prompt_sha256: ?[]const u8,
    base_fingerprint: ?[]const u8,
    pos_offset: u32,
) [MONGRELKV_SALT_PREFIX.len + 64]u8 {
    var ctx: mk.mk_sha256_ctx_t = undefined;
    mk.mk_sha256_init(&ctx);
    const domain = "mongrelkv:salt_v1:";
    mk.mk_sha256_update(&ctx, domain.ptr, domain.len);
    if (tenant_id.len > 0) mk.mk_sha256_update(&ctx, tenant_id.ptr, tenant_id.len);
    const nul = [_]u8{0};
    mk.mk_sha256_update(&ctx, &nul, 1);
    var le_off: [4]u8 = undefined;
    std.mem.writeInt(u32, &le_off, pos_offset, .little);
    mk.mk_sha256_update(&ctx, &le_off, 4);
    mk.mk_sha256_update(&ctx, &nul, 1);
    if (system_prompt_sha256) |s| {
        const t = std.mem.trim(u8, s, " \t\r\n");
        updateLowerAscii(&ctx, t);
    }
    mk.mk_sha256_update(&ctx, &nul, 1);
    if (base_fingerprint) |b| {
        const t = std.mem.trim(u8, b, " \t\r\n");
        updateLowerAscii(&ctx, t);
    }
    for (page_sha256s) |p| {
        mk.mk_sha256_update(&ctx, &nul, 1);
        const t = std.mem.trim(u8, p, " \t\r\n");
        updateLowerAscii(&ctx, t);
    }
    var digest: [32]u8 = undefined;
    mk.mk_sha256_final(&ctx, &digest);
    var hex_buf: [65]u8 = undefined;
    mk.mk_hex_encode(&digest, 32, &hex_buf);

    var out: [MONGRELKV_SALT_PREFIX.len + 64]u8 = undefined;
    @memcpy(out[0..MONGRELKV_SALT_PREFIX.len], MONGRELKV_SALT_PREFIX);
    @memcpy(out[MONGRELKV_SALT_PREFIX.len..], hex_buf[0..64]);
    return out;
}

fn updateLowerAscii(ctx: *mk.mk_sha256_ctx_t, s: []const u8) void {
    var buf: [128]u8 = undefined;
    var off: usize = 0;
    while (off < s.len) {
        const take = @min(buf.len, s.len - off);
        for (0..take) |i| buf[i] = std.ascii.toLower(s[off + i]);
        mk.mk_sha256_update(ctx, &buf, take);
        off += take;
    }
}

/// Escape standard-request caller `cache_salt` beginning with `"mongrelkv:"` (`spec/SECURITY.md` §5).
pub fn escapeStandardCacheSalt(allocator: std.mem.Allocator, salt: []const u8) ![]u8 {
    if (std.mem.startsWith(u8, salt, MONGRELKV_SALT_PREFIX)) {
        return std.fmt.allocPrint(allocator, "{s}{s}", .{ STANDARD_ESCAPE_PREFIX, salt });
    }
    return allocator.dupe(u8, salt);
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
