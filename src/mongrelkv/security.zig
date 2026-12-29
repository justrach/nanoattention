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

fn dupeSentinelOpt(allocator: std.mem.Allocator, s: ?[]const u8) SecurityError!?[:0]u8 {
    const slice = s orelse return null;
    if (std.mem.indexOfScalar(u8, slice, 0) != null) return error.InvalidManifestJson;
    return allocator.dupeSentinel(u8, slice, 0) catch return error.OutOfMemory;
}

fn mkStrSlice(s: mk.mk_str_t) []const u8 {
    if (s.ptr == null or s.len == 0) return "";
    return s.ptr[0..s.len];
}

/// Verify page bytes + optional manifest JSON + optional `.raw` sidecar bytes under `policy`,
/// delegating manifest parsing, 42-key schema validation, HMAC, `.raw` combined checksum,
/// provenance verification, and hybrid envelope <-> manifest cross-checking directly to
/// canonical `mk_verify_manifest_bundle` in `<mongrelkv.h>`.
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
    var exp_sha_z: [65]u8 = @splat(0);
    if (policy.expected_sha256_hex) |exp_sha| {
        const norm = try normalizeHex64(exp_sha);
        if (!try ctEqHex32(&sha_hex, &norm)) return error.PageSha256Mismatch;
        @memcpy(exp_sha_z[0..64], &norm);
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

    if (policy.hmac_key) |key| {
        try verifyManifestHmac(mjson, key);
    } else if (policy.require_hmac) {
        return error.InvalidHmacKey;
    }

    // Build canonical `mk_bundle_policy_t` (including `is_hybrid_page` for MHSP/CHSP envelope cross-check).
    const det_fmt = mk.mk_detect_format(page_bytes.ptr, page_bytes.len);
    var bpol: mk.mk_bundle_policy_t = std.mem.zeroes(mk.mk_bundle_policy_t);
    bpol.is_hybrid_page = if (det_fmt == mk.MK_FORMAT_MHSP or det_fmt == mk.MK_FORMAT_CHSP) 1 else 0;
    if (policy.expected_crc32) |exp_crc| {
        bpol.check_crc32 = 1;
        bpol.expected_crc32 = exp_crc;
    }
    if (policy.expected_sha256_hex != null) bpol.expected_page_sha256 = &exp_sha_z;
    if (policy.hmac_key) |key| {
        bpol.hmac_key = key.ptr;
        bpol.hmac_key_len = key.len;
        bpol.require_manifest = 1;
        bpol.require_checksum = 1;
    }
    if (needs_manifest) bpol.require_manifest = 1;
    if (needs_sys_prov) bpol.require_system_prompt_sha256 = 1;
    var exp_sys_z: [65]u8 = @splat(0);
    if (policy.expected_system_prompt_sha256) |exp_sys| {
        const norm = try normalizeHex64(exp_sys);
        @memcpy(exp_sys_z[0..64], &norm);
        bpol.expected_system_prompt_sha256 = &exp_sys_z;
    }
    if (needs_base_prov) bpol.require_base_fingerprint = 1;
    var exp_vo_z: [65]u8 = @splat(0);
    if (policy.expected_base_fingerprint) |exp_vo| {
        const norm = try normalizeHex64(exp_vo);
        @memcpy(exp_vo_z[0..64], &norm);
        bpol.expected_vo_basis_sha256 = &exp_vo_z;
    }
    if (policy.expected_is_oscar_rv_folded) |exp_folded| {
        bpol.check_is_oscar_rv_folded = 1;
        bpol.expected_is_oscar_rv_folded = @intFromBool(exp_folded);
    }
    const exp_model_z = try dupeSentinelOpt(allocator, policy.expected_model_fingerprint);
    defer if (exp_model_z) |z| allocator.free(z);
    if (exp_model_z) |z| bpol.expected_model_fingerprint = z.ptr;

    const exp_tok_z = try dupeSentinelOpt(allocator, policy.expected_tokenizer_fingerprint);
    defer if (exp_tok_z) |z| allocator.free(z);
    if (exp_tok_z) |z| bpol.expected_tokenizer_fingerprint = z.ptr;

    const exp_adp_z = try dupeSentinelOpt(allocator, policy.expected_adapter_fingerprint);
    defer if (exp_adp_z) |z| allocator.free(z);
    if (exp_adp_z) |z| bpol.expected_adapter_fingerprint = z.ptr;

    var exp_pref_z: [65]u8 = @splat(0);
    if (policy.expected_prefix_token_sha256) |exp_pref| {
        const norm = try normalizeHex64(exp_pref);
        @memcpy(exp_pref_z[0..64], &norm);
        bpol.expected_prefix_token_sha256 = &exp_pref_z;
    }

    const r_ptr: ?[*]const u8 = if (raw_bytes) |r| (if (r.len == 0) null else r.ptr) else null;
    const r_len: usize = if (raw_bytes) |r| r.len else 0;
    const has_raw: c_int = if (raw_bytes != null) 1 else 0;

    var mf: mk.mk_manifest_t = std.mem.zeroes(mk.mk_manifest_t);
    const vst = mk.mk_verify_manifest_bundle(
        page_bytes.ptr,
        page_bytes.len,
        mjson.ptr,
        mjson.len,
        r_ptr,
        r_len,
        has_raw,
        &bpol,
        &mf,
    );
    if (vst != mk.MK_OK) {
        // Map canonical status into specific SecurityError variants for callers & diagnostics.
        if (vst == mk.MK_ERR_HMAC_MISMATCH) return error.ManifestHmacMismatch;
        if (vst == mk.MK_ERR_CRC_MISMATCH) return error.Crc32Mismatch;
        if (vst == mk.MK_ERR_DIGEST_MISMATCH) return error.CombinedChecksumMismatch;
        if (vst == mk.MK_ERR_BAD_HEADER or vst == mk.MK_ERR_INVALID_ARG or vst == mk.MK_ERR_TRAILING_BYTES) return error.InvalidManifestJson;
        // Distinguish provenance mismatch vs missing provenance on MK_ERR_SECURITY.
        var pm: mk.mk_manifest_t = std.mem.zeroes(mk.mk_manifest_t);
        if (mk.mk_manifest_parse(mjson.ptr, mjson.len, &pm) == mk.MK_OK) {
            defer mk.mk_manifest_free(&pm);
            if (pm.has_enable_thinking != 0 and pm.enable_thinking != 0) return error.EnableThinkingForbidden;
            if (needs_hmac and (pm.content_hash.len == 0 or pm.checksum.len == 0)) return error.MissingManifestProvenance;
            if (policy.expected_system_prompt_sha256) |exp_sys| {
                if (pm.has_system_prompt_sha256 == 0) return error.MissingManifestProvenance;
                if (!(ctEqHex32(mkStrSlice(pm.system_prompt_sha256), exp_sys) catch false)) return error.SystemPromptSha256Mismatch;
            }
            if (policy.expected_base_fingerprint) |exp_vo| {
                if (pm.has_base_fingerprint == 0 or pm.base_fingerprint.has_vo_basis_sha256 == 0) return error.MissingManifestProvenance;
                if (!(ctEqHex32(mkStrSlice(pm.base_fingerprint.vo_basis_sha256), exp_vo) catch false)) return error.BaseFingerprintMismatch;
            }
            if (policy.expected_is_oscar_rv_folded) |exp_f| {
                if (pm.has_base_fingerprint == 0 or pm.base_fingerprint.has_is_oscar_rv_folded == 0) return error.MissingManifestProvenance;
                if ((pm.base_fingerprint.is_oscar_rv_folded != 0) != exp_f) return error.OscarFoldedMismatch;
            }
            if (bpol.is_hybrid_page != 0) return error.HybridFingerprintMismatch;
        }
        return error.MissingManifestProvenance;
    }
    defer mk.mk_manifest_free(&mf);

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

/// Load a MongrelKV page from an allowlisted directory via canonical single-pinned-dirfd
/// `mk_read_confined_bundle`, automatically discovering and verifying its confined companion
/// `.manifest.json` and `.raw` sidecars without multi-open TOCTOU.
pub fn loadConfinedPage(
    allocator: std.mem.Allocator,
    req_path: []const u8,
    policy: Policy,
) SecurityError!VerifiedPage {
    if (policy.allowed_dirs.len == 0) return error.DiskLoadingDisabled;
    try validatePathSyntax(req_path);

    const req_z = allocator.dupeSentinel(u8, req_path, 0) catch return error.OutOfMemory;
    defer allocator.free(req_z);

    var last_err: SecurityError = error.PathEscapesAllowlist;
    for (policy.allowed_dirs) |root| {
        if (root.len == 0 or std.mem.indexOfScalar(u8, root, 0) != null) continue;
        const root_z = allocator.dupeSentinel(u8, root, 0) catch return error.OutOfMemory;
        defer allocator.free(root_z);

        var bundle: mk.mk_confined_bundle_t = std.mem.zeroes(mk.mk_confined_bundle_t);
        const st = mk.mk_read_confined_bundle(root_z.ptr, req_z.ptr, policy.max_page_bytes, &bundle);
        if (st == mk.MK_OK) {
            defer mk.mk_confined_bundle_free(&bundle);
            if (bundle.has_manifest != 0 and bundle.manifest_len > policy.max_manifest_bytes) {
                return error.SizeLimitExceeded;
            }
            if (bundle.has_raw != 0 and bundle.raw_len > policy.max_page_bytes) {
                return error.SizeLimitExceeded;
            }
            const page_copy = allocator.alloc(u8, bundle.page_len) catch return error.OutOfMemory;
            errdefer allocator.free(page_copy);
            if (bundle.page_len > 0) @memcpy(page_copy, bundle.page_bytes[0..bundle.page_len]);

            const manifest_slice: ?[]const u8 = if (bundle.has_manifest != 0)
                bundle.manifest_json[0..bundle.manifest_len]
            else
                null;
            const raw_slice: ?[]const u8 = if (bundle.has_raw != 0)
                bundle.raw_bytes[0..bundle.raw_len]
            else
                null;
            return verifyPageAndManifest(allocator, page_copy, manifest_slice, raw_slice, policy);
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
    const z = alloc.dupeSentinel(u8, s, 0) catch return "";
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
    var stack_buf: [8192]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&stack_buf);
    const alloc = fba.allocator();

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
