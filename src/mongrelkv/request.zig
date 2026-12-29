//! Pure request-body parser and fail-closed validator for MongrelKV requests
//! (`mongrel_kv_page`, `mongrel_kv_pos_offset`, `mongrel_kv_system_prompt_sha256`,
//! `mongrel_kv_base_fingerprint`, inline opt-in, and system-prompt provenance binding).
//! GPU-free so every validation rule runs hermetically in `zig build test-mongrelkv`.

const std = @import("std");
const security = @import("security.zig");
const page_mod = @import("page.zig");

pub const LaunchConfig = struct {
    arena: std.heap.ArenaAllocator,
    allowed_dirs: []const []const u8 = &.{},
    hmac_key: ?[]u8 = null,
    expected_system_prompt_sha256: ?[]const u8 = null,
    expected_base_fingerprint: ?[]const u8 = null,
    allow_inline_pages: bool = false,
    max_inline_bytes: usize = security.MAX_PAGE_BYTES,

    pub fn deinit(self: *LaunchConfig) void {
        if (self.hmac_key) |k| std.crypto.secureZero(u8, k);
        self.arena.deinit();
    }
};

pub const Rejection = struct {
    status: []const u8 = "400 Bad Request",
    code: u32 = 400,
    msg: []const u8,
};

/// Ownership-tracked staged page + scheduler-pinned integrity digests carried from HTTP validation to the scheduler slot.
pub const PreparedRequest = struct {
    allocator: std.mem.Allocator,
    staged: page_mod.StagedHydration,
    pinned_sha256: [64]u8,
    pinned_crc32: u32,

    pub fn deinit(self: *PreparedRequest) void {
        const a = self.allocator;
        self.staged.deinit();
        a.destroy(self);
    }
};

/// Fast zero-allocation probe returning true iff the request JSON carries any `mongrel_kv_*` field.
pub fn hasAnyField(root: std.json.ObjectMap) bool {
    return root.get("mongrel_kv_page") != null or
        root.get("mongrel_kv_page_b64") != null or
        root.get("mongrel_kv_pos_offset") != null or
        root.get("mongrel_kv_system_prompt_sha256") != null or
        root.get("mongrel_kv_base_fingerprint") != null or
        root.get("mongrel_kv_expected_crc32") != null or
        root.get("mongrel_kv_expected_sha256") != null or
        root.get("mongrel_kv_tenant_id") != null or
        root.get("mongrel_kv_manifest_json") != null;
}

/// Extract the effective system prompt text from OpenAI `messages`, Anthropic `system`, or Responses `instructions`.
/// Fails closed with `error.MalformedSystemPrompt` on any non-text or malformed system prompt content block.
pub fn extractEffectiveSystemPrompt(allocator: std.mem.Allocator, root: std.json.ObjectMap) error{ MalformedSystemPrompt, OutOfMemory }![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    if (root.get("system")) |sv| {
        try appendTextValue(allocator, &out, sv);
    } else if (root.get("instructions")) |iv| {
        try appendTextValue(allocator, &out, iv);
    } else if (root.get("messages")) |mv| {
        if (mv != .array) return error.MalformedSystemPrompt;
        for (mv.array.items) |item| {
            if (item != .object) continue;
            const role = item.object.get("role") orelse continue;
            if (role != .string) continue;
            if (!std.mem.eql(u8, role.string, "system") and !std.mem.eql(u8, role.string, "developer")) continue;
            const cv = item.object.get("content") orelse continue;
            if (cv == .null) continue;
            if (out.items.len > 0) try out.append(allocator, '\n');
            try appendTextValue(allocator, &out, cv);
        }
    }
    return out.toOwnedSlice(allocator);
}

fn appendTextValue(allocator: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value) error{ MalformedSystemPrompt, OutOfMemory }!void {
    switch (v) {
        .null => {},
        .string => |s| try out.appendSlice(allocator, s),
        .array => |arr| {
            var n: usize = 0;
            for (arr.items) |part| {
                if (part != .object) return error.MalformedSystemPrompt;
                const pt = part.object.get("type") orelse return error.MalformedSystemPrompt;
                const tv = part.object.get("text") orelse return error.MalformedSystemPrompt;
                if (pt != .string or !std.mem.eql(u8, pt.string, "text") or tv != .string) {
                    return error.MalformedSystemPrompt;
                }
                if (n > 0) try out.append(allocator, '\n');
                try out.appendSlice(allocator, tv.string);
                n += 1;
            }
        },
        else => return error.MalformedSystemPrompt,
    }
}

fn parseJsonU32(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |i| std.math.cast(u32, i),
        .number_string => |s| std.fmt.parseInt(u32, std.mem.trim(u8, s, " \t\r\n"), 10) catch null,
        else => null,
    };
}

/// Fail-closed validation and Phase-1 CPU staging of a request body.
/// Returns `null` with `out_prepared.* == null` when the request carries no MongrelKV fields (zero overhead when disabled).
pub fn prepareForRequest(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    launch_cfg: ?*const LaunchConfig,
    geo: *const page_mod.ModelGeometry,
    model_dir: ?[]const u8,
    has_media: bool,
    is_completions: bool,
    out_prepared: *?*PreparedRequest,
) ?Rejection {
    out_prepared.* = null;

    const req_page = root.get("mongrel_kv_page");
    const req_b64 = root.get("mongrel_kv_page_b64");
    const req_offset = root.get("mongrel_kv_pos_offset");
    const req_sys_sha = root.get("mongrel_kv_system_prompt_sha256");
    const req_base_fp = root.get("mongrel_kv_base_fingerprint");
    const req_crc = root.get("mongrel_kv_expected_crc32");
    const req_sha = root.get("mongrel_kv_expected_sha256");
    const req_tenant = root.get("mongrel_kv_tenant_id");
    const req_manifest = root.get("mongrel_kv_manifest_json");

    const has_any = req_page != null or req_b64 != null or req_offset != null or
        req_sys_sha != null or req_base_fp != null or req_crc != null or
        req_sha != null or req_tenant != null or req_manifest != null;
    if (!has_any) return null;

    if (req_page != null and req_b64 != null) {
        return .{ .msg = "Specify at most one of 'mongrel_kv_page' or 'mongrel_kv_page_b64'" };
    }
    if (req_page != null and req_manifest != null) {
        return .{ .msg = "'mongrel_kv_manifest_json' is only supported with inline 'mongrel_kv_page_b64', not disk 'mongrel_kv_page'" };
    }
    if (req_page == null and req_b64 == null) {
        return .{ .msg = "MongrelKV option fields require 'mongrel_kv_page' or 'mongrel_kv_page_b64'" };
    }

    const pos_offset: u32 = if (req_offset) |ov|
        parseJsonU32(ov) orelse return .{ .msg = "'mongrel_kv_pos_offset' must be a non-negative 32-bit integer" }
    else
        0;

    if (has_media) {
        return .{ .msg = "MongrelKV hydration is not supported with multimodal inputs" };
    }

    if (validateThinkingControlsDisabled(root)) |rej| return rej;

    const tenant_id: []const u8 = if (req_tenant) |tv| switch (tv) {
        .string => |s| blk: {
            if (std.mem.indexOfScalar(u8, s, 0) != null) {
                return .{ .msg = "'mongrel_kv_tenant_id' must not contain NUL bytes" };
            }
            break :blk s;
        },
        else => return .{ .msg = "'mongrel_kv_tenant_id' must be a string" },
    } else "";

    var policy: security.Policy = if (launch_cfg) |lc| .{
        .allowed_dirs = lc.allowed_dirs,
        .allow_inline_pages = lc.allow_inline_pages,
        .max_inline_bytes = lc.max_inline_bytes,
        .hmac_key = lc.hmac_key,
        .expected_system_prompt_sha256 = lc.expected_system_prompt_sha256,
        .expected_base_fingerprint = lc.expected_base_fingerprint,
    } else .{};

    var req_sys_norm: ?[64]u8 = null;
    if (req_sys_sha) |sv| {
        if (sv != .string) return .{ .msg = "'mongrel_kv_system_prompt_sha256' must be a 64-hex string" };
        req_sys_norm = security.normalizeHex64(sv.string) catch
            return .{ .msg = "'mongrel_kv_system_prompt_sha256' must be a valid 64-hex SHA-256 digest" };
        if (policy.expected_system_prompt_sha256) |srv| {
            const same = security.ctEqHex32(srv, &req_sys_norm.?) catch false;
            if (!same) return .{ .msg = "Request 'mongrel_kv_system_prompt_sha256' conflicts with server policy" };
        } else {
            policy.expected_system_prompt_sha256 = &req_sys_norm.?;
        }
    }

    var req_base_norm: ?[64]u8 = null;
    if (req_base_fp) |bv| {
        if (bv != .string) return .{ .msg = "'mongrel_kv_base_fingerprint' must be a 64-hex string" };
        req_base_norm = security.normalizeHex64(bv.string) catch
            return .{ .msg = "'mongrel_kv_base_fingerprint' must be a valid 64-hex SHA-256 digest" };
        if (policy.expected_base_fingerprint) |srv| {
            const same = security.ctEqHex32(srv, &req_base_norm.?) catch false;
            if (!same) return .{ .msg = "Request 'mongrel_kv_base_fingerprint' conflicts with server policy" };
        } else {
            policy.expected_base_fingerprint = &req_base_norm.?;
        }
    }

    var local_vo_buf: ?[64]u8 = null;
    if (model_dir) |mdir| {
        if (mdir.len > 0) {
            const local_fp = security.readBaseFingerprintFromDir(allocator, mdir) catch
                return .{ .msg = "Invalid mindfall_base_fingerprint.json in model directory" };
            if (local_fp) |fp| {
                if (fp.vo_basis_sha256) |vo| {
                    local_vo_buf = vo;
                    if (policy.expected_base_fingerprint) |exp| {
                        const same = security.ctEqHex32(exp, &local_vo_buf.?) catch false;
                        if (!same) return .{ .msg = "Expected base_fingerprint disagrees with model mindfall_base_fingerprint.json" };
                    } else {
                        policy.expected_base_fingerprint = &local_vo_buf.?;
                    }
                }
                if (fp.is_oscar_rv_folded) |folded| {
                    policy.expected_is_oscar_rv_folded = folded;
                }
            }
        }
    }

    if (req_crc) |cv| {
        switch (cv) {
            .integer, .number_string => {
                policy.expected_crc32 = parseJsonU32(cv) orelse return .{ .msg = "'mongrel_kv_expected_crc32' out of u32 range" };
            },
            .string => |s| {
                policy.expected_crc32 = std.fmt.parseInt(u32, std.mem.trim(u8, s, " \t\r\n"), 16) catch
                    return .{ .msg = "'mongrel_kv_expected_crc32' must be a u32 integer or 8-hex string" };
            },
            else => return .{ .msg = "'mongrel_kv_expected_crc32' must be a u32 integer or hex string" },
        }
    }

    var req_sha_norm: ?[64]u8 = null;
    if (req_sha) |sv| {
        if (sv != .string) return .{ .msg = "'mongrel_kv_expected_sha256' must be a 64-hex string" };
        req_sha_norm = security.normalizeHex64(sv.string) catch
            return .{ .msg = "'mongrel_kv_expected_sha256' must be a valid 64-hex SHA-256 digest" };
        policy.expected_sha256_hex = &req_sha_norm.?;
    }

    const raw_completions_surface = is_completions or
        (root.get("messages") == null and root.get("system") == null and root.get("instructions") == null);
    if (raw_completions_surface and policy.expected_system_prompt_sha256 != null) {
        return .{ .msg = "MongrelKV system_prompt_sha256 binding is unsupported on raw completion requests without a system-prompt boundary" };
    }

    var verified = if (req_page) |pv| blk: {
        if (pv != .string or pv.string.len == 0) {
            return .{ .msg = "'mongrel_kv_page' must be a non-empty string" };
        }
        break :blk security.loadConfinedPage(allocator, pv.string, policy) catch |err| {
            return .{ .msg = securityErrorMessage(err) };
        };
    } else blk: {
        const bv = req_b64.?;
        if (bv != .string or bv.string.len == 0) {
            return .{ .msg = "'mongrel_kv_page_b64' must be a non-empty base64 string" };
        }
        const mjson: ?[]const u8 = if (req_manifest) |mv| switch (mv) {
            .string => |s| s,
            else => return .{ .msg = "'mongrel_kv_manifest_json' must be a JSON string" },
        } else null;
        break :blk security.loadInlinePageBase64(allocator, bv.string, mjson, null, policy) catch |err| {
            return .{ .msg = securityErrorMessage(err) };
        };
    };
    defer verified.deinit(allocator);

    // If the verified manifest binds a `system_prompt_sha256`, verify it matches the effective request system prompt.
    // On raw completion surfaces (no system-prompt boundary), fail closed unconditionally even when `system_prompt_sha256 == sha256("")`.
    if (verified.system_prompt_sha256) |manifest_sys| {
        if (raw_completions_surface) {
            return .{ .msg = "MongrelKV manifest system_prompt_sha256 binding is unsupported on raw completion requests without a system-prompt boundary" };
        }
        const eff_sys = extractEffectiveSystemPrompt(allocator, root) catch
            return .{ .msg = "Failed to extract effective system prompt for MongrelKV verification" };
        defer allocator.free(eff_sys);
        const eff_sha = security.computeSha256Hex(eff_sys);
        const match = security.ctEqHex32(&manifest_sys, &eff_sha) catch false;
        if (!match) {
            return .{ .msg = "Effective request system prompt SHA-256 does not match MongrelKV manifest system_prompt_sha256" };
        }
    }

    var staged = page_mod.stageVerifiedPage(allocator, &verified, geo, .{
        .pos_offset = pos_offset,
        .tenant_id = tenant_id,
    }) catch |err| {
        return .{ .msg = hydrateErrorMessage(err) };
    };
    errdefer staged.deinit();

    const prep = allocator.create(PreparedRequest) catch return .{ .msg = "Out of memory staging MongrelKV page" };
    prep.* = .{
        .allocator = allocator,
        .staged = staged,
        .pinned_sha256 = verified.sha256_hex,
        .pinned_crc32 = verified.crc32,
    };
    out_prepared.* = prep;
    return null;
}

pub fn securityErrorMessage(err: security.SecurityError) []const u8 {
    return switch (err) {
        error.DiskLoadingDisabled => "MongrelKV disk page loading is disabled; start server with --enable-mongrel-kv-dir",
        error.InlineLoadingDisabled => "Inline MongrelKV pages are disabled; start server with --enable-mongrel-kv-inline",
        error.InvalidPath, error.PathEscapesAllowlist => "MongrelKV page path rejected by confined path security policy",
        error.FileReadFailed => "MongrelKV page file could not be read",
        error.SizeLimitExceeded => "MongrelKV page or manifest exceeds the 256 MiB / 4 MiB ceiling",
        error.InvalidManifestJson => "MongrelKV companion manifest JSON is malformed",
        error.InvalidHmacKey => "MongrelKV manifest HMAC key is invalid or empty",
        error.ManifestHmacMismatch => "MongrelKV manifest HMAC-SHA256 verification failed",
        error.UnsignedClientManifest => "Client-supplied 'mongrel_kv_manifest_json' requires --mongrel-kv-hmac-key-file to verify HMAC-SHA256",
        error.EnableThinkingForbidden => "MongrelKV manifest enable_thinking must be false or omitted",
        error.InvalidBaseFingerprint => "MongrelKV base_fingerprint schema or boolean field is invalid",
        error.MissingRawSidecar => "MongrelKV manifest declares content_hash/checksum but .raw sidecar is missing",
        error.ContentHashMismatch => "MongrelKV .raw sidecar SHA-256 does not match manifest content_hash",
        error.CombinedChecksumMismatch => "MongrelKV combined .raw+page checksum does not match manifest checksum",
        error.Crc32Mismatch => "MongrelKV page CRC32 checksum mismatch",
        error.PageSha256Mismatch => "MongrelKV page SHA-256 digest mismatch",
        error.MissingManifestProvenance => "MongrelKV provenance policy requires a verified companion manifest",
        error.SystemPromptSha256Mismatch => "MongrelKV manifest system_prompt_sha256 does not match expected digest",
        error.BaseFingerprintMismatch => "MongrelKV manifest vo_basis_sha256 does not match expected base fingerprint",
        error.OscarFoldedMismatch => "MongrelKV manifest is_oscar_rv_folded does not match model policy",
        error.HybridFingerprintMismatch => "MongrelKV model/tokenizer/adapter/prefix fingerprint mismatch",
        error.InvalidHexDigest => "MongrelKV digest must be a valid 64-character hex SHA-256 string",
        error.InvalidBase64 => "MongrelKV inline payload is not valid base64",
        error.OutOfMemory => "Out of memory verifying MongrelKV page",
    };
}

pub fn hydrateErrorMessage(err: page_mod.HydrateError) []const u8 {
    return switch (err) {
        error.UnknownMagic => "MongrelKV page has unknown binary magic (expected MKKV, MHSP, or CHSP)",
        error.DecodeFailed => "MongrelKV binary page failed fail-closed wire decoding",
        error.NonFiniteValue => "MongrelKV page contains non-finite (NaN or Inf) tensor values",
        error.UnsupportedArchitecture => "MongrelKV page format is unsupported by the loaded model architecture",
        error.UnsupportedPosOffset => "Requested mongrel_kv_pos_offset is unsupported for this page scope or format",
        error.UnsupportedRopeRebase => "RoPE position rebasing is unsupported for local SWA, post-RoPE K-norm, or YaRN layers",
        error.GeometryMismatch => "MongrelKV page dimensions or layer geometry do not match the loaded model",
        error.HybridFingerprintMismatch => "MongrelKV hybrid envelope model/tokenizer/adapter/prefix fingerprint mismatch",
        error.ContextOverflow => "MongrelKV page plus pos_offset exceeds the model context window",
        error.ToctouMismatch => "MongrelKV staged page failed integrity re-verification",
        error.OutOfMemory => "Out of memory decoding MongrelKV page",
    };
}

/// Escape a standard (non-MongrelKV) prefix-cache salt per `spec/SECURITY.md` §5 so
/// client-supplied salts can never collide with the `"mongrelkv:"` isolation namespace.
pub fn escapeStandardCacheSalt(allocator: std.mem.Allocator, raw_salt: []const u8) ![]u8 {
    if (std.mem.startsWith(u8, raw_salt, security.MONGRELKV_SALT_PREFIX)) {
        return std.fmt.allocPrint(allocator, "standard:{s}", .{raw_salt});
    }
    return allocator.dupe(u8, raw_salt);
}

/// Typed programmatic MongrelKV request used by NanoAttention's JSONL session, CLI (`nano run`/`nano chat`),
/// Zig library API (`Model.replyWithMongrelKv`), and C ABI (`nano_hydrate_mongrel_kv_page`).
pub const DirectRequest = struct {
    page_path: ?[]const u8 = null,
    page_b64: ?[]const u8 = null,
    manifest_json: ?[]const u8 = null,
    pos_offset: u32 = 0,
    tenant_id: []const u8 = "",
    expected_system_prompt_sha256: ?[]const u8 = null,
    expected_base_fingerprint: ?[]const u8 = null,
    expected_crc32: ?u32 = null,
    expected_sha256: ?[]const u8 = null,
    /// Effective system prompt text for `system_prompt_sha256` binding.
    /// `null` indicates a raw/completions surface with no system-prompt boundary (fails closed if manifest binds `system_prompt_sha256`).
    effective_system_prompt: ?[]const u8 = null,
    enable_thinking: bool = false,
    has_media: bool = false,

    pub fn hasAnyField(self: DirectRequest) bool {
        return self.page_path != null or
            self.page_b64 != null or
            self.manifest_json != null or
            self.pos_offset != 0 or
            self.tenant_id.len > 0 or
            self.expected_system_prompt_sha256 != null or
            self.expected_base_fingerprint != null or
            self.expected_crc32 != null or
            self.expected_sha256 != null;
    }
};

/// Single-source-of-truth fail-closed validation and Phase-1 CPU staging for typed callers.
pub fn prepareDirect(
    allocator: std.mem.Allocator,
    req: DirectRequest,
    launch_cfg: ?*const LaunchConfig,
    geo: *const page_mod.ModelGeometry,
    model_dir: ?[]const u8,
    out_prepared: *?*PreparedRequest,
) ?Rejection {
    out_prepared.* = null;
    if (!req.hasAnyField()) return null;

    if (req.page_path != null and req.page_b64 != null) {
        return .{ .msg = "Specify at most one of 'mongrel_kv_page' or 'mongrel_kv_page_b64'" };
    }
    if (req.page_path != null and req.manifest_json != null) {
        return .{ .msg = "'mongrel_kv_manifest_json' is only supported with inline 'mongrel_kv_page_b64', not disk 'mongrel_kv_page'" };
    }
    if (req.page_path == null and req.page_b64 == null) {
        return .{ .msg = "MongrelKV option fields require 'mongrel_kv_page' or 'mongrel_kv_page_b64'" };
    }
    if (req.enable_thinking) {
        return .{ .msg = "'enable_thinking' must be false when hydrating a MongrelKV page" };
    }
    if (req.has_media) {
        return .{ .msg = "MongrelKV hydration is not supported with multimodal inputs" };
    }
    if (std.mem.indexOfScalar(u8, req.tenant_id, 0) != null) {
        return .{ .msg = "'mongrel_kv_tenant_id' must not contain NUL bytes" };
    }

    var policy: security.Policy = if (launch_cfg) |lc| .{
        .allowed_dirs = lc.allowed_dirs,
        .allow_inline_pages = lc.allow_inline_pages,
        .max_inline_bytes = lc.max_inline_bytes,
        .hmac_key = lc.hmac_key,
        .expected_system_prompt_sha256 = lc.expected_system_prompt_sha256,
        .expected_base_fingerprint = lc.expected_base_fingerprint,
    } else .{};

    var req_sys_norm: ?[64]u8 = null;
    if (req.expected_system_prompt_sha256) |s| {
        req_sys_norm = security.normalizeHex64(s) catch
            return .{ .msg = "'mongrel_kv_system_prompt_sha256' must be a valid 64-hex SHA-256 digest" };
        if (policy.expected_system_prompt_sha256) |srv| {
            const same = security.ctEqHex32(srv, &req_sys_norm.?) catch false;
            if (!same) return .{ .msg = "Request 'mongrel_kv_system_prompt_sha256' conflicts with server policy" };
        } else {
            policy.expected_system_prompt_sha256 = &req_sys_norm.?;
        }
    }

    var req_base_norm: ?[64]u8 = null;
    if (req.expected_base_fingerprint) |b| {
        req_base_norm = security.normalizeHex64(b) catch
            return .{ .msg = "'mongrel_kv_base_fingerprint' must be a valid 64-hex SHA-256 digest" };
        if (policy.expected_base_fingerprint) |srv| {
            const same = security.ctEqHex32(srv, &req_base_norm.?) catch false;
            if (!same) return .{ .msg = "Request 'mongrel_kv_base_fingerprint' conflicts with server policy" };
        } else {
            policy.expected_base_fingerprint = &req_base_norm.?;
        }
    }

    var local_vo_buf: ?[64]u8 = null;
    if (model_dir) |mdir| {
        if (mdir.len > 0) {
            const local_fp = security.readBaseFingerprintFromDir(allocator, mdir) catch
                return .{ .msg = "Invalid mindfall_base_fingerprint.json in model directory" };
            if (local_fp) |fp| {
                if (fp.vo_basis_sha256) |vo| {
                    local_vo_buf = vo;
                    if (policy.expected_base_fingerprint) |exp| {
                        const same = security.ctEqHex32(exp, &local_vo_buf.?) catch false;
                        if (!same) return .{ .msg = "Expected base_fingerprint disagrees with model mindfall_base_fingerprint.json" };
                    } else {
                        policy.expected_base_fingerprint = &local_vo_buf.?;
                    }
                }
                if (fp.is_oscar_rv_folded) |folded| {
                    policy.expected_is_oscar_rv_folded = folded;
                }
            }
        }
    }

    if (req.expected_crc32) |crc| {
        policy.expected_crc32 = crc;
    }

    var req_sha_norm: ?[64]u8 = null;
    if (req.expected_sha256) |s| {
        req_sha_norm = security.normalizeHex64(s) catch
            return .{ .msg = "'mongrel_kv_expected_sha256' must be a valid 64-hex SHA-256 digest" };
        policy.expected_sha256_hex = &req_sha_norm.?;
    }

    if (req.effective_system_prompt == null and policy.expected_system_prompt_sha256 != null) {
        return .{ .msg = "MongrelKV system_prompt_sha256 binding is unsupported on raw prompts without a system prompt" };
    }

    var verified = if (req.page_path) |p| blk: {
        if (p.len == 0) return .{ .msg = "'mongrel_kv_page' must be a non-empty string" };
        break :blk security.loadConfinedPage(allocator, p, policy) catch |err| {
            return .{ .msg = securityErrorMessage(err) };
        };
    } else blk: {
        const b64 = req.page_b64.?;
        if (b64.len == 0) return .{ .msg = "'mongrel_kv_page_b64' must be a non-empty base64 string" };
        break :blk security.loadInlinePageBase64(allocator, b64, req.manifest_json, null, policy) catch |err| {
            return .{ .msg = securityErrorMessage(err) };
        };
    };
    defer verified.deinit(allocator);

    if (verified.system_prompt_sha256) |manifest_sys| {
        const eff_sys = req.effective_system_prompt orelse
            return .{ .msg = "MongrelKV page requires system_prompt_sha256 binding, which is unsupported on raw prompts without a system prompt" };
        const eff_sha = security.computeSha256Hex(eff_sys);
        const match = security.ctEqHex32(&manifest_sys, &eff_sha) catch false;
        if (!match) {
            return .{ .msg = "Effective request system prompt SHA-256 does not match MongrelKV manifest system_prompt_sha256" };
        }
    }

    var staged = page_mod.stageVerifiedPage(allocator, &verified, geo, .{
        .pos_offset = req.pos_offset,
        .tenant_id = req.tenant_id,
    }) catch |err| {
        return .{ .msg = hydrateErrorMessage(err) };
    };
    errdefer staged.deinit();

    const prep = allocator.create(PreparedRequest) catch return .{ .msg = "Out of memory staging MongrelKV page" };
    prep.* = .{
        .allocator = allocator,
        .staged = staged,
        .pinned_sha256 = verified.sha256_hex,
        .pinned_crc32 = verified.crc32,
    };
    out_prepared.* = prep;
    return null;
}

fn validateDisabledBudgetField(v: std.json.Value, msg_active: []const u8, msg_type: []const u8) ?Rejection {
    switch (v) {
        .null => return null,
        else => if (parseJsonI64(v)) |n| {
            if (n != 0) return .{ .msg = msg_active };
            return null;
        } else return .{ .msg = msg_type },
    }
}

fn validateDisabledBoolField(v: std.json.Value, msg: []const u8) ?Rejection {
    switch (v) {
        .null => return null,
        .bool => |b| if (b) return .{ .msg = msg } else return null,
        else => return .{ .msg = msg },
    }
}

fn validateReasoningObjectDisabled(rv: std.json.Value) ?Rejection {
    switch (rv) {
        .null => return null,
        .bool => |b| if (b) return .{ .msg = "'reasoning' cannot be enabled when hydrating a MongrelKV page" } else return null,
        .object => |ro| {
            if (ro.count() == 0) {
                return .{ .msg = "Empty 'reasoning' object is forbidden when hydrating a MongrelKV page" };
            }
            if (ro.get("enabled")) |en| {
                if (validateDisabledBoolField(en, "'reasoning.enabled' must be boolean false when hydrating a MongrelKV page")) |r| return r;
            }
            if (ro.get("effort")) |re| {
                if (isActiveReasoningEffort(re)) return .{ .msg = "'reasoning.effort' must be disabled when hydrating a MongrelKV page" };
            }
            inline for (.{ "budget_tokens", "max_tokens" }) |bk| {
                if (ro.get(bk)) |bv| {
                    if (validateDisabledBudgetField(bv, "'reasoning' token budget must be 0 when hydrating a MongrelKV page", "'reasoning' token budget must be an integer when hydrating a MongrelKV page")) |r| return r;
                }
            }
            return null;
        },
        else => return .{ .msg = "'reasoning' must be an object when hydrating a MongrelKV page" },
    }
}

fn validateOutputConfigDisabled(oc: std.json.Value) ?Rejection {
    switch (oc) {
        .null => return null,
        .object => |oo| {
            if (oo.get("effort")) |ef| {
                if (isActiveReasoningEffort(ef)) return .{ .msg = "'output_config.effort' must be disabled when hydrating a MongrelKV page" };
            }
            return null;
        },
        else => return .{ .msg = "'output_config' must be an object when hydrating a MongrelKV page" },
    }
}

fn validateThinkingObjectDisabled(tv: std.json.Value) ?Rejection {
    switch (tv) {
        .null => return null,
        .bool => |b| if (b) return .{ .msg = "Thinking mode cannot be enabled when hydrating a MongrelKV page" } else return null,
        .string => |s| {
            const trimmed = std.mem.trim(u8, s, " \t\r\n");
            if (std.ascii.eqlIgnoreCase(trimmed, "disabled") or std.ascii.eqlIgnoreCase(trimmed, "none") or std.ascii.eqlIgnoreCase(trimmed, "off")) {
                return null;
            }
            return .{ .msg = "Thinking mode cannot be enabled when hydrating a MongrelKV page" };
        },
        .object => |to| {
            const tt_opt = to.get("type");
            const en_opt = to.get("enabled");
            if (tt_opt == null and en_opt == null) {
                return .{ .msg = "'thinking' object must explicitly disable thinking when hydrating a MongrelKV page" };
            }
            if (tt_opt) |tt| {
                if (tt != .string) return .{ .msg = "Thinking mode type must be disabled when hydrating a MongrelKV page" };
                if (!std.ascii.eqlIgnoreCase(tt.string, "disabled") and !std.ascii.eqlIgnoreCase(tt.string, "none") and !std.ascii.eqlIgnoreCase(tt.string, "off")) {
                    return .{ .msg = "Thinking mode cannot be enabled when hydrating a MongrelKV page" };
                }
            }
            if (en_opt) |en| {
                if (validateDisabledBoolField(en, "'thinking.enabled' must be boolean false when hydrating a MongrelKV page")) |r| return r;
            }
            if (to.get("enable")) |en| {
                if (validateDisabledBoolField(en, "'thinking.enable' must be boolean false when hydrating a MongrelKV page")) |r| return r;
            }
            if (to.get("budget_tokens")) |bt| {
                if (validateDisabledBudgetField(bt, "'thinking.budget_tokens' must be 0 when hydrating a MongrelKV page", "'thinking.budget_tokens' must be an integer when hydrating a MongrelKV page")) |r| return r;
            }
            return null;
        },
        else => return .{ .msg = "Thinking mode cannot be enabled when hydrating a MongrelKV page" },
    }
}

fn validateThinkingControlsDisabled(root: std.json.ObjectMap) ?Rejection {
    if (root.get("enable_thinking")) |et| {
        if (validateDisabledBoolField(et, "'enable_thinking' must be boolean false when hydrating a MongrelKV page")) |r| return r;
    }
    if (root.get("preserve_thinking")) |pt| {
        if (validateDisabledBoolField(pt, "'preserve_thinking' must be boolean false when hydrating a MongrelKV page")) |r| return r;
    }
    if (root.get("chat_template_kwargs")) |ctk| switch (ctk) {
        .null => {},
        .object => |co| {
            if (co.get("enable_thinking")) |et| {
                if (validateDisabledBoolField(et, "'chat_template_kwargs.enable_thinking' must be boolean false when hydrating a MongrelKV page")) |r| return r;
            }
            if (co.get("preserve_thinking")) |pt| {
                if (validateDisabledBoolField(pt, "'chat_template_kwargs.preserve_thinking' must be boolean false when hydrating a MongrelKV page")) |r| return r;
            }
            if (co.get("thinking")) |tv| {
                if (validateThinkingObjectDisabled(tv)) |r| return r;
            }
            if (co.get("reasoning")) |rv| {
                if (validateReasoningObjectDisabled(rv)) |r| return r;
            }
            if (co.get("output_config")) |oc| {
                if (validateOutputConfigDisabled(oc)) |r| return r;
            }
            inline for (.{ "reasoning_effort", "effort" }) |ek| {
                if (co.get(ek)) |re| {
                    if (isActiveReasoningEffort(re)) return .{ .msg = "'chat_template_kwargs' effort control must be disabled when hydrating a MongrelKV page" };
                }
            }
            inline for (.{ "thinking_budget", "thinking_budget_tokens", "reasoning_budget", "reasoning_budget_tokens", "max_thinking_tokens", "budget_tokens" }) |bk| {
                if (co.get(bk)) |bv| {
                    if (validateDisabledBudgetField(bv, "Thinking/reasoning budget in 'chat_template_kwargs' must be 0 when hydrating a MongrelKV page", "Thinking/reasoning budget in 'chat_template_kwargs' must be an integer when hydrating a MongrelKV page")) |r| return r;
                }
            }
        },
        else => return .{ .msg = "'chat_template_kwargs' must be an object when hydrating a MongrelKV page" },
    };
    if (root.get("thinking")) |tv| {
        if (validateThinkingObjectDisabled(tv)) |r| return r;
    }
    if (root.get("reasoning")) |rv| {
        if (validateReasoningObjectDisabled(rv)) |r| return r;
    }
    if (root.get("output_config")) |oc| {
        if (validateOutputConfigDisabled(oc)) |r| return r;
    }
    inline for (.{ "reasoning_effort", "effort" }) |ek| {
        if (root.get(ek)) |re| {
            if (isActiveReasoningEffort(re)) return .{ .msg = "Reasoning effort must be disabled when hydrating a MongrelKV page" };
        }
    }
    inline for (.{ "reasoning_budget_tokens", "reasoning_budget", "thinking_budget", "thinking_budget_tokens", "max_thinking_tokens", "budget_tokens" }) |bk| {
        if (root.get(bk)) |bv| {
            if (validateDisabledBudgetField(bv, "Thinking/reasoning token budget must be 0 when hydrating a MongrelKV page", "Thinking/reasoning token budget must be an integer when hydrating a MongrelKV page")) |r| return r;
        }
    }
    return null;
}

fn isActiveReasoningEffort(v: std.json.Value) bool {
    return switch (v) {
        .null => false,
        .string => |s| blk: {
            const trimmed = std.mem.trim(u8, s, " \t\r\n");
            if (trimmed.len == 0) break :blk false;
            if (std.ascii.eqlIgnoreCase(trimmed, "none") or std.ascii.eqlIgnoreCase(trimmed, "off")) break :blk false;
            break :blk true;
        },
        else => true,
    };
}

fn parseJsonI64(v: std.json.Value) ?i64 {
    return switch (v) {
        .integer => |i| i,
        .number_string => |s| std.fmt.parseInt(i64, s, 10) catch null,
        else => null,
    };
}
