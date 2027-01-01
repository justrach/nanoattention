//! Hermetic MongrelKV conformance, security, RoPE, sparse-SWA, and hybrid-state
//! test suite for NanoAttention, exercising the canonical `mongrelkv.h` C11 library through Zig.

const std = @import("std");
const testing = std.testing;
const mk = @import("mongrelkv_c");
const mongrelkv = @import("root.zig");
const security = mongrelkv.security;
const page_mod = mongrelkv.page;
const request_mod = mongrelkv.request;

extern "c" fn mkdtemp(template: [*:0]u8) ?[*:0]u8;
extern "c" fn unlink(path: [*:0]const u8) c_int;
extern "c" fn rmdir(path: [*:0]const u8) c_int;

fn writeFileBytes(path_z: [:0]const u8, data: []const u8) !void {
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
    if (fd < 0) return error.FileOpenFailed;
    defer _ = std.c.close(fd);
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.write(fd, data[off..].ptr, data.len - off);
        if (n <= 0) return error.FileWriteFailed;
        off += @intCast(n);
    }
}

/// Local error-equality helper without cross-root imports.
fn expectError(expected: anyerror, actual: anytype) !void {
    if (actual) |_| {
        return error.TestExpectedError;
    } else |err| if (err != expected) {
        std.debug.print("expected error.{s}, found error.{s}\n", .{ @errorName(expected), @errorName(err) });
        return error.TestUnexpectedError;
    }
}

fn findConformanceDir(allocator: std.mem.Allocator) !?[]u8 {
    if (std.c.getenv("MONGRELKV_CONFORMANCE_DIR")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) return try allocator.dupe(u8, s);
    }
    const candidates = [_][]const u8{
        @import("mongrelkv_test_options").conformance_dir,
        "../mongrelkv/conformance",
        "../../mongrelkv/conformance",
    };
    for (candidates) |cand| {
        const vec = try std.fmt.allocPrint(allocator, "{s}/vectors.json", .{cand});
        defer allocator.free(vec);
        const vec_z = try allocator.dupeSentinel(u8, vec, 0);
        defer allocator.free(vec_z);
        if (std.c.access(vec_z.ptr, 0) == 0) {
            return try allocator.dupe(u8, cand);
        }
    }
    return null;
}

fn readLocalFile(allocator: std.mem.Allocator, base: []const u8, rel: []const u8) ![]u8 {
    const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ base, rel });
    defer allocator.free(full);
    const full_z = try allocator.dupeSentinel(u8, full, 0);
    defer allocator.free(full_z);
    const fd = std.c.open(full_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var chunk: [16384]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &chunk, chunk.len);
        if (n < 0) return error.ReadFailed;
        if (n == 0) break;
        try out.appendSlice(allocator, chunk[0..@intCast(n)]);
    }
    return out.toOwnedSlice(allocator);
}

fn jsonFloat(v: std.json.Value) !f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.InvalidJson,
    };
}

fn boltE4bGeometry() mongrelkv.ModelGeometry {
    return .{
        .arch = .standard_or_gemma,
        .model_type = "gemma4",
        .num_hidden_layers = 24,
        .hidden_size = 2560,
        .max_context = 131072,
        .n_kv_heads = 2,
        .head_dim = 256,
        .global_head_dim = 512,
        .has_sliding_window = true,
        .sliding_window = 512,
        .sliding_window_pattern = 6,
        .rope_proportional = true,
        .rope_theta = 1_000_000.0,
        .rope_local_base = 10_000.0,
        .partial_rotary_factor_global = 0.25,
    };
}

fn sha256UpdateF32Le(ctx: *mk.mk_sha256_ctx_t, vals: []const f32) void {
    for (vals) |v| {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, @bitCast(v), .little);
        mk.mk_sha256_update(ctx, &b, 4);
    }
}

fn sha256FinalHex(ctx: *mk.mk_sha256_ctx_t) [64]u8 {
    var digest: [32]u8 = undefined;
    mk.mk_sha256_final(ctx, &digest);
    var buf: [65]u8 = undefined;
    mk.mk_hex_encode(&digest, 32, &buf);
    var out: [64]u8 = undefined;
    @memcpy(&out, buf[0..64]);
    return out;
}

fn hashF32LeHex(vals: []const f32) [64]u8 {
    var ctx: mk.mk_sha256_ctx_t = undefined;
    mk.mk_sha256_init(&ctx);
    sha256UpdateF32Le(&ctx, vals);
    return sha256FinalHex(&ctx);
}

test "mongrelkv conformance: all 11 positive MKKV/MHSP/CHSP v1/v2 fixtures decode via mongrelkv.h" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const vec_bytes = try readLocalFile(a, dir, "vectors.json");
    defer a.free(vec_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, vec_bytes, .{});
    defer parsed.deinit();

    const pos_arr = parsed.value.object.get("positive").?.array.items;
    try testing.expect(pos_arr.len >= 11);

    for (pos_arr) |entry| {
        const obj = entry.object;
        const rel = obj.get("path").?.string;
        const fmt_str = obj.get("format").?.string;
        const expected_len: usize = std.math.cast(usize, obj.get("byte_len").?.integer) orelse return error.InvalidJson;
        const expected_crc: u32 = std.math.cast(u32, obj.get("crc32").?.integer) orelse return error.InvalidJson;
        const expected_sha = obj.get("sha256").?.string;

        const bytes = try readLocalFile(a, dir, rel);
        defer a.free(bytes);

        try testing.expectEqual(expected_len, bytes.len);
        try testing.expectEqual(expected_crc, security.computeCrc32(bytes));
        const actual_sha = security.computeSha256Hex(bytes);
        try testing.expectEqualStrings(expected_sha, &actual_sha);

        if (std.mem.eql(u8, fmt_str, "MKKV")) {
            try testing.expectEqual(page_mod.PageFormat.mkkv, page_mod.detectFormat(bytes).?);
            var page: mk.mk_mkkv_page_t = undefined;
            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_parse(bytes.ptr, bytes.len, 1, &page));
            defer mk.mk_mkkv_page_free(&page);

            var hctx: mk.mk_sha256_ctx_t = undefined;
            mk.mk_sha256_init(&hctx);
            for (0..page.n_layers) |li| {
                const lv = page.layers[li];
                const elems: usize = @as(usize, page.n_tokens) * @as(usize, page.n_kv_heads) * @as(usize, lv.head_dim);
                const k = try a.alloc(f32, elems);
                defer a.free(k);
                const v = try a.alloc(f32, elems);
                defer a.free(v);
                try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_dequantize_layer(&page, li, k.ptr, v.ptr, elems));
                sha256UpdateF32Le(&hctx, k);
                sha256UpdateF32Le(&hctx, v);
            }
            const dq_sha = sha256FinalHex(&hctx);
            try testing.expectEqualStrings(obj.get("dequant_f32_le_sha256").?.string, &dq_sha);
        } else if (std.mem.eql(u8, fmt_str, "MHSP")) {
            try testing.expectEqual(page_mod.PageFormat.mhsp, page_mod.detectFormat(bytes).?);
            var page: mk.mk_mhsp_page_t = undefined;
            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mhsp_decode(bytes.ptr, bytes.len, &page));
            defer mk.mk_mhsp_page_free(&page);

            var kv_ctx: mk.mk_sha256_ctx_t = undefined;
            var st_ctx: mk.mk_sha256_ctx_t = undefined;
            mk.mk_sha256_init(&kv_ctx);
            mk.mk_sha256_init(&st_ctx);
            const kv_elems: usize = @as(usize, page.envelope.n_pos) * @as(usize, page.header.n_kv_heads) * @as(usize, page.header.head_dim);
            for (0..page.n_layer_rows) |i| {
                const l = page.layers[i];
                if ((l.row.presence & mk.MK_MHSP_PRESENCE_KV) != 0) {
                    const kf = try a.alloc(f32, kv_elems);
                    defer a.free(kf);
                    const vf = try a.alloc(f32, kv_elems);
                    defer a.free(vf);
                    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(l.k_bytes, l.kv_bytes_len, page.header.kv_type, page.envelope.n_pos, page.header.n_kv_heads, page.header.head_dim, kf.ptr, kv_elems));
                    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(l.v_bytes, l.kv_bytes_len, page.header.kv_type, page.envelope.n_pos, page.header.n_kv_heads, page.header.head_dim, vf.ptr, kv_elems));
                    sha256UpdateF32Le(&kv_ctx, kf);
                    sha256UpdateF32Le(&kv_ctx, vf);
                }
                if ((l.row.presence & mk.MK_MHSP_PRESENCE_GDN) != 0) {
                    sha256UpdateF32Le(&st_ctx, l.gdn_state[0..l.gdn_state_len]);
                }
            }
            const kv_sha = sha256FinalHex(&kv_ctx);
            const st_sha = sha256FinalHex(&st_ctx);
            const ple_sha = hashF32LeHex(page.ple_conv[0..page.ple_conv_len]);
            try testing.expectEqualStrings(obj.get("decoded_kv_f32_le_sha256").?.string, &kv_sha);
            try testing.expectEqualStrings(obj.get("decoded_state_f32_le_sha256").?.string, &st_sha);
            try testing.expectEqualStrings(obj.get("ple_conv_f32_le_sha256").?.string, &ple_sha);
        } else if (std.mem.eql(u8, fmt_str, "CHSP")) {
            try testing.expectEqual(page_mod.PageFormat.chsp, page_mod.detectFormat(bytes).?);
            var page: mk.mk_chsp_page_t = undefined;
            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_chsp_decode(bytes.ptr, bytes.len, &page));
            defer mk.mk_chsp_page_free(&page);
            try testing.expectEqual(@as(u32, 0), page.header.rope_dim);

            var kv_ctx: mk.mk_sha256_ctx_t = undefined;
            var ssm_ctx: mk.mk_sha256_ctx_t = undefined;
            mk.mk_sha256_init(&kv_ctx);
            mk.mk_sha256_init(&ssm_ctx);
            for (0..page.n_mamba_layers) |i| {
                const ml = page.mamba_layers[i];
                sha256UpdateF32Le(&ssm_ctx, ml.ssm_state[0..ml.ssm_len]);
            }
            const kv_elems: usize = @as(usize, page.envelope.n_pos) * @as(usize, page.header.n_kv_heads) * @as(usize, page.header.head_dim);
            for (0..page.n_attn_layers) |i| {
                const al = page.attn_layers[i];
                const kf = try a.alloc(f32, kv_elems);
                defer a.free(kf);
                const vf = try a.alloc(f32, kv_elems);
                defer a.free(vf);
                try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(al.k_bytes, al.kv_bytes_len, page.header.kv_type, page.envelope.n_pos, page.header.n_kv_heads, page.header.head_dim, kf.ptr, kv_elems));
                try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(al.v_bytes, al.kv_bytes_len, page.header.kv_type, page.envelope.n_pos, page.header.n_kv_heads, page.header.head_dim, vf.ptr, kv_elems));
                sha256UpdateF32Le(&kv_ctx, kf);
                sha256UpdateF32Le(&kv_ctx, vf);
            }
            const kv_sha = sha256FinalHex(&kv_ctx);
            const ssm_sha = sha256FinalHex(&ssm_ctx);
            const lh_sha = hashF32LeHex(page.last_hidden[0..page.last_hidden_len]);
            try testing.expectEqualStrings(obj.get("decoded_kv_f32_le_sha256").?.string, &kv_sha);
            try testing.expectEqualStrings(obj.get("decoded_ssm_f32_le_sha256").?.string, &ssm_sha);
            try testing.expectEqualStrings(obj.get("last_hidden_f32_le_sha256").?.string, &lh_sha);
        } else {
            return error.UnexpectedFormat;
        }
    }
}

test "mongrelkv conformance: all 24 negative adversarial fixtures fail closed" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const vec_bytes = try readLocalFile(a, dir, "vectors.json");
    defer a.free(vec_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, vec_bytes, .{});
    defer parsed.deinit();

    const neg_arr = parsed.value.object.get("negative").?.array.items;
    try testing.expect(neg_arr.len >= 24);

    for (neg_arr) |entry| {
        const obj = entry.object;
        const rel = obj.get("path").?.string;
        const bytes = try readLocalFile(a, dir, rel);
        defer a.free(bytes);

        const fmt = page_mod.detectFormat(bytes);
        if (fmt == null) continue; // bad_magic fails closed on detectFormat

        var vp: security.VerifiedPage = .{
            .bytes = bytes,
            .crc32 = security.computeCrc32(bytes),
            .sha256_hex = security.computeSha256Hex(bytes),
        };
        const geo: mongrelkv.ModelGeometry = switch (fmt.?) {
            .mkkv => boltE4bGeometry(),
            .mhsp => .{ .arch = .hybrid_mhsp },
            .chsp => .{ .arch = .nemotron_h_cascade },
        };
        try expectError(
            error.DecodeFailed,
            page_mod.stageVerifiedPage(a, &vp, &geo, .{ .strict_bolt_geometry = true }) catch |err| switch (err) {
                error.NonFiniteValue, error.DecodeFailed, error.UnknownMagic, error.GeometryMismatch, error.HybridFingerprintMismatch => error.DecodeFailed,
                else => err,
            },
        );
    }
}

test "mongrelkv conformance: FP64 RoPE rebasing matches all 3 vectors within 1e-6 and preserves unrotated dims bit-exact" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const vec_bytes = try readLocalFile(a, dir, "vectors.json");
    defer a.free(vec_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, vec_bytes, .{});
    defer parsed.deinit();

    const rope_arr = parsed.value.object.get("rope").?.array.items;
    try testing.expect(rope_arr.len >= 3);

    for (rope_arr) |entry| {
        const obj = entry.object;
        const in_bytes = try readLocalFile(a, dir, obj.get("input_f32_path").?.string);
        defer a.free(in_bytes);
        const exp_bytes = try readLocalFile(a, dir, obj.get("expected_f32_path").?.string);
        defer a.free(exp_bytes);
        try testing.expectEqual(in_bytes.len, exp_bytes.len);

        const n_f32 = in_bytes.len / 4;
        const work = try a.alloc(f32, n_f32);
        defer a.free(work);
        const orig = try a.alloc(f32, n_f32);
        defer a.free(orig);
        const exp = try a.alloc(f32, n_f32);
        defer a.free(exp);
        for (0..n_f32) |i| {
            work[i] = @bitCast(std.mem.readInt(u32, in_bytes[i * 4 ..][0..4], .little));
            orig[i] = work[i];
            exp[i] = @bitCast(std.mem.readInt(u32, exp_bytes[i * 4 ..][0..4], .little));
        }

        const style_s = obj.get("style").?.string;
        const style: page_mod.RopeStyle = if (std.mem.eql(u8, style_s, "gemma4_proportional"))
            .proportional
        else if (std.mem.eql(u8, style_s, "neox"))
            .neox
        else if (std.mem.eql(u8, style_s, "norm"))
            .norm
        else
            return error.UnexpectedRopeStyle;

        const head_dim: usize = std.math.cast(usize, obj.get("head_dim").?.integer) orelse return error.InvalidJson;
        const rope_dim: usize = std.math.cast(usize, obj.get("rope_dim").?.integer) orelse return error.InvalidJson;
        const n_vecs: usize = std.math.cast(usize, obj.get("n_vectors").?.integer) orelse return error.InvalidJson;
        const rope_base: f64 = try jsonFloat(obj.get("rope_base").?);
        const freq_scale: f64 = try jsonFloat(obj.get("freq_scale").?);
        const delta_pos: i64 = obj.get("delta_pos").?.integer;
        const tol: f64 = try jsonFloat(obj.get("max_abs_tol").?);

        try page_mod.rebaseRopeKeysF32(work, n_vecs, delta_pos, style, head_dim, rope_dim, rope_base, freq_scale, false, 0.0);

        for (0..n_f32) |i| {
            const diff = @abs(@as(f64, work[i]) - @as(f64, exp[i]));
            try testing.expect(diff <= tol);
        }
        const ranges = obj.get("unrotated_exact_ranges").?.array.items;
        for (0..n_vecs) |v| {
            for (ranges) |rng| {
                const lo: usize = std.math.cast(usize, rng.array.items[0].integer) orelse return error.InvalidJson;
                const hi: usize = std.math.cast(usize, rng.array.items[1].integer) orelse return error.InvalidJson;
                for (lo..hi) |d| {
                    const idx = v * head_dim + d;
                    try testing.expectEqual(@as(u32, @bitCast(orig[idx])), @as(u32, @bitCast(work[idx])));
                }
            }
        }
    }

    var dummy = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    try expectError(error.UnsupportedRopeRebase, page_mod.rebaseRopeKeysF32(&dummy, 1, 8, .neox, 4, 4, 10000.0, 1.0, true, 0.0));
    try expectError(error.UnsupportedRopeRebase, page_mod.rebaseRopeKeysF32(&dummy, 1, 8, .neox, 4, 4, 10000.0, 1.0, false, 1.0));
}

test "mongrelkv conformance: golden HMAC, bound provenance bundle, and all 5 negative security cases" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const vec_bytes = try readLocalFile(a, dir, "vectors.json");
    defer a.free(vec_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, vec_bytes, .{});
    defer parsed.deinit();

    const golden_json = try readLocalFile(a, dir, "security/golden_manifest.json");
    defer a.free(golden_json);
    try security.verifyManifestHmac(golden_json, "mindfall-hmac-golden-key");
    try expectError(error.ManifestHmacMismatch, security.verifyManifestHmac(golden_json, "wrong-hmac-key"));
    try expectError(error.InvalidHmacKey, security.verifyManifestHmac(golden_json, ""));

    const sec_dir = try std.fmt.allocPrint(a, "{s}/security", .{dir});
    defer a.free(sec_dir);
    const dirs = [_][]const u8{sec_dir};
    const bb = parsed.value.object.get("security").?.object.get("bound_bundle").?.object;

    var loaded = try security.loadConfinedPage(a, "bound_page.mkkv", .{
        .allowed_dirs = &dirs,
        .hmac_key = bb.get("hmac_key_utf8").?.string,
        .expected_crc32 = std.math.cast(u32, bb.get("expected_crc32").?.integer) orelse return error.InvalidJson,
        .expected_sha256_hex = bb.get("expected_page_sha256").?.string,
        .expected_system_prompt_sha256 = bb.get("expected_system_prompt_sha256").?.string,
        .expected_base_fingerprint = bb.get("expected_vo_basis_sha256").?.string,
        .expected_is_oscar_rv_folded = bb.get("expected_is_oscar_rv_folded").?.bool,
    });
    defer loaded.deinit(a);
    try testing.expect(loaded.has_manifest);
    try testing.expectEqual(@as(?bool, true), loaded.is_oscar_rv_folded);

    const local_fp = (try security.readBaseFingerprintFromDir(a, sec_dir)).?;
    try testing.expectEqualStrings(bb.get("expected_vo_basis_sha256").?.string, &local_fp.vo_basis_sha256.?);
    try testing.expectEqual(@as(?bool, true), local_fp.is_oscar_rv_folded);

    const neg_dir = try std.fmt.allocPrint(a, "{s}/negative", .{dir});
    defer a.free(neg_dir);
    const neg_dirs = [_][]const u8{neg_dir};
    try expectError(error.Crc32Mismatch, security.loadConfinedPage(a, "mkkv_corrupt_crc32.mkkv", .{
        .allowed_dirs = &neg_dirs,
        .expected_crc32 = 1280629799,
    }));

    try expectError(error.SystemPromptSha256Mismatch, security.loadConfinedPage(a, "bound_page.mkkv", .{
        .allowed_dirs = &dirs,
        .expected_system_prompt_sha256 = "0000000000000000000000000000000000000000000000000000000000000000",
    }));

    try expectError(error.BaseFingerprintMismatch, security.loadConfinedPage(a, "bound_page.mkkv", .{
        .allowed_dirs = &dirs,
        .expected_base_fingerprint = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
    }));

    // Manifest-less provenance bypass MUST fail closed for all provenance/fingerprint flags.
    const raw_copy = try a.dupe(u8, loaded.bytes);
    defer a.free(raw_copy);
    try expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_system_prompt_sha256 = bb.get("expected_system_prompt_sha256").?.string,
    }));
    try expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_base_fingerprint = bb.get("expected_vo_basis_sha256").?.string,
    }));
    try expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_model_fingerprint = "model-fp-expected",
    }));
    try expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_tokenizer_fingerprint = "tok-fp-expected",
    }));
    try expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_adapter_fingerprint = "adapter-fp-expected",
    }));
    try expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_prefix_token_sha256 = bb.get("expected_page_sha256").?.string,
    }));

    // Strict boolean checks, closed 42-key manifest schema, duplicate keys, unbound HMAC, pretty HMAC, and golden cache salt.
    try expectError(
        error.InvalidManifestJson,
        security.parseManifestJson(a, "{\"base_fingerprint\":{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"is_oscar_rv_folded\":\"false\"}}"),
    );
    try expectError(
        error.InvalidManifestJson,
        security.parseManifestJson(a, "{\"enable_thinking\":\"false\"}"),
    );
    try expectError(
        error.EnableThinkingForbidden,
        security.parseManifestJson(a, "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1]," ++
            "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000,\"valid_to_ts\":1900000000," ++
            "\"content_hash\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",\"source_byte_ranges\":[[0,1]],\"tokenizer_fingerprint\":\"tok\"," ++
            "\"token_ids\":[1],\"byte_token_map\":[[0,0]],\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\"," ++
            "\"model_fingerprint\":\"mod\",\"adapter_fingerprint\":null,\"layer_set\":[5],\"shape\":[1,1,1]," ++
            "\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\",\"position_contract\":\"rope_delta\"," ++
            "\"payload_reference\":\"p.mkkv\",\"checksum\":\"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\",\"enable_thinking\":true}"),
    );

    // Pretty-printed golden manifest HMAC MUST verify cleanly via canonical signing JSON.
    const pretty_manifest = try readLocalFile(a, dir, "security/golden_manifest_pretty.json");
    defer a.free(pretty_manifest);
    try security.verifyManifestHmac(pretty_manifest, "mindfall-hmac-golden-key");

    // Unknown field, duplicate key, and unbound HMAC manifests MUST all fail closed.
    const unk_manifest = try readLocalFile(a, dir, "security/unknown_field_manifest.json");
    defer a.free(unk_manifest);
    try expectError(error.InvalidManifestJson, security.parseManifestJson(a, unk_manifest));

    const dup_manifest = try readLocalFile(a, dir, "security/duplicate_key_manifest.json");
    defer a.free(dup_manifest);
    try expectError(error.InvalidManifestJson, security.parseManifestJson(a, dup_manifest));

    const unbound_manifest = try readLocalFile(a, dir, "security/unbound_hmac_manifest.json");
    defer a.free(unbound_manifest);
    const unbound_page_copy = try a.dupe(u8, loaded.bytes);
    defer a.free(unbound_page_copy);
    const bound_raw = try readLocalFile(a, dir, "security/bound_page.raw");
    defer a.free(bound_raw);
    try expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, unbound_page_copy, unbound_manifest, bound_raw, .{
        .hmac_key = bb.get("hmac_key_utf8").?.string,
    }));

    // Normative `spec/SECURITY.md` §5 `cache_salt_golden` exact match.
    const csg = parsed.value.object.get("security").?.object.get("cache_salt_golden").?.object;
    const csg_pages_json = csg.get("page_sha256s").?.array.items;
    const csg_pages = try a.alloc([]const u8, csg_pages_json.len);
    defer a.free(csg_pages);
    for (csg_pages_json, 0..) |pv, idx| csg_pages[idx] = pv.string;
    const computed_salt = security.computePrefixCacheIsolationSalt(
        csg.get("tenant_id").?.string,
        csg_pages,
        csg.get("system_prompt_sha256").?.string,
        csg.get("base_fingerprint").?.string,
        @intCast(csg.get("pos_offset").?.integer),
    );
    try testing.expectEqualStrings(csg.get("expected_salt").?.string, &computed_salt);
}

test "mongrelkv security: confined POSIX loader rejects empty allowlist, traversal, NUL, symlinks, and FIFOs" {
    const a = testing.allocator;
    try expectError(error.DiskLoadingDisabled, security.readFileConfined(a, &.{}, "foo.mkkv", 1024));

    var pid_buf: [64]u8 = undefined;
    const base_dir = try std.fmt.bufPrint(&pid_buf, "/tmp/sushi_mk_sec_{d}", .{std.c.getpid()});
    const base_z = try a.dupeSentinel(u8, base_dir, 0);
    defer a.free(base_z);
    _ = std.c.mkdir(base_z.ptr, 0o700);
    defer {
        const files = [_][]const u8{ "ok.mkkv", "leaf_link.mkkv", "sub_link", "sub/nested.mkkv", "pipe.fifo" };
        for (files) |f| {
            if (std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ base_dir, f }, 0)) |p| {
                _ = std.c.unlink(p.ptr);
                a.free(p);
            } else |_| {}
        }
        if (std.fmt.allocPrintSentinel(a, "{s}/sub", .{base_dir}, 0)) |p| {
            _ = std.c.rmdir(p.ptr);
            a.free(p);
        } else |_| {}
        _ = std.c.rmdir(base_z.ptr);
    }

    const ok_path = try std.fmt.allocPrintSentinel(a, "{s}/ok.mkkv", .{base_dir}, 0);
    defer a.free(ok_path);
    {
        const fd = std.c.open(ok_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        const payload = "MKKV-TEST-BYTES";
        try testing.expectEqual(@as(isize, payload.len), std.c.write(fd, payload.ptr, payload.len));
    }

    const sub_dir = try std.fmt.allocPrintSentinel(a, "{s}/sub", .{base_dir}, 0);
    defer a.free(sub_dir);
    _ = std.c.mkdir(sub_dir.ptr, 0o700);

    const nested_path = try std.fmt.allocPrintSentinel(a, "{s}/sub/nested.mkkv", .{base_dir}, 0);
    defer a.free(nested_path);
    {
        const fd = std.c.open(nested_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        const payload = "NESTED";
        try testing.expectEqual(@as(isize, payload.len), std.c.write(fd, payload.ptr, payload.len));
    }

    const leaf_link = try std.fmt.allocPrintSentinel(a, "{s}/leaf_link.mkkv", .{base_dir}, 0);
    defer a.free(leaf_link);
    _ = std.c.unlink(leaf_link.ptr);
    try testing.expectEqual(@as(c_int, 0), std.c.symlink(ok_path.ptr, leaf_link.ptr));

    const sub_link = try std.fmt.allocPrintSentinel(a, "{s}/sub_link", .{base_dir}, 0);
    defer a.free(sub_link);
    _ = std.c.unlink(sub_link.ptr);
    try testing.expectEqual(@as(c_int, 0), std.c.symlink(sub_dir.ptr, sub_link.ptr));

    const fifo_path = try std.fmt.allocPrintSentinel(a, "{s}/pipe.fifo", .{base_dir}, 0);
    defer a.free(fifo_path);
    _ = std.c.unlink(fifo_path.ptr);
    const mkfifo = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
    }.mkfifo;
    try testing.expectEqual(@as(c_int, 0), mkfifo(fifo_path.ptr, 0o600));

    const dirs = [_][]const u8{base_dir};
    const r = try security.readFileConfined(a, &dirs, "ok.mkkv", 1024);
    defer a.free(r.bytes);
    try testing.expectEqualStrings("MKKV-TEST-BYTES", r.bytes);

    try expectError(error.InvalidPath, security.readFileConfined(a, &dirs, "", 1024));
    try expectError(error.InvalidPath, security.readFileConfined(a, &dirs, "ok\x00.mkkv", 1024));
    try expectError(error.InvalidPath, security.readFileConfined(a, &dirs, "~/ok.mkkv", 1024));
    try expectError(error.PathEscapesAllowlist, security.readFileConfined(a, &dirs, "../etc/passwd", 1024));
    try expectError(error.PathEscapesAllowlist, security.readFileConfined(a, &dirs, "/etc/passwd", 1024));
    try expectError(error.PathEscapesAllowlist, security.readFileConfined(a, &dirs, "leaf_link.mkkv", 1024));
    try expectError(error.PathEscapesAllowlist, security.readFileConfined(a, &dirs, "sub_link/nested.mkkv", 1024));
    try expectError(error.PathEscapesAllowlist, security.readFileConfined(a, &dirs, "pipe.fifo", 1024));
    try expectError(error.SizeLimitExceeded, security.readFileConfined(a, &dirs, "ok.mkkv", 4));
}

test "mongrelkv security: prefix-cache isolation salt and standard spoofing escape" {
    const a = testing.allocator;
    const pages_a = [_][]const u8{"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"};
    const pages_b = [_][]const u8{"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"};

    const s1 = security.computePrefixCacheIsolationSalt("tenant-a", &pages_a, "sys1", "fp1", 0);
    const s2 = security.computePrefixCacheIsolationSalt("tenant-b", &pages_a, "sys1", "fp1", 0);
    const s3 = security.computePrefixCacheIsolationSalt("tenant-a", &pages_a, "sys1", "fp1", 64);
    const s4 = security.computePrefixCacheIsolationSalt("tenant-a", &pages_b, "sys1", "fp1", 0);
    try testing.expect(std.mem.startsWith(u8, &s1, "mongrelkv:"));
    try testing.expect(!std.mem.eql(u8, &s1, &s2));
    try testing.expect(!std.mem.eql(u8, &s1, &s3));
    try testing.expect(!std.mem.eql(u8, &s1, &s4));
    try testing.expect(security.variantFromIsolationSalt(&s1) != 0);
    try testing.expect(security.variantFromIsolationSalt(&s1) != security.variantFromIsolationSalt(&s2));

    const escaped = try security.escapeStandardCacheSalt(a, "mongrelkv:deadbeef");
    defer a.free(escaped);
    try testing.expectEqualStrings("standard:mongrelkv:deadbeef", escaped);

    const normal = try security.escapeStandardCacheSalt(a, "my-tenant-salt");
    defer a.free(normal);
    try testing.expectEqualStrings("my-tenant-salt", normal);

    try testing.expect(security.hashEscapedStandardCacheSalt(1, "mongrelkv:abc") != std.hash.Wyhash.hash(1, "mongrelkv:abc"));
    try testing.expectEqual(security.hashEscapedStandardCacheSalt(1, "plain"), std.hash.Wyhash.hash(1, "plain"));
}

test "mongrelkv hydration: sparse global-only MKKV v2 leaves SWA empty, supports RoPE/P_orig, and blocks TOCTOU" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const raw = try readLocalFile(a, dir, "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
    defer a.free(raw);
    const sha = security.computeSha256Hex(raw);
    const crc = security.computeCrc32(raw);

    var vp: security.VerifiedPage = .{
        .bytes = raw,
        .crc32 = crc,
        .sha256_hex = sha,
        .captured_token_origin = 0,
    };
    const geo = boltE4bGeometry();

    var staged = try page_mod.stageVerifiedPage(a, &vp, &geo, .{
        .pos_offset = 64,
        .tenant_id = "tenant-1",
        .strict_bolt_geometry = true,
    });
    defer staged.deinit();
    try testing.expectEqual(page_mod.PageFormat.mkkv, staged.format);
    try testing.expectEqual(@as(u16, 2), staged.version);
    try testing.expectEqual(@as(u32, 4), staged.n_tokens);
    try testing.expectEqual(@as(u32, 64), staged.pos_offset);
    try testing.expect(staged.sparse_swa_compacted);
    try testing.expectEqual(@as(usize, 4), staged.kv_layers.len);

    var staged0 = try page_mod.stageVerifiedPage(a, &vp, &geo, .{
        .pos_offset = 0,
        .tenant_id = "tenant-1",
        .strict_bolt_geometry = true,
    });
    defer staged0.deinit();

    var cache = try mongrelkv.CpuReferenceCache.init(a, 24);
    defer cache.deinit();

    try expectError(error.ToctouMismatch, cache.hydrateAtomic(&staged0, &sha, crc ^ 1));
    try testing.expectEqual(@as(u32, 0), cache.step);
    try testing.expect(!cache.layers[5].initialized);

    try cache.hydrateAtomic(&staged0, &sha, crc);
    try testing.expectEqual(@as(u32, 4), cache.step);
    const globals = [_]usize{ 5, 11, 17, 23 };
    for (0..24) |li| {
        const is_g = for (globals) |g| {
            if (g == li) break true;
        } else false;
        if (is_g) {
            try testing.expect(cache.layers[li].initialized);
            try testing.expectEqual(@as(u32, 4), cache.layers[li].offset);
        } else {
            try testing.expect(!cache.layers[li].initialized);
            try testing.expectEqual(@as(u32, 0), cache.layers[li].offset);
            try testing.expectEqual(@as(usize, 0), cache.layers[li].k_thd.items.len);
        }
    }

    // Incomplete global coverage (4-global-layer page on 42-layer / 7-global geometry) MUST fail closed.
    var geo_42 = geo;
    geo_42.num_hidden_layers = 42;
    try expectError(error.GeometryMismatch, page_mod.stageVerifiedPage(a, &vp, &geo_42, .{}));

    // Partial SWA coverage (`fa_plus_22`: 4 globals + 1 SWA layer) stages cleanly at pos_offset=0
    // with `sparse_swa_compacted=true` and fails closed on non-zero `pos_offset` (local SWA present).
    const raw_partial_swa = try readLocalFile(a, dir, "positive/mkkv_v1_fa_plus_22_int4.mkkv");
    defer a.free(raw_partial_swa);
    var vp_partial_swa: security.VerifiedPage = .{
        .bytes = raw_partial_swa,
        .crc32 = security.computeCrc32(raw_partial_swa),
        .sha256_hex = security.computeSha256Hex(raw_partial_swa),
    };
    try expectError(error.UnsupportedRopeRebase, page_mod.stageVerifiedPage(a, &vp_partial_swa, &geo, .{ .pos_offset = 4 }));
    var staged_partial_swa = try page_mod.stageVerifiedPage(a, &vp_partial_swa, &geo, .{});
    defer staged_partial_swa.deinit();
    try testing.expectEqual(@as(usize, 5), staged_partial_swa.kv_layers.len);
    try testing.expect(staged_partial_swa.sparse_swa_compacted);

    // Full 24-layer page (all 4 globals + all 20 SWA) stages cleanly at pos_offset=0, P_orig=0,
    // and fails closed with UnsupportedRopeRebase on non-zero delta_pos.
    {
        const k0 = [_]f32{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 };
        const v0 = [_]f32{ 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1 };
        var layers_in: [24]mk.mk_mkkv_layer_input_t = undefined;
        for (0..24) |li| {
            const is_g: u8 = if ((li % 6) == 5) 1 else 0;
            layers_in[li] = .{
                .layer_id = @intCast(li),
                .is_global = is_g,
                .head_dim = 4,
                .quant = mk.MK_MKKV_QUANT_BF16,
                .k_f32 = &k0,
                .v_f32 = &v0,
            };
        }
        var raw_ptr: ?[*]u8 = null;
        var raw_len: usize = 0;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_encode_v1(mk.MK_SCOPE_FULL_0_23, mk.MK_MKKV_QUANT_BF16, 1, 2, &layers_in, layers_in.len, 0, &raw_ptr, &raw_len));
        defer mk.mk_free(raw_ptr);
        const raw_full = raw_ptr.?[0..raw_len];
        var geo_24_tiny = geo;
        geo_24_tiny.head_dim = 4;
        geo_24_tiny.global_head_dim = 4;
        var vp_full: security.VerifiedPage = .{
            .bytes = raw_full,
            .crc32 = security.computeCrc32(raw_full),
            .sha256_hex = security.computeSha256Hex(raw_full),
        };
        var staged_full = try page_mod.stageVerifiedPage(a, &vp_full, &geo_24_tiny, .{});
        defer staged_full.deinit();
        try testing.expect(!staged_full.sparse_swa_compacted);
        try testing.expectEqual(@as(usize, 24), staged_full.kv_layers.len);
        try expectError(error.UnsupportedRopeRebase, page_mod.stageVerifiedPage(a, &vp_full, &geo_24_tiny, .{ .pos_offset = 16 }));
        vp_full.captured_token_origin = 64;
        try expectError(error.UnsupportedRopeRebase, page_mod.stageVerifiedPage(a, &vp_full, &geo_24_tiny, .{ .pos_offset = 0 }));
    }

    // P_orig = 64: pos_offset = 64 => delta_pos = 0 (bit-exact unrotated); pos_offset = 0 => delta_pos = -64 (rotated).
    var vp_orig64 = vp;
    vp_orig64.captured_token_origin = 64;
    var staged_same = try page_mod.stageVerifiedPage(a, &vp_orig64, &geo, .{
        .pos_offset = 64,
        .tenant_id = "tenant-1",
        .strict_bolt_geometry = true,
    });
    defer staged_same.deinit();
    try testing.expectEqualSlices(f32, staged0.kv_layers[0].k_thd.f32, staged_same.kv_layers[0].k_thd.f32);

    var staged_neg = try page_mod.stageVerifiedPage(a, &vp_orig64, &geo, .{
        .pos_offset = 0,
        .tenant_id = "tenant-1",
        .strict_bolt_geometry = true,
    });
    defer staged_neg.deinit();
    try testing.expect(!std.mem.eql(f32, staged0.kv_layers[0].k_thd.f32, staged_neg.kv_layers[0].k_thd.f32));
}

test "mongrelkv hydration: circular QSA ring linearization and exact PLE ngram tail extraction" {
    const a = testing.allocator;
    var ring: [64 * 2]f32 = undefined;
    for (0..64) |s| {
        ring[s * 2] = @floatFromInt(s);
        ring[s * 2 + 1] = @as(f32, @floatFromInt(s)) + 0.5;
    }

    const lin10 = try page_mod.linearizeCircularQsaRing(a, &ring, 2, 10, 32);
    defer a.free(lin10.data);
    try testing.expectEqual(@as(u32, 10), lin10.rows);
    try testing.expectEqual(@as(f32, 8.0), lin10.data[8 * 2]);
    try testing.expectEqual(@as(f32, 9.0), lin10.data[9 * 2]);

    const lin65 = try page_mod.linearizeCircularQsaRing(a, &ring, 2, 65, 32);
    defer a.free(lin65.data);
    try testing.expectEqual(@as(u32, 32), lin65.rows);
    try testing.expectEqual(@as(f32, 33.0), lin65.data[0]);
    try testing.expectEqual(@as(f32, 63.0), lin65.data[30 * 2]);
    try testing.expectEqual(@as(f32, 0.0), lin65.data[31 * 2]);
    try testing.expectEqual(@as(f32, 0.5), lin65.data[31 * 2 + 1]);

    const short_hist = [_]i32{42};
    const p_short = page_mod.extractPlePrevTail(&short_hist, 3, 248044);
    try testing.expectEqualSlices(u32, &.{ 248044, 42 }, p_short[0..2]);

    var long_hist: [100]i32 = undefined;
    for (0..100) |idx| long_hist[idx] = @intCast(idx);
    const p_long = page_mod.extractPlePrevTail(&long_hist, 3, 248044);
    try testing.expectEqualSlices(u32, &.{ 98, 99 }, p_long[0..2]);
}

test "mongrelkv hydration: MHSP v2 hydrates on hybrid GDN+QSA architecture and CHSP v2 fails closed on unsupported architectures" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const gemma_geo = boltE4bGeometry();
    const hybrid_geo: mongrelkv.ModelGeometry = .{ .arch = .hybrid_mhsp, .model_type = "hybrid_mhsp" };
    const other_geo: mongrelkv.ModelGeometry = .{ .arch = .other, .model_type = "other_arch" };

    // 1. MHSP v2 Int8Group32: succeeds on hybrid_mhsp, fails closed on non-hybrid architectures.
    const mhsp_raw = try readLocalFile(a, dir, "positive/mhsp_v2_int8_g32.mhsp");
    defer a.free(mhsp_raw);
    const mhsp_sha = security.computeSha256Hex(mhsp_raw);
    const mhsp_crc = security.computeCrc32(mhsp_raw);
    var mhsp_vp: security.VerifiedPage = .{ .bytes = mhsp_raw, .crc32 = mhsp_crc, .sha256_hex = mhsp_sha };

    try expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &mhsp_vp, &gemma_geo, .{}));
    try expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &mhsp_vp, &other_geo, .{}));
    try expectError(error.UnsupportedPosOffset, page_mod.stageVerifiedPage(a, &mhsp_vp, &hybrid_geo, .{ .pos_offset = 4 }));

    var mhsp_staged = try page_mod.stageVerifiedPage(a, &mhsp_vp, &hybrid_geo, .{});
    defer mhsp_staged.deinit();
    try testing.expectEqual(page_mod.PageFormat.mhsp, mhsp_staged.format);
    try testing.expectEqual(@as(u16, 2), mhsp_staged.version);
    try testing.expectEqual(@as(u32, 4), mhsp_staged.n_tokens);
    try testing.expectEqual(@as(usize, 1), mhsp_staged.kv_layers.len);
    try testing.expectEqual(@as(usize, 1), mhsp_staged.recurrent_layers.len);
    try testing.expect(mhsp_staged.ple_conv_f32.len > 0);

    var qcache = try mongrelkv.CpuReferenceCache.init(a, 4);
    defer qcache.deinit();
    try qcache.hydrateAtomic(&mhsp_staged, &mhsp_sha, mhsp_crc);
    try testing.expectEqual(@as(u32, 4), qcache.step);

    // 2. CHSP v2 Int8Group32: validated via mongrelkv.h and fails closed with UnsupportedArchitecture on NanoAttention models.
    const chsp_raw = try readLocalFile(a, dir, "positive/chsp_v2_int8_g32.chsp");
    defer a.free(chsp_raw);
    var chsp_vp: security.VerifiedPage = .{
        .bytes = chsp_raw,
        .crc32 = security.computeCrc32(chsp_raw),
        .sha256_hex = security.computeSha256Hex(chsp_raw),
    };
    try expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &chsp_vp, &gemma_geo, .{}));
    try expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &chsp_vp, &hybrid_geo, .{}));
    try expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &chsp_vp, &other_geo, .{}));
}

test "mongrelkv server API validation: fail-closed HTTP 400 on disabled dir, invalid pages, provenance/thinking, and zero overhead when disabled" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const geo = boltE4bGeometry();
    const req_mod = mongrelkv.request;

    // 1. Standard request: zero-overhead bypass (`hasAnyField == false`).
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .{});
        defer p.deinit();
        try testing.expect(!req_mod.hasAnyField(p.value.object));
        var prep: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(req_mod.prepareForRequest(a, p.value.object, null, &geo, null, false, false, &prep) == null);
        try testing.expect(prep == null);
    }

    // 2. Disk loading disabled by default -> HTTP 400.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"bound_page.mkkv\"}", .{});
        defer p.deinit();
        try testing.expect(req_mod.hasAnyField(p.value.object));
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, null, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
        try testing.expect(prep == null);
    }

    const sec_dir = try std.fmt.allocPrint(a, "{s}/security", .{dir});
    defer a.free(sec_dir);
    const neg_dir = try std.fmt.allocPrint(a, "{s}/negative", .{dir});
    defer a.free(neg_dir);
    const pos_dir = try std.fmt.allocPrint(a, "{s}/positive", .{dir});
    defer a.free(pos_dir);
    const allowed = [_][]const u8{ sec_dir, pos_dir, neg_dir };
    const key_copy = try a.dupe(u8, "mongrelkv-conformance-bundle-key");
    defer a.free(key_copy);
    const lcfg: mongrelkv.LaunchConfig = .{
        .arena = .init(a),
        .allowed_dirs = &allowed,
        .hmac_key = key_copy,
        .allow_inline_pages = false,
    };

    // 3. Inline base64 disabled by default -> HTTP 400.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page_b64\":\"TUtLVg==\"}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &lcfg, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
    }

    // 4. Path traversal, corrupt page, mismatched arch, and ALL active/malformed thinking/reasoning/effort/budget controls -> HTTP 400.
    const no_hmac_cfg: mongrelkv.LaunchConfig = .{ .arena = .init(a), .allowed_dirs = &allowed };
    const bad_bodies = [_][]const u8{
        "{\"mongrel_kv_page\":\"../negative/bad_magic.bin\"}",
        "{\"mongrel_kv_page\":\"mkkv_nan_bf16.mkkv\"}",
        "{\"mongrel_kv_page\":\"mhsp_v2_int8_g32.mhsp\"}",
        "{\"mongrel_kv_page\":\"chsp_v2_int8_g32.chsp\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"enable_thinking\":true}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"enable_thinking\":\"false\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":{\"enable_thinking\":true}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":{\"preserve_thinking\":true}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":{\"thinking\":{\"type\":\"enabled\"}}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":{\"effort\":\"high\"}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":{\"thinking_budget\":128}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":\"bad\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking\":{}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking\":\"enabled\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking\":{\"type\":\"enabled\"}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking\":{\"type\":\"adaptive\"}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking\":{\"type\":\"disabled\",\"budget_tokens\":2048}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking\":{\"type\":\"disabled\",\"enabled\":true}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"output_config\":{\"effort\":\"high\"}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"output_config\":\"bad\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning_effort\":\"high\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"effort\":\"high\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning\":{\"enabled\":true}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning\":{\"effort\":\"medium\"}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning\":{\"budget_tokens\":256}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning\":{\"max_tokens\":256}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning\":\"bad\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning_budget_tokens\":128}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning_budget\":128}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking_budget\":128}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking_budget_tokens\":128}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"max_thinking_tokens\":128}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"budget_tokens\":128}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"mongrel_kv_manifest_json\":\"{}\"}",
    };
    for (bad_bodies) |body| {
        const p = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &no_hmac_cfg, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
        try testing.expect(prep == null);
    }

    // Multimodal is rejected unconditionally (both pos_offset == 0 and pos_offset > 0) -> HTTP 400.
    for ([_][]const u8{
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"mongrel_kv_pos_offset\":0}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"mongrel_kv_pos_offset\":16}",
    }) |mbody| {
        const p = try std.json.parseFromSlice(std.json.Value, a, mbody, .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &no_hmac_cfg, &geo, null, true, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
    }

    // Bound bundle with wrong chat system prompt -> HTTP 400.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"bound_page.mkkv\",\"messages\":[{\"role\":\"system\",\"content\":\"wrong\"},{\"role\":\"user\",\"content\":\"q\"}]}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &lcfg, &geo, sec_dir, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
    }

    // Raw completions (`is_completions = true` OR no `messages`/`system`/`instructions`) MUST fail closed
    // whenever `system_prompt_sha256` is bound (even when equal to `sha256("")`).
    {
        var pid_buf: [64]u8 = undefined;
        const comp_dir = try std.fmt.bufPrint(&pid_buf, "/tmp/nano_mk_comp_{d}", .{std.c.getpid()});
        const comp_dir_z = try a.dupeSentinel(u8, comp_dir, 0);
        defer a.free(comp_dir_z);
        _ = std.c.mkdir(comp_dir_z.ptr, 0o700);
        const page_dst = try std.fmt.allocPrintSentinel(a, "{s}/empty_sys.mkkv", .{comp_dir}, 0);
        defer a.free(page_dst);
        const raw_dst = try std.fmt.allocPrintSentinel(a, "{s}/empty_sys.raw", .{comp_dir}, 0);
        defer a.free(raw_dst);
        const mf_dst = try std.fmt.allocPrintSentinel(a, "{s}/empty_sys.manifest.json", .{comp_dir}, 0);
        defer a.free(mf_dst);
        defer {
            _ = std.c.unlink(page_dst.ptr);
            _ = std.c.unlink(raw_dst.ptr);
            _ = std.c.unlink(mf_dst.ptr);
            _ = std.c.rmdir(comp_dir_z.ptr);
        }

        const page_bytes = try readLocalFile(a, dir, "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
        defer a.free(page_bytes);
        {
            const fd = std.c.open(page_dst.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
            try testing.expect(fd >= 0);
            defer _ = std.c.close(fd);
            try testing.expectEqual(@as(isize, @intCast(page_bytes.len)), std.c.write(fd, page_bytes.ptr, page_bytes.len));
        }
        const raw_txt = "empty-sys-raw";
        {
            const fd = std.c.open(raw_dst.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
            try testing.expect(fd >= 0);
            defer _ = std.c.close(fd);
            try testing.expectEqual(@as(isize, @intCast(raw_txt.len)), std.c.write(fd, raw_txt.ptr, raw_txt.len));
        }
        const empty_sha = security.computeSha256Hex("");
        const raw_sha = security.computeSha256Hex(raw_txt);
        const comb_hex = try security.computeCombinedChecksumHex(raw_txt, page_bytes);
        const mf_json = try std.fmt.allocPrint(
            a,
            "{{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1]," ++
                "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000,\"valid_to_ts\":1900000000," ++
                "\"content_hash\":\"{s}\",\"source_byte_ranges\":[[0,1]],\"tokenizer_fingerprint\":\"tok\"," ++
                "\"token_ids\":[1],\"byte_token_map\":[[0,0]],\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\"," ++
                "\"model_fingerprint\":\"mod\",\"adapter_fingerprint\":null,\"layer_set\":[5,11,17,23],\"shape\":[1,1,1]," ++
                "\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\",\"position_contract\":\"rope_delta\"," ++
                "\"payload_reference\":\"empty_sys.mkkv\",\"checksum\":\"{s}\",\"enable_thinking\":false," ++
                "\"system_prompt_sha256\":\"{s}\"}}",
            .{ raw_sha, comb_hex, empty_sha },
        );
        defer a.free(mf_json);
        {
            const fd = std.c.open(mf_dst.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
            try testing.expect(fd >= 0);
            defer _ = std.c.close(fd);
            try testing.expectEqual(@as(isize, @intCast(mf_json.len)), std.c.write(fd, mf_json.ptr, mf_json.len));
        }

        const comp_dirs = [_][]const u8{comp_dir};
        const comp_cfg: mongrelkv.LaunchConfig = .{ .arena = .init(a), .allowed_dirs = &comp_dirs };
        const p_chat = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"empty_sys.mkkv\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .{});
        defer p_chat.deinit();
        var prep_chat: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(req_mod.prepareForRequest(a, p_chat.value.object, &comp_cfg, &geo, null, false, false, &prep_chat) == null);
        try testing.expect(prep_chat != null);
        prep_chat.?.deinit();

        const p_comp = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"empty_sys.mkkv\",\"prompt\":\"arbitrary prefix\"}", .{});
        defer p_comp.deinit();
        var prep_comp: ?*mongrelkv.PreparedRequest = null;
        const rej1 = req_mod.prepareForRequest(a, p_comp.value.object, &comp_cfg, &geo, null, false, false, &prep_comp) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej1.code);
        const rej2 = req_mod.prepareForRequest(a, p_comp.value.object, &comp_cfg, &geo, null, false, true, &prep_comp) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej2.code);
    }

    // Unsigned inline manifest rejected when server has no HMAC key; oversized inline manifest rejected.
    {
        const page_bytes = try readLocalFile(a, dir, "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
        defer a.free(page_bytes);
        const enc_len = std.base64.standard.Encoder.calcSize(page_bytes.len);
        const b64_buf = try a.alloc(u8, enc_len);
        defer a.free(b64_buf);
        _ = std.base64.standard.Encoder.encode(b64_buf, page_bytes);
        const forged_sys_sha = security.computeSha256Hex("trusted system");
        const forged_manifest = try std.fmt.allocPrint(a, "{{\"system_prompt_sha256\":\"{s}\"}}", .{forged_sys_sha});
        defer a.free(forged_manifest);

        try expectError(error.UnsignedClientManifest, security.loadInlinePageBase64(a, b64_buf, forged_manifest, null, .{
            .allow_inline_pages = true,
            .expected_system_prompt_sha256 = &forged_sys_sha,
        }));
        try expectError(error.SizeLimitExceeded, security.loadInlinePageBase64(a, b64_buf, forged_manifest, null, .{
            .allow_inline_pages = true,
            .max_manifest_bytes = 8,
            .hmac_key = "some-key",
        }));
    }

    // Malformed / non-text system prompt blocks fail closed.
    {
        const malformed_bodies = [_][]const u8{
            "{\"system\":[{\"type\":\"text\",\"text\":\"ok\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AA==\"}}]}",
            "{\"system\":123}",
            "{\"instructions\":[\"bad\"]}",
            "{\"messages\":[{\"role\":\"system\",\"content\":[{\"type\":\"input_file\",\"file_id\":\"f1\"}]}]}",
        };
        for (malformed_bodies) |body| {
            const p = try std.json.parseFromSlice(std.json.Value, a, body, .{});
            defer p.deinit();
            try expectError(error.MalformedSystemPrompt, req_mod.extractEffectiveSystemPrompt(a, p.value.object));
        }
    }

    // Hybrid envelope fingerprint verification (positive + negative via mongrelkv.h).
    {
        const mhsp_raw = try readLocalFile(a, dir, "positive/mhsp_v2_int8_g32.mhsp");
        defer a.free(mhsp_raw);
        var env: mk.mk_hybrid_envelope_t = undefined;
        try testing.expectEqual(mk.MK_OK, mk.mk_hybrid_envelope_decode(mhsp_raw.ptr, mhsp_raw.len, &env));

        var vp: security.VerifiedPage = .{
            .bytes = mhsp_raw,
            .crc32 = security.computeCrc32(mhsp_raw),
            .sha256_hex = security.computeSha256Hex(mhsp_raw),
        };
        const hybrid_geo: mongrelkv.ModelGeometry = .{ .arch = .hybrid_mhsp, .model_type = "hybrid_mhsp" };

        var ok_staged = try page_mod.stageVerifiedPage(a, &vp, &hybrid_geo, .{
            .expected_model_fp = env.model_fingerprint,
            .expected_tokenizer_fp = env.tokenizer_fingerprint,
            .expected_adapter_fp = env.adapter_fingerprint,
            .expected_prefix_token_sha256 = env.prefix_token_sha256,
        });
        defer ok_staged.deinit();

        var bad_model = env.model_fingerprint;
        bad_model[0] ^= 0xff;
        try expectError(error.HybridFingerprintMismatch, page_mod.stageVerifiedPage(a, &vp, &hybrid_geo, .{
            .expected_model_fp = bad_model,
            .expected_tokenizer_fp = env.tokenizer_fingerprint,
        }));
    }

    // Valid sparse global-only MKKV v2 page with pos_offset = 64 stages cleanly with non-zero isolation salt.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"mongrel_kv_pos_offset\":64,\"mongrel_kv_tenant_id\":\"tenant-a\"}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(req_mod.prepareForRequest(a, p.value.object, &no_hmac_cfg, &geo, null, false, false, &prep) == null);
        try testing.expect(prep != null);
        defer prep.?.deinit();
        try testing.expectEqual(@as(u32, 64), prep.?.staged.pos_offset);
        try testing.expectEqual(@as(u32, 4), prep.?.staged.n_tokens);
        try testing.expect(prep.?.staged.sparse_swa_compacted);
        try testing.expect(prep.?.staged.cache_variant != 0);
        try testing.expect(std.mem.startsWith(u8, &prep.?.staged.isolation_salt, "mongrelkv:"));
    }
}

test "mongrelkv non-Bolt pure full-attention full_0_23 and Bolt fa_plus_22 staging + confined bundle" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    // 1. Non-Bolt 24-layer pure full-attention model (`has_sliding_window = false`, all layers `.full`, D=64)
    //    MUST accept canonical `full_0_23` MKKV v2 with ZERO hardcoded Bolt `{5,11,17,23}` breakage!
    const n_tokens: u32 = 2;
    const n_kv_heads: u16 = 2;
    const head_dim: u16 = 64;
    const elems: usize = @as(usize, n_tokens) * n_kv_heads * head_dim;
    const k_vals = try a.alloc(f32, elems);
    defer a.free(k_vals);
    const v_vals = try a.alloc(f32, elems);
    defer a.free(v_vals);
    for (0..elems) |i| {
        k_vals[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.125;
        v_vals[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.125;
    }
    var inputs: [24]mk.mk_mkkv_layer_input_t = undefined;
    for (0..24) |li| {
        const lid: u16 = @intCast(li);
        inputs[li] = .{
            .layer_id = lid,
            .head_dim = head_dim,
            .is_global = @intCast(mk.mk_mkkv_is_global_layer(lid)),
            .quant = mk.MK_MKKV_QUANT_BF16,
            .k_f32 = k_vals.ptr,
            .v_f32 = v_vals.ptr,
        };
    }
    var enc_ptr: [*c]u8 = null;
    var enc_len: usize = 0;
    try testing.expectEqual(mk.MK_OK, mk.mk_mkkv_encode_v2(
        mk.MK_SCOPE_FULL_0_23,
        n_tokens,
        n_kv_heads,
        &inputs,
        24,
        0,
        &enc_ptr,
        &enc_len,
    ));
    defer mk.mk_free(enc_ptr);
    const wire = enc_ptr[0..enc_len];

    var pure_full_layers: [24]mongrelkv.LayerSpec = undefined;
    for (0..24) |li| {
        pure_full_layers[li] = .{
            .kind = .full,
            .head_dim = head_dim,
            .n_kv_heads = n_kv_heads,
            .rope_dim = head_dim,
            .rope_base = 1_000_000.0,
            .rope_style = .neox,
        };
    }
    const pure_full_geo: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .model_type = "nanbeige",
        .num_hidden_layers = 24,
        .max_context = 4096,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .has_sliding_window = false,
        .layers = &pure_full_layers,
    };
    var vp: security.VerifiedPage = .{
        .bytes = wire,
        .crc32 = security.computeCrc32(wire),
        .sha256_hex = security.computeSha256Hex(wire),
    };
    var staged_full = try page_mod.stageVerifiedPage(a, &vp, &pure_full_geo, .{ .pos_offset = 4 });
    defer staged_full.deinit();
    try testing.expectEqual(@as(usize, 24), staged_full.kv_layers.len);
    try testing.expect(!staged_full.sparse_swa_compacted);
    for (staged_full.kv_layers) |l| try testing.expect(l.is_global);

    // 2. Bolt `fa_plus_22` (4 global + 1 SWA layer 22) stages cleanly at pos_offset=0 with
    //    `sparse_swa_compacted=true` and fails closed on non-zero `pos_offset`!
    const fa22_raw = try readLocalFile(a, dir, "positive/mkkv_v1_fa_plus_22_int4.mkkv");
    defer a.free(fa22_raw);
    const bolt_geo = boltE4bGeometry();
    var vp22: security.VerifiedPage = .{
        .bytes = fa22_raw,
        .crc32 = security.computeCrc32(fa22_raw),
        .sha256_hex = security.computeSha256Hex(fa22_raw),
    };
    try expectError(error.UnsupportedRopeRebase, page_mod.stageVerifiedPage(a, &vp22, &bolt_geo, .{ .pos_offset = 4 }));
    var staged22 = try page_mod.stageVerifiedPage(a, &vp22, &bolt_geo, .{ .pos_offset = 0 });
    defer staged22.deinit();
    try testing.expectEqual(@as(usize, 5), staged22.kv_layers.len);
    try testing.expect(staged22.sparse_swa_compacted);

    // 3. Canonical 42-key Mindfall hybrid manifest (`manifest_schema`, `ordered_revisions`, `n_pos`, `tmax`,
    //    `separator`, `family`, `question_sha256`, `rank0_chunk_id`, `constituent_memory_ids`) +
    //    hybrid MHSP envelope <-> manifest cross-check (`bpol.is_hybrid_page = 1`).
    {
        const mhsp_raw = try readLocalFile(a, dir, "positive/mhsp_v1.mhsp");
        defer a.free(mhsp_raw);
        const raw_txt = "hybrid-nano-raw";
        const raw_sha = security.computeSha256Hex(raw_txt);
        const comb_hex = try security.computeCombinedChecksumHex(raw_txt, mhsp_raw);
        const mfp = "1112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f30";
        const tfp = "22232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f4041";
        const afp = "333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152";
        const psha = "a63d1c7c4e13a50a775009d430fbd9b87ac07fc27f933dac9395da814ce64a5a";

        const ok_mf = try std.fmt.allocPrint(
            a,
            "{{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1]," ++
                "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000,\"valid_to_ts\":1900000000," ++
                "\"content_hash\":\"{s}\",\"source_byte_ranges\":[[0,1]],\"tokenizer_fingerprint\":\"{s}\"," ++
                "\"token_ids\":[1],\"byte_token_map\":[[0,0]],\"embedder_fingerprint\":\"none\",\"representation_kind\":\"qwen4_hybrid_state\"," ++
                "\"model_fingerprint\":\"{s}\",\"adapter_fingerprint\":\"{s}\",\"layer_set\":[0,1],\"shape\":[1,1,1]," ++
                "\"dtype\":\"f16\",\"quantization\":\"fp32\",\"position_contract\":\"hybrid_prefix_v1\"," ++
                "\"payload_reference\":\"mhsp_v1.mhsp\",\"checksum\":\"{s}\",\"manifest_schema\":2,\"ordered_revisions\":[]," ++
                "\"prefix_token_sha256\":\"{s}\",\"n_pos\":4,\"tmax\":64,\"enable_thinking\":false,\"separator\":\"\\n\"," ++
                "\"family\":\"qwen4\",\"question_sha256\":null,\"rank0_chunk_id\":\"c0\",\"constituent_memory_ids\":[1]," ++
                "\"captured_token_origin\":0}}",
            .{ raw_sha, tfp, mfp, afp, comb_hex, psha },
        );
        defer a.free(ok_mf);

        try security.parseManifestJson(a, ok_mf);
        const page_ok = try a.dupe(u8, mhsp_raw);
        var vp_ok = try security.verifyPageAndManifest(a, page_ok, ok_mf, raw_txt, .{});
        defer vp_ok.deinit(a);
        try testing.expect(vp_ok.has_manifest);

        // Mismatched n_pos MUST fail closed via hybrid envelope cross-check.
        const bad_npos = try std.mem.replaceOwned(u8, a, ok_mf, "\"n_pos\":4", "\"n_pos\":99");
        defer a.free(bad_npos);
        const p_bad1 = try a.dupe(u8, mhsp_raw);
        defer a.free(p_bad1);
        try expectError(error.HybridFingerprintMismatch, security.verifyPageAndManifest(a, p_bad1, bad_npos, raw_txt, .{}));

        // Mismatched family MUST fail closed.
        const bad_fam = try std.mem.replaceOwned(u8, a, ok_mf, "\"family\":\"qwen4\"", "\"family\":\"cascade\"");
        defer a.free(bad_fam);
        const p_bad2 = try a.dupe(u8, mhsp_raw);
        defer a.free(p_bad2);
        try expectError(error.HybridFingerprintMismatch, security.verifyPageAndManifest(a, p_bad2, bad_fam, raw_txt, .{}));

        // Mismatched model_fingerprint MUST fail closed.
        const bad_mfp = try std.mem.replaceOwned(u8, a, ok_mf, mfp, "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff");
        defer a.free(bad_mfp);
        const p_bad3 = try a.dupe(u8, mhsp_raw);
        defer a.free(p_bad3);
        try expectError(error.HybridFingerprintMismatch, security.verifyPageAndManifest(a, p_bad3, bad_mfp, raw_txt, .{}));

        // Non-zero captured_token_origin MUST fail closed on hybrid page.
        const bad_orig = try std.mem.replaceOwned(u8, a, ok_mf, "\"captured_token_origin\":0", "\"captured_token_origin\":8");
        defer a.free(bad_orig);
        const p_bad4 = try a.dupe(u8, mhsp_raw);
        defer a.free(p_bad4);
        try expectError(error.HybridFingerprintMismatch, security.verifyPageAndManifest(a, p_bad4, bad_orig, raw_txt, .{}));
    }

    // 4. Pass 2 regressions: top-level preserve_thinking, empty reasoning {},
    //    nested chat_template_kwargs.{reasoning,output_config}, and negative budgets fail closed.
    {
        const bolt_geo_p2 = boltE4bGeometry();
        const cases = [_][]const u8{
            "{\"mongrel_kv_page\":\"a.mkkv\",\"preserve_thinking\":true}",
            "{\"mongrel_kv_page\":\"a.mkkv\",\"reasoning\":{}}",
            "{\"mongrel_kv_page\":\"a.mkkv\",\"thinking_budget\":-1}",
            "{\"mongrel_kv_page\":\"a.mkkv\",\"budget_tokens\":-1}",
            "{\"mongrel_kv_page\":\"a.mkkv\",\"chat_template_kwargs\":{\"reasoning\":{}}}",
            "{\"mongrel_kv_page\":\"a.mkkv\",\"chat_template_kwargs\":{\"reasoning\":{\"enabled\":true}}}",
            "{\"mongrel_kv_page\":\"a.mkkv\",\"chat_template_kwargs\":{\"reasoning\":{\"effort\":\"high\"}}}",
            "{\"mongrel_kv_page\":\"a.mkkv\",\"chat_template_kwargs\":{\"output_config\":{\"effort\":\"medium\"}}}",
            "{\"mongrel_kv_page\":\"a.mkkv\",\"chat_template_kwargs\":{\"output_config\":\"high\"}}",
        };
        for (cases) |json_body| {
            const parsed = try std.json.parseFromSlice(std.json.Value, a, json_body, .{});
            defer parsed.deinit();
            var prep: ?*mongrelkv.request.PreparedRequest = null;
            const rej = mongrelkv.request.prepareForRequest(a, parsed.value.object, null, &bolt_geo_p2, null, false, false, &prep);
            try testing.expect(rej != null);
            try testing.expect(prep == null);
        }
    }

    // 5. Long tenant_id (> 8192 bytes) MUST NOT silently truncate or collapse distinct isolation salts.
    {
        const long_a = try a.alloc(u8, 9000);
        defer a.free(long_a);
        @memset(long_a, 'a');
        const long_b = try a.alloc(u8, 9000);
        defer a.free(long_b);
        @memset(long_b, 'b');
        const psha = [_][]const u8{"99fa206f7fbf42d3295463ea38b1cf5718bf473bd01eb88b2a16c18ae519b746"};
        const sa = security.computePrefixCacheIsolationSalt(long_a, &psha, null, null, 0);
        const sb = security.computePrefixCacheIsolationSalt(long_b, &psha, null, null, 0);
        const se = security.computePrefixCacheIsolationSalt("", &psha, null, null, 0);
        try testing.expect(!std.mem.eql(u8, &sa, &sb));
        try testing.expect(!std.mem.eql(u8, &sa, &se));
    }

    // 6. Missing file in confined loader reports FileReadFailed (not PathEscapesAllowlist).
    {
        const dirs = [_][]const u8{dir};
        try expectError(error.FileReadFailed, security.readFileConfined(a, &dirs, "definitely_missing_page.mkkv", 1024));
    }
}

// ============================================================================
// Bit-Exact Parity vs Canonical `<mongrelkv.h>` FP32 Reference & Negative Tests
// ============================================================================

fn refMkkvCompare(
    a: std.mem.Allocator,
    wire: []const u8,
    geo: *const mongrelkv.ModelGeometry,
    pos_offset: u32,
    captured_origin: u32,
    target_dtype: mongrelkv.KvTargetDtype,
) !void {
    // 1. Canonical `<mongrelkv.h>` FP32 reference decode + RoPE rebase.
    var parsed: mk.mk_mkkv_page_t = undefined;
    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_parse(wire.ptr, wire.len, 0, &parsed));
    defer mk.mk_mkkv_page_free(&parsed);

    const delta_pos: i64 = @as(i64, pos_offset) - @as(i64, captured_origin);

    // 2. Fast direct `[T, H, D]` path under test.
    var vp: security.VerifiedPage = .{
        .bytes = @constCast(wire),
        .crc32 = security.computeCrc32(wire),
        .sha256_hex = security.computeSha256Hex(wire),
        .captured_token_origin = captured_origin,
    };
    var staged = try page_mod.stageVerifiedPage(a, &vp, geo, .{
        .pos_offset = pos_offset,
        .kv_dtype_override = target_dtype,
    });
    defer staged.deinit();

    try testing.expectEqual(@as(usize, parsed.n_layers), staged.kv_layers.len);
    const n_tokens: usize = parsed.n_tokens;
    const n_kv_heads: usize = parsed.n_kv_heads;

    for (0..parsed.n_layers) |li| {
        const cl = parsed.layers[li];
        const sl = staged.kv_layers[li];
        try testing.expectEqual(@as(u32, cl.layer_id), sl.layer_id);
        try testing.expectEqual(target_dtype, sl.dtype());
        const hd: usize = cl.head_dim;
        const elems = n_tokens * n_kv_heads * hd;

        const ref_k = try a.alloc(f32, elems);
        defer a.free(ref_k);
        const ref_v = try a.alloc(f32, elems);
        defer a.free(ref_v);
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_dequantize_layer(&parsed, li, ref_k.ptr, ref_v.ptr, elems));

        if (delta_pos != 0) {
            const spec = geo.layerSpec(cl.layer_id);
            try page_mod.rebaseRopeKeysF32(
                ref_k,
                n_tokens * n_kv_heads,
                delta_pos,
                spec.rope_style,
                spec.head_dim,
                spec.rope_dim,
                spec.rope_base,
                spec.freq_scale,
                spec.has_k_norm_after_rope,
                spec.yarn_ext_factor,
            );
        }

        switch (target_dtype) {
            .f32 => {
                try testing.expectEqual(elems, sl.k_thd.f32.len);
                try testing.expectEqual(elems, sl.v_thd.f32.len);
                for (0..elems) |i| {
                    try testing.expectEqual(@as(u32, @bitCast(ref_k[i])), @as(u32, @bitCast(sl.k_thd.f32[i])));
                    try testing.expectEqual(@as(u32, @bitCast(ref_v[i])), @as(u32, @bitCast(sl.v_thd.f32[i])));
                }
            },
            .bf16 => {
                try testing.expectEqual(elems, sl.k_thd.bf16.len);
                try testing.expectEqual(elems, sl.v_thd.bf16.len);
                for (0..elems) |i| {
                    var ek: u16 = 0;
                    var ev: u16 = 0;
                    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_f32_to_bf16_finite(ref_k[i], &ek));
                    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_f32_to_bf16_finite(ref_v[i], &ev));
                    try testing.expectEqual(ek, sl.k_thd.bf16[i]);
                    try testing.expectEqual(ev, sl.v_thd.bf16[i]);
                }
            },
        }
    }
}

test "mongrelkv parity: exhaustive F16->F32, F32->BF16 RNE/overflow, SHA-256 and slicing-by-8 CRC32 vs mongrelkv.h" {
    const a = testing.allocator;
    const fk = mongrelkv.fast;

    // 1. All 65,536 IEEE-754 binary16 bit patterns.
    for (0..65536) |u| {
        const bits: u16 = @intCast(u);
        var c_val: f32 = 0.0;
        const c_st = mk.mk_f16_to_f32_finite(bits, &c_val);
        if (c_st == mk.MK_OK) {
            const z_val = try fk.f16BitsToF32Finite(bits);
            try testing.expectEqual(@as(u32, @bitCast(c_val)), @as(u32, @bitCast(z_val)));
        } else {
            try testing.expectError(error.NonFiniteValue, fk.f16BitsToF32Finite(bits));
        }
    }

    // 2. F32 -> BF16 round-to-nearest-even, ties, subnormals, overflow, NaN/Inf.
    const edge_u32 = [_]u32{
        0x0000_0000, 0x8000_0000, 0x0000_0001, 0x0000_8000,
        0x3F80_0000, 0x3F80_7FFF, 0x3F80_8000, 0x3F80_8001,
        0x3F81_8000, 0xBF80_8000, 0xBF81_8000, 0x7F7F_0000,
        0x7F7F_7FFF, 0x7F7F_8000, 0x7F7F_FFFF, 0xFF7F_8000,
        0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0x7FFF_FFFF,
    };
    for (edge_u32) |bits| {
        const fv: f32 = @bitCast(bits);
        var c_bf: u16 = 0;
        const c_st = mk.mk_f32_to_bf16_finite(fv, &c_bf);
        if (c_st == mk.MK_OK) {
            const z_bf = try fk.f32ToBf16Finite(fv);
            try testing.expectEqual(c_bf, z_bf);
            // Also test 8-wide SIMD path.
            const v8: @Vector(8, f32) = @splat(fv);
            const bf8 = try fk.f32Vec8ToBf16Finite(v8);
            try testing.expectEqual(c_bf, bf8[0]);
        } else {
            try testing.expectError(error.NonFiniteValue, fk.f32ToBf16Finite(fv));
            const v8: @Vector(8, f32) = @splat(fv);
            try testing.expectError(error.NonFiniteValue, fk.f32Vec8ToBf16Finite(v8));
        }
    }

    // 3. Hardware SHA-256 & slicing-by-8 CRC32 across boundary lengths + >=1 MiB concurrent path.
    const lens = [_]usize{ 0, 1, 7, 15, 63, 64, 65, 127, 128, 129, 1024, 65537, 1024 * 1024 + 17 };
    for (lens) |n| {
        const buf = try a.alloc(u8, n);
        defer a.free(buf);
        for (buf, 0..) |*b, i| b.* = @truncate((i *% 131) ^ (i >> 3) ^ 0x5A);

        var c_sha: [32]u8 = undefined;
        mk.mk_sha256(buf.ptr, buf.len, &c_sha);
        var c_hex: [65]u8 = undefined;
        mk.mk_hex_encode(&c_sha, 32, &c_hex);
        const c_crc = mk.mk_crc32(buf.ptr, buf.len);

        const z_crc = security.computeCrc32(buf);
        const z_hex = security.computeSha256Hex(buf);
        const combo = security.computeSha256AndCrc32(buf);

        try testing.expectEqual(c_crc, z_crc);
        try testing.expectEqual(c_crc, combo.crc32);
        try testing.expectEqualSlices(u8, c_hex[0..64], &z_hex);
        try testing.expectEqualSlices(u8, c_hex[0..64], &combo.sha256);
    }
}

test "mongrelkv parity: MKKV v1/v2 (BF16, INT8_G32, INT4_G32, mixed, +delta/-delta RoPE, f32 & bf16) bit-exact vs mongrelkv.h" {
    const a = testing.allocator;

    const n_tokens: u32 = 5;
    const n_kv_heads: u16 = 2;
    const head_dim: u16 = 64;
    const elems: usize = @as(usize, n_tokens) * n_kv_heads * head_dim;

    const layer_ids = [_]u16{ 5, 11, 17, 23 };
    var ks: [4][]f32 = undefined;
    var vs: [4][]f32 = undefined;
    for (0..4) |li| {
        ks[li] = try a.alloc(f32, elems);
        vs[li] = try a.alloc(f32, elems);
        for (0..elems) |i| {
            const x: f32 = @floatFromInt(@as(i32, @intCast((i * 17 + li * 31) % 41)) - 20);
            const y: f32 = @floatFromInt(@as(i32, @intCast((i * 13 + li * 29) % 37)) - 18);
            ks[li][i] = x * 0.0625;
            vs[li][i] = y * 0.0625;
        }
    }
    defer for (0..4) |li| {
        a.free(ks[li]);
        a.free(vs[li]);
    };

    const quants = [_]mk.mk_mkkv_quant_t{
        mk.MK_MKKV_QUANT_BF16,
        mk.MK_MKKV_QUANT_INT8_G32,
        mk.MK_MKKV_QUANT_INT4_G32,
    };

    const styles = [_]mongrelkv.RopeStyle{ .proportional, .neox, .norm };
    for (styles) |rstyle| {
        var geo = boltE4bGeometry();
        geo.head_dim = head_dim;
        geo.global_head_dim = head_dim;
        geo.rope_proportional = (rstyle == .proportional);
        var lspecs: [24]mongrelkv.LayerSpec = undefined;
        for (0..24) |li| {
            const is_g = ((li % 6) == 5);
            lspecs[li] = .{
                .kind = if (is_g) .full else .sliding,
                .head_dim = head_dim,
                .n_kv_heads = n_kv_heads,
                .rope_dim = if (rstyle == .proportional) 16 else head_dim,
                .rope_base = 1_000_000.0,
                .rope_style = rstyle,
                .freq_scale = 1.0,
            };
        }
        geo.layers = &lspecs;

        // V1 uniform quant pages (BF16, INT8_G32, INT4_G32).
        for (quants) |q| {
            var inputs: [4]mk.mk_mkkv_layer_input_t = undefined;
            for (0..4) |li| {
                inputs[li] = .{
                    .layer_id = layer_ids[li],
                    .head_dim = head_dim,
                    .is_global = 1,
                    .quant = q,
                    .k_f32 = ks[li].ptr,
                    .v_f32 = vs[li].ptr,
                };
            }
            var raw_ptr: [*c]u8 = null;
            var raw_len: usize = 0;
            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_encode_v1(
                mk.MK_SCOPE_FA_5_11_17_23,
                q,
                n_tokens,
                n_kv_heads,
                &inputs,
                4,
                0,
                &raw_ptr,
                &raw_len,
            ));
            defer mk.mk_free(raw_ptr);
            const wire = raw_ptr[0..raw_len];

            for ([_]mongrelkv.KvTargetDtype{ .f32, .bf16 }) |dt| {
                try refMkkvCompare(a, wire, &geo, 0, 0, dt);
                try refMkkvCompare(a, wire, &geo, 19, 0, dt);
                try refMkkvCompare(a, wire, &geo, 7, 31, dt); // negative delta_pos = -24
            }
        }

        // V2 mixed-quant page (BF16 + INT8_G32 + INT4_G32 + INT8_G32).
        {
            const mix_q = [_]mk.mk_mkkv_quant_t{
                mk.MK_MKKV_QUANT_BF16,
                mk.MK_MKKV_QUANT_INT4_G32,
                mk.MK_MKKV_QUANT_INT8_G32,
                mk.MK_MKKV_QUANT_INT8_G32,
            };
            var inputs: [4]mk.mk_mkkv_layer_input_t = undefined;
            for (0..4) |li| {
                inputs[li] = .{
                    .layer_id = layer_ids[li],
                    .head_dim = head_dim,
                    .is_global = 1,
                    .quant = mix_q[li],
                    .k_f32 = ks[li].ptr,
                    .v_f32 = vs[li].ptr,
                };
            }
            var raw_ptr: [*c]u8 = null;
            var raw_len: usize = 0;
            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_encode_v2(
                mk.MK_SCOPE_FA_5_11_17_23,
                n_tokens,
                n_kv_heads,
                &inputs,
                4,
                0,
                &raw_ptr,
                &raw_len,
            ));
            defer mk.mk_free(raw_ptr);
            const wire = raw_ptr[0..raw_len];

            for ([_]mongrelkv.KvTargetDtype{ .f32, .bf16 }) |dt| {
                try refMkkvCompare(a, wire, &geo, 0, 0, dt);
                try refMkkvCompare(a, wire, &geo, 43, 0, dt);
                try refMkkvCompare(a, wire, &geo, 5, 29, dt);
            }
        }
    }
}

test "mongrelkv parity: MHSP and CHSP (F16 and Q8_0 KV, f32 & bf16 targets) bit-exact vs mongrelkv.h" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    // 1. MHSP fixtures across both `.f32` and `.bf16`.
    const mhsp_files = [_][]const u8{
        "positive/mhsp_v1.mhsp",
        "positive/mhsp_v2_bf16.mhsp",
        "positive/mhsp_v2_int8_g32.mhsp",
    };
    const hybrid_geo: mongrelkv.ModelGeometry = .{ .arch = .hybrid_mhsp, .model_type = "qwen4_moe_text" };
    for (mhsp_files) |rel| {
        const raw = try readLocalFile(a, dir, rel);
        defer a.free(raw);

        var ref_page: mk.mk_mhsp_page_t = undefined;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mhsp_decode(raw.ptr, raw.len, &ref_page));
        defer mk.mk_mhsp_page_free(&ref_page);

        var vp: security.VerifiedPage = .{
            .bytes = raw,
            .crc32 = security.computeCrc32(raw),
            .sha256_hex = security.computeSha256Hex(raw),
        };
        for ([_]mongrelkv.KvTargetDtype{ .f32, .bf16 }) |dt| {
            var staged = try page_mod.stageVerifiedPage(a, &vp, &hybrid_geo, .{ .kv_dtype_override = dt });
            defer staged.deinit();

            const elems: usize = @as(usize, ref_page.envelope.n_pos) * ref_page.header.n_kv_heads * ref_page.header.head_dim;
            var kv_idx: usize = 0;
            for (0..ref_page.n_layer_rows) |li| {
                const lr = ref_page.layers[li];
                if (lr.row.layer_type != mk.MK_MHSP_LAYER_TYPE_QSA) continue;
                const ref_k = try a.alloc(f32, elems);
                defer a.free(ref_k);
                const ref_v = try a.alloc(f32, elems);
                defer a.free(ref_v);
                try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(lr.k_bytes, lr.kv_bytes_len, ref_page.header.kv_type, ref_page.envelope.n_pos, ref_page.header.n_kv_heads, ref_page.header.head_dim, ref_k.ptr, elems));
                try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(lr.v_bytes, lr.kv_bytes_len, ref_page.header.kv_type, ref_page.envelope.n_pos, ref_page.header.n_kv_heads, ref_page.header.head_dim, ref_v.ptr, elems));

                const sl = staged.kv_layers[kv_idx];
                kv_idx += 1;
                switch (dt) {
                    .f32 => {
                        for (0..elems) |i| {
                            try testing.expectEqual(@as(u32, @bitCast(ref_k[i])), @as(u32, @bitCast(sl.k_thd.f32[i])));
                            try testing.expectEqual(@as(u32, @bitCast(ref_v[i])), @as(u32, @bitCast(sl.v_thd.f32[i])));
                        }
                    },
                    .bf16 => {
                        for (0..elems) |i| {
                            var ek: u16 = 0;
                            var ev: u16 = 0;
                            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_f32_to_bf16_finite(ref_k[i], &ek));
                            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_f32_to_bf16_finite(ref_v[i], &ev));
                            try testing.expectEqual(ek, sl.k_thd.bf16[i]);
                            try testing.expectEqual(ev, sl.v_thd.bf16[i]);
                        }
                    },
                }
            }
            try testing.expectEqual(kv_idx, staged.kv_layers.len);
        }
    }

    // 2. CHSP fixtures across both `.f32` and `.bf16`.
    const chsp_files = [_][]const u8{
        "positive/chsp_v1.chsp",
        "positive/chsp_v2_bf16.chsp",
        "positive/chsp_v2_int8_g32.chsp",
    };
    const chsp_geo: mongrelkv.ModelGeometry = .{ .arch = .nemotron_h_cascade, .model_type = "nemotron_h" };
    for (chsp_files) |rel| {
        const raw = try readLocalFile(a, dir, rel);
        defer a.free(raw);

        var ref_page: mk.mk_chsp_page_t = undefined;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_chsp_decode(raw.ptr, raw.len, &ref_page));
        defer mk.mk_chsp_page_free(&ref_page);

        var vp: security.VerifiedPage = .{
            .bytes = raw,
            .crc32 = security.computeCrc32(raw),
            .sha256_hex = security.computeSha256Hex(raw),
        };
        for ([_]mongrelkv.KvTargetDtype{ .f32, .bf16 }) |dt| {
            var staged = try page_mod.stageVerifiedPage(a, &vp, &chsp_geo, .{ .kv_dtype_override = dt });
            defer staged.deinit();

            const elems: usize = @as(usize, ref_page.envelope.n_pos) * ref_page.header.n_kv_heads * ref_page.header.head_dim;
            try testing.expectEqual(ref_page.n_attn_layers, staged.kv_layers.len);
            for (0..ref_page.n_attn_layers) |li| {
                const lr = ref_page.attn_layers[li];
                const ref_k = try a.alloc(f32, elems);
                defer a.free(ref_k);
                const ref_v = try a.alloc(f32, elems);
                defer a.free(ref_v);
                try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(lr.k_bytes, lr.kv_bytes_len, ref_page.header.kv_type, ref_page.envelope.n_pos, ref_page.header.n_kv_heads, ref_page.header.head_dim, ref_k.ptr, elems));
                try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(lr.v_bytes, lr.kv_bytes_len, ref_page.header.kv_type, ref_page.envelope.n_pos, ref_page.header.n_kv_heads, ref_page.header.head_dim, ref_v.ptr, elems));

                const sl = staged.kv_layers[li];
                switch (dt) {
                    .f32 => {
                        for (0..elems) |i| {
                            try testing.expectEqual(@as(u32, @bitCast(ref_k[i])), @as(u32, @bitCast(sl.k_thd.f32[i])));
                            try testing.expectEqual(@as(u32, @bitCast(ref_v[i])), @as(u32, @bitCast(sl.v_thd.f32[i])));
                        }
                    },
                    .bf16 => {
                        for (0..elems) |i| {
                            var ek: u16 = 0;
                            var ev: u16 = 0;
                            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_f32_to_bf16_finite(ref_k[i], &ek));
                            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_f32_to_bf16_finite(ref_v[i], &ev));
                            try testing.expectEqual(ek, sl.k_thd.bf16[i]);
                            try testing.expectEqual(ev, sl.v_thd.bf16[i]);
                        }
                    },
                }
            }
        }
    }

    // 3. Direct Q8_0 hybrid KV kernel parity vs `mk_hybrid_kv_dequantize_f32` (both f32 and bf16).
    {
        const elems: usize = 256;
        var vals: [elems]f32 = undefined;
        for (&vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.125;
        var q8_ptr: [*c]u8 = null;
        var q8_len: usize = 0;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_quantize_q8_0(&vals, elems, &q8_ptr, &q8_len));
        defer mk.mk_free(q8_ptr);
        const q8_wire = q8_ptr[0..q8_len];

        var ref_f32: [elems]f32 = undefined;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(q8_wire.ptr, q8_wire.len, mk.MK_HYBRID_KV_Q8_0, 4, 2, 32, &ref_f32, elems));

        var got_f32: [elems]f32 = undefined;
        var got_bf16: [elems]u16 = undefined;
        try mongrelkv.fast.hybridKvWireToF32(q8_wire, mk.MK_HYBRID_KV_Q8_0, elems, &got_f32);
        try mongrelkv.fast.hybridKvWireToBf16(q8_wire, mk.MK_HYBRID_KV_Q8_0, elems, &got_bf16);

        for (0..elems) |i| {
            try testing.expectEqual(@as(u32, @bitCast(ref_f32[i])), @as(u32, @bitCast(got_f32[i])));
            var eb: u16 = 0;
            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_f32_to_bf16_finite(ref_f32[i], &eb));
            try testing.expectEqual(eb, got_bf16[i]);
        }

        // Damaged Q8_0 block (NaN f16 scale) MUST fail closed.
        const bad_q8 = try a.dupe(u8, q8_wire);
        defer a.free(bad_q8);
        bad_q8[0] = 0x00;
        bad_q8[1] = 0x7E; // NaN f16
        try testing.expectError(error.NonFiniteValue, mongrelkv.fast.hybridKvWireToF32(bad_q8, mk.MK_HYBRID_KV_Q8_0, elems, &got_f32));
        try testing.expectError(error.NonFiniteValue, mongrelkv.fast.hybridKvWireToBf16(bad_q8, mk.MK_HYBRID_KV_Q8_0, elems, &got_bf16));
    }
}

test "mongrelkv negative: damaged wire, non-finite BF16/INT8/INT4/F16, bad CRC/SHA/HMAC, and TOCTOU fail closed" {
    const a = testing.allocator;
    const fk = mongrelkv.fast;

    // 1. BF16 NaN and Inf rejected in both direct BF16 and F32 staging paths.
    {
        var wire_nan: [64]u8 = @splat(0);
        std.mem.writeInt(u16, wire_nan[6..8], 0x7FC0, .little); // qNaN
        var dst_bf: [32]u16 = undefined;
        var dst_f32: [32]f32 = undefined;
        try testing.expectError(error.NonFiniteValue, fk.bf16WireToBf16Slice(&wire_nan, &dst_bf));
        try testing.expectError(error.NonFiniteValue, fk.mkkvWireToF32(&wire_nan, &.{}, mk.MK_MKKV_QUANT_BF16, &dst_f32));

        var wire_inf: [64]u8 = @splat(0);
        std.mem.writeInt(u16, wire_inf[30..32], 0xFF80, .little); // -Inf
        try testing.expectError(error.NonFiniteValue, fk.bf16WireToBf16Slice(&wire_inf, &dst_bf));
        try testing.expectError(error.NonFiniteValue, fk.mkkvWireToF32(&wire_inf, &.{}, mk.MK_MKKV_QUANT_BF16, &dst_f32));
    }

    // 2. INT8_G32 forbidden q=-128, negative scale, zero-scale with non-zero q, and NaN scale.
    {
        var data: [32]u8 = @splat(0);
        var scales = [_]u8{ 0x00, 0x3C }; // f16 1.0
        var dst_bf: [32]u16 = undefined;
        var dst_f32: [32]f32 = undefined;

        // q = -128 (0x80)
        data[7] = 0x80;
        try testing.expectError(error.DecodeFailed, fk.mkkvInt8G32ToBf16(&data, &scales, &dst_bf));
        try testing.expectError(error.DecodeFailed, fk.mkkvWireToF32(&data, &scales, mk.MK_MKKV_QUANT_INT8_G32, &dst_f32));

        // negative scale (-1.0 = 0xBC00)
        data[7] = 1;
        scales = .{ 0x00, 0xBC };
        try testing.expectError(error.DecodeFailed, fk.mkkvInt8G32ToBf16(&data, &scales, &dst_bf));
        try testing.expectError(error.DecodeFailed, fk.mkkvWireToF32(&data, &scales, mk.MK_MKKV_QUANT_INT8_G32, &dst_f32));

        // zero scale with non-zero q
        scales = .{ 0x00, 0x00 };
        try testing.expectError(error.DecodeFailed, fk.mkkvInt8G32ToBf16(&data, &scales, &dst_bf));
        try testing.expectError(error.DecodeFailed, fk.mkkvWireToF32(&data, &scales, mk.MK_MKKV_QUANT_INT8_G32, &dst_f32));

        // NaN scale (0x7E00)
        scales = .{ 0x00, 0x7E };
        try testing.expectError(error.NonFiniteValue, fk.mkkvInt8G32ToBf16(&data, &scales, &dst_bf));
        try testing.expectError(error.NonFiniteValue, fk.mkkvWireToF32(&data, &scales, mk.MK_MKKV_QUANT_INT8_G32, &dst_f32));
    }

    // 3. INT4_G32 NaN/Inf scale rejected.
    {
        const data: [16]u8 = @splat(0x12);
        const scales_nan = [_]u8{ 0x00, 0x7E };
        var dst_bf: [32]u16 = undefined;
        var dst_f32: [32]f32 = undefined;
        try testing.expectError(error.NonFiniteValue, fk.mkkvInt4G32ToBf16(&data, &scales_nan, &dst_bf));
        try testing.expectError(error.NonFiniteValue, fk.mkkvWireToF32(&data, &scales_nan, mk.MK_MKKV_QUANT_INT4_G32, &dst_f32));
    }

    // 4. End-to-end MKKV staging rejects corrupted wire (NaN payload, truncated bytes, trailing bytes, bad TOCTOU pin).
    {
        const n_tokens: u32 = 2;
        const n_kv_heads: u16 = 2;
        const head_dim: u16 = 32;
        const elems = @as(usize, n_tokens) * n_kv_heads * head_dim;
        const zeros = try a.alloc(f32, elems);
        defer a.free(zeros);
        @memset(zeros, 0.25);

        const lids = [_]u16{ 5, 11, 17, 23 };
        var inputs: [4]mk.mk_mkkv_layer_input_t = undefined;
        for (0..4) |li| {
            inputs[li] = .{
                .layer_id = lids[li],
                .head_dim = head_dim,
                .is_global = 1,
                .quant = mk.MK_MKKV_QUANT_BF16,
                .k_f32 = zeros.ptr,
                .v_f32 = zeros.ptr,
            };
        }
        var raw_ptr: [*c]u8 = null;
        var raw_len: usize = 0;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_encode_v2(
            mk.MK_SCOPE_FA_5_11_17_23,
            n_tokens,
            n_kv_heads,
            &inputs,
            4,
            0,
            &raw_ptr,
            &raw_len,
        ));
        defer mk.mk_free(raw_ptr);
        const good_wire = raw_ptr[0..raw_len];

        var geo = boltE4bGeometry();
        geo.head_dim = head_dim;
        geo.global_head_dim = head_dim;

        // Corrupt last BF16 element to NaN -> fail closed on both `.bf16` and `.f32`!
        const nan_wire = try a.dupe(u8, good_wire);
        defer a.free(nan_wire);
        std.mem.writeInt(u16, nan_wire[nan_wire.len - 2 ..][0..2], 0x7FC0, .little);
        var vp_nan: security.VerifiedPage = .{
            .bytes = nan_wire,
            .crc32 = security.computeCrc32(nan_wire),
            .sha256_hex = security.computeSha256Hex(nan_wire),
        };
        try testing.expectError(error.NonFiniteValue, page_mod.stageVerifiedPage(a, &vp_nan, &geo, .{ .kv_dtype_override = .bf16 }));
        try testing.expectError(error.NonFiniteValue, page_mod.stageVerifiedPage(a, &vp_nan, &geo, .{ .kv_dtype_override = .f32 }));

        // Truncated wire -> DecodeFailed.
        var vp_trunc: security.VerifiedPage = .{
            .bytes = good_wire[0 .. good_wire.len - 1],
            .crc32 = security.computeCrc32(good_wire[0 .. good_wire.len - 1]),
            .sha256_hex = security.computeSha256Hex(good_wire[0 .. good_wire.len - 1]),
        };
        try testing.expectError(error.DecodeFailed, page_mod.stageVerifiedPage(a, &vp_trunc, &geo, .{ .kv_dtype_override = .bf16 }));

        // Trailing garbage byte -> DecodeFailed.
        const trail = try a.alloc(u8, good_wire.len + 1);
        defer a.free(trail);
        @memcpy(trail[0..good_wire.len], good_wire);
        trail[good_wire.len] = 0xAA;
        var vp_trail: security.VerifiedPage = .{
            .bytes = trail,
            .crc32 = security.computeCrc32(trail),
            .sha256_hex = security.computeSha256Hex(trail),
        };
        try testing.expectError(error.DecodeFailed, page_mod.stageVerifiedPage(a, &vp_trail, &geo, .{ .kv_dtype_override = .bf16 }));

        // Pinned SHA-256 and CRC32 TOCTOU checks.
        var vp_good: security.VerifiedPage = .{
            .bytes = good_wire,
            .crc32 = security.computeCrc32(good_wire),
            .sha256_hex = security.computeSha256Hex(good_wire),
        };
        var staged = try page_mod.stageVerifiedPage(a, &vp_good, &geo, .{ .kv_dtype_override = .bf16 });
        defer staged.deinit();
        try staged.verifyStagedIntegrity(&vp_good.sha256_hex, vp_good.crc32);
        var bad_sha = vp_good.sha256_hex;
        bad_sha[0] = if (bad_sha[0] == 'a') 'b' else 'a';
        try testing.expectError(error.ToctouMismatch, staged.verifyStagedIntegrity(&bad_sha, vp_good.crc32));
        try testing.expectError(error.ToctouMismatch, staged.verifyStagedIntegrity(&vp_good.sha256_hex, vp_good.crc32 ^ 1));
    }
}

fn buildScope8Bf16TestWire(
    a: std.mem.Allocator,
    ver: u16,
    nkv: u16,
    ntok: u32,
    lids: []const u16,
    hd: u16,
    v1_is_glob: u8,
) ![]u8 {
    const dlen: u32 = ntok * @as(u32, nkv) * @as(u32, hd) * 2;
    const desc_len: usize = if (ver == 1) 22 else 24;
    const total = 20 + lids.len * (desc_len + 2 * @as(usize, dlen));
    const buf = try a.alloc(u8, total);
    var p: usize = 0;
    @memcpy(buf[p .. p + 4], "MKKV");
    p += 4;
    std.mem.writeInt(u16, buf[p..][0..2], ver, .little);
    p += 2;
    buf[p] = 8; // generic_global
    p += 1;
    buf[p] = if (ver == 1) 0 else 0xFF;
    p += 1;
    std.mem.writeInt(u16, buf[p..][0..2], 0, .little);
    p += 2;
    std.mem.writeInt(u16, buf[p..][0..2], nkv, .little);
    p += 2;
    std.mem.writeInt(u32, buf[p..][0..4], ntok, .little);
    p += 4;
    std.mem.writeInt(u16, buf[p..][0..2], @intCast(lids.len), .little);
    p += 2;
    std.mem.writeInt(u16, buf[p..][0..2], 0, .little);
    p += 2;
    for (lids) |lid| {
        std.mem.writeInt(u16, buf[p..][0..2], lid, .little);
        p += 2;
        std.mem.writeInt(u16, buf[p..][0..2], hd, .little);
        p += 2;
        if (ver == 1) {
            buf[p] = v1_is_glob;
            buf[p + 1] = 0;
            p += 2;
        } else {
            buf[p] = 1; // BF16 v2
            buf[p + 1] = 0;
            buf[p + 2] = 0;
            buf[p + 3] = 0;
            p += 4;
        }
        std.mem.writeInt(u32, buf[p..][0..4], dlen, .little);
        p += 4;
        std.mem.writeInt(u32, buf[p..][0..4], dlen, .little);
        p += 4;
        std.mem.writeInt(u32, buf[p..][0..4], 0, .little);
        p += 4;
        std.mem.writeInt(u32, buf[p..][0..4], 0, .little);
        p += 4;
        var bi: usize = 0;
        while (bi < 2 * @as(usize, dlen)) : (bi += 2) {
            buf[p + bi] = 0x80;
            buf[p + bi + 1] = 0x3F;
        }
        p += 2 * @as(usize, dlen);
    }
    return buf;
}

test "gemma4 30L/60L/E2B scope_id=8 generic_global asymmetric kv_heads and 24L fail-closed" {
    const a = testing.allocator;

    // 1. Gemma 4 30L (global [5,11,17,23,29] with 2 KV heads, SWA with 8 KV heads)
    var layers30: [30]mongrelkv.LayerSpec = undefined;
    for (0..30) |i| {
        const is_g = (i == 5 or i == 11 or i == 17 or i == 23 or i == 29);
        layers30[i] = .{
            .kind = if (is_g) .full else .sliding,
            .head_dim = if (is_g) 512 else 256,
            .n_kv_heads = if (is_g) 2 else 8,
            .rope_dim = 128,
            .rope_base = 1_000_000.0,
            .rope_style = .proportional,
        };
    }
    const geo30: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .num_hidden_layers = 30,
        .max_context = 131072,
        .n_kv_heads = 8,
        .head_dim = 256,
        .global_head_dim = 512,
        .has_sliding_window = true,
        .sliding_window = 512,
        .layers = &layers30,
    };
    const w30 = try buildScope8Bf16TestWire(a, 2, 2, 4, &.{ 5, 11, 17, 23, 29 }, 512, 1);
    defer a.free(w30);
    var vp30: security.VerifiedPage = .{ .bytes = w30, .crc32 = security.computeCrc32(w30), .sha256_hex = security.computeSha256Hex(w30) };
    var st30 = try page_mod.stageVerifiedPage(a, &vp30, &geo30, .{ .pos_offset = 16 });
    defer st30.deinit();
    try testing.expectEqual(@as(usize, 5), st30.kv_layers.len);
    // strict_bolt_geometry MUST reject scope_id=8
    try testing.expectError(error.GeometryMismatch, page_mod.stageVerifiedPage(a, &vp30, &geo30, .{ .strict_bolt_geometry = true }));

    // 2. 24L fa_5_11_17_23 page MUST fail closed on 30L Gemma 4!
    const w24 = try buildScope8Bf16TestWire(a, 2, 2, 4, &.{ 5, 11, 17, 23 }, 512, 1);
    defer a.free(w24);
    var vp24: security.VerifiedPage = .{ .bytes = w24, .crc32 = security.computeCrc32(w24), .sha256_hex = security.computeSha256Hex(w24) };
    try testing.expectError(error.GeometryMismatch, page_mod.stageVerifiedPage(a, &vp24, &geo30, .{}));

    // 3. Gemma 4 60L (global [5,11,...,59] with 4 KV heads, SWA with 16 KV heads) v1
    var layers60: [60]mongrelkv.LayerSpec = undefined;
    for (0..60) |i| {
        const is_g = ((i + 1) % 6 == 0);
        layers60[i] = .{
            .kind = if (is_g) .full else .sliding,
            .head_dim = if (is_g) 512 else 256,
            .n_kv_heads = if (is_g) 4 else 16,
            .rope_dim = 128,
            .rope_base = 1_000_000.0,
            .rope_style = .proportional,
        };
    }
    const geo60: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .num_hidden_layers = 60,
        .max_context = 131072,
        .n_kv_heads = 16,
        .head_dim = 256,
        .global_head_dim = 512,
        .has_sliding_window = true,
        .sliding_window = 512,
        .layers = &layers60,
    };
    const w60 = try buildScope8Bf16TestWire(a, 1, 4, 2, &.{ 5, 11, 17, 23, 29, 35, 41, 47, 53, 59 }, 512, 1);
    defer a.free(w60);
    var vp60: security.VerifiedPage = .{ .bytes = w60, .crc32 = security.computeCrc32(w60), .sha256_hex = security.computeSha256Hex(w60) };
    var st60 = try page_mod.stageVerifiedPage(a, &vp60, &geo60, .{});
    defer st60.deinit();
    try testing.expectEqual(@as(usize, 10), st60.kv_layers.len);

    // 4. Gemma 4 E2B ([4,9,14], 1 global KV head)
    var layers15: [15]mongrelkv.LayerSpec = undefined;
    for (0..15) |i| {
        const is_g = (i == 4 or i == 9 or i == 14);
        layers15[i] = .{
            .kind = if (is_g) .full else .sliding,
            .head_dim = if (is_g) 512 else 256,
            .n_kv_heads = if (is_g) 1 else 4,
            .rope_dim = 128,
            .rope_base = 1_000_000.0,
            .rope_style = .proportional,
        };
    }
    const geo15: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .num_hidden_layers = 15,
        .max_context = 131072,
        .n_kv_heads = 4,
        .head_dim = 256,
        .global_head_dim = 512,
        .has_sliding_window = true,
        .sliding_window = 512,
        .layers = &layers15,
    };
    const w15 = try buildScope8Bf16TestWire(a, 2, 1, 3, &.{ 4, 9, 14 }, 512, 1);
    defer a.free(w15);
    var vp15: security.VerifiedPage = .{ .bytes = w15, .crc32 = security.computeCrc32(w15), .sha256_hex = security.computeSha256Hex(w15) };
    var st15 = try page_mod.stageVerifiedPage(a, &vp15, &geo15, .{});
    defer st15.deinit();
    try testing.expectEqual(@as(usize, 3), st15.kv_layers.len);

    // 5. Negative scope_id=8 cases
    const bad_nonasc = try buildScope8Bf16TestWire(a, 2, 2, 1, &.{ 11, 5 }, 64, 1);
    defer a.free(bad_nonasc);
    const bad_v1loc = try buildScope8Bf16TestWire(a, 1, 2, 1, &.{ 5, 11 }, 64, 0);
    defer a.free(bad_v1loc);
    const bad_empty = try buildScope8Bf16TestWire(a, 2, 2, 1, &.{}, 64, 1);
    defer a.free(bad_empty);
    var lids65: [65]u16 = undefined;
    for (0..65) |i| lids65[i] = @intCast(i);
    const bad_65 = try buildScope8Bf16TestWire(a, 2, 1, 1, &lids65, 32, 1);
    defer a.free(bad_65);
    for ([_][]u8{ bad_nonasc, bad_v1loc, bad_empty, bad_65 }) |bad| {
        var vp_bad: security.VerifiedPage = .{ .bytes = bad, .crc32 = security.computeCrc32(bad), .sha256_hex = security.computeSha256Hex(bad) };
        try testing.expect(if (page_mod.stageVerifiedPage(a, &vp_bad, &geo30, .{})) |_| false else |_| true);
    }
}

test "mongrelkv wave2: zero-dequant parsePageMetadata & validatePageMetadata across MKKV/MHSP/CHSP + malformed" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    // 1. MKKV v1/v2 positive fixtures
    const mkkv_geo = boltE4bGeometry();
    for ([_][]const u8{
        "positive/mkkv_v1_bf16.mkkv",
        "positive/mkkv_v1_int8_g32.mkkv",
        "positive/mkkv_v1_int4_g32.mkkv",
        "positive/mkkv_v1_fa_plus_22_int4.mkkv",
        "positive/mkkv_v2_mixed_l23q8_restq4.mkkv",
    }) |rel| {
        const raw = try readLocalFile(a, dir, rel);
        defer a.free(raw);
        var meta = try page_mod.parsePageMetadata(a, raw, true);
        defer meta.deinit();
        try testing.expectEqual(mongrelkv.PageFormat.mkkv, meta.format);
        try testing.expect(meta.n_tokens > 0);
        try testing.expect(meta.mkkv_layers.len > 0);
        const val = try page_mod.validatePageMetadata(a, &meta, &mkkv_geo, .{}, 0);
        try testing.expect(!val.is_complete_pure_attention_mkkv); // Bolt has SWA layers
        // Partial slice rejected on SWA model
        try testing.expectError(error.UnsupportedPosOffset, page_mod.validatePageMetadata(a, &meta, &mkkv_geo, .{ .source_token_start = 1 }, 0));
        // Wrong arch rejected
        const hyb_geo: mongrelkv.ModelGeometry = .{ .arch = .hybrid_mhsp };
        try testing.expectError(error.UnsupportedArchitecture, page_mod.validatePageMetadata(a, &meta, &hyb_geo, .{}, 0));
        // Truncated wire rejected fail-closed
        try testing.expectError(error.DecodeFailed, page_mod.parsePageMetadata(a, raw[0 .. raw.len - 1], true));
    }

    // 2. MHSP v1/v2 zero-dequant metadata + compact tok_hist_le32 prefix match
    const mhsp_geo: mongrelkv.ModelGeometry = .{ .arch = .hybrid_mhsp, .model_type = "qwen4_moe_text" };
    for ([_][]const u8{ "positive/mhsp_v1.mhsp", "positive/mhsp_v2_bf16.mhsp", "positive/mhsp_v2_int8_g32.mhsp" }) |rel| {
        const raw = try readLocalFile(a, dir, rel);
        defer a.free(raw);
        var meta = try page_mod.parsePageMetadata(a, raw, false);
        defer meta.deinit();
        try testing.expectEqual(mongrelkv.PageFormat.mhsp, meta.format);
        try testing.expect(meta.n_tokens > 0);
        try testing.expectEqual(@as(usize, meta.n_tokens) * 4, meta.tok_hist_le32.len);
        _ = try page_mod.validatePageMetadata(a, &meta, &mhsp_geo, .{}, 0);
        // Non-zero pos_offset or partial slice fails closed on MHSP
        try testing.expectError(error.UnsupportedPosOffset, page_mod.validatePageMetadata(a, &meta, &mhsp_geo, .{ .pos_offset = 1 }, 0));
        try testing.expectError(error.UnsupportedPosOffset, page_mod.validatePageMetadata(a, &meta, &mhsp_geo, .{ .source_token_start = 1 }, 0));

        // Verify exact matchTokHistPrefix positive & negative
        const toks = try a.alloc(u32, meta.n_tokens + 2);
        defer a.free(toks);
        for (0..meta.n_tokens) |i| {
            toks[i] = @intCast(std.mem.readInt(i32, meta.tok_hist_le32[i * 4 ..][0..4], .little));
        }
        toks[meta.n_tokens] = 99;
        toks[meta.n_tokens + 1] = 100;
        try testing.expect(meta.matchTokHistPrefix(toks));
        try testing.expect(!meta.matchTokHistPrefix(toks[0 .. meta.n_tokens - 1]));
        toks[0] ^= 1;
        try testing.expect(!meta.matchTokHistPrefix(toks));

        // Corrupt a tok_hist byte -> prefix_token_sha256 mismatch fails closed in parsePageMetadata!
        const bad = try a.dupe(u8, raw);
        defer a.free(bad);
        const nextn_b = @as(usize, meta.mhsp_hdr.hc) * meta.mhsp_hdr.hidden * 4;
        const tok_pos = bad.len - nextn_b - 4;
        bad[tok_pos] ^= 0x01;
        try testing.expectError(error.HybridFingerprintMismatch, page_mod.parsePageMetadata(a, bad, false));
    }

    // 3. CHSP v1/v2 zero-dequant metadata
    const chsp_geo: mongrelkv.ModelGeometry = .{ .arch = .nemotron_h_cascade, .model_type = "nemotron_h" };
    for ([_][]const u8{ "positive/chsp_v1.chsp", "positive/chsp_v2_bf16.chsp", "positive/chsp_v2_int8_g32.chsp" }) |rel| {
        const raw = try readLocalFile(a, dir, rel);
        defer a.free(raw);
        var meta = try page_mod.parsePageMetadata(a, raw, false);
        defer meta.deinit();
        try testing.expectEqual(mongrelkv.PageFormat.chsp, meta.format);
        try testing.expect(meta.n_tokens > 0);
        _ = try page_mod.validatePageMetadata(a, &meta, &chsp_geo, .{}, 0);
        try testing.expectError(error.DecodeFailed, page_mod.parsePageMetadata(a, raw[0 .. raw.len - 4], false));
    }
}

test "mongrelkv wave2: RequestCache base_fingerprint once, TOCTOU-safe digest cache, opt-in immutable path cache" {
    const a = testing.allocator;

    var tmp_dir_buf = "/tmp/nano-mk-cache-XXXXXX".*;
    const tmp_dir = std.mem.span(mkdtemp(&tmp_dir_buf) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(tmp_dir);

    var model_dir_buf = "/tmp/nano-mk-mdir-XXXXXX".*;
    const model_dir = std.mem.span(mkdtemp(&model_dir_buf) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(model_dir);

    const vo_hex = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const bf_path = try std.fmt.allocPrintSentinel(a, "{s}/mindfall_base_fingerprint.json", .{model_dir}, 0);
    defer a.free(bf_path);
    defer _ = unlink(bf_path);
    try writeFileBytes(bf_path, "{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"vo_basis_sha256\":\"" ++ vo_hex ++ "\",\"is_oscar_rv_folded\":false}");

    // Build a valid 2-layer pure-GQA scope_id=8 page.
    var lspecs = [_]mongrelkv.LayerSpec{
        .{ .kind = .full, .head_dim = 64, .n_kv_heads = 2, .rope_dim = 64, .rope_base = 10000.0, .rope_style = .neox },
        .{ .kind = .full, .head_dim = 64, .n_kv_heads = 2, .rope_dim = 64, .rope_base = 10000.0, .rope_style = .neox },
    };
    const geo: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .num_hidden_layers = 2,
        .max_context = 1024,
        .n_kv_heads = 2,
        .head_dim = 64,
        .layers = &lspecs,
    };
    const wire = try buildScope8Bf16TestWire(a, 2, 2, 4, &.{ 0, 1 }, 64, 1);
    defer a.free(wire);
    const raw_sidecar = "cached-page-raw-text";
    const sys_prompt = "You are a concise assistant.";
    const sys_sha = security.computeSha256Hex(sys_prompt);
    const raw_sha = security.computeSha256Hex(raw_sidecar);
    const comb_sha = try security.computeCombinedChecksumHex(raw_sidecar, wire);
    const hmac_key = "test-wave2-hmac-key-0123456789abcdef";

    const page_path = try std.fmt.allocPrintSentinel(a, "{s}/cached.mkkv", .{tmp_dir}, 0);
    defer a.free(page_path);
    defer _ = unlink(page_path);
    const raw_path = try std.fmt.allocPrintSentinel(a, "{s}/cached.raw", .{tmp_dir}, 0);
    defer a.free(raw_path);
    defer _ = unlink(raw_path);
    const man_path = try std.fmt.allocPrintSentinel(a, "{s}/cached.manifest.json", .{tmp_dir}, 0);
    defer a.free(man_path);
    defer _ = unlink(man_path);

    try writeFileBytes(page_path, wire);
    try writeFileBytes(raw_path, raw_sidecar);

    const unsigned_man = try std.fmt.allocPrint(
        a,
        "{{\"memory_id\":101,\"revision_id\":101,\"parent_id\":null,\"lineage_id\":10,\"principal_scope\":[1,1],\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000,\"valid_to_ts\":1900000000,\"content_hash\":\"{s}\",\"source_byte_ranges\":[[0,20]],\"tokenizer_fingerprint\":\"tok-w2\",\"token_ids\":[1,2,3,4],\"byte_token_map\":[[0,0],[5,1],[10,2],[15,3]],\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\",\"model_fingerprint\":\"model-w2\",\"adapter_fingerprint\":\"adapter-w2\",\"layer_set\":[0,1],\"shape\":[2,4,2],\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\",\"position_contract\":\"rope_delta\",\"payload_reference\":\"cached.mkkv\",\"checksum\":\"{s}\",\"enable_thinking\":false,\"system_prompt_sha256\":\"{s}\",\"captured_token_origin\":0,\"base_fingerprint\":{{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"base_model_name_or_path\":\"wave2-model\",\"vo_basis_sha256\":\"{s}\",\"is_oscar_rv_folded\":false}}}}",
        .{ raw_sha, comb_sha, sys_sha, vo_hex },
    );
    defer a.free(unsigned_man);
    var mf: mk.mk_manifest_t = std.mem.zeroes(mk.mk_manifest_t);
    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_manifest_parse(unsigned_man.ptr, unsigned_man.len, &mf));
    defer mk.mk_manifest_free(&mf);
    var canon_ptr: [*c]u8 = null;
    var canon_len: usize = 0;
    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_manifest_canonical_signing_json(&mf, &canon_ptr, &canon_len));
    defer mk.mk_free(canon_ptr);
    var mac: [32]u8 = undefined;
    std.crypto.auth.hmac.sha2.HmacSha256.create(&mac, canon_ptr[0..canon_len], hmac_key);
    const mac_hex = std.fmt.bytesToHex(mac, .lower);
    const signed_man = try std.fmt.allocPrint(
        a,
        "{{\"memory_id\":101,\"revision_id\":101,\"parent_id\":null,\"lineage_id\":10,\"principal_scope\":[1,1],\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000,\"valid_to_ts\":1900000000,\"content_hash\":\"{s}\",\"source_byte_ranges\":[[0,20]],\"tokenizer_fingerprint\":\"tok-w2\",\"token_ids\":[1,2,3,4],\"byte_token_map\":[[0,0],[5,1],[10,2],[15,3]],\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\",\"model_fingerprint\":\"model-w2\",\"adapter_fingerprint\":\"adapter-w2\",\"layer_set\":[0,1],\"shape\":[2,4,2],\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\",\"position_contract\":\"rope_delta\",\"payload_reference\":\"cached.mkkv\",\"checksum\":\"{s}\",\"manifest_hmac_hex\":\"{s}\",\"enable_thinking\":false,\"system_prompt_sha256\":\"{s}\",\"captured_token_origin\":0,\"base_fingerprint\":{{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"base_model_name_or_path\":\"wave2-model\",\"vo_basis_sha256\":\"{s}\",\"is_oscar_rv_folded\":false}}}}",
        .{ raw_sha, comb_sha, mac_hex, sys_sha, vo_hex },
    );
    defer a.free(signed_man);
    try writeFileBytes(man_path, signed_man);

    var req_cache = mongrelkv.RequestCache.init(a, .{});
    defer req_cache.deinit();

    var lcfg: mongrelkv.LaunchConfig = .{
        .arena = std.heap.ArenaAllocator.init(a),
        .allowed_dirs = &.{tmp_dir},
        .hmac_key = try a.dupe(u8, hmac_key),
        .immutable_page_cache = false, // MUST default false!
    };
    defer {
        a.free(lcfg.hmac_key.?);
        lcfg.hmac_key = null;
        lcfg.deinit();
    }

    const base_req: mongrelkv.DirectRequest = .{
        .page_path = "cached.mkkv",
        .tenant_id = "tenant-a",
        .effective_system_prompt = sys_prompt,
    };

    // 1. Cold admission: 1 base_fp disk read, 1 digest miss, 1 metadata parse.
    var adm1: ?*mongrelkv.AdmittedRequest = null;
    try testing.expect(request_mod.admitDirect(&req_cache, a, base_req, &lcfg, &geo, model_dir, &adm1) == null);
    defer adm1.?.deinit();
    try testing.expect(!adm1.?.digest_cache_hit);
    try testing.expect(!adm1.?.immutable_cache_hit);
    try testing.expect(adm1.?.page_bytes != null);
    var st = req_cache.snapshotStats();
    try testing.expectEqual(@as(u64, 1), st.base_fp_disk_reads);
    try testing.expectEqual(@as(u64, 1), st.digest_cache_misses);
    try testing.expectEqual(@as(u64, 1), st.metadata_parses);

    // 2. Warm admission (immutable_page_cache=false): base_fp HIT, digest cache HIT, ZERO metadata re-parse!
    var adm2: ?*mongrelkv.AdmittedRequest = null;
    try testing.expect(request_mod.admitDirect(&req_cache, a, base_req, &lcfg, &geo, model_dir, &adm2) == null);
    defer adm2.?.deinit();
    try testing.expect(adm2.?.digest_cache_hit);
    try testing.expect(!adm2.?.immutable_cache_hit);
    st = req_cache.snapshotStats();
    try testing.expectEqual(@as(u64, 1), st.base_fp_disk_reads);
    try testing.expectEqual(@as(u64, 1), st.base_fp_cache_hits);
    try testing.expectEqual(@as(u64, 1), st.digest_cache_hits);
    try testing.expectEqual(@as(u64, 1), st.metadata_parses);

    // 3. Per-request security constraints STILL enforced on digest cache hit!
    {
        var bad_crc_req = base_req;
        bad_crc_req.expected_crc32 = adm1.?.page_crc32 ^ 1;
        var out_bad: ?*mongrelkv.AdmittedRequest = null;
        try testing.expect(request_mod.admitDirect(&req_cache, a, bad_crc_req, &lcfg, &geo, model_dir, &out_bad) != null);
        try testing.expect(out_bad == null);

        var bad_sys_req = base_req;
        bad_sys_req.effective_system_prompt = "Different system prompt!";
        try testing.expect(request_mod.admitDirect(&req_cache, a, bad_sys_req, &lcfg, &geo, model_dir, &out_bad) != null);
        try testing.expect(out_bad == null);

        var bad_think_req = base_req;
        bad_think_req.enable_thinking = true;
        try testing.expect(request_mod.admitDirect(&req_cache, a, bad_think_req, &lcfg, &geo, model_dir, &out_bad) != null);
    }

    // 4. TOCTOU safety (immutable_page_cache=false): mutating file in place MUST be detected immediately!
    const mutated = try a.dupe(u8, wire);
    defer a.free(mutated);
    mutated[mutated.len - 1] ^= 0x01;
    try writeFileBytes(page_path, mutated);
    {
        var out_mut: ?*mongrelkv.AdmittedRequest = null;
        try testing.expect(request_mod.admitDirect(&req_cache, a, base_req, &lcfg, &geo, model_dir, &out_mut) != null);
        try testing.expect(out_mut == null);
    }
    try writeFileBytes(page_path, wire); // restore original

    // 5. Opt-in immutable path cache (`immutable_page_cache = true`): skips disk read on hit, invalidates cleanly!
    lcfg.immutable_page_cache = true;
    var adm3: ?*mongrelkv.AdmittedRequest = null;
    try testing.expect(request_mod.admitDirect(&req_cache, a, base_req, &lcfg, &geo, model_dir, &adm3) == null);
    defer adm3.?.deinit();
    try testing.expect(!adm3.?.immutable_cache_hit); // first immutable lookup misses & populates

    var adm4: ?*mongrelkv.AdmittedRequest = null;
    try testing.expect(request_mod.admitDirect(&req_cache, a, base_req, &lcfg, &geo, model_dir, &adm4) == null);
    defer adm4.?.deinit();
    try testing.expect(adm4.?.immutable_cache_hit);
    try testing.expect(adm4.?.page_bytes == null); // zero disk read on immutable hit!

    // Per-request constraint STILL enforced on immutable path hit!
    {
        var bad_sys = base_req;
        bad_sys.effective_system_prompt = "Wrong prompt on immutable hit";
        var out_bad: ?*mongrelkv.AdmittedRequest = null;
        try testing.expect(request_mod.admitDirect(&req_cache, a, bad_sys, &lcfg, &geo, model_dir, &out_bad) != null);
    }

    // If file mutated while immutable cache holds it, cold `stageAdmitted` STILL fails closed with ToctouMismatch!
    try writeFileBytes(page_path, mutated);
    {
        var out_prep: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(request_mod.stageAdmitted(a, adm4.?, base_req, &lcfg, &geo, 0, null, &out_prep) != null);
        try testing.expect(out_prep == null);
    }
    try writeFileBytes(page_path, wire);

    // Explicit invalidation forces reload from disk.
    req_cache.invalidateImmutableCache();
    var adm5: ?*mongrelkv.AdmittedRequest = null;
    try testing.expect(request_mod.admitDirect(&req_cache, a, base_req, &lcfg, &geo, model_dir, &adm5) == null);
    defer adm5.?.deinit();
    try testing.expect(!adm5.?.immutable_cache_hit);
    try testing.expectEqual(@as(u64, 1), req_cache.snapshotStats().base_fp_disk_reads);
}

test "mongrelkv wave2: Issue 4 partial-overlap slice-injection with captured_token_origin delta_pos & out-of-slice validation" {
    const a = testing.allocator;
    const n_tokens: u32 = 8;
    const n_kv_heads: u16 = 2;
    const head_dim: u16 = 64;
    const elems: usize = @as(usize, n_tokens) * n_kv_heads * head_dim;

    var lspecs = [_]mongrelkv.LayerSpec{
        .{ .kind = .full, .head_dim = head_dim, .n_kv_heads = n_kv_heads, .rope_dim = head_dim, .rope_base = 10000.0, .rope_style = .neox },
        .{ .kind = .full, .head_dim = head_dim, .n_kv_heads = n_kv_heads, .rope_dim = head_dim, .rope_base = 10000.0, .rope_style = .neox },
    };
    const geo: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .num_hidden_layers = 2,
        .max_context = 1024,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .layers = &lspecs,
    };

    var ks: [2][]f32 = undefined;
    var vs: [2][]f32 = undefined;
    for (0..2) |li| {
        ks[li] = try a.alloc(f32, elems);
        vs[li] = try a.alloc(f32, elems);
        for (0..elems) |i| {
            ks[li][i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 19 + li * 37) % 31)) - 15)) * 0.0625;
            vs[li][i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 11 + li * 23) % 29)) - 14)) * 0.0625;
        }
    }
    defer for (0..2) |li| {
        a.free(ks[li]);
        a.free(vs[li]);
    };

    for ([_]mk.mk_mkkv_quant_t{ mk.MK_MKKV_QUANT_BF16, mk.MK_MKKV_QUANT_INT8_G32, mk.MK_MKKV_QUANT_INT4_G32 }) |q| {
        // Encode 4 canonical quantized layers via `mk_mkkv_encode_v2` (FA_5_11_17_23), then
        // repack the first 2 layers verbatim into a canonical `scope_id=8` (`generic_global`)
        // page for our 2-layer pure-GQA model (`layer_ids = [0, 1]`).
        var inputs4: [4]mk.mk_mkkv_layer_input_t = .{
            .{ .layer_id = 5, .head_dim = head_dim, .is_global = 1, .quant = q, .k_f32 = ks[0].ptr, .v_f32 = vs[0].ptr },
            .{ .layer_id = 11, .head_dim = head_dim, .is_global = 1, .quant = q, .k_f32 = ks[1].ptr, .v_f32 = vs[1].ptr },
            .{ .layer_id = 17, .head_dim = head_dim, .is_global = 1, .quant = q, .k_f32 = ks[0].ptr, .v_f32 = vs[0].ptr },
            .{ .layer_id = 23, .head_dim = head_dim, .is_global = 1, .quant = q, .k_f32 = ks[1].ptr, .v_f32 = vs[1].ptr },
        };
        var raw4_ptr: [*c]u8 = null;
        var raw4_len: usize = 0;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_encode_v2(mk.MK_SCOPE_FA_5_11_17_23, n_tokens, n_kv_heads, &inputs4, 4, 0, &raw4_ptr, &raw4_len));
        defer mk.mk_free(raw4_ptr);
        const raw4 = raw4_ptr[0..raw4_len];
        // Compute exact byte size of each uniform layer block in v2: (raw4_len - 20) / 4.
        const per_layer_bytes = (raw4_len - 20) / 4;
        const wire = try a.alloc(u8, 20 + 2 * per_layer_bytes);
        defer a.free(wire);
        @memcpy(wire[0..20], raw4[0..20]);
        wire[6] = 8; // scope_id = generic_global
        std.mem.writeInt(u16, wire[16..18], 2, .little); // n_layers = 2
        @memcpy(wire[20 .. 20 + 2 * per_layer_bytes], raw4[20 .. 20 + 2 * per_layer_bytes]);
        std.mem.writeInt(u16, wire[20..22], 0, .little); // layer 0
        std.mem.writeInt(u16, wire[20 + per_layer_bytes ..][0..2], 1, .little); // layer 1

        // Test P_orig == 0 (+16), P_orig == 16 with pos_offset == 64 (+48), and negative delta (P_orig == 64, pos_offset == 8 -> -56)!
        const cases = [_]struct { pos_offset: u32, p_orig: u32, src_start: u32, load_cnt: u32 }{
            .{ .pos_offset = 16, .p_orig = 0, .src_start = 3, .load_cnt = 5 },
            .{ .pos_offset = 64, .p_orig = 16, .src_start = 2, .load_cnt = 6 },
            .{ .pos_offset = 8, .p_orig = 64, .src_start = 5, .load_cnt = 3 },
        };
        for (cases) |c| {
            var vp: security.VerifiedPage = .{
                .bytes = wire,
                .crc32 = security.computeCrc32(wire),
                .sha256_hex = security.computeSha256Hex(wire),
                .captured_token_origin = c.p_orig,
            };
            for ([_]mongrelkv.KvTargetDtype{ .f32, .bf16 }) |dt| {
                var full = try page_mod.stageVerifiedPage(a, &vp, &geo, .{ .pos_offset = c.pos_offset, .kv_dtype_override = dt });
                defer full.deinit();
                var part = try page_mod.stageVerifiedPage(a, &vp, &geo, .{
                    .pos_offset = c.pos_offset,
                    .source_token_start = c.src_start,
                    .load_token_count = c.load_cnt,
                    .kv_dtype_override = dt,
                });
                defer part.deinit();

                try testing.expectEqual(c.src_start, part.source_token_start);
                try testing.expectEqual(c.load_cnt, part.effectiveLoadTokens());
                try testing.expectEqual(c.pos_offset + c.src_start, part.destinationStart());

                const eb: usize = if (dt == .bf16) 2 else 4;
                const row_b: usize = @as(usize, n_kv_heads) * head_dim * eb;
                for (0..2) |li| {
                    try testing.expectEqualSlices(u8, full.kv_layers[li].kBytes()[c.src_start * row_b ..][0 .. c.load_cnt * row_b], part.kv_layers[li].kBytes());
                    try testing.expectEqualSlices(u8, full.kv_layers[li].vBytes()[c.src_start * row_b ..][0 .. c.load_cnt * row_b], part.kv_layers[li].vBytes());
                }
            }
        }

        // Out-of-slice wire corruption (token 0 when requesting [3..8)) MUST STILL fail closed!
        if (q == mk.MK_MKKV_QUANT_BF16 or q == mk.MK_MKKV_QUANT_INT8_G32) {
            const corrupt = try a.dupe(u8, wire);
            defer a.free(corrupt);
            // Layer 0 K payload starts immediately after 20B header + 24B v2 descriptor = offset 44.
            if (q == mk.MK_MKKV_QUANT_BF16) {
                std.mem.writeInt(u16, corrupt[44..46], 0x7FC0, .little); // qNaN in token 0
            } else {
                corrupt[44] = 0x80; // illegal INT8 q = -128 in token 0
            }
            var vp_bad: security.VerifiedPage = .{
                .bytes = corrupt,
                .crc32 = security.computeCrc32(corrupt),
                .sha256_hex = security.computeSha256Hex(corrupt),
            };
            const exp_err = if (q == mk.MK_MKKV_QUANT_BF16) error.NonFiniteValue else error.DecodeFailed;
            try testing.expectError(exp_err, page_mod.stageVerifiedPage(a, &vp_bad, &geo, .{
                .pos_offset = 16,
                .source_token_start = 3,
                .load_token_count = 5,
            }));
        }
    }
}

test "mongrelkv fix2: stat-verified hydrated-first fast path, pin reject, strict_disk_reverify, symlink reject, and ctime tamper guard" {
    const builtin = @import("builtin");
    const c_fs = struct {
        extern "c" fn symlink([*:0]const u8, [*:0]const u8) c_int;
        extern "c" fn utimensat(c_int, [*:0]const u8, *const [2]std.c.timespec, c_int) c_int;
        extern "c" fn nanosleep(*const std.c.timespec, ?*std.c.timespec) c_int;
    };

    const a = testing.allocator;
    try testing.expectEqual(@as(usize, 1024), mongrelkv.RequestCache.default_max_path_meta_entries);

    var lspecs = [_]mongrelkv.LayerSpec{
        .{ .kind = .full, .head_dim = 64, .n_kv_heads = 2, .rope_dim = 64, .rope_base = 10000.0, .rope_style = .neox },
        .{ .kind = .full, .head_dim = 64, .n_kv_heads = 2, .rope_dim = 64, .rope_base = 10000.0, .rope_style = .neox },
    };
    const geo: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .num_hidden_layers = 2,
        .max_context = 512,
        .n_kv_heads = 2,
        .head_dim = 64,
        .layers = &lspecs,
    };

    const n_tokens: u32 = 4;
    const elems: usize = @as(usize, n_tokens) * 2 * 64;
    const kbuf = try a.alloc(f32, elems);
    defer a.free(kbuf);
    const vbuf = try a.alloc(f32, elems);
    defer a.free(vbuf);
    for (0..elems) |i| {
        kbuf[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.0625;
        vbuf[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 17)) - 8)) * 0.0625;
    }
    var inputs = [_]mk.mk_mkkv_layer_input_t{
        .{ .layer_id = 0, .head_dim = 64, .is_global = 1, .quant = mk.MK_MKKV_QUANT_BF16, .k_f32 = kbuf.ptr, .v_f32 = vbuf.ptr },
        .{ .layer_id = 1, .head_dim = 64, .is_global = 1, .quant = mk.MK_MKKV_QUANT_BF16, .k_f32 = kbuf.ptr, .v_f32 = vbuf.ptr },
    };
    var enc_ptr: [*c]u8 = null;
    var enc_len: usize = 0;
    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_encode_v2(mk.MK_SCOPE_GENERIC_GLOBAL, n_tokens, 2, &inputs[0], inputs.len, 0, &enc_ptr, &enc_len));
    defer mk.mk_free(enc_ptr);
    const wire = enc_ptr[0..enc_len];
    const good_sha = security.computeSha256Hex(wire);
    const good_crc = security.computeCrc32(wire);

    var tmpl = "/tmp/nano-mk-fix2-XXXXXX".*;
    const tmp_dir = std.mem.span(mkdtemp(&tmpl) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(tmp_dir);

    const page_path = try std.fmt.allocPrintSentinel(a, "{s}/page.mkkv", .{tmp_dir}, 0);
    defer a.free(page_path);
    defer _ = unlink(page_path);
    try writeFileBytes(page_path, wire);

    var req_cache = mongrelkv.RequestCache.init(a, .{});
    defer req_cache.deinit();

    var lcfg: mongrelkv.LaunchConfig = .{
        .arena = std.heap.ArenaAllocator.init(a),
        .allowed_dirs = &.{tmp_dir},
        .immutable_page_cache = false,
        .strict_disk_reverify = false,
    };
    defer lcfg.deinit();

    const MockHydrated = struct {
        resident: bool = false,
        sha256: [64]u8 = @splat(0),
        crc32: u32 = 0,

        fn isResident(
            raw: *const anyopaque,
            summary: *const mongrelkv.VerifiedPageSummary,
            _: u32,
            _: i64,
            _: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
            _: [32]u8,
        ) bool {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            return self.resident and self.crc32 == summary.page_crc32 and std.mem.eql(u8, &self.sha256, &summary.page_sha256);
        }
    };
    var hydrated: MockHydrated = .{};
    const probe: mongrelkv.HydratedResidencyProbe = .{
        .ctx = &hydrated,
        .is_resident_fn = MockHydrated.isResident,
    };

    const base_req: mongrelkv.DirectRequest = .{
        .page_path = "page.mkkv",
        .tenant_id = "tenant-a",
        .expected_crc32 = good_crc,
        .expected_sha256 = &good_sha,
    };

    // 1. Cold admission: hydrated miss -> 1 disk read, populates lightweight path_meta.
    var adm1: ?*mongrelkv.AdmittedRequest = null;
    try testing.expect(request_mod.admitDirectWithProbe(&req_cache, a, base_req, &lcfg, &geo, null, probe, &adm1) == null);
    defer adm1.?.deinit();
    try testing.expect(!adm1.?.stat_path_hit);
    try testing.expect(adm1.?.page_bytes != null);
    try testing.expectEqual(@as(u64, 1), req_cache.snapshotStats().disk_bundle_reads);
    try testing.expectEqual(@as(usize, 1), req_cache.snapshotStats().path_meta_entries);

    // Mark page resident in hydrated cache -> warm hit under default `immutable_page_cache=false`
    // MUST perform ZERO disk blob reads and ZERO re-hash!
    hydrated.resident = true;
    hydrated.sha256 = adm1.?.page_sha256;
    hydrated.crc32 = adm1.?.page_crc32;

    var adm2: ?*mongrelkv.AdmittedRequest = null;
    try testing.expect(request_mod.admitDirectWithProbe(&req_cache, a, base_req, &lcfg, &geo, null, probe, &adm2) == null);
    defer adm2.?.deinit();
    try testing.expect(adm2.?.stat_path_hit);
    try testing.expect(adm2.?.page_bytes == null);
    try testing.expectEqualSlices(u8, &adm1.?.page_sha256, &adm2.?.page_sha256);
    try testing.expectEqual(@as(u64, 1), req_cache.snapshotStats().disk_bundle_reads);
    try testing.expectEqual(@as(u64, 1), req_cache.snapshotStats().stat_path_hits);

    // 2. Fail-closed digest-pin mismatch on warm stat-verified hit (ZERO disk read!).
    {
        var bad_sha = good_sha;
        bad_sha[0] = if (bad_sha[0] == '0') '1' else '0';
        var bad_req = base_req;
        bad_req.expected_sha256 = &bad_sha;
        var adm_bad: ?*mongrelkv.AdmittedRequest = null;
        try testing.expect(request_mod.admitDirectWithProbe(&req_cache, a, bad_req, &lcfg, &geo, null, probe, &adm_bad) != null);
        try testing.expect(adm_bad == null);

        var bad_crc_req = base_req;
        bad_crc_req.expected_crc32 = good_crc ^ 1;
        try testing.expect(request_mod.admitDirectWithProbe(&req_cache, a, bad_crc_req, &lcfg, &geo, null, probe, &adm_bad) != null);
        try testing.expectEqual(@as(u64, 1), req_cache.snapshotStats().disk_bundle_reads);
    }

    // 3. `strict_disk_reverify=true` forces full disk re-read on every hit.
    {
        lcfg.strict_disk_reverify = true;
        defer lcfg.strict_disk_reverify = false;
        var adm_s: ?*mongrelkv.AdmittedRequest = null;
        try testing.expect(request_mod.admitDirectWithProbe(&req_cache, a, base_req, &lcfg, &geo, null, probe, &adm_s) == null);
        defer adm_s.?.deinit();
        try testing.expect(!adm_s.?.stat_path_hit);
        try testing.expect(adm_s.?.page_bytes != null);
        try testing.expectEqual(@as(u64, 2), req_cache.snapshotStats().disk_bundle_reads);
    }

    // 4. Symlink rejection (`O_NOFOLLOW` / `AT_SYMLINK_NOFOLLOW`).
    {
        const sym_path = try std.fmt.allocPrintSentinel(a, "{s}/page_sym.mkkv", .{tmp_dir}, 0);
        defer a.free(sym_path);
        try testing.expectEqual(@as(c_int, 0), c_fs.symlink(page_path, sym_path));
        defer _ = unlink(sym_path);
        var sym_req = base_req;
        sym_req.page_path = "page_sym.mkkv";
        var adm_sym: ?*mongrelkv.AdmittedRequest = null;
        try testing.expect(request_mod.admitDirectWithProbe(&req_cache, a, sym_req, &lcfg, &geo, null, probe, &adm_sym) != null);
        try testing.expect(adm_sym == null);
    }

    // 5. Per-tenant invalidation evicts only target tenant, keeping sibling tenant warm.
    {
        var req_b = base_req;
        req_b.tenant_id = "tenant-b";
        var adm_b: ?*mongrelkv.AdmittedRequest = null;
        try testing.expect(request_mod.admitDirectWithProbe(&req_cache, a, req_b, &lcfg, &geo, null, probe, &adm_b) == null);
        defer adm_b.?.deinit();
        const reads_before = req_cache.snapshotStats().disk_bundle_reads;
        req_cache.invalidatePathMetaForTenant("tenant-b");

        var adm_a2: ?*mongrelkv.AdmittedRequest = null;
        try testing.expect(request_mod.admitDirectWithProbe(&req_cache, a, base_req, &lcfg, &geo, null, probe, &adm_a2) == null);
        defer adm_a2.?.deinit();
        try testing.expect(adm_a2.?.stat_path_hit);
        try testing.expectEqual(reads_before, req_cache.snapshotStats().disk_bundle_reads);
    }

    // 6. Same-size in-place O_WRONLY overwrite + mtime restore (`utimensat`) changing `ctime`
    //    MUST detect corrupted bytes fail-closed!
    if (builtin.os.tag == .linux) {
        var st_before: std.os.linux.Statx = undefined;
        try testing.expectEqual(@as(c_int, 0), std.c.statx(std.c.AT.FDCWD, page_path, 0, .{ .INO = true, .SIZE = true, .ATIME = true, .MTIME = true, .CTIME = true }, &st_before));
        const ts_sleep: std.c.timespec = .{ .sec = 0, .nsec = 20_000_000 };
        _ = c_fs.nanosleep(&ts_sleep, null);

        const tampered = try a.dupe(u8, wire);
        defer a.free(tampered);
        tampered[tampered.len - 1] ^= 0x01;
        const wfd = std.c.open(page_path, .{ .ACCMODE = .WRONLY, .NOFOLLOW = true }, @as(std.c.mode_t, 0));
        try testing.expect(wfd >= 0);
        var written: usize = 0;
        while (written < tampered.len) {
            const n = std.c.write(wfd, tampered[written..].ptr, tampered.len - written);
            try testing.expect(n > 0);
            written += @intCast(n);
        }
        _ = std.c.close(wfd);
        const restore_times: [2]std.c.timespec = .{
            .{ .sec = @intCast(st_before.atime.sec), .nsec = @intCast(st_before.atime.nsec) },
            .{ .sec = @intCast(st_before.mtime.sec), .nsec = @intCast(st_before.mtime.nsec) },
        };
        try testing.expectEqual(@as(c_int, 0), c_fs.utimensat(std.c.AT.FDCWD, page_path, &restore_times, 0));

        var st_after: std.os.linux.Statx = undefined;
        try testing.expectEqual(@as(c_int, 0), std.c.statx(std.c.AT.FDCWD, page_path, 0, .{ .INO = true, .SIZE = true, .ATIME = true, .MTIME = true, .CTIME = true }, &st_after));
        try testing.expectEqual(st_before.ino, st_after.ino);
        try testing.expectEqual(st_before.size, st_after.size);
        try testing.expectEqual(st_before.mtime.sec, st_after.mtime.sec);
        try testing.expectEqual(st_before.mtime.nsec, st_after.mtime.nsec);
        try testing.expect(st_before.ctime.sec != st_after.ctime.sec or st_before.ctime.nsec != st_after.ctime.nsec);

        const stale_before = req_cache.snapshotStats().stat_path_stale_evictions;
        const reads_before = req_cache.snapshotStats().disk_bundle_reads;
        var adm_tamper: ?*mongrelkv.AdmittedRequest = null;
        try testing.expect(request_mod.admitDirectWithProbe(&req_cache, a, base_req, &lcfg, &geo, null, probe, &adm_tamper) != null);
        try testing.expect(adm_tamper == null);
        try testing.expect(req_cache.snapshotStats().stat_path_stale_evictions > stale_before);
        try testing.expect(req_cache.snapshotStats().disk_bundle_reads > reads_before);
    }
}
