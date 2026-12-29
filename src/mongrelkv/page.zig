//! MongrelKV page decoding, FP64 RoPE rebasing, architecture compatibility checks,
//! and two-phase atomic staging for `MKKV` v1/v2, `MHSP` v1/v2, and `CHSP` v1/v2.
//! Consumes the canonical C11 `mongrelkv.h` library directly (zero duplicated wire codec).

const std = @import("std");
const mk = @import("mongrelkv_c");
const security = @import("security.zig");

pub const PageFormat = enum {
    mkkv,
    mhsp,
    chsp,
};

pub const RopeStyle = enum {
    proportional,
    neox,
    norm,
    none,

    pub fn toC(self: RopeStyle) mk.mk_rope_style_t {
        return switch (self) {
            .proportional => mk.MK_ROPE_PROPORTIONAL,
            .neox => mk.MK_ROPE_NEOX,
            .norm => mk.MK_ROPE_NORM,
            .none => mk.MK_ROPE_NONE,
        };
    }
};

pub const LayerSpec = struct {
    kind: enum { full, sliding, gdn, mamba2, other } = .full,
    head_dim: u32 = 0,
    n_kv_heads: u32 = 0,
    rope_dim: u32 = 0,
    rope_base: f64 = 10000.0,
    rope_style: RopeStyle = .neox,
    freq_scale: f64 = 1.0,
    has_k_norm_after_rope: bool = false,
    yarn_ext_factor: f64 = 0.0,
};

pub const ArchFamily = enum {
    standard_or_gemma,
    hybrid_mhsp,
    nemotron_h_cascade,
    other,
};

/// Architecture-neutral target model geometry used for fail-closed validation and RoPE rebasing.
pub const ModelGeometry = struct {
    arch: ArchFamily = .standard_or_gemma,
    model_type: []const u8 = "",
    num_hidden_layers: u32 = 0,
    hidden_size: u32 = 0,
    vocab_size: u32 = 0,
    max_context: u32 = 0,
    n_kv_heads: u32 = 0,
    head_dim: u32 = 0,
    global_head_dim: u32 = 0,
    has_sliding_window: bool = false,
    sliding_window: u32 = 0,
    sliding_window_pattern: u32 = 0,
    rope_proportional: bool = false,
    rope_theta: f64 = 10000.0,
    rope_local_base: f64 = 10000.0,
    partial_rotary_factor_global: f64 = 1.0,
    freq_scale: f64 = 1.0,
    has_k_norm_after_rope: bool = false,
    yarn_ext_factor: f64 = 0.0,
    layers: []const LayerSpec = &.{},

    // Qwen4 (`MHSP`) fields
    gdn_nk: u32 = 0,
    gdn_nv: u32 = 0,
    gdn_dk: u32 = 0,
    gdn_dv: u32 = 0,
    gdn_dconv: u32 = 0,
    ple_index: u32 = 0,
    ple_conv_k: u32 = 0,
    ple_ngram: u32 = 0,
    hc: u32 = 0,
    idx_hd: u32 = 0,
    idx_kpool: u32 = 0,

    // Nemotron-H / Cascade 3 (`CHSP`) fields (fails closed as UnsupportedArchitecture on non-NemotronH models)
    ssm_conv_kernel: u32 = 0,
    ssm_inner_size: u32 = 0,
    ssm_n_groups: u32 = 0,
    ssm_state_size: u32 = 0,
    ssm_n_heads: u32 = 0,
    ssm_head_dim: u32 = 0,

    pub fn layerSpec(self: *const ModelGeometry, layer_id: u32) LayerSpec {
        if (layer_id < self.layers.len) return self.layers[layer_id];
        const is_global = !self.has_sliding_window or self.sliding_window_pattern == 0 or
            ((layer_id % self.sliding_window_pattern) == self.sliding_window_pattern - 1);
        const hd = if (is_global and self.global_head_dim > 0) self.global_head_dim else self.head_dim;
        const rdim: u32 = if (is_global)
            @intFromFloat(@round(@as(f64, @floatFromInt(hd)) * self.partial_rotary_factor_global))
        else
            hd;
        return .{
            .kind = if (is_global) .full else .sliding,
            .head_dim = hd,
            .n_kv_heads = self.n_kv_heads,
            .rope_dim = rdim,
            .rope_base = if (is_global) self.rope_theta else self.rope_local_base,
            .rope_style = if (is_global and self.rope_proportional) .proportional else .neox,
            .freq_scale = self.freq_scale,
            .has_k_norm_after_rope = self.has_k_norm_after_rope,
            .yarn_ext_factor = self.yarn_ext_factor,
        };
    }
};

pub const HydrateError = error{
    UnknownMagic,
    DecodeFailed,
    NonFiniteValue,
    UnsupportedArchitecture,
    UnsupportedPosOffset,
    UnsupportedRopeRebase,
    GeometryMismatch,
    HybridFingerprintMismatch,
    ContextOverflow,
    ToctouMismatch,
    OutOfMemory,
};

/// Staged K/V layer in engine `[1, n_kv_heads, n_tokens, head_dim]` contiguous FP32 order.
pub const StagedKvLayer = struct {
    layer_id: u32,
    is_global: bool,
    n_kv_heads: u32,
    n_tokens: u32,
    head_dim: u32,
    k_bhtd: []f32,
    v_bhtd: []f32,

    pub fn deinit(self: *StagedKvLayer, allocator: std.mem.Allocator) void {
        allocator.free(self.k_bhtd);
        allocator.free(self.v_bhtd);
    }
};

pub const StagedQsaIndexer = struct {
    layer_id: u32,
    idx_hd: u32,
    pool_stride: u32,
    n_pool: u32,
    ring_f32: []f32,
    pooled_f32: []f32,

    pub fn deinit(self: *StagedQsaIndexer, allocator: std.mem.Allocator) void {
        allocator.free(self.ring_f32);
        allocator.free(self.pooled_f32);
    }
};

pub const StagedRecurrentLayer = struct {
    layer_id: u32,
    conv_rows: u32,
    conv_dim: u32,
    conv_f32: []f32,
    state_d0: u32, // GDN: nv; Mamba2: ssm_n_heads
    state_d1: u32, // GDN: dv; Mamba2: ssm_head_dim
    state_d2: u32, // GDN: dk; Mamba2: ssm_state_size
    state_f32: []f32,

    pub fn deinit(self: *StagedRecurrentLayer, allocator: std.mem.Allocator) void {
        allocator.free(self.conv_f32);
        allocator.free(self.state_f32);
    }
};

/// Fully decoded, validated, RoPE-rebased, finite CPU-side hydration plan (Phase 1 of two-phase atomic injection).
/// Also holds scheduler-pinned `page_sha256` + `page_crc32` + staged payload digest for worker-side TOCTOU checks.
pub const StagedHydration = struct {
    allocator: std.mem.Allocator,
    format: PageFormat,
    version: u16,
    n_tokens: u32,
    pos_offset: u32,
    captured_token_origin: u32,
    sparse_swa_compacted: bool,
    page_crc32: u32,
    page_sha256: [64]u8,
    isolation_salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
    cache_variant: u64,
    staged_sha256: [64]u8,

    kv_layers: []StagedKvLayer = &.{},
    qsa_indexers: []StagedQsaIndexer = &.{},
    recurrent_layers: []StagedRecurrentLayer = &.{},

    // MHSP PLE + token history + nextn hidden
    ple_layer_id: u32 = 0,
    ple_conv_rows: u32 = 0,
    ple_conv_dim: u32 = 0,
    ple_conv_f32: []f32 = &.{},
    tok_hist: []i32 = &.{},
    last_h_nextn_f32: []f32 = &.{},
    has_mtp_layer: bool = false,

    // CHSP metadata
    chsp_rope_dim: u32 = 0,
    last_hidden_f32: []f32 = &.{},

    pub fn deinit(self: *StagedHydration) void {
        const a = self.allocator;
        for (self.kv_layers) |*l| l.deinit(a);
        if (self.kv_layers.len > 0) a.free(self.kv_layers);
        for (self.qsa_indexers) |*q| q.deinit(a);
        if (self.qsa_indexers.len > 0) a.free(self.qsa_indexers);
        for (self.recurrent_layers) |*r| r.deinit(a);
        if (self.recurrent_layers.len > 0) a.free(self.recurrent_layers);
        if (self.ple_conv_f32.len > 0) a.free(self.ple_conv_f32);
        if (self.tok_hist.len > 0) a.free(self.tok_hist);
        if (self.last_h_nextn_f32.len > 0) a.free(self.last_h_nextn_f32);
        if (self.last_hidden_f32.len > 0) a.free(self.last_hidden_f32);
        self.* = undefined;
    }

    /// Worker-side TOCTOU verification against scheduler-pinned page SHA-256, CRC32, and staged FP32 digest.
    pub fn verifyStagedIntegrity(self: *const StagedHydration, expected_sha256: []const u8, expected_crc32: u32) HydrateError!void {
        if (self.page_crc32 != expected_crc32) return error.ToctouMismatch;
        const ok = security.ctEqHex32(&self.page_sha256, expected_sha256) catch return error.ToctouMismatch;
        if (!ok) return error.ToctouMismatch;
        const recomputed = computeStagedDigest(self);
        if (mk.mk_ct_eq(&recomputed, &self.staged_sha256, 64) == 0) return error.ToctouMismatch;
    }
};

pub fn detectFormat(bytes: []const u8) ?PageFormat {
    const fmt = mk.mk_detect_format(if (bytes.len == 0) null else bytes.ptr, bytes.len);
    return switch (fmt) {
        mk.MK_FORMAT_MKKV => .mkkv,
        mk.MK_FORMAT_MHSP => .mhsp,
        mk.MK_FORMAT_CHSP => .chsp,
        else => null,
    };
}

/// Linearize the chronological trailing `tail_rows = @min(n_pos, @min(max_rows, ring_rows))`
/// rows ending at logical position `n_pos` from an `MHSP` circular `indexer_ring` indexed by `pos % ring_rows`
/// (typically 64 entries, `pos & 63`).
pub fn linearizeCircularQsaRing(
    allocator: std.mem.Allocator,
    ring_f32: []const f32,
    idx_hd: u32,
    n_pos: u32,
    max_rows: u32,
) HydrateError!struct { rows: u32, data: []f32 } {
    if (idx_hd == 0 or n_pos == 0 or max_rows == 0 or ring_f32.len == 0) {
        return .{ .rows = 0, .data = &.{} };
    }
    const hd: usize = idx_hd;
    if (ring_f32.len % hd != 0) return error.GeometryMismatch;
    const ring_rows: usize = ring_f32.len / hd;
    if (ring_rows == 0) return error.GeometryMismatch;
    const tail_rows: usize = @min(@as(usize, n_pos), @min(@as(usize, max_rows), ring_rows));
    const start_pos: usize = @as(usize, n_pos) - tail_rows;
    const out = allocator.alloc(f32, tail_rows * hd) catch return error.OutOfMemory;
    for (0..tail_rows) |m| {
        const slot = (start_pos + m) % ring_rows;
        @memcpy(out[m * hd .. (m + 1) * hd], ring_f32[slot * hd .. (slot + 1) * hd]);
    }
    return .{ .rows = @intCast(tail_rows), .data = out };
}

/// Extract the exact trailing `ctx_len = @min(8, ngram_size -| 1)` PLE token history,
/// left-padding with `eos_token_id` when `tok_hist.len < ctx_len` (matching `qwen4_ple`).
pub fn extractPlePrevTail(tok_hist: []const i32, ngram_size: u32, eos_token_id: u32) [8]u32 {
    var out: [8]u32 = @splat(eos_token_id);
    const ctx_len: usize = @min(out.len, @as(usize, ngram_size -| 1));
    if (ctx_len == 0 or tok_hist.len == 0) return out;
    const take: usize = @min(ctx_len, tok_hist.len);
    const src_start: usize = tok_hist.len - take;
    const dst_start: usize = ctx_len - take;
    for (0..take) |i| {
        const raw = tok_hist[src_start + i];
        out[dst_start + i] = if (raw >= 0) @intCast(raw) else eos_token_id;
    }
    return out;
}

/// Transpose `[T, H, D]` (MongrelKV wire layout) to `[1, H, T, D]` (engine KVCache layout)
/// while verifying every element is finite.
pub fn transposeThdToBhtdChecked(
    src_thd: []const f32,
    dst_bhtd: []f32,
    n_tokens: usize,
    n_kv_heads: usize,
    head_dim: usize,
) HydrateError!void {
    const expected = n_tokens * n_kv_heads * head_dim;
    if (src_thd.len != expected or dst_bhtd.len != expected) return error.GeometryMismatch;
    for (0..n_tokens) |t| {
        for (0..n_kv_heads) |h| {
            const src_off = (t * n_kv_heads + h) * head_dim;
            const dst_off = (h * n_tokens + t) * head_dim;
            for (0..head_dim) |d| {
                const v = src_thd[src_off + d];
                if (!std.math.isFinite(v)) return error.NonFiniteValue;
                dst_bhtd[dst_off + d] = v;
            }
        }
    }
}

/// Apply canonical FP64-accumulated RoPE rebasing to `[n_vecs, head_dim]` keys via `mk_rope_rebase_keys_f32`.
pub fn rebaseRopeKeysF32(
    keys: []f32,
    n_vecs: usize,
    delta_pos: i64,
    style: RopeStyle,
    head_dim: usize,
    rope_dim: usize,
    rope_base: f64,
    freq_scale: f64,
    has_k_norm_after_rope: bool,
    yarn_ext_factor: f64,
) HydrateError!void {
    if (delta_pos != 0 and yarn_ext_factor != 0.0) return error.UnsupportedRopeRebase;
    var params: mk.mk_rope_params_t = .{
        .style = style.toC(),
        .head_dim = head_dim,
        .rope_dim = rope_dim,
        .rope_base = rope_base,
        .freq_scale = freq_scale,
        .has_k_norm_after_rope = if (has_k_norm_after_rope) 1 else 0,
        .ext_factor = yarn_ext_factor,
    };
    const st = mk.mk_rope_rebase_keys_f32(
        if (keys.len == 0) null else keys.ptr,
        n_vecs,
        delta_pos,
        &params,
    );
    if (st == mk.MK_OK) return;
    if (st == mk.MK_ERR_UNSUPPORTED) return error.UnsupportedRopeRebase;
    if (st == mk.MK_ERR_NON_FINITE) return error.NonFiniteValue;
    return error.DecodeFailed;
}

pub const StageOptions = struct {
    pos_offset: u32 = 0,
    tenant_id: []const u8 = "",
    strict_bolt_geometry: bool = false,
    expected_model_fp: ?[32]u8 = null,
    expected_tokenizer_fp: ?[32]u8 = null,
    expected_adapter_fp: ?[32]u8 = null,
    expected_prefix_token_sha256: ?[32]u8 = null,
};

/// Phase 1: Decode, validate geometry/architecture/RoPE/finiteness, and build a complete
/// CPU-side `StagedHydration` without mutating any live GPU/cache state.
pub fn stageVerifiedPage(
    allocator: std.mem.Allocator,
    verified: *const security.VerifiedPage,
    geo: *const ModelGeometry,
    opts: StageOptions,
) HydrateError!StagedHydration {
    const fmt = detectFormat(verified.bytes) orelse return error.UnknownMagic;
    const sha_slice = [_][]const u8{&verified.sha256_hex};
    const salt = security.computePrefixCacheIsolationSalt(
        opts.tenant_id,
        &sha_slice,
        if (verified.system_prompt_sha256) |*s| s else null,
        if (verified.vo_basis_sha256) |*b| b else null,
        opts.pos_offset,
    );
    var staged = switch (fmt) {
        .mkkv => try stageMkkv(allocator, verified, geo, opts, salt),
        .mhsp => try stageMhsp(allocator, verified, geo, opts, salt),
        .chsp => try stageChsp(allocator, verified, geo, opts, salt),
    };
    staged.staged_sha256 = computeStagedDigest(&staged);
    return staged;
}

fn stageMkkv(
    allocator: std.mem.Allocator,
    verified: *const security.VerifiedPage,
    geo: *const ModelGeometry,
    opts: StageOptions,
    salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
) HydrateError!StagedHydration {
    var page: mk.mk_mkkv_page_t = undefined;
    const st = mk.mk_mkkv_parse(
        verified.bytes.ptr,
        verified.bytes.len,
        if (opts.strict_bolt_geometry) 1 else 0,
        &page,
    );
    if (st != mk.MK_OK) return mapCStatus(st);
    defer mk.mk_mkkv_page_free(&page);

    if (geo.arch != .standard_or_gemma) return error.UnsupportedArchitecture;
    if (geo.num_hidden_layers == 0 or geo.n_kv_heads == 0) return error.GeometryMismatch;
    if (page.n_kv_heads != geo.n_kv_heads) return error.GeometryMismatch;
    const end_pos = std.math.add(u64, opts.pos_offset, page.n_tokens) catch return error.ContextOverflow;
    if (geo.max_context > 0 and end_pos >= geo.max_context) return error.ContextOverflow;

    const delta_pos: i64 = @as(i64, opts.pos_offset) - @as(i64, verified.captured_token_origin);
    const n_layers: usize = page.n_layers;
    var expected_global: usize = 0;
    var expected_swa: usize = 0;
    for (0..geo.num_hidden_layers) |li| {
        switch (geo.layerSpec(@intCast(li)).kind) {
            .full => expected_global += 1,
            .sliding => expected_swa += 1,
            .gdn, .mamba2, .other => return error.UnsupportedArchitecture,
        }
    }
    const seen_layer_ids = allocator.alloc(bool, geo.num_hidden_layers) catch return error.OutOfMemory;
    defer allocator.free(seen_layer_ids);
    @memset(seen_layer_ids, false);
    var seen_global: usize = 0;
    var seen_swa: usize = 0;
    var has_local = false;
    for (0..n_layers) |i| {
        const lv = page.layers[i];
        if (lv.layer_id >= geo.num_hidden_layers) return error.GeometryMismatch;
        if (seen_layer_ids[lv.layer_id]) return error.GeometryMismatch;
        seen_layer_ids[lv.layer_id] = true;
        const lspec = geo.layerSpec(lv.layer_id);
        if (lspec.kind == .gdn or lspec.kind == .mamba2 or lspec.kind == .other) return error.UnsupportedArchitecture;
        // MKKV v2 derives `lv.is_global` from Bolt's `{5,11,17,23}` helper; classify layers using
        // the target model's own geometry (`lspec.kind`) so pure full-attention and non-Bolt SWA
        // models are never tied to Bolt layer indices. In MKKV v1 on SWA models, the wire `is_global`
        // bit is explicit and must agree with `lspec.kind`.
        if (page.version == mk.MK_MKKV_VERSION_V1 and geo.has_sliding_window and ((lv.is_global != 0) != (lspec.kind == .full))) {
            return error.GeometryMismatch;
        }
        if (lspec.kind == .sliding) {
            has_local = true;
            seen_swa += 1;
        } else {
            seen_global += 1;
        }
        if (lspec.head_dim > 0 and lv.head_dim != lspec.head_dim) return error.GeometryMismatch;
    }
    // Every global layer in `geo` MUST be hydrated (for pure full-attention models, all layers).
    // Partial-SWA scopes (`fa_plus_22`, `fa_plus_top17`) are permitted to stage with `has_local=true`
    // and `sparse_swa_compacted=true`; backends without SWA skip-masking fail closed at hydration.
    if (seen_global != expected_global) return error.GeometryMismatch;
    // `spec/MKKV-v2.md` §6: non-zero delta_pos MUST fail closed on pages containing local SWA layers.
    if (delta_pos != 0 and has_local) return error.UnsupportedRopeRebase;
    if (opts.pos_offset > 0 and has_local) return error.UnsupportedPosOffset;

    var kv_layers = allocator.alloc(StagedKvLayer, n_layers) catch return error.OutOfMemory;
    var built: usize = 0;
    errdefer {
        for (kv_layers[0..built]) |*l| l.deinit(allocator);
        allocator.free(kv_layers);
    }

    for (0..n_layers) |i| {
        const lv = page.layers[i];
        const elems = std.math.mul(usize, @as(usize, page.n_tokens), std.math.mul(usize, @as(usize, page.n_kv_heads), @as(usize, lv.head_dim)) catch return error.GeometryMismatch) catch return error.GeometryMismatch;
        const k_thd = allocator.alloc(f32, elems) catch return error.OutOfMemory;
        defer allocator.free(k_thd);
        const v_thd = allocator.alloc(f32, elems) catch return error.OutOfMemory;
        defer allocator.free(v_thd);

        const dst = mk.mk_mkkv_dequantize_layer(&page, i, k_thd.ptr, v_thd.ptr, elems);
        if (dst != mk.MK_OK) return mapCStatus(dst);

        const lspec = geo.layerSpec(lv.layer_id);
        if (delta_pos != 0) {
            const n_vecs = @as(usize, page.n_tokens) * @as(usize, page.n_kv_heads);
            try rebaseRopeKeysF32(
                k_thd,
                n_vecs,
                delta_pos,
                lspec.rope_style,
                lv.head_dim,
                lspec.rope_dim,
                lspec.rope_base,
                lspec.freq_scale,
                lspec.has_k_norm_after_rope,
                lspec.yarn_ext_factor,
            );
        }

        const k_bhtd = allocator.alloc(f32, elems) catch return error.OutOfMemory;
        errdefer allocator.free(k_bhtd);
        const v_bhtd = allocator.alloc(f32, elems) catch return error.OutOfMemory;
        errdefer allocator.free(v_bhtd);

        try transposeThdToBhtdChecked(k_thd, k_bhtd, page.n_tokens, page.n_kv_heads, lv.head_dim);
        try transposeThdToBhtdChecked(v_thd, v_bhtd, page.n_tokens, page.n_kv_heads, lv.head_dim);

        kv_layers[i] = .{
            .layer_id = lv.layer_id,
            .is_global = lspec.kind == .full,
            .n_kv_heads = page.n_kv_heads,
            .n_tokens = page.n_tokens,
            .head_dim = lv.head_dim,
            .k_bhtd = k_bhtd,
            .v_bhtd = v_bhtd,
        };
        built = i + 1;
    }

    const sparse_swa = geo.has_sliding_window and seen_swa < expected_swa;
    return .{
        .allocator = allocator,
        .format = .mkkv,
        .version = page.version,
        .n_tokens = page.n_tokens,
        .pos_offset = opts.pos_offset,
        .captured_token_origin = verified.captured_token_origin,
        .sparse_swa_compacted = sparse_swa,
        .page_crc32 = verified.crc32,
        .page_sha256 = verified.sha256_hex,
        .isolation_salt = salt,
        .cache_variant = security.variantFromIsolationSalt(&salt),
        .staged_sha256 = @splat('0'),
        .kv_layers = kv_layers,
    };
}

fn verifyHybridEnvelopeFingerprints(env: *const mk.mk_hybrid_envelope_t, opts: StageOptions) HydrateError!void {
    if (opts.expected_model_fp != null and opts.expected_tokenizer_fp != null) {
        const st = mk.mk_hybrid_envelope_verify_fingerprints(
            env,
            &opts.expected_model_fp.?,
            &opts.expected_tokenizer_fp.?,
            if (opts.expected_adapter_fp) |*p| p else null,
        );
        if (st != mk.MK_OK) return error.HybridFingerprintMismatch;
    } else {
        if (opts.expected_model_fp) |exp| {
            if (mk.mk_ct_eq(&env.model_fingerprint, &exp, 32) == 0) return error.HybridFingerprintMismatch;
        }
        if (opts.expected_tokenizer_fp) |exp| {
            if (mk.mk_ct_eq(&env.tokenizer_fingerprint, &exp, 32) == 0) return error.HybridFingerprintMismatch;
        }
        if (opts.expected_adapter_fp) |exp| {
            if (mk.mk_ct_eq(&env.adapter_fingerprint, &exp, 32) == 0) return error.HybridFingerprintMismatch;
        }
    }
    if (opts.expected_prefix_token_sha256) |exp| {
        if (mk.mk_ct_eq(&env.prefix_token_sha256, &exp, 32) == 0) return error.HybridFingerprintMismatch;
    }
}

fn stageMhsp(
    allocator: std.mem.Allocator,
    verified: *const security.VerifiedPage,
    geo: *const ModelGeometry,
    opts: StageOptions,
    salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
) HydrateError!StagedHydration {
    var page: mk.mk_mhsp_page_t = undefined;
    const st = mk.mk_mhsp_decode(verified.bytes.ptr, verified.bytes.len, &page);
    if (st != mk.MK_OK) return mapCStatus(st);
    defer mk.mk_mhsp_page_free(&page);

    // Fail closed on any architecture other than Qwen4 hybrid (`MHSP`) after verifying wire integrity.
    if (geo.arch != .hybrid_mhsp) return error.UnsupportedArchitecture;
    if (opts.pos_offset != 0 or verified.captured_token_origin != 0) return error.UnsupportedPosOffset;

    try verifyHybridEnvelopeFingerprints(&page.envelope, opts);

    // `spec/SECURITY.md` §2.3: verify internal provenance `SHA256(le32(tok_hist[0..n_pos])) == envelope.prefix_token_sha256`.
    if (page.tok_hist_len > 0) {
        if (page.tok_hist == null or page.tok_hist_len != page.envelope.n_pos) return error.GeometryMismatch;
        var pctx: mk.mk_sha256_ctx_t = undefined;
        mk.mk_sha256_init(&pctx);
        for (0..page.tok_hist_len) |ti| {
            var le4: [4]u8 = undefined;
            std.mem.writeInt(u32, &le4, @bitCast(page.tok_hist[ti]), .little);
            mk.mk_sha256_update(&pctx, &le4, 4);
        }
        var actual_prefix_sha: [32]u8 = undefined;
        mk.mk_sha256_final(&pctx, &actual_prefix_sha);
        if (mk.mk_ct_eq(&actual_prefix_sha, &page.envelope.prefix_token_sha256, 32) == 0) {
            return error.HybridFingerprintMismatch;
        }
    }

    const h = page.header;
    if (geo.num_hidden_layers > 0 and h.n_layers != geo.num_hidden_layers) return error.GeometryMismatch;
    if (geo.hidden_size > 0 and h.hidden != geo.hidden_size) return error.GeometryMismatch;
    if (geo.n_kv_heads > 0 and h.n_kv_heads != geo.n_kv_heads) return error.GeometryMismatch;
    if (geo.head_dim > 0 and h.head_dim != geo.head_dim) return error.GeometryMismatch;
    if (geo.gdn_nk > 0 and h.gdn_nk != geo.gdn_nk) return error.GeometryMismatch;
    if (geo.gdn_nv > 0 and h.gdn_nv != geo.gdn_nv) return error.GeometryMismatch;
    if (geo.gdn_dk > 0 and h.gdn_dk != geo.gdn_dk) return error.GeometryMismatch;
    if (geo.gdn_dv > 0 and h.gdn_dv != geo.gdn_dv) return error.GeometryMismatch;
    if (geo.gdn_dconv > 0 and h.gdn_dconv != geo.gdn_dconv) return error.GeometryMismatch;
    if (geo.hc > 0 and h.hc != geo.hc) return error.GeometryMismatch;
    if (geo.idx_hd > 0 and h.idx_hd != geo.idx_hd) return error.GeometryMismatch;
    if (geo.idx_kpool > 0 and h.idx_kpool != geo.idx_kpool) return error.GeometryMismatch;
    if (geo.ple_conv_k > 0 and h.ple_conv_k != geo.ple_conv_k) return error.GeometryMismatch;
    if (geo.ple_ngram > 0 and h.ple_ngram != geo.ple_ngram) return error.GeometryMismatch;
    if (geo.ple_conv_k > 0 and geo.ple_index != h.ple_index) return error.GeometryMismatch;
    if (geo.max_context > 0 and page.envelope.n_pos >= geo.max_context) return error.ContextOverflow;

    var kv_list: std.ArrayList(StagedKvLayer) = .empty;
    errdefer {
        for (kv_list.items) |*l| l.deinit(allocator);
        kv_list.deinit(allocator);
    }
    var idx_list: std.ArrayList(StagedQsaIndexer) = .empty;
    errdefer {
        for (idx_list.items) |*q| q.deinit(allocator);
        idx_list.deinit(allocator);
    }
    var rec_list: std.ArrayList(StagedRecurrentLayer) = .empty;
    errdefer {
        for (rec_list.items) |*r| r.deinit(allocator);
        rec_list.deinit(allocator);
    }

    const gdn_c: u32 = 2 * h.gdn_nk * h.gdn_dk + h.gdn_nv * h.gdn_dv;
    const kv_elems: usize = @as(usize, page.envelope.n_pos) * @as(usize, h.n_kv_heads) * @as(usize, h.head_dim);

    const seen_layers = allocator.alloc(bool, h.n_layers) catch return error.OutOfMemory;
    defer allocator.free(seen_layers);
    @memset(seen_layers, false);
    var seen_mtp = false;

    for (0..page.n_layer_rows) |i| {
        const layer = page.layers[i];
        const row = layer.row;
        if (row.layer_type == mk.MK_MHSP_LAYER_TYPE_MTP) {
            if (h.has_mtp == 0 or row.layer_id != h.n_layers or seen_mtp) return error.GeometryMismatch;
            seen_mtp = true;
            continue;
        }
        if (row.layer_type != mk.MK_MHSP_LAYER_TYPE_QSA and row.layer_type != mk.MK_MHSP_LAYER_TYPE_GDN) {
            return error.DecodeFailed;
        }
        if (row.layer_id >= h.n_layers or seen_layers[row.layer_id]) return error.GeometryMismatch;
        seen_layers[row.layer_id] = true;
        if (geo.num_hidden_layers > 0 and row.layer_id >= geo.num_hidden_layers) return error.GeometryMismatch;
        if (row.layer_id < geo.layers.len) {
            const expected_kind = geo.layers[row.layer_id].kind;
            if (row.layer_type == mk.MK_MHSP_LAYER_TYPE_QSA and expected_kind != .full) return error.GeometryMismatch;
            if (row.layer_type == mk.MK_MHSP_LAYER_TYPE_GDN and expected_kind != .gdn) return error.GeometryMismatch;
        }
        if (row.layer_type == mk.MK_MHSP_LAYER_TYPE_QSA) {
            if (page.envelope.n_pos > 0 and (row.presence & mk.MK_MHSP_PRESENCE_KV) == 0) {
                return error.GeometryMismatch;
            }
            if ((row.presence & mk.MK_MHSP_PRESENCE_KV) != 0) {
                const k_thd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
                defer allocator.free(k_thd);
                const v_thd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
                defer allocator.free(v_thd);
                const kst = mk.mk_hybrid_kv_dequantize(layer.k_bytes, layer.kv_bytes_len, h.kv_type, page.envelope.n_pos, h.n_kv_heads, h.head_dim, k_thd.ptr, kv_elems);
                if (kst != mk.MK_OK) return mapCStatus(kst);
                const vst = mk.mk_hybrid_kv_dequantize(layer.v_bytes, layer.kv_bytes_len, h.kv_type, page.envelope.n_pos, h.n_kv_heads, h.head_dim, v_thd.ptr, kv_elems);
                if (vst != mk.MK_OK) return mapCStatus(vst);

                const k_bhtd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
                errdefer allocator.free(k_bhtd);
                const v_bhtd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
                errdefer allocator.free(v_bhtd);
                try transposeThdToBhtdChecked(k_thd, k_bhtd, page.envelope.n_pos, h.n_kv_heads, h.head_dim);
                try transposeThdToBhtdChecked(v_thd, v_bhtd, page.envelope.n_pos, h.n_kv_heads, h.head_dim);
                kv_list.append(allocator, .{
                    .layer_id = row.layer_id,
                    .is_global = true,
                    .n_kv_heads = h.n_kv_heads,
                    .n_tokens = page.envelope.n_pos,
                    .head_dim = h.head_dim,
                    .k_bhtd = k_bhtd,
                    .v_bhtd = v_bhtd,
                }) catch return error.OutOfMemory;
            }
            if (page.envelope.n_pos > 0 and h.idx_hd > 0 and (row.presence & mk.MK_MHSP_PRESENCE_INDEXER) == 0) {
                return error.GeometryMismatch;
            }
            if ((row.presence & mk.MK_MHSP_PRESENCE_INDEXER) != 0) {
                if (geo.idx_kpool > 0 and row.pool_stride != geo.idx_kpool) return error.GeometryMismatch;
                const ring = try dupeFiniteF32(allocator, layer.indexer_ring, layer.indexer_ring_len);
                errdefer allocator.free(ring);
                const pooled = try dupeFiniteF32(allocator, layer.indexer_pooled_keys, layer.indexer_pooled_len);
                errdefer allocator.free(pooled);
                idx_list.append(allocator, .{
                    .layer_id = row.layer_id,
                    .idx_hd = h.idx_hd,
                    .pool_stride = row.pool_stride,
                    .n_pool = row.n_pool,
                    .ring_f32 = ring,
                    .pooled_f32 = pooled,
                }) catch return error.OutOfMemory;
            }
        } else if (row.layer_type == mk.MK_MHSP_LAYER_TYPE_GDN) {
            if (page.envelope.n_pos > 0 and ((row.presence & mk.MK_MHSP_PRESENCE_CONV) == 0 or (row.presence & mk.MK_MHSP_PRESENCE_GDN) == 0)) {
                return error.GeometryMismatch;
            }
            const conv: []f32 = if ((row.presence & mk.MK_MHSP_PRESENCE_CONV) != 0)
                try dupeFiniteF32(allocator, layer.gdn_conv_state, layer.gdn_conv_len)
            else
                &.{};
            errdefer if (conv.len > 0) allocator.free(conv);
            const gdn: []f32 = if ((row.presence & mk.MK_MHSP_PRESENCE_GDN) != 0)
                try dupeFiniteF32(allocator, layer.gdn_state, layer.gdn_state_len)
            else
                &.{};
            errdefer if (gdn.len > 0) allocator.free(gdn);
            rec_list.append(allocator, .{
                .layer_id = row.layer_id,
                .conv_rows = h.gdn_dconv -| 1,
                .conv_dim = gdn_c,
                .conv_f32 = conv,
                .state_d0 = h.gdn_nv,
                .state_d1 = h.gdn_dv,
                .state_d2 = h.gdn_dk,
                .state_f32 = gdn,
            }) catch return error.OutOfMemory;
        }
    }

    const ple_conv = try dupeFiniteF32(allocator, page.ple_conv, page.ple_conv_len);
    errdefer if (ple_conv.len > 0) allocator.free(ple_conv);
    const nextn = try dupeFiniteF32(allocator, page.last_h_nextn, page.last_h_nextn_len);
    errdefer if (nextn.len > 0) allocator.free(nextn);
    const tok_hist: []i32 = if (page.tok_hist_len > 0) blk: {
        const buf = allocator.alloc(i32, page.tok_hist_len) catch return error.OutOfMemory;
        for (0..page.tok_hist_len) |ti| {
            const raw_tok = page.tok_hist[ti];
            if (raw_tok < 0) {
                allocator.free(buf);
                return error.GeometryMismatch;
            }
            if (geo.vocab_size > 0 and @as(u32, @intCast(raw_tok)) >= geo.vocab_size) {
                allocator.free(buf);
                return error.GeometryMismatch;
            }
            buf[ti] = raw_tok;
        }
        break :blk buf;
    } else &.{};
    errdefer if (tok_hist.len > 0) allocator.free(tok_hist);

    return .{
        .allocator = allocator,
        .format = .mhsp,
        .version = page.envelope.version,
        .n_tokens = page.envelope.n_pos,
        .pos_offset = 0,
        .captured_token_origin = 0,
        .sparse_swa_compacted = false,
        .page_crc32 = verified.crc32,
        .page_sha256 = verified.sha256_hex,
        .isolation_salt = salt,
        .cache_variant = security.variantFromIsolationSalt(&salt),
        .staged_sha256 = @splat('0'),
        .kv_layers = kv_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .qsa_indexers = idx_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .recurrent_layers = rec_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .ple_layer_id = h.ple_index,
        .ple_conv_rows = (h.ple_conv_k -| 1) * h.ple_ngram,
        .ple_conv_dim = h.hc * h.hidden,
        .ple_conv_f32 = ple_conv,
        .tok_hist = tok_hist,
        .last_h_nextn_f32 = nextn,
        .has_mtp_layer = h.has_mtp != 0,
    };
}

fn stageChsp(
    allocator: std.mem.Allocator,
    verified: *const security.VerifiedPage,
    geo: *const ModelGeometry,
    opts: StageOptions,
    salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
) HydrateError!StagedHydration {
    var page: mk.mk_chsp_page_t = undefined;
    const st = mk.mk_chsp_decode(verified.bytes.ptr, verified.bytes.len, &page);
    if (st != mk.MK_OK) return mapCStatus(st);
    defer mk.mk_chsp_page_free(&page);

    // Fail closed on any architecture other than Nemotron-H / Cascade 3 (`CHSP`) after verifying wire integrity.
    if (geo.arch != .nemotron_h_cascade) return error.UnsupportedArchitecture;
    if (opts.pos_offset != 0 or verified.captured_token_origin != 0) return error.UnsupportedPosOffset;

    try verifyHybridEnvelopeFingerprints(&page.envelope, opts);

    const h = page.header;
    if (h.rope_dim != 0) return error.GeometryMismatch;
    if (geo.hidden_size > 0 and h.hidden != geo.hidden_size) return error.GeometryMismatch;
    if (geo.n_kv_heads > 0 and h.n_kv_heads != geo.n_kv_heads) return error.GeometryMismatch;
    if (geo.head_dim > 0 and h.head_dim != geo.head_dim) return error.GeometryMismatch;
    if (geo.ssm_conv_kernel > 0 and h.ssm_conv_kernel != geo.ssm_conv_kernel) return error.GeometryMismatch;
    if (geo.ssm_inner_size > 0 and h.ssm_inner_size != geo.ssm_inner_size) return error.GeometryMismatch;
    if (geo.ssm_n_groups > 0 and h.ssm_n_groups != geo.ssm_n_groups) return error.GeometryMismatch;
    if (geo.ssm_state_size > 0 and h.ssm_state_size != geo.ssm_state_size) return error.GeometryMismatch;
    if (geo.ssm_n_heads > 0 and h.ssm_n_heads != geo.ssm_n_heads) return error.GeometryMismatch;
    if (geo.ssm_head_dim > 0 and h.ssm_head_dim != geo.ssm_head_dim) return error.GeometryMismatch;
    if (geo.max_context > 0 and page.envelope.n_pos >= geo.max_context) return error.ContextOverflow;

    var mamba_ids: std.ArrayList(u32) = .empty;
    defer mamba_ids.deinit(allocator);
    var attn_ids: std.ArrayList(u32) = .empty;
    defer attn_ids.deinit(allocator);

    if (geo.layers.len > 0) {
        for (geo.layers, 0..) |lspec, li| {
            switch (lspec.kind) {
                .mamba2 => mamba_ids.append(allocator, @intCast(li)) catch return error.OutOfMemory,
                .full => attn_ids.append(allocator, @intCast(li)) catch return error.OutOfMemory,
                else => {},
            }
        }
    } else if (h.layer_pattern != null and h.layer_pattern_len > 0) {
        const pat = h.layer_pattern[0..h.layer_pattern_len];
        for (pat, 0..) |ch, li| {
            if (ch == 'M') {
                mamba_ids.append(allocator, @intCast(li)) catch return error.OutOfMemory;
            } else if (ch == 'A' or ch == '*') {
                attn_ids.append(allocator, @intCast(li)) catch return error.OutOfMemory;
            }
        }
    } else {
        for (0..page.n_mamba_layers) |i| mamba_ids.append(allocator, @intCast(i)) catch return error.OutOfMemory;
        for (0..page.n_attn_layers) |i| attn_ids.append(allocator, @intCast(page.n_mamba_layers + i)) catch return error.OutOfMemory;
    }

    if (mamba_ids.items.len != page.n_mamba_layers or attn_ids.items.len != page.n_attn_layers) {
        return error.GeometryMismatch;
    }

    var rec_list: std.ArrayList(StagedRecurrentLayer) = .empty;
    errdefer {
        for (rec_list.items) |*r| r.deinit(allocator);
        rec_list.deinit(allocator);
    }
    const conv_dim: u32 = h.ssm_inner_size + 2 * h.ssm_n_groups * h.ssm_state_size;
    const conv_rows: u32 = h.ssm_conv_kernel -| 1;

    for (0..page.n_mamba_layers) |i| {
        const ml = page.mamba_layers[i];
        const conv = try dupeFiniteF32(allocator, ml.conv_state, ml.conv_len);
        errdefer if (conv.len > 0) allocator.free(conv);
        const ssm = try dupeFiniteF32(allocator, ml.ssm_state, ml.ssm_len);
        errdefer if (ssm.len > 0) allocator.free(ssm);
        rec_list.append(allocator, .{
            .layer_id = mamba_ids.items[i],
            .conv_rows = conv_rows,
            .conv_dim = conv_dim,
            .conv_f32 = conv,
            .state_d0 = h.ssm_n_heads,
            .state_d1 = h.ssm_head_dim,
            .state_d2 = h.ssm_state_size,
            .state_f32 = ssm,
        }) catch return error.OutOfMemory;
    }

    var kv_list: std.ArrayList(StagedKvLayer) = .empty;
    errdefer {
        for (kv_list.items) |*l| l.deinit(allocator);
        kv_list.deinit(allocator);
    }
    const kv_elems: usize = @as(usize, page.envelope.n_pos) * @as(usize, h.n_kv_heads) * @as(usize, h.head_dim);
    for (0..page.n_attn_layers) |i| {
        const al = page.attn_layers[i];
        const k_thd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
        defer allocator.free(k_thd);
        const v_thd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
        defer allocator.free(v_thd);
        const kst = mk.mk_hybrid_kv_dequantize(al.k_bytes, al.kv_bytes_len, h.kv_type, page.envelope.n_pos, h.n_kv_heads, h.head_dim, k_thd.ptr, kv_elems);
        if (kst != mk.MK_OK) return mapCStatus(kst);
        const vst = mk.mk_hybrid_kv_dequantize(al.v_bytes, al.kv_bytes_len, h.kv_type, page.envelope.n_pos, h.n_kv_heads, h.head_dim, v_thd.ptr, kv_elems);
        if (vst != mk.MK_OK) return mapCStatus(vst);

        const k_bhtd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
        errdefer allocator.free(k_bhtd);
        const v_bhtd = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
        errdefer allocator.free(v_bhtd);
        try transposeThdToBhtdChecked(k_thd, k_bhtd, page.envelope.n_pos, h.n_kv_heads, h.head_dim);
        try transposeThdToBhtdChecked(v_thd, v_bhtd, page.envelope.n_pos, h.n_kv_heads, h.head_dim);

        kv_list.append(allocator, .{
            .layer_id = attn_ids.items[i],
            .is_global = true,
            .n_kv_heads = h.n_kv_heads,
            .n_tokens = page.envelope.n_pos,
            .head_dim = h.head_dim,
            .k_bhtd = k_bhtd,
            .v_bhtd = v_bhtd,
        }) catch return error.OutOfMemory;
    }

    const last_hidden = try dupeFiniteF32(allocator, page.last_hidden, page.last_hidden_len);
    errdefer if (last_hidden.len > 0) allocator.free(last_hidden);

    return .{
        .allocator = allocator,
        .format = .chsp,
        .version = page.envelope.version,
        .n_tokens = page.envelope.n_pos,
        .pos_offset = 0,
        .captured_token_origin = 0,
        .sparse_swa_compacted = false,
        .page_crc32 = verified.crc32,
        .page_sha256 = verified.sha256_hex,
        .isolation_salt = salt,
        .cache_variant = security.variantFromIsolationSalt(&salt),
        .staged_sha256 = @splat('0'),
        .kv_layers = kv_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .recurrent_layers = rec_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .chsp_rope_dim = h.rope_dim,
        .last_hidden_f32 = last_hidden,
    };
}

fn dupeFiniteF32(allocator: std.mem.Allocator, ptr: [*c]const f32, len: usize) HydrateError![]f32 {
    if (len == 0 or ptr == null) return &.{};
    const out = allocator.alloc(f32, len) catch return error.OutOfMemory;
    errdefer allocator.free(out);
    for (0..len) |i| {
        const v = ptr[i];
        if (!std.math.isFinite(v)) return error.NonFiniteValue;
        out[i] = v;
    }
    return out;
}

fn mapCStatus(st: mk.mk_status_t) HydrateError {
    return switch (st) {
        mk.MK_ERR_NON_FINITE => error.NonFiniteValue,
        mk.MK_ERR_ALLOC => error.OutOfMemory,
        mk.MK_ERR_UNSUPPORTED => error.UnsupportedArchitecture,
        mk.MK_ERR_BAD_HEADER => error.GeometryMismatch,
        else => error.DecodeFailed,
    };
}

fn updateShaSlice(ctx: *mk.mk_sha256_ctx_t, comptime T: type, slice: []const T) void {
    if (slice.len == 0) return;
    const bytes = std.mem.sliceAsBytes(slice);
    mk.mk_sha256_update(ctx, bytes.ptr, bytes.len);
}

pub fn computeStagedDigest(s: *const StagedHydration) [64]u8 {
    var ctx: mk.mk_sha256_ctx_t = undefined;
    mk.mk_sha256_init(&ctx);
    mk.mk_sha256_update(&ctx, &s.page_sha256, 64);
    mk.mk_sha256_update(&ctx, &s.isolation_salt, s.isolation_salt.len);
    for (s.kv_layers) |l| {
        updateShaSlice(&ctx, f32, l.k_bhtd);
        updateShaSlice(&ctx, f32, l.v_bhtd);
    }
    for (s.qsa_indexers) |q| {
        updateShaSlice(&ctx, f32, q.ring_f32);
        updateShaSlice(&ctx, f32, q.pooled_f32);
    }
    for (s.recurrent_layers) |r| {
        updateShaSlice(&ctx, f32, r.conv_f32);
        updateShaSlice(&ctx, f32, r.state_f32);
    }
    updateShaSlice(&ctx, f32, s.ple_conv_f32);
    updateShaSlice(&ctx, i32, s.tok_hist);
    updateShaSlice(&ctx, f32, s.last_h_nextn_f32);
    updateShaSlice(&ctx, f32, s.last_hidden_f32);
    var digest: [32]u8 = undefined;
    mk.mk_sha256_final(&ctx, &digest);
    var hex_buf: [65]u8 = undefined;
    mk.mk_hex_encode(&digest, 32, &hex_buf);
    var out: [64]u8 = undefined;
    @memcpy(&out, hex_buf[0..64]);
    return out;
}
