//! MongrelKV page decoding, FP64 RoPE rebasing, architecture compatibility checks,
//! and two-phase atomic staging for `MKKV` v1/v2, `MHSP` v1/v2, and `CHSP` v1/v2.
//! Stages directly from wire `[T, H, D]` into engine-native `[T, H, D]` `bf16` or `f32`
//! in parallel across layers (zero double-transpose, zero 512 MiB in-RAM FP32 digest passes).

const std = @import("std");
const mk = @import("mongrelkv_c");
const security = @import("security.zig");
const fk = @import("fast_kernels.zig");

pub const PageFormat = enum {
    mkkv,
    mhsp,
    chsp,
};

pub const KvTargetDtype = enum {
    f32,
    bf16,
};

pub const KvData = union(KvTargetDtype) {
    f32: []f32,
    bf16: []u16,

    pub fn bytes(self: KvData) []const u8 {
        return switch (self) {
            .f32 => |s| std.mem.sliceAsBytes(s),
            .bf16 => |s| std.mem.sliceAsBytes(s),
        };
    }

    pub fn len(self: KvData) usize {
        return switch (self) {
            .f32 => |s| s.len,
            .bf16 => |s| s.len,
        };
    }

    pub fn free(self: KvData, allocator: std.mem.Allocator) void {
        switch (self) {
            .f32 => |s| if (s.len > 0) allocator.free(s),
            .bf16 => |s| if (s.len > 0) allocator.free(s),
        }
    }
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
    kv_dtype: KvTargetDtype = .f32,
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

pub const HydrateError = fk.KernelError;

/// Staged K/V layer in engine-native `[n_tokens, n_kv_heads, head_dim]` contiguous order (`bf16` or `f32`).
pub const StagedKvLayer = struct {
    layer_id: u32,
    is_global: bool,
    n_kv_heads: u32,
    n_tokens: u32,
    head_dim: u32,
    k_thd: KvData,
    v_thd: KvData,

    pub fn dtype(self: *const StagedKvLayer) KvTargetDtype {
        return std.meta.activeTag(self.k_thd);
    }

    pub fn kBytes(self: *const StagedKvLayer) []const u8 {
        return self.k_thd.bytes();
    }

    pub fn vBytes(self: *const StagedKvLayer) []const u8 {
        return self.v_thd.bytes();
    }

    pub fn deinit(self: *StagedKvLayer, allocator: std.mem.Allocator) void {
        self.k_thd.free(allocator);
        self.v_thd.free(allocator);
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
/// Holds scheduler-pinned wire `page_sha256` + `page_crc32` for O(1) worker-side TOCTOU verification.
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

    /// Worker-side TOCTOU verification against scheduler-pinned wire page SHA-256 and CRC32.
    pub fn verifyStagedIntegrity(self: *const StagedHydration, expected_sha256: []const u8, expected_crc32: u32) HydrateError!void {
        if (self.page_crc32 != expected_crc32) return error.ToctouMismatch;
        const ok = security.ctEqHex32(&self.page_sha256, expected_sha256) catch return error.ToctouMismatch;
        if (!ok) return error.ToctouMismatch;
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
    kv_dtype_override: ?KvTargetDtype = null,
    expected_model_fp: ?[32]u8 = null,
    expected_tokenizer_fp: ?[32]u8 = null,
    expected_adapter_fp: ?[32]u8 = null,
    expected_prefix_token_sha256: ?[32]u8 = null,
};

/// Phase 1: Decode, validate geometry/architecture/RoPE/finiteness, and build a complete
/// CPU-side `StagedHydration` in engine-native `[T, H, D]` layout without mutating any live GPU/cache state.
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
    const target_dtype: KvTargetDtype = opts.kv_dtype_override orelse geo.kv_dtype;
    return switch (fmt) {
        .mkkv => try stageMkkv(allocator, verified, geo, opts, target_dtype, salt),
        .mhsp => try stageMhsp(allocator, verified, geo, opts, target_dtype, salt),
        .chsp => try stageChsp(allocator, verified, geo, opts, target_dtype, salt),
    };
}

const MkkvWireLayerView = struct {
    layer_id: u16,
    head_dim: u16,
    is_global_wire: bool,
    quant: mk.mk_mkkv_quant_t,
    k_data: []const u8,
    v_data: []const u8,
    k_scales_f16: []const u8,
    v_scales_f16: []const u8,
    n_el: usize,
};

const MkkvWireParsed = struct {
    version: u16,
    n_kv_heads: u16,
    n_tokens: u32,
    layers: []MkkvWireLayerView,
};

fn mkkvQuantGroupSize(q: mk.mk_mkkv_quant_t) u16 {
    return if (q == mk.MK_MKKV_QUANT_BF16) 0 else mk.MK_MKKV_GROUP_SIZE;
}

fn mkkvQuantFromV1(b: u8) ?mk.mk_mkkv_quant_t {
    return switch (b) {
        0 => mk.MK_MKKV_QUANT_BF16,
        1 => mk.MK_MKKV_QUANT_INT8_G32,
        2 => mk.MK_MKKV_QUANT_INT4_G32,
        else => null,
    };
}

fn mkkvQuantFromV2(b: u8) ?mk.mk_mkkv_quant_t {
    return switch (b) {
        1 => mk.MK_MKKV_QUANT_BF16,
        2 => mk.MK_MKKV_QUANT_INT8_G32,
        3 => mk.MK_MKKV_QUANT_INT4_G32,
        else => null,
    };
}

/// Zero-copy MKKV v1/v2 framing parser (exact mirror of `mk_mkkv_parse` framing & decompression-bomb guards,
/// deferring tensor element validation to the fused parallel wire-to-target staging pass).
fn parseMkkvWireViews(
    allocator: std.mem.Allocator,
    raw: []const u8,
    strict_bolt_geometry: bool,
) HydrateError!MkkvWireParsed {
    if (raw.len > security.MAX_PAGE_BYTES) return error.DecodeFailed;
    if (raw.len < mk.MK_MKKV_HEADER_BYTES or !std.mem.eql(u8, raw[0..4], "MKKV")) return error.DecodeFailed;

    const version = std.mem.readInt(u16, raw[4..6], .little);
    const scope_byte = raw[6];
    const quant_byte = raw[7];
    const group_size = std.mem.readInt(u16, raw[8..10], .little);
    const n_kv_heads = std.mem.readInt(u16, raw[10..12], .little);
    const n_tokens = std.mem.readInt(u32, raw[12..16], .little);
    const n_layers = std.mem.readInt(u16, raw[16..18], .little);
    const flags = std.mem.readInt(u16, raw[18..20], .little);

    const is_generic_global = (scope_byte == 8);
    if (flags != 0 or (!is_generic_global and scope_byte > @as(u8, @intCast(mk.MK_SCOPE_TOP_11_23)))) return error.DecodeFailed;
    var exp_layers_ptr: [*c]const u16 = null;
    var exp_count: usize = 0;
    if (is_generic_global) {
        if (strict_bolt_geometry) return error.GeometryMismatch;
        if (n_tokens == 0 or n_kv_heads == 0 or n_layers < 1 or n_layers > 64) return error.GeometryMismatch;
        exp_count = @as(usize, n_layers);
    } else {
        if (mk.mk_mkkv_scope_layers(@intCast(scope_byte), &exp_layers_ptr, &exp_count) != mk.MK_OK or exp_layers_ptr == null) {
            return error.DecodeFailed;
        }
        if (n_tokens == 0 or n_kv_heads == 0 or @as(usize, n_layers) != exp_count) return error.GeometryMismatch;
        if (strict_bolt_geometry and n_kv_heads != mk.MK_BOLT_N_KV_HEADS) return error.GeometryMismatch;
    }

    var page_quant: mk.mk_mkkv_quant_t = mk.MK_MKKV_QUANT_BF16;
    if (version == mk.MK_MKKV_VERSION_V1) {
        page_quant = mkkvQuantFromV1(quant_byte) orelse return error.DecodeFailed;
        if (group_size != mkkvQuantGroupSize(page_quant)) return error.GeometryMismatch;
    } else if (version == mk.MK_MKKV_VERSION_V2) {
        if (quant_byte != mk.MK_MKKV_QUANT_MIXED_V2 or group_size != 0) return error.DecodeFailed;
    } else {
        return error.DecodeFailed;
    }

    const layers = allocator.alloc(MkkvWireLayerView, exp_count) catch return error.OutOfMemory;
    errdefer allocator.free(layers);

    var pos: usize = mk.MK_MKKV_HEADER_BYTES;
    var expanded_fp32_bytes: u64 = 0;
    const desc_bytes: usize = if (version == mk.MK_MKKV_VERSION_V1) mk.MK_MKKV_V1_LAYER_DESC_BYTES else mk.MK_MKKV_V2_LAYER_DESC_BYTES;
    var prev_lid: u16 = 0;

    for (0..exp_count) |i| {
        const desc_end = std.math.add(usize, pos, desc_bytes) catch return error.DecodeFailed;
        if (desc_end > raw.len) return error.DecodeFailed;
        const d = raw[pos..desc_end];
        pos = desc_end;

        const lid = std.mem.readInt(u16, d[0..2], .little);
        const head_dim = std.mem.readInt(u16, d[2..4], .little);
        if (head_dim == 0) return error.GeometryMismatch;
        if (is_generic_global) {
            if (i > 0 and lid <= prev_lid) return error.GeometryMismatch;
            prev_lid = lid;
        } else {
            const exp_layers = exp_layers_ptr[0..exp_count];
            if (lid != exp_layers[i]) return error.GeometryMismatch;
        }

        var is_global: bool = false;
        var lq: mk.mk_mkkv_quant_t = page_quant;
        var k_len: u32 = 0;
        var v_len: u32 = 0;
        var ks_len: u32 = 0;
        var vs_len: u32 = 0;
        if (version == mk.MK_MKKV_VERSION_V1) {
            if (d[4] > 1 or d[5] != 0) return error.DecodeFailed;
            is_global = d[4] != 0;
            k_len = std.mem.readInt(u32, d[6..10], .little);
            v_len = std.mem.readInt(u32, d[10..14], .little);
            ks_len = std.mem.readInt(u32, d[14..18], .little);
            vs_len = std.mem.readInt(u32, d[18..22], .little);
        } else {
            lq = mkkvQuantFromV2(d[4]) orelse return error.DecodeFailed;
            if (@as(u16, d[5]) != mkkvQuantGroupSize(lq) or d[6] != 0 or d[7] != 0) return error.DecodeFailed;
            is_global = if (is_generic_global) true else (mk.mk_mkkv_is_global_layer(lid) != 0);
            k_len = std.mem.readInt(u32, d[8..12], .little);
            v_len = std.mem.readInt(u32, d[12..16], .little);
            ks_len = std.mem.readInt(u32, d[16..20], .little);
            vs_len = std.mem.readInt(u32, d[20..24], .little);
        }
        if (is_generic_global) {
            if (!is_global) return error.GeometryMismatch;
        } else {
            if (is_global != (mk.mk_mkkv_is_global_layer(lid) != 0)) return error.GeometryMismatch;
        }
        if (!is_generic_global and strict_bolt_geometry) {
            const exp_hd: u16 = if (is_global) mk.MK_BOLT_GLOBAL_HEAD_DIM else mk.MK_BOLT_LOCAL_HEAD_DIM;
            if (head_dim != exp_hd) return error.GeometryMismatch;
        }

        const tmp_el = std.math.mul(u64, n_tokens, n_kv_heads) catch return error.DecodeFailed;
        const n_el64 = std.math.mul(u64, tmp_el, head_dim) catch return error.DecodeFailed;
        if (n_el64 > std.math.maxInt(usize)) return error.DecodeFailed;
        const n_el: usize = @intCast(n_el64);

        var exp_dlen: usize = 0;
        var exp_slen: usize = 0;
        if (lq == mk.MK_MKKV_QUANT_BF16) {
            const d64 = std.math.mul(u64, n_el64, 2) catch return error.DecodeFailed;
            if (d64 > security.MAX_PAGE_BYTES) return error.DecodeFailed;
            exp_dlen = @intCast(d64);
            exp_slen = 0;
        } else {
            if ((head_dim % 32) != 0) return error.GeometryMismatch;
            const s64 = std.math.mul(u64, n_el64 / 32, 2) catch return error.DecodeFailed;
            if (lq == mk.MK_MKKV_QUANT_INT8_G32) {
                if (n_el64 > security.MAX_PAGE_BYTES or s64 > security.MAX_PAGE_BYTES) return error.DecodeFailed;
                exp_dlen = n_el;
            } else {
                if ((n_el64 % 2) != 0) return error.GeometryMismatch;
                const d64 = n_el64 / 2;
                if (d64 > security.MAX_PAGE_BYTES or s64 > security.MAX_PAGE_BYTES) return error.DecodeFailed;
                exp_dlen = @intCast(d64);
            }
            exp_slen = @intCast(s64);
        }

        if (@as(usize, k_len) != exp_dlen or @as(usize, v_len) != exp_dlen or
            @as(usize, ks_len) != exp_slen or @as(usize, vs_len) != exp_slen)
        {
            return error.GeometryMismatch;
        }

        const layer_fp32 = std.math.mul(u64, n_el64, 8) catch return error.DecodeFailed;
        expanded_fp32_bytes = std.math.add(u64, expanded_fp32_bytes, layer_fp32) catch return error.DecodeFailed;
        if (expanded_fp32_bytes > security.MAX_PAGE_BYTES) return error.DecodeFailed;

        const k_end = std.math.add(usize, pos, exp_dlen) catch return error.DecodeFailed;
        if (k_end > raw.len) return error.DecodeFailed;
        const k_data = raw[pos..k_end];
        pos = k_end;

        const v_end = std.math.add(usize, pos, exp_dlen) catch return error.DecodeFailed;
        if (v_end > raw.len) return error.DecodeFailed;
        const v_data = raw[pos..v_end];
        pos = v_end;

        const ks_end = std.math.add(usize, pos, exp_slen) catch return error.DecodeFailed;
        if (ks_end > raw.len) return error.DecodeFailed;
        const k_scales = raw[pos..ks_end];
        pos = ks_end;

        const vs_end = std.math.add(usize, pos, exp_slen) catch return error.DecodeFailed;
        if (vs_end > raw.len) return error.DecodeFailed;
        const v_scales = raw[pos..vs_end];
        pos = vs_end;

        layers[i] = .{
            .layer_id = lid,
            .head_dim = head_dim,
            .is_global_wire = is_global,
            .quant = lq,
            .k_data = k_data,
            .v_data = v_data,
            .k_scales_f16 = k_scales,
            .v_scales_f16 = v_scales,
            .n_el = n_el,
        };
    }

    if (pos != raw.len) return error.DecodeFailed;
    return .{
        .version = version,
        .n_kv_heads = n_kv_heads,
        .n_tokens = n_tokens,
        .layers = layers,
    };
}

fn stageMkkv(
    allocator: std.mem.Allocator,
    verified: *const security.VerifiedPage,
    geo: *const ModelGeometry,
    opts: StageOptions,
    target_dtype: KvTargetDtype,
    salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
) HydrateError!StagedHydration {
    const parsed = try parseMkkvWireViews(allocator, verified.bytes, opts.strict_bolt_geometry);
    defer allocator.free(parsed.layers);

    if (geo.arch != .standard_or_gemma) return error.UnsupportedArchitecture;
    if (geo.num_hidden_layers == 0 or parsed.n_kv_heads == 0) return error.GeometryMismatch;
    if (geo.layers.len == 0 and (geo.n_kv_heads == 0 or parsed.n_kv_heads != geo.n_kv_heads)) return error.GeometryMismatch;
    const end_pos = std.math.add(u64, opts.pos_offset, parsed.n_tokens) catch return error.ContextOverflow;
    if (geo.max_context > 0 and end_pos >= geo.max_context) return error.ContextOverflow;

    const delta_pos: i64 = @as(i64, opts.pos_offset) - @as(i64, verified.captured_token_origin);
    const n_layers: usize = parsed.layers.len;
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

    for (parsed.layers) |lv| {
        if (lv.layer_id >= geo.num_hidden_layers) return error.GeometryMismatch;
        if (seen_layer_ids[lv.layer_id]) return error.GeometryMismatch;
        seen_layer_ids[lv.layer_id] = true;
        const lspec = geo.layerSpec(lv.layer_id);
        if (lspec.kind == .gdn or lspec.kind == .mamba2 or lspec.kind == .other) return error.UnsupportedArchitecture;
        if (geo.has_sliding_window and (lv.is_global_wire != (lspec.kind == .full))) {
            return error.GeometryMismatch;
        }
        if (lspec.kind == .sliding) {
            has_local = true;
            seen_swa += 1;
        } else {
            seen_global += 1;
        }
        if (lspec.head_dim > 0 and lv.head_dim != lspec.head_dim) return error.GeometryMismatch;
        const exp_kv_heads = if (lspec.n_kv_heads > 0) lspec.n_kv_heads else geo.n_kv_heads;
        if (exp_kv_heads == 0 or parsed.n_kv_heads != exp_kv_heads) return error.GeometryMismatch;
    }

    if (seen_global != expected_global) return error.GeometryMismatch;
    if (delta_pos != 0 and has_local) return error.UnsupportedRopeRebase;
    if (opts.pos_offset > 0 and has_local) return error.UnsupportedPosOffset;

    // Pre-validate and precompute per-layer RoPE tables on main thread when delta_pos != 0.
    const rope_tables = allocator.alloc(fk.RopeTable, n_layers) catch return error.OutOfMemory;
    var rope_built: usize = 0;
    defer {
        for (rope_tables[0..rope_built]) |*rt| rt.deinit(allocator);
        allocator.free(rope_tables);
    }
    for (parsed.layers, 0..) |lv, i| {
        const lspec = geo.layerSpec(lv.layer_id);
        if (delta_pos != 0) {
            rope_tables[i] = try fk.RopeTable.init(
                allocator,
                lspec.rope_style.toC(),
                lv.head_dim,
                lspec.rope_dim,
                lspec.rope_base,
                lspec.freq_scale,
                delta_pos,
                lspec.has_k_norm_after_rope,
                lspec.yarn_ext_factor,
            );
        } else {
            rope_tables[i] = .{ .style = lspec.rope_style.toC(), .head_dim = lv.head_dim, .rope_dim = lspec.rope_dim, .pairs = 0 };
        }
        rope_built = i + 1;
    }

    // Allocate all target `[T, H, D]` K/V buffers up front so worker threads never contend on allocator locks.
    const kv_layers = allocator.alloc(StagedKvLayer, n_layers) catch return error.OutOfMemory;
    var built: usize = 0;
    errdefer {
        for (kv_layers[0..built]) |*l| l.deinit(allocator);
        allocator.free(kv_layers);
    }

    for (parsed.layers, 0..) |lv, i| {
        const lspec = geo.layerSpec(lv.layer_id);
        if (target_dtype == .bf16) {
            const kb = allocator.alloc(u16, lv.n_el) catch return error.OutOfMemory;
            errdefer allocator.free(kb);
            const vb = allocator.alloc(u16, lv.n_el) catch return error.OutOfMemory;
            kv_layers[i] = .{
                .layer_id = lv.layer_id,
                .is_global = lspec.kind == .full,
                .n_kv_heads = parsed.n_kv_heads,
                .n_tokens = parsed.n_tokens,
                .head_dim = lv.head_dim,
                .k_thd = .{ .bf16 = kb },
                .v_thd = .{ .bf16 = vb },
            };
        } else {
            const kf = allocator.alloc(f32, lv.n_el) catch return error.OutOfMemory;
            errdefer allocator.free(kf);
            const vf = allocator.alloc(f32, lv.n_el) catch return error.OutOfMemory;
            kv_layers[i] = .{
                .layer_id = lv.layer_id,
                .is_global = lspec.kind == .full,
                .n_kv_heads = parsed.n_kv_heads,
                .n_tokens = parsed.n_tokens,
                .head_dim = lv.head_dim,
                .k_thd = .{ .f32 = kf },
                .v_thd = .{ .f32 = vf },
            };
        }
        built = i + 1;
    }

    // Parallel direct wire `[T, H, D]` -> target `[T, H, D]` (`bf16` or `f32`) across all 2 * n_layers planes!
    const Ctx = struct {
        allocator: std.mem.Allocator,
        views: []const MkkvWireLayerView,
        kv_layers: []StagedKvLayer,
        rope_tables: []const fk.RopeTable,
        n_vecs: usize,
        delta_pos: i64,
    };
    const ctx: Ctx = .{
        .allocator = allocator,
        .views = parsed.layers,
        .kv_layers = kv_layers,
        .rope_tables = rope_tables,
        .n_vecs = @as(usize, parsed.n_tokens) * @as(usize, parsed.n_kv_heads),
        .delta_pos = delta_pos,
    };
    try fk.parallelFor(n_layers * 2, ctx, struct {
        fn work(w: Ctx, task_idx: usize) HydrateError!void {
            const li = task_idx >> 1;
            const is_v = (task_idx & 1) == 1;
            const lv = w.views[li];
            const dst_layer = &w.kv_layers[li];
            if (is_v) {
                switch (dst_layer.v_thd) {
                    .bf16 => |dst| try fk.mkkvWireToBf16(lv.v_data, lv.v_scales_f16, lv.quant, dst),
                    .f32 => |dst| try fk.mkkvWireToF32(lv.v_data, lv.v_scales_f16, lv.quant, dst),
                }
            } else if (w.delta_pos == 0) {
                switch (dst_layer.k_thd) {
                    .bf16 => |dst| try fk.mkkvWireToBf16(lv.k_data, lv.k_scales_f16, lv.quant, dst),
                    .f32 => |dst| try fk.mkkvWireToF32(lv.k_data, lv.k_scales_f16, lv.quant, dst),
                }
            } else {
                const rt = &w.rope_tables[li];
                switch (dst_layer.k_thd) {
                    .bf16 => |dst| try fk.mkkvWireRopeToBf16(w.allocator, lv.k_data, lv.k_scales_f16, lv.quant, w.n_vecs, rt, dst),
                    .f32 => |dst| try fk.mkkvWireRopeToF32(lv.k_data, lv.k_scales_f16, lv.quant, w.n_vecs, rt, dst),
                }
            }
        }
    }.work);

    const sparse_swa = geo.has_sliding_window and seen_swa < expected_swa;
    return .{
        .allocator = allocator,
        .format = .mkkv,
        .version = parsed.version,
        .n_tokens = parsed.n_tokens,
        .pos_offset = opts.pos_offset,
        .captured_token_origin = verified.captured_token_origin,
        .sparse_swa_compacted = sparse_swa,
        .page_crc32 = verified.crc32,
        .page_sha256 = verified.sha256_hex,
        .isolation_salt = salt,
        .cache_variant = security.variantFromIsolationSalt(&salt),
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
            if (!std.crypto.timing_safe.eql([32]u8, env.model_fingerprint, exp)) return error.HybridFingerprintMismatch;
        }
        if (opts.expected_tokenizer_fp) |exp| {
            if (!std.crypto.timing_safe.eql([32]u8, env.tokenizer_fingerprint, exp)) return error.HybridFingerprintMismatch;
        }
        if (opts.expected_adapter_fp) |exp| {
            if (!std.crypto.timing_safe.eql([32]u8, env.adapter_fingerprint, exp)) return error.HybridFingerprintMismatch;
        }
    }
    if (opts.expected_prefix_token_sha256) |exp| {
        if (!std.crypto.timing_safe.eql([32]u8, env.prefix_token_sha256, exp)) return error.HybridFingerprintMismatch;
    }
}

fn stageMhsp(
    allocator: std.mem.Allocator,
    verified: *const security.VerifiedPage,
    geo: *const ModelGeometry,
    opts: StageOptions,
    target_dtype: KvTargetDtype,
    salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
) HydrateError!StagedHydration {
    var page: mk.mk_mhsp_page_t = undefined;
    const st = mk.mk_mhsp_decode(verified.bytes.ptr, verified.bytes.len, &page);
    if (st != mk.MK_OK) return mapCStatus(st);
    defer mk.mk_mhsp_page_free(&page);

    if (geo.arch != .hybrid_mhsp) return error.UnsupportedArchitecture;
    if (opts.pos_offset != 0 or verified.captured_token_origin != 0) return error.UnsupportedPosOffset;

    try verifyHybridEnvelopeFingerprints(&page.envelope, opts);

    // Note: `mk_mhsp_decode` already verified `SHA256(le32(tok_hist[0..n_pos])) == envelope.prefix_token_sha256`
    // and finiteness of all decoded tensors; only check length sanity here.
    if (page.tok_hist_len > 0 and (page.tok_hist == null or page.tok_hist_len != page.envelope.n_pos)) {
        return error.GeometryMismatch;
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
    var kv_src_rows: std.ArrayList(usize) = .empty;
    defer kv_src_rows.deinit(allocator);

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
                if (target_dtype == .bf16) {
                    const kb = allocator.alloc(u16, kv_elems) catch return error.OutOfMemory;
                    errdefer allocator.free(kb);
                    const vb = allocator.alloc(u16, kv_elems) catch return error.OutOfMemory;
                    errdefer allocator.free(vb);
                    kv_list.append(allocator, .{
                        .layer_id = row.layer_id,
                        .is_global = true,
                        .n_kv_heads = h.n_kv_heads,
                        .n_tokens = page.envelope.n_pos,
                        .head_dim = h.head_dim,
                        .k_thd = .{ .bf16 = kb },
                        .v_thd = .{ .bf16 = vb },
                    }) catch return error.OutOfMemory;
                } else {
                    const kf = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
                    errdefer allocator.free(kf);
                    const vf = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
                    errdefer allocator.free(vf);
                    kv_list.append(allocator, .{
                        .layer_id = row.layer_id,
                        .is_global = true,
                        .n_kv_heads = h.n_kv_heads,
                        .n_tokens = page.envelope.n_pos,
                        .head_dim = h.head_dim,
                        .k_thd = .{ .f32 = kf },
                        .v_thd = .{ .f32 = vf },
                    }) catch return error.OutOfMemory;
                }
                kv_src_rows.append(allocator, i) catch return error.OutOfMemory;
            }
            if (page.envelope.n_pos > 0 and h.idx_hd > 0 and (row.presence & mk.MK_MHSP_PRESENCE_INDEXER) == 0) {
                return error.GeometryMismatch;
            }
            if ((row.presence & mk.MK_MHSP_PRESENCE_INDEXER) != 0) {
                if (geo.idx_kpool > 0 and row.pool_stride != geo.idx_kpool) return error.GeometryMismatch;
                const ring = try dupeVerifiedF32(allocator, layer.indexer_ring, layer.indexer_ring_len);
                errdefer allocator.free(ring);
                const pooled = try dupeVerifiedF32(allocator, layer.indexer_pooled_keys, layer.indexer_pooled_len);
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
                try dupeVerifiedF32(allocator, layer.gdn_conv_state, layer.gdn_conv_len)
            else
                &.{};
            errdefer if (conv.len > 0) allocator.free(conv);
            const gdn: []f32 = if ((row.presence & mk.MK_MHSP_PRESENCE_GDN) != 0)
                try dupeVerifiedF32(allocator, layer.gdn_state, layer.gdn_state_len)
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

    // Parallel direct wire `[T, H, D]` (`F16` / `Q8_0`) -> target `[T, H, D]` (`bf16` or `f32`) across all QSA K/V planes!
    const KvCtx = struct {
        page_layers: [*]const mk.mk_mhsp_layer_t,
        src_rows: []const usize,
        kv_layers: []StagedKvLayer,
        kv_type: u8,
        kv_elems: usize,
    };
    const kv_ctx: KvCtx = .{
        .page_layers = page.layers,
        .src_rows = kv_src_rows.items,
        .kv_layers = kv_list.items,
        .kv_type = h.kv_type,
        .kv_elems = kv_elems,
    };
    try fk.parallelFor(kv_list.items.len * 2, kv_ctx, struct {
        fn work(w: KvCtx, task_idx: usize) HydrateError!void {
            const qi = task_idx >> 1;
            const is_v = (task_idx & 1) == 1;
            const src = w.page_layers[w.src_rows[qi]];
            const wire_ptr = if (is_v) src.v_bytes else src.k_bytes;
            const wire = if (src.kv_bytes_len > 0) wire_ptr[0..src.kv_bytes_len] else &[_]u8{};
            const dst_data = if (is_v) w.kv_layers[qi].v_thd else w.kv_layers[qi].k_thd;
            switch (dst_data) {
                .bf16 => |dst| try fk.hybridKvWireToBf16(wire, w.kv_type, w.kv_elems, dst),
                .f32 => |dst| try fk.hybridKvWireToF32(wire, w.kv_type, w.kv_elems, dst),
            }
        }
    }.work);

    const ple_conv = try dupeVerifiedF32(allocator, page.ple_conv, page.ple_conv_len);
    errdefer if (ple_conv.len > 0) allocator.free(ple_conv);
    const nextn = try dupeVerifiedF32(allocator, page.last_h_nextn, page.last_h_nextn_len);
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
    target_dtype: KvTargetDtype,
    salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
) HydrateError!StagedHydration {
    var page: mk.mk_chsp_page_t = undefined;
    const st = mk.mk_chsp_decode(verified.bytes.ptr, verified.bytes.len, &page);
    if (st != mk.MK_OK) return mapCStatus(st);
    defer mk.mk_chsp_page_free(&page);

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
        const conv = try dupeVerifiedF32(allocator, ml.conv_state, ml.conv_len);
        errdefer if (conv.len > 0) allocator.free(conv);
        const ssm = try dupeVerifiedF32(allocator, ml.ssm_state, ml.ssm_len);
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
        if (target_dtype == .bf16) {
            const kb = allocator.alloc(u16, kv_elems) catch return error.OutOfMemory;
            errdefer allocator.free(kb);
            const vb = allocator.alloc(u16, kv_elems) catch return error.OutOfMemory;
            errdefer allocator.free(vb);
            kv_list.append(allocator, .{
                .layer_id = attn_ids.items[i],
                .is_global = true,
                .n_kv_heads = h.n_kv_heads,
                .n_tokens = page.envelope.n_pos,
                .head_dim = h.head_dim,
                .k_thd = .{ .bf16 = kb },
                .v_thd = .{ .bf16 = vb },
            }) catch return error.OutOfMemory;
        } else {
            const kf = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
            errdefer allocator.free(kf);
            const vf = allocator.alloc(f32, kv_elems) catch return error.OutOfMemory;
            errdefer allocator.free(vf);
            kv_list.append(allocator, .{
                .layer_id = attn_ids.items[i],
                .is_global = true,
                .n_kv_heads = h.n_kv_heads,
                .n_tokens = page.envelope.n_pos,
                .head_dim = h.head_dim,
                .k_thd = .{ .f32 = kf },
                .v_thd = .{ .f32 = vf },
            }) catch return error.OutOfMemory;
        }
    }

    const KvCtx = struct {
        attn_layers: [*]const mk.mk_chsp_attn_layer_t,
        kv_layers: []StagedKvLayer,
        kv_type: u8,
        kv_elems: usize,
    };
    const kv_ctx: KvCtx = .{
        .attn_layers = page.attn_layers,
        .kv_layers = kv_list.items,
        .kv_type = h.kv_type,
        .kv_elems = kv_elems,
    };
    try fk.parallelFor(kv_list.items.len * 2, kv_ctx, struct {
        fn work(w: KvCtx, task_idx: usize) HydrateError!void {
            const ai = task_idx >> 1;
            const is_v = (task_idx & 1) == 1;
            const al = w.attn_layers[ai];
            const wire_ptr = if (is_v) al.v_bytes else al.k_bytes;
            const wire = if (al.kv_bytes_len > 0) wire_ptr[0..al.kv_bytes_len] else &[_]u8{};
            const dst_data = if (is_v) w.kv_layers[ai].v_thd else w.kv_layers[ai].k_thd;
            switch (dst_data) {
                .bf16 => |dst| try fk.hybridKvWireToBf16(wire, w.kv_type, w.kv_elems, dst),
                .f32 => |dst| try fk.hybridKvWireToF32(wire, w.kv_type, w.kv_elems, dst),
            }
        }
    }.work);

    const last_hidden = try dupeVerifiedF32(allocator, page.last_hidden, page.last_hidden_len);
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
        .kv_layers = kv_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .recurrent_layers = rec_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .chsp_rope_dim = h.rope_dim,
        .last_hidden_f32 = last_hidden,
    };
}

/// Fast `@memcpy` dupe for FP32 slices already finiteness-verified by `mk_mhsp_decode` / `mk_chsp_decode`.
fn dupeVerifiedF32(allocator: std.mem.Allocator, ptr: [*c]const f32, len: usize) HydrateError![]f32 {
    if (len == 0 or ptr == null) return &.{};
    const out = allocator.alloc(f32, len) catch return error.OutOfMemory;
    @memcpy(out, ptr[0..len]);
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
