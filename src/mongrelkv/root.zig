//! MongrelKV SDK module for NanoAttention: fail-closed security (`spec/SECURITY.md`),
//! direct `mongrelkv.h` wire decoding + FP64 RoPE rebasing (`MKKV` v1/v2, `MHSP` v1/v2, `CHSP` v1/v2),
//! pure request validation, host launch-policy loading, and a portable CPU reference cache.

const std = @import("std");
pub const security = @import("security.zig");
pub const page = @import("page.zig");
pub const request = @import("request.zig");
pub const host = @import("host.zig");

pub const Policy = security.Policy;
pub const VerifiedPage = security.VerifiedPage;
pub const SecurityError = security.SecurityError;

pub const PageFormat = page.PageFormat;
pub const RopeStyle = page.RopeStyle;
pub const LayerSpec = page.LayerSpec;
pub const ArchFamily = page.ArchFamily;
pub const ModelGeometry = page.ModelGeometry;
pub const HydrateError = page.HydrateError;
pub const StagedHydration = page.StagedHydration;
pub const StageOptions = page.StageOptions;

pub const LaunchConfig = request.LaunchConfig;
pub const LaunchFlags = host.LaunchFlags;
pub const Rejection = request.Rejection;
pub const PreparedRequest = request.PreparedRequest;
pub const DirectRequest = request.DirectRequest;

pub const CpuLayerCache = struct {
    initialized: bool = false,
    offset: u32 = 0,
    n_kv_heads: u32 = 0,
    head_dim: u32 = 0,
    k_bhtd: std.ArrayList(f32) = .empty,
    v_bhtd: std.ArrayList(f32) = .empty,

    pub fn deinit(self: *CpuLayerCache, allocator: std.mem.Allocator) void {
        self.k_bhtd.deinit(allocator);
        self.v_bhtd.deinit(allocator);
    }

    pub fn appendBhtd(
        self: *CpuLayerCache,
        allocator: std.mem.Allocator,
        n_kv_heads: u32,
        n_tokens: u32,
        head_dim: u32,
        k_new: []const f32,
        v_new: []const f32,
    ) !void {
        const elems = @as(usize, n_kv_heads) * @as(usize, n_tokens) * @as(usize, head_dim);
        if (k_new.len != elems or v_new.len != elems) return error.GeometryMismatch;
        if (!self.initialized) {
            self.n_kv_heads = n_kv_heads;
            self.head_dim = head_dim;
            try self.k_bhtd.appendSlice(allocator, k_new);
            try self.v_bhtd.appendSlice(allocator, v_new);
            self.offset = n_tokens;
            self.initialized = true;
            return;
        }
        if (self.n_kv_heads != n_kv_heads or self.head_dim != head_dim) return error.GeometryMismatch;
        const old_t: usize = self.offset;
        const new_t: usize = old_t + n_tokens;
        const h_count: usize = n_kv_heads;
        const hd: usize = head_dim;
        var k_merged = try std.ArrayList(f32).initCapacity(allocator, h_count * new_t * hd);
        errdefer k_merged.deinit(allocator);
        var v_merged = try std.ArrayList(f32).initCapacity(allocator, h_count * new_t * hd);
        errdefer v_merged.deinit(allocator);
        for (0..h_count) |h| {
            const old_off = h * old_t * hd;
            const add_off = h * @as(usize, n_tokens) * hd;
            k_merged.appendSliceAssumeCapacity(self.k_bhtd.items[old_off .. old_off + old_t * hd]);
            k_merged.appendSliceAssumeCapacity(k_new[add_off .. add_off + @as(usize, n_tokens) * hd]);
            v_merged.appendSliceAssumeCapacity(self.v_bhtd.items[old_off .. old_off + old_t * hd]);
            v_merged.appendSliceAssumeCapacity(v_new[add_off .. add_off + @as(usize, n_tokens) * hd]);
        }
        self.k_bhtd.deinit(allocator);
        self.v_bhtd.deinit(allocator);
        self.k_bhtd = k_merged;
        self.v_bhtd = v_merged;
        self.offset = @intCast(new_t);
    }
};

pub const CpuSsmLayer = struct {
    initialized: bool = false,
    conv_f32: []f32 = &.{},
    state_f32: []f32 = &.{},
    qsa_ring_f32: []f32 = &.{},
    qsa_pooled_f32: []f32 = &.{},
    qsa_hist_rows: u32 = 0,
    ple_conv_f32: []f32 = &.{},
    ple_prev: [8]u32 = @splat(0),
    ple_prev_valid: bool = false,

    pub fn deinit(self: *CpuSsmLayer, allocator: std.mem.Allocator) void {
        if (self.conv_f32.len > 0) allocator.free(self.conv_f32);
        if (self.state_f32.len > 0) allocator.free(self.state_f32);
        if (self.qsa_ring_f32.len > 0) allocator.free(self.qsa_ring_f32);
        if (self.qsa_pooled_f32.len > 0) allocator.free(self.qsa_pooled_f32);
        if (self.ple_conv_f32.len > 0) allocator.free(self.ple_conv_f32);
        self.* = .{};
    }
};

/// Metal-free portable CPU mirror of a KV + SSM cache array used to verify
/// two-phase atomic hydration, sparse empty-SWA semantics, circular QSA linearization, and hybrid state injection.
pub const CpuReferenceCache = struct {
    allocator: std.mem.Allocator,
    step: u32 = 0,
    layers: []CpuLayerCache,
    ssm: []CpuSsmLayer,

    pub fn init(allocator: std.mem.Allocator, num_layers: usize) !CpuReferenceCache {
        const layers = try allocator.alloc(CpuLayerCache, num_layers);
        errdefer allocator.free(layers);
        for (layers) |*l| l.* = .{};
        const ssm = try allocator.alloc(CpuSsmLayer, num_layers);
        for (ssm) |*s| s.* = .{};
        return .{ .allocator = allocator, .step = 0, .layers = layers, .ssm = ssm };
    }

    pub fn deinit(self: *CpuReferenceCache) void {
        for (self.layers) |*l| l.deinit(self.allocator);
        for (self.ssm) |*s| s.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.allocator.free(self.ssm);
    }

    /// Two-phase atomic hydration with worker-side TOCTOU check.
    /// Leaves unpopulated SWA layers strictly untouched (zero phantom keys or denominator dilution).
    pub fn hydrateAtomic(
        self: *CpuReferenceCache,
        staged: *const StagedHydration,
        pinned_sha256: []const u8,
        pinned_crc32: u32,
    ) HydrateError!void {
        try staged.verifyStagedIntegrity(pinned_sha256, pinned_crc32);

        for (staged.kv_layers) |l| {
            if (l.layer_id >= self.layers.len) return error.GeometryMismatch;
            if (self.layers[l.layer_id].offset != staged.pos_offset) return error.GeometryMismatch;
        }
        for (staged.recurrent_layers) |r| {
            if (r.layer_id >= self.ssm.len) return error.GeometryMismatch;
        }
        for (staged.qsa_indexers) |q| {
            if (q.layer_id >= self.ssm.len) return error.GeometryMismatch;
        }
        if ((staged.ple_conv_f32.len > 0 or staged.tok_hist.len > 0) and staged.ple_layer_id >= self.ssm.len) {
            return error.GeometryMismatch;
        }

        // Phase 2: Commit into populated layers only.
        for (staged.kv_layers) |l| {
            self.layers[l.layer_id].appendBhtd(
                self.allocator,
                l.n_kv_heads,
                l.n_tokens,
                l.head_dim,
                l.k_bhtd,
                l.v_bhtd,
            ) catch return error.OutOfMemory;
        }
        for (staged.recurrent_layers) |r| {
            const dst = &self.ssm[r.layer_id];
            if (r.conv_f32.len > 0) {
                const c = self.allocator.dupe(f32, r.conv_f32) catch return error.OutOfMemory;
                if (dst.conv_f32.len > 0) self.allocator.free(dst.conv_f32);
                dst.conv_f32 = c;
            }
            if (r.state_f32.len > 0) {
                const st = self.allocator.dupe(f32, r.state_f32) catch return error.OutOfMemory;
                if (dst.state_f32.len > 0) self.allocator.free(dst.state_f32);
                dst.state_f32 = st;
            }
            dst.initialized = true;
        }
        for (staged.qsa_indexers) |q| {
            const dst = &self.ssm[q.layer_id];
            if (q.ring_f32.len > 0 and q.idx_hd > 0) {
                const lin = try page.linearizeCircularQsaRing(self.allocator, q.ring_f32, q.idx_hd, staged.n_tokens, 32);
                if (dst.qsa_ring_f32.len > 0) self.allocator.free(dst.qsa_ring_f32);
                dst.qsa_ring_f32 = lin.data;
                dst.qsa_hist_rows = staged.n_tokens;
            }
            if (q.pooled_f32.len > 0) {
                const p = self.allocator.dupe(f32, q.pooled_f32) catch return error.OutOfMemory;
                if (dst.qsa_pooled_f32.len > 0) self.allocator.free(dst.qsa_pooled_f32);
                dst.qsa_pooled_f32 = p;
            }
            dst.initialized = true;
        }
        if (staged.ple_conv_f32.len > 0 or staged.tok_hist.len > 0) {
            const dst = &self.ssm[staged.ple_layer_id];
            if (staged.ple_conv_f32.len > 0) {
                const p = self.allocator.dupe(f32, staged.ple_conv_f32) catch return error.OutOfMemory;
                if (dst.ple_conv_f32.len > 0) self.allocator.free(dst.ple_conv_f32);
                dst.ple_conv_f32 = p;
            }
            if (staged.tok_hist.len > 0) {
                dst.ple_prev = page.extractPlePrevTail(staged.tok_hist, 3, 0);
                dst.ple_prev_valid = true;
            }
            dst.initialized = true;
        }
        self.step = staged.pos_offset + staged.n_tokens;
    }
};
