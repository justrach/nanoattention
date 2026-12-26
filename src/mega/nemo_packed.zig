//! Zero-copy bindless GPUVA pointer tables for Mistral 5 MXFP4 routed experts.
//! Supports both official per-expert safetensors tensors (`{prefix}.{eid}.{w1|w2}.*`)
//! and stacked 3D MLX/oQ4e banks (`[experts, rows, cols/{2,8}]` + E8M0 scales)
//! behind one uniform `[experts]u64` GPU ABI with zero weight-byte copies.
const std = @import("std");
const ir = @import("ir.zig");
const weights = @import("weights");
const metal = weights.metal;
const st = weights.st;

pub const Geometry = struct {
    experts: u32,
    rows: u32,
    cols: u32,
    /// Packed MXFP4 columns in bytes (`cols / 2`, two E2M1 values per U8 byte).
    weight_cols_u8: usize,
    /// E8M0 block-scale columns in bytes (`cols / 32`, one U8 scale per 32 values).
    scale_cols_u8: usize,
    /// Total packed weight bytes per expert matrix (`rows * (cols / 2)`).
    expert_weight_bytes: usize,
    /// Total E8M0 scale bytes per expert matrix (`rows * (cols / 32)`).
    expert_scale_bytes: usize,

    pub fn validate(experts: u32, rows: u32, cols: u32) !Geometry {
        if (experts == 0 or rows == 0 or cols == 0) return error.InvalidExpertGeometry;
        if (cols % 32 != 0) return error.InvalidExpertGeometry;
        const w_cols: usize = cols / 2;
        const s_cols: usize = cols / 32;
        const w_bytes = std.math.mul(usize, rows, w_cols) catch return error.ExpertSizeOverflow;
        const s_bytes = std.math.mul(usize, rows, s_cols) catch return error.ExpertSizeOverflow;
        return .{
            .experts = experts,
            .rows = rows,
            .cols = cols,
            .weight_cols_u8 = w_cols,
            .scale_cols_u8 = s_cols,
            .expert_weight_bytes = w_bytes,
            .expert_scale_bytes = s_bytes,
        };
    }
};

pub const TensorNames = struct {
    weight: []const u8,
    scale: []const u8,
};

pub fn projSuffix(proj: ir.NemoExpertProj) []const u8 {
    return switch (proj) {
        .w1 => "w1",
        .w2 => "w2",
    };
}

pub fn formatTensorNames(
    proj: ir.NemoExpertProj,
    prefix: []const u8,
    eid: u32,
    w_buf: []u8,
    s_buf: []u8,
) !TensorNames {
    const suffix = projSuffix(proj);
    return .{
        .weight = try std.fmt.bufPrint(w_buf, "{s}.{d}.{s}.weight", .{ prefix, eid, suffix }),
        .scale = try std.fmt.bufPrint(s_buf, "{s}.{d}.{s}.weight_scale", .{ prefix, eid, suffix }),
    };
}

pub fn validateExpertTensor(
    tensor: st.Tensor,
    expected_dtype: st.DType,
    expected_rows: usize,
    expected_cols: usize,
    expected_bytes: usize,
) !void {
    if (tensor.dtype != expected_dtype) return error.PackedTensorDTypeMismatch;
    if (tensor.shape.len != 2 or tensor.shape[0] != expected_rows or tensor.shape[1] != expected_cols)
        return error.PackedTensorShapeMismatch;
    if (tensor.len != expected_bytes) return error.PackedTensorSizeMismatch;
}

pub fn validateStackedTensors(geom: Geometry, payload: st.Tensor, scales: st.Tensor) !void {
    const expected_payload_cols: usize = switch (payload.dtype) {
        .u8 => geom.weight_cols_u8,
        .u32 => geom.cols / 8,
        else => return error.PackedTensorDTypeMismatch,
    };
    if (payload.shape.len != 3 or
        payload.shape[0] != geom.experts or
        payload.shape[1] != geom.rows or
        payload.shape[2] != expected_payload_cols)
        return error.PackedTensorShapeMismatch;
    const total_w = std.math.mul(usize, geom.experts, geom.expert_weight_bytes) catch return error.ExpertSizeOverflow;
    if (payload.len != total_w) return error.PackedTensorSizeMismatch;

    if (scales.dtype != .u8) return error.PackedTensorDTypeMismatch;
    if (scales.shape.len != 3 or
        scales.shape[0] != geom.experts or
        scales.shape[1] != geom.rows or
        scales.shape[2] != geom.scale_cols_u8)
        return error.PackedTensorShapeMismatch;
    const total_s = std.math.mul(usize, geom.experts, geom.expert_scale_bytes) catch return error.ExpertSizeOverflow;
    if (scales.len != total_s) return error.PackedTensorSizeMismatch;
}

pub fn resolveAddress(base_addr: u64, buf_len: usize, tensor: st.Tensor) !u64 {
    if (tensor.offset > buf_len or tensor.len > buf_len - tensor.offset)
        return error.ExpertBufferOutOfBounds;
    const off_u64 = std.math.cast(u64, tensor.offset) orelse return error.ExpertAddressOverflow;
    return std.math.add(u64, base_addr, off_u64) catch return error.ExpertAddressOverflow;
}

pub fn fillStackedAddrs(
    geom: Geometry,
    payload_base: u64,
    payload_buf_len: usize,
    payload: st.Tensor,
    scales_base: u64,
    scales_buf_len: usize,
    scales: st.Tensor,
    out_w: []u64,
    out_s: []u64,
) !void {
    if (out_w.len != geom.experts or out_s.len != geom.experts) return error.InvalidExpertGeometry;
    try validateStackedTensors(geom, payload, scales);
    const w_base = try resolveAddress(payload_base, payload_buf_len, payload);
    const s_base = try resolveAddress(scales_base, scales_buf_len, scales);
    const w_stride = std.math.cast(u64, geom.expert_weight_bytes) orelse return error.ExpertAddressOverflow;
    const s_stride = std.math.cast(u64, geom.expert_scale_bytes) orelse return error.ExpertAddressOverflow;
    for (0..geom.experts) |eid| {
        const idx: u64 = @intCast(eid);
        const w_off = std.math.mul(u64, idx, w_stride) catch return error.ExpertAddressOverflow;
        const s_off = std.math.mul(u64, idx, s_stride) catch return error.ExpertAddressOverflow;
        out_w[eid] = std.math.add(u64, w_base, w_off) catch return error.ExpertAddressOverflow;
        out_s[eid] = std.math.add(u64, s_base, s_off) catch return error.ExpertAddressOverflow;
    }
}

/// Bindless pointer table referencing zero-copy expert tensors inside `weights.Store` shards.
/// For 512 experts, each buffer is only 4 KiB (8 KiB total).
pub const ExpertTable = struct {
    weight_addrs: metal.Buffer,
    scale_addrs: metal.Buffer,
    experts: u32,
    rows: u32,
    cols: u32,
    expert_weight_bytes: usize,
    expert_scale_bytes: usize,
    all_aligned_16: bool,

    pub fn deinit(self: *ExpertTable) void {
        self.weight_addrs.deinit();
        self.scale_addrs.deinit();
        self.* = undefined;
    }

    /// Declare both pointer-table buffers resident inside an active command encoder.
    /// Backing shard buffers must be declared resident separately (e.g. `store.resident(ctx)`).
    pub fn resident(self: *const ExpertTable, ctx: metal.Context) !void {
        try ctx.resident(self.weight_addrs);
        try ctx.resident(self.scale_addrs);
    }

    pub fn initPerExpert(
        allocator: std.mem.Allocator,
        ctx: metal.Context,
        store: *const weights.Store,
        prefix: []const u8,
        proj: ir.NemoExpertProj,
        experts: u32,
        rows: u32,
        cols: u32,
    ) !ExpertTable {
        const geom = try Geometry.validate(experts, rows, cols);
        const host_w = try allocator.alloc(u64, experts);
        defer allocator.free(host_w);
        const host_s = try allocator.alloc(u64, experts);
        defer allocator.free(host_s);

        var w_buf: [512]u8 = undefined;
        var s_buf: [512]u8 = undefined;
        for (0..experts) |eid| {
            const names = try formatTensorNames(proj, prefix, @intCast(eid), &w_buf, &s_buf);
            const w = (try store.find(names.weight)) orelse return error.MissingPackedTensor;
            const s = (try store.find(names.scale)) orelse return error.MissingPackedTensor;
            try validateExpertTensor(w.tensor, .u8, geom.rows, geom.weight_cols_u8, geom.expert_weight_bytes);
            try validateExpertTensor(s.tensor, .u8, geom.rows, geom.scale_cols_u8, geom.expert_scale_bytes);
            host_w[eid] = try resolveAddress(w.buffer.address(), w.buffer.len, w.tensor);
            host_s[eid] = try resolveAddress(s.buffer.address(), s.buffer.len, s.tensor);
        }
        return uploadTables(ctx, geom, host_w, host_s);
    }

    pub fn initStacked(
        allocator: std.mem.Allocator,
        ctx: metal.Context,
        payload: weights.Weight,
        scales: weights.Weight,
        experts: u32,
        rows: u32,
        cols: u32,
    ) !ExpertTable {
        const geom = try Geometry.validate(experts, rows, cols);
        const host_w = try allocator.alloc(u64, experts);
        defer allocator.free(host_w);
        const host_s = try allocator.alloc(u64, experts);
        defer allocator.free(host_s);
        try fillStackedAddrs(
            geom,
            payload.buffer.address(),
            payload.buffer.len,
            payload.tensor,
            scales.buffer.address(),
            scales.buffer.len,
            scales.tensor,
            host_w,
            host_s,
        );
        return uploadTables(ctx, geom, host_w, host_s);
    }

    pub fn initFromSource(
        allocator: std.mem.Allocator,
        ctx: metal.Context,
        store: *const weights.Store,
        source: ir.NemoExpertSource,
        bound_weights: []const weights.Weight,
        experts: u32,
        rows: u32,
        cols: u32,
    ) !ExpertTable {
        return switch (source) {
            .per_expert => |pe| initPerExpert(allocator, ctx, store, pe.prefix, pe.proj, experts, rows, cols),
            .stacked => |s| blk: {
                if (s.payload >= bound_weights.len or s.scales >= bound_weights.len)
                    return error.WeightIdOutOfBounds;
                break :blk initStacked(allocator, ctx, bound_weights[s.payload], bound_weights[s.scales], experts, rows, cols);
            },
        };
    }
};

fn uploadTable(ctx: metal.Context, addrs: []const u64) !metal.Buffer {
    const byte_len = std.math.mul(usize, addrs.len, @sizeOf(u64)) catch return error.ExpertSizeOverflow;
    const buf = try ctx.allocBytes(byte_len);
    errdefer buf.deinit();
    try buf.upload(ctx, 0, std.mem.sliceAsBytes(addrs));
    return buf;
}

fn allAligned16(host_w: []const u64, host_s: []const u64) bool {
    for (host_w, host_s) |wa, sa| {
        if ((wa & 15) != 0 or (sa & 15) != 0) return false;
    }
    return true;
}

fn uploadTables(ctx: metal.Context, geom: Geometry, host_w: []const u64, host_s: []const u64) !ExpertTable {
    const weight_addrs = try uploadTable(ctx, host_w);
    errdefer weight_addrs.deinit();
    const scale_addrs = try uploadTable(ctx, host_s);
    errdefer scale_addrs.deinit();
    return .{
        .weight_addrs = weight_addrs,
        .scale_addrs = scale_addrs,
        .experts = geom.experts,
        .rows = geom.rows,
        .cols = geom.cols,
        .expert_weight_bytes = geom.expert_weight_bytes,
        .expert_scale_bytes = geom.expert_scale_bytes,
        .all_aligned_16 = allAligned16(host_w, host_s),
    };
}

fn fixtureTensor(dtype: st.DType, shape: []const usize, offset: usize, len: usize) st.Tensor {
    return .{ .dtype = dtype, .shape = shape, .offset = offset, .len = len };
}

test "Geometry validates MXFP4 dimensions matching NemoChonk-Nano w1 and w2" {
    const w1 = try Geometry.validate(512, 4096, 768);
    try std.testing.expectEqual(@as(usize, 384), w1.weight_cols_u8);
    try std.testing.expectEqual(@as(usize, 24), w1.scale_cols_u8);
    try std.testing.expectEqual(@as(usize, 1_572_864), w1.expert_weight_bytes);
    try std.testing.expectEqual(@as(usize, 98_304), w1.expert_scale_bytes);

    const w2 = try Geometry.validate(512, 768, 4096);
    try std.testing.expectEqual(@as(usize, 2048), w2.weight_cols_u8);
    try std.testing.expectEqual(@as(usize, 128), w2.scale_cols_u8);
    try std.testing.expectEqual(@as(usize, 1_572_864), w2.expert_weight_bytes);
    try std.testing.expectEqual(@as(usize, 98_304), w2.expert_scale_bytes);

    try std.testing.expectError(error.InvalidExpertGeometry, Geometry.validate(0, 4096, 768));
    try std.testing.expectError(error.InvalidExpertGeometry, Geometry.validate(512, 0, 768));
    try std.testing.expectError(error.InvalidExpertGeometry, Geometry.validate(512, 4096, 0));
    try std.testing.expectError(error.InvalidExpertGeometry, Geometry.validate(512, 4096, 48));
}

test "per-expert naming and tensor validation match official Mistral 5 layout" {
    var w_buf: [128]u8 = undefined;
    var s_buf: [128]u8 = undefined;
    const w1 = try formatTensorNames(.w1, "layers.7.experts", 42, &w_buf, &s_buf);
    try std.testing.expectEqualStrings("layers.7.experts.42.w1.weight", w1.weight);
    try std.testing.expectEqualStrings("layers.7.experts.42.w1.weight_scale", w1.scale);
    const w2 = try formatTensorNames(.w2, "mtp_layers.0.experts", 511, &w_buf, &s_buf);
    try std.testing.expectEqualStrings("mtp_layers.0.experts.511.w2.weight", w2.weight);
    try std.testing.expectEqualStrings("mtp_layers.0.experts.511.w2.weight_scale", w2.scale);

    var tiny_buf: [8]u8 = undefined;
    try std.testing.expectError(error.NoSpaceLeft, formatTensorNames(.w1, "layers.7.experts", 0, &tiny_buf, &s_buf));

    const geom = try Geometry.validate(4, 2, 32);
    try validateExpertTensor(fixtureTensor(.u8, &.{ 2, 16 }, 0, 32), .u8, geom.rows, geom.weight_cols_u8, geom.expert_weight_bytes);
    try validateExpertTensor(fixtureTensor(.u8, &.{ 2, 1 }, 0, 2), .u8, geom.rows, geom.scale_cols_u8, geom.expert_scale_bytes);
    try std.testing.expectError(error.PackedTensorDTypeMismatch, validateExpertTensor(fixtureTensor(.u32, &.{ 2, 16 }, 0, 32), .u8, geom.rows, geom.weight_cols_u8, geom.expert_weight_bytes));
    try std.testing.expectError(error.PackedTensorShapeMismatch, validateExpertTensor(fixtureTensor(.u8, &.{ 2, 15 }, 0, 32), .u8, geom.rows, geom.weight_cols_u8, geom.expert_weight_bytes));
    try std.testing.expectError(error.PackedTensorSizeMismatch, validateExpertTensor(fixtureTensor(.u8, &.{ 2, 16 }, 0, 31), .u8, geom.rows, geom.weight_cols_u8, geom.expert_weight_bytes));
}

test "stacked u8 and u32 MXFP4 address math and bounds checks" {
    const geom = try Geometry.validate(3, 4, 64);
    var out_w: [3]u64 = undefined;
    var out_s: [3]u64 = undefined;

    // U8 stacked: [3, 4, 32] = 384 bytes; scales [3, 4, 2] = 24 bytes.
    try fillStackedAddrs(
        geom,
        0x1000_0000,
        512,
        fixtureTensor(.u8, &.{ 3, 4, 32 }, 64, 384),
        0x2000_0000,
        64,
        fixtureTensor(.u8, &.{ 3, 4, 2 }, 16, 24),
        &out_w,
        &out_s,
    );
    try std.testing.expectEqualSlices(u64, &.{ 0x1000_0040, 0x1000_00C0, 0x1000_0140 }, &out_w);
    try std.testing.expectEqualSlices(u64, &.{ 0x2000_0010, 0x2000_0018, 0x2000_0020 }, &out_s);

    // U32 stacked: [3, 4, 8] = 384 bytes (identical byte stride!).
    try fillStackedAddrs(
        geom,
        0x3000_0000,
        400,
        fixtureTensor(.u32, &.{ 3, 4, 8 }, 0, 384),
        0x4000_0000,
        24,
        fixtureTensor(.u8, &.{ 3, 4, 2 }, 0, 24),
        &out_w,
        &out_s,
    );
    try std.testing.expectEqualSlices(u64, &.{ 0x3000_0000, 0x3000_0080, 0x3000_0100 }, &out_w);
    try std.testing.expectEqualSlices(u64, &.{ 0x4000_0000, 0x4000_0008, 0x4000_0010 }, &out_s);

    // Reject wrong dtype, wrong shape, wrong byte length, out-of-bounds buffer, and address overflow.
    try std.testing.expectError(error.PackedTensorDTypeMismatch, fillStackedAddrs(geom, 0, 512, fixtureTensor(.f16, &.{ 3, 4, 32 }, 0, 384), 0, 64, fixtureTensor(.u8, &.{ 3, 4, 2 }, 0, 24), &out_w, &out_s));
    try std.testing.expectError(error.PackedTensorShapeMismatch, fillStackedAddrs(geom, 0, 512, fixtureTensor(.u32, &.{ 3, 4, 32 }, 0, 384), 0, 64, fixtureTensor(.u8, &.{ 3, 4, 2 }, 0, 24), &out_w, &out_s));
    try std.testing.expectError(error.PackedTensorSizeMismatch, fillStackedAddrs(geom, 0, 512, fixtureTensor(.u8, &.{ 3, 4, 32 }, 0, 380), 0, 64, fixtureTensor(.u8, &.{ 3, 4, 2 }, 0, 24), &out_w, &out_s));
    try std.testing.expectError(error.ExpertBufferOutOfBounds, fillStackedAddrs(geom, 0, 400, fixtureTensor(.u8, &.{ 3, 4, 32 }, 64, 384), 0, 64, fixtureTensor(.u8, &.{ 3, 4, 2 }, 0, 24), &out_w, &out_s));
    try std.testing.expectError(error.ExpertAddressOverflow, resolveAddress(std.math.maxInt(u64) - 8, 64, fixtureTensor(.u8, &.{ 2, 16 }, 16, 32)));
}

test "allAligned16 requires every weight and scale address to be 16B aligned" {
    try std.testing.expect(allAligned16(&.{ 0x1000, 0x1010, 0x2080 }, &.{ 0x3000, 0x3010, 0x4000 }));
    try std.testing.expect(!allAligned16(&.{ 0x1002, 0x1010 }, &.{ 0x3000, 0x3010 }));
    try std.testing.expect(!allAligned16(&.{ 0x1000, 0x1010 }, &.{ 0x300a, 0x3010 }));
    try std.testing.expect(!allAligned16(&.{ 0x1000, 0x100a }, &.{ 0x3000, 0x3010 }));
}
