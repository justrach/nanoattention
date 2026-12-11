const std = @import("std");
pub const metal = @import("metal.zig");
pub const st = @import("safetensors.zig");
// Keep Flint's relative weights and Metal imports in the same Zig module as nano's.
pub const flint_cli = @import("flint_cli.zig");

pub fn fastInt4GroupSize(group_size: u32) bool {
    return group_size == 32 or group_size == 64;
}

pub const Quant = struct {
    scales: metal.Buffer,
    biases: metal.Buffer,
    scale_offset: u64,
    bias_offset: u64,
    scale_dtype: u32,
    bias_dtype: u32,
    bits: u32,
    group_size: u32,
};
pub const Weight = struct {
    buffer: metal.Buffer,
    tensor: st.Tensor,
    quant: ?Quant = null,

    pub fn params(self: Weight) metal.Params {
        var p: metal.Params = .{ .offset = self.tensor.offset, .dtype = @backingInt(self.tensor.dtype) };
        if (self.quant) |q| {
            p.scale_offset = q.scale_offset;
            p.bias_offset = q.bias_offset;
            p.scale_dtype = q.scale_dtype;
            p.bias_dtype = q.bias_dtype;
            p.bits = q.bits;
            p.k = q.group_size;
        }
        return p;
    }
    pub fn matrix(self: Weight) metal.Matrix {
        var m: metal.Matrix = .{
            .weight = self.buffer.address() + self.tensor.offset,
            .rows = @intCast(self.tensor.shape[0]),
            .cols = @intCast(self.tensor.shape[1]),
            .dtype = @backingInt(self.tensor.dtype),
        };
        if (self.quant) |q| {
            m.scales = q.scales.address() + q.scale_offset;
            m.biases = q.biases.address() + q.bias_offset;
            m.bits = q.bits;
            m.group_size = q.group_size;
            m.scale_dtype = q.scale_dtype;
            m.bias_dtype = q.bias_dtype;
            m.reserved = @intFromBool(q.bits == 4 and fastInt4GroupSize(q.group_size) and m.cols != 0 and m.cols % q.group_size == 0 and m.weight % 4 == 0);
        }
        return m;
    }
    pub fn scalar(self: Weight, i: usize) f32 {
        const bytes: [*]const u8 = @ptrCast(self.buffer.floats().ptr);
        const p = bytes + self.tensor.offset;
        return switch (self.tensor.dtype) {
            .f32 => @bitCast(std.mem.readInt(u32, p[i * 4 ..][0..4], .little)),
            .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[i * 2 ..][0..2], .little)))),
            .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, p[i * 2 ..][0..2], .little)) << 16),
            .u8, .u32, .f8_e4m3, .i64 => unreachable,
        };
    }
    pub fn expert(self: Weight, index: usize) Weight {
        var w = self;
        const elements = self.tensor.shape[1] * self.tensor.shape[2];
        w.tensor.shape = self.tensor.shape[1..];
        if (w.quant) |*q| {
            w.tensor.offset += index * elements * q.bits / 8;
            const groups = elements / q.group_size;
            q.scale_offset += index * groups * floatBytes(q.scale_dtype);
            q.bias_offset += index * groups * floatBytes(q.bias_dtype);
        } else {
            w.tensor.offset += index * elements * floatBytes(@backingInt(w.tensor.dtype));
        }
        return w;
    }
};
fn floatBytes(dtype: u32) usize {
    return if (dtype == 0) 4 else 2;
}
fn floating(w: Weight) bool {
    return w.tensor.dtype == .f32 or w.tensor.dtype == .f16 or w.tensor.dtype == .bf16;
}

pub const HostWeight = struct {
    weight: Weight,
    host: []const u8,
};

pub fn isStreamedPleName(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".ple_embedding.ngram_embedding.") != null;
}

pub const StreamedSlice = struct {
    base: [*]const u8,
    len: usize,
    dtype: st.DType,
    shape: []const usize,
};

pub const StreamedQuant = struct {
    scales: StreamedSlice,
    biases: StreamedSlice,
    bits: u32,
    group_size: u32,
};

pub const StreamedWeight = struct {
    tensor: StreamedSlice,
    quant: ?StreamedQuant = null,
};

pub const StoreOptions = struct {
    /// Exclude large PLE n-gram embedding tables from GPU mmap/MTLBuffer residency and stream rows via CPU read-only mapping.
    stream_ple: bool = false,
};

const Segment = struct {
    file_start: usize,
    file_end: usize,
    mapping: metal.Mapping,
    buffer: metal.Buffer,

    fn deinit(self: *Segment) void {
        self.buffer.deinit();
        self.mapping.deinit();
    }
};

const Shard = struct {
    mapping: metal.Mapping = undefined,
    buffer: metal.Buffer = undefined,
    segmented: bool = false,
    segments: std.ArrayList(Segment) = .empty,
    ro_mapping: ?metal.ReadOnlyMapping = null,
    header: st.Header,
    gpu_offsets: std.AutoHashMapUnmanaged(usize, usize) = .empty,

    fn deinit(self: *Shard, allocator: std.mem.Allocator) void {
        self.gpu_offsets.deinit(allocator);
        self.header.deinit();
        if (self.segmented) {
            for (self.segments.items) |*seg| seg.deinit();
            self.segments.deinit(allocator);
        } else {
            self.buffer.deinit();
            self.mapping.deinit();
        }
        if (self.ro_mapping) |rm| rm.deinit();
    }
};

pub const Store = struct {
    allocator: std.mem.Allocator,
    shards: std.ArrayList(Shard) = .empty,
    bytes: usize = 0,
    streamed_bytes: usize = 0,
    group_size: u32,
    stream_ple: bool = false,

    pub fn init(allocator: std.mem.Allocator, ctx: metal.Context, directory: []const u8, group_size: u32) !Store {
        return initOpts(allocator, ctx, directory, group_size, .{});
    }

    pub fn initOpts(allocator: std.mem.Allocator, ctx: metal.Context, directory: []const u8, group_size: u32, opts: StoreOptions) !Store {
        var self: Store = .{ .allocator = allocator, .group_size = group_size, .stream_ple = opts.stream_ple and !metal.is_cuda };
        errdefer self.deinit();
        const index_path = try std.fs.path.join(allocator, &.{ directory, "model.safetensors.index.json" });
        defer allocator.free(index_path);
        const index = metal.Mapping.open(allocator, index_path) catch {
            self.add(ctx, directory, "model.safetensors") catch |err| {
                if (err != error.FileMappingFailed) return err;
                // Official MLX export uses contiguous model-00000.safetensors shards without an index.
                var i: usize = 0;
                while (i < 1024) : (i += 1) {
                    var name_buf: [64]u8 = undefined;
                    const name = try std.fmt.bufPrint(&name_buf, "model-{d:0>5}.safetensors", .{i});
                    self.add(ctx, directory, name) catch |shard_error| {
                        if (shard_error == error.FileMappingFailed and i > 0) break;
                        return shard_error;
                    };
                }
            };
            return self;
        };
        defer index.deinit();
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, index.bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidWeightIndex;
        const map = parsed.value.object.get("weight_map") orelse return error.InvalidWeightIndex;
        if (map != .object or map.object.count() == 0) return error.InvalidWeightIndex;
        var names: std.StringHashMap(void) = .init(allocator);
        defer names.deinit();
        var iter = map.object.iterator();
        while (iter.next()) |entry| {
            if (entry.value_ptr.* != .string) return error.InvalidWeightIndex;
            const name = entry.value_ptr.string;
            if (name.len == 0 or std.mem.indexOfAny(u8, name, "/\\") != null or
                std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return error.UnsafeShardPath;
            const result = try names.getOrPut(name);
            if (!result.found_existing) try self.add(ctx, directory, name);
        }
        return self;
    }

    fn add(self: *Store, ctx: metal.Context, directory: []const u8, name: []const u8) !void {
        const path = try std.fs.path.join(self.allocator, &.{ directory, name });
        defer self.allocator.free(path);

        if (self.stream_ple) {
            // Read only the tiny safetensors JSON header via pread first so PLE-only shards are never mmap'd!
            const rf = try metal.ReadFile.open(self.allocator, path);
            defer rf.close();
            if (rf.size < 8) return error.TruncatedFile;
            var len_buf: [8]u8 = undefined;
            try rf.preadAll(&len_buf, 0);
            const h_u64 = std.mem.readInt(u64, &len_buf, .little);
            if (h_u64 == 0 or h_u64 > 100_000_000) return error.InvalidHeaderLength;
            const data_start: usize = @intCast(8 + h_u64);
            const file_len: usize = @intCast(rf.size);
            if (data_start > file_len) return error.TruncatedFile;
            const hdr_buf = try self.allocator.alloc(u8, data_start);
            defer self.allocator.free(hdr_buf);
            try rf.preadAll(hdr_buf, 0);
            var header = try st.Header.parseSized(self.allocator, hdr_buf, file_len);
            errdefer header.deinit();

            var has_ple = false;
            var ple_bytes: usize = 0;
            const Span = struct { start: usize, end: usize };
            var spans: std.ArrayList(Span) = .empty;
            defer spans.deinit(self.allocator);

            var it = header.tensors.iterator();
            while (it.next()) |entry| {
                const t = entry.value_ptr.*;
                if (isStreamedPleName(entry.key_ptr.*)) {
                    has_ple = true;
                    ple_bytes += t.len;
                } else if (t.len > 0) {
                    try spans.append(self.allocator, .{ .start = t.offset, .end = t.offset + t.len });
                }
            }

            if (has_ple) {
                const page = metal.pageSize();
                const merge_gap: usize = 4 * 1024 * 1024; // merge non-PLE spans separated by < 4 MiB
                std.mem.sort(Span, spans.items, {}, struct {
                    fn lt(_: void, a: Span, b: Span) bool {
                        return a.start < b.start;
                    }
                }.lt);
                var segments: std.ArrayList(Segment) = .empty;
                errdefer {
                    for (segments.items) |*seg| seg.deinit();
                    segments.deinit(self.allocator);
                }
                var mapped_total: usize = 0;
                var idx: usize = 0;
                while (idx < spans.items.len) {
                    const seg_start = spans.items[idx].start & ~(page - 1);
                    var seg_end = @min(file_len, (spans.items[idx].end + page - 1) & ~(page - 1));
                    idx += 1;
                    while (idx < spans.items.len) : (idx += 1) {
                        const next_start = spans.items[idx].start & ~(page - 1);
                        const next_end = @min(file_len, (spans.items[idx].end + page - 1) & ~(page - 1));
                        if (next_start <= seg_end + merge_gap) {
                            if (next_end > seg_end) seg_end = next_end;
                        } else break;
                    }
                    const seg_len = seg_end - seg_start;
                    const smap = try metal.Mapping.openRange(self.allocator, path, seg_start, seg_len);
                    errdefer smap.deinit();
                    const sbuf = try ctx.wrap(smap);
                    errdefer sbuf.deinit();
                    try segments.append(self.allocator, .{
                        .file_start = seg_start,
                        .file_end = seg_end,
                        .mapping = smap,
                        .buffer = sbuf,
                    });
                    mapped_total += seg_len;
                }
                const ro_map = try metal.ReadOnlyMapping.openRandom(self.allocator, path);
                errdefer ro_map.deinit();
                try self.shards.append(self.allocator, .{
                    .segmented = true,
                    .segments = segments,
                    .ro_mapping = ro_map,
                    .header = header,
                });
                self.bytes += mapped_total;
                self.streamed_bytes += ple_bytes;
                return;
            }
            // No PLE tables in this shard: fall through to standard whole-shard mmap!
            header.deinit();
        }

        const mapping = try metal.Mapping.open(self.allocator, path);
        errdefer mapping.deinit();
        var header = try st.Header.parse(self.allocator, mapping.bytes);
        errdefer header.deinit();
        var gpu_offsets: std.AutoHashMapUnmanaged(usize, usize) = .empty;
        errdefer gpu_offsets.deinit(self.allocator);
        const buffer = if (metal.is_cuda) blk: {
            const Span = struct {
                src_off: u64,
                len: u64,
                fn lessThan(_: void, a: @This(), b: @This()) bool {
                    return a.src_off < b.src_off;
                }
            };
            var spans: std.ArrayList(Span) = .empty;
            defer spans.deinit(self.allocator);
            var it = header.tensors.valueIterator();
            while (it.next()) |tp| {
                if (tp.len != 0) {
                    try spans.append(self.allocator, .{
                        .src_off = @intCast(tp.offset),
                        .len = @intCast(tp.len),
                    });
                }
            }
            if (spans.items.len > 0) {
                std.mem.sort(Span, spans.items, {}, Span.lessThan);
                const src_offs = try self.allocator.alloc(u64, spans.items.len);
                defer self.allocator.free(src_offs);
                const dst_offs = try self.allocator.alloc(u64, spans.items.len);
                defer self.allocator.free(dst_offs);
                const lens = try self.allocator.alloc(u64, spans.items.len);
                defer self.allocator.free(lens);
                var cursor: usize = 0;
                for (spans.items, 0..) |sp, i| {
                    const dst_off = (cursor + 255) & ~@as(usize, 255);
                    try gpu_offsets.put(self.allocator, @intCast(sp.src_off), dst_off);
                    src_offs[i] = sp.src_off;
                    dst_offs[i] = @intCast(dst_off);
                    lens[i] = sp.len;
                    cursor = dst_off + @as(usize, @intCast(sp.len));
                }
                const total_gpu_bytes = (cursor + 255) & ~@as(usize, 255);
                break :blk try ctx.wrapAligned(mapping, src_offs, dst_offs, lens, total_gpu_bytes);
            }
            break :blk try ctx.wrap(mapping);
        } else try ctx.wrap(mapping);
        errdefer buffer.deinit();
        try self.shards.append(self.allocator, .{
            .mapping = mapping,
            .header = header,
            .buffer = buffer,
            .gpu_offsets = gpu_offsets,
        });
        self.bytes += mapping.bytes.len;
    }

    pub fn resident(self: *const Store, ctx: metal.Context) !void {
        for (self.shards.items) |shard| {
            if (!shard.segmented) try ctx.resident(shard.buffer)
            else for (shard.segments.items) |seg| try ctx.resident(seg.buffer);
        }
    }

    pub fn deinit(self: *Store) void {
        for (self.shards.items) |*shard| shard.deinit(self.allocator);
        self.shards.deinit(self.allocator);
    }

    /// True if `name` exists in any shard (resident OR streamed).
    pub fn has(self: *const Store, name: []const u8) bool {
        for (self.shards.items) |*shard| {
            if (shard.header.get(name) != null) return true;
        }
        return false;
    }

    pub fn find(self: *const Store, name: []const u8) !?Weight {
        var result: ?Weight = null;
        for (self.shards.items) |*shard| {
            if (shard.header.get(name)) |tensor| {
                if (result != null) return error.DuplicateWeight;
                if (!shard.segmented) {
                    var t = tensor;
                    if (shard.gpu_offsets.get(tensor.offset)) |go| t.offset = go;
                    result = .{ .buffer = shard.buffer, .tensor = t };
                } else {
                    if (isStreamedPleName(name)) return error.StreamedWeightNotMapped;
                    var matched: ?Weight = null;
                    for (shard.segments.items) |seg| {
                        if (tensor.offset >= seg.file_start and tensor.offset + tensor.len <= seg.file_end) {
                            var rel = tensor;
                            rel.offset = tensor.offset - seg.file_start;
                            matched = .{ .buffer = seg.buffer, .tensor = rel };
                            break;
                        }
                    }
                    result = matched orelse return error.StreamedWeightNotMapped;
                }
            }
        }
        return result;
    }
    pub fn findWithHost(self: *const Store, name: []const u8) !?HostWeight {
        var result: ?HostWeight = null;
        for (self.shards.items) |*shard| {
            if (shard.header.get(name)) |tensor| {
                if (result != null) return error.DuplicateWeight;
                if (!shard.segmented) {
                    var t = tensor;
                    if (shard.gpu_offsets.get(tensor.offset)) |go| t.offset = go;
                    result = .{
                        .weight = .{ .buffer = shard.buffer, .tensor = t },
                        .host = shard.mapping.bytes[tensor.offset..][0..tensor.len],
                    };
                } else {
                    if (isStreamedPleName(name)) return error.StreamedWeightNotMapped;
                    var matched: ?Weight = null;
                    for (shard.segments.items) |seg| {
                        if (tensor.offset >= seg.file_start and tensor.offset + tensor.len <= seg.file_end) {
                            var rel = tensor;
                            rel.offset = tensor.offset - seg.file_start;
                            matched = .{ .buffer = seg.buffer, .tensor = rel };
                            break;
                        }
                    }
                    const w = matched orelse return error.StreamedWeightNotMapped;
                    const rm = shard.ro_mapping orelse return error.WeightNotStreamed;
                    if (tensor.offset + tensor.len > rm.bytes.len) return error.InvalidDataLayout;
                    result = .{
                        .weight = w,
                        .host = rm.bytes[tensor.offset..][0..tensor.len],
                    };
                }
            }
        }
        return result;
    }

    pub fn findStreamedSlice(self: *const Store, name: []const u8) !?StreamedSlice {
        var result: ?StreamedSlice = null;
        for (self.shards.items) |*shard| {
            if (shard.header.get(name)) |tensor| {
                if (result != null) return error.DuplicateWeight;
                const rm = shard.ro_mapping orelse return error.WeightNotStreamed;
                if (tensor.offset + tensor.len > rm.bytes.len) return error.InvalidDataLayout;
                result = .{
                    .base = rm.bytes.ptr + tensor.offset,
                    .len = tensor.len,
                    .dtype = tensor.dtype,
                    .shape = tensor.shape,
                };
            }
        }
        return result;
    }

    pub fn getStreamed(self: *const Store, name: []const u8, shape: []const usize) !StreamedWeight {
        var w: StreamedWeight = .{
            .tensor = (try self.findStreamedSlice(name)) orelse return error.MissingWeight,
        };
        if (w.tensor.dtype.isFloat()) {
            if (!std.mem.eql(usize, shape, w.tensor.shape)) return error.WeightShapeMismatch;
            return w;
        }
        if (self.group_size == 0 or shape.len < 2 or shape.len != w.tensor.shape.len or !std.mem.endsWith(u8, name, ".weight")) return error.InvalidQuantizedWeight;
        const last = shape.len - 1;
        if (!std.mem.eql(usize, shape[0..last], w.tensor.shape[0..last])) return error.WeightShapeMismatch;
        const row_bytes = w.tensor.shape[last] * @as(usize, if (w.tensor.dtype == .u8) 1 else 4);
        const bits = row_bytes * 8 / shape[last];
        if ((bits != 4 and bits != 8) or row_bytes * 8 != shape[last] * bits or shape[last] % self.group_size != 0) return error.InvalidQuantizedWeight;
        var buf: [256]u8 = undefined;
        const prefix = name[0 .. name.len - ".weight".len];
        const scales = (try self.findStreamedSlice(try std.fmt.bufPrint(&buf, "{s}.scales", .{prefix}))) orelse return error.MissingQuantizationScales;
        const biases = (try self.findStreamedSlice(try std.fmt.bufPrint(&buf, "{s}.biases", .{prefix}))) orelse return error.MissingQuantizationBiases;
        if (!scales.dtype.isFloat() or !biases.dtype.isFloat() or scales.shape.len != shape.len or !std.mem.eql(usize, scales.shape, biases.shape) or
            !std.mem.eql(usize, shape[0..last], scales.shape[0..last]) or scales.shape[last] != shape[last] / self.group_size) return error.InvalidQuantizationScales;
        w.quant = .{
            .scales = scales,
            .biases = biases,
            .bits = @intCast(bits),
            .group_size = self.group_size,
        };
        w.tensor.shape = try self.allocator.dupe(usize, shape);
        return w;
    }

    /// Bind a tensor as already-packed storage, with no affine-quant interpretation.
    pub fn getRaw(self: *const Store, name: []const u8, shape: []const usize, dtype: st.DType) !Weight {
        const w = (try self.find(name)) orelse {
            std.debug.print("Missing checkpoint tensor: {s}\n", .{name});
            return error.MissingWeight;
        };
        if (w.tensor.dtype != dtype) return error.WeightDTypeMismatch;
        if (!std.mem.eql(usize, shape, w.tensor.shape)) return error.WeightShapeMismatch;
        return w;
    }

    pub fn get(self: *const Store, name: []const u8, shape: []const usize) !Weight {
        var w = (try self.find(name)) orelse {
            std.debug.print("Missing checkpoint tensor: {s}\n", .{name});
            return error.MissingWeight;
        };
        if (w.tensor.dtype == .f8_e4m3 or w.tensor.dtype == .i64) return error.PackedFormatRequiresSpecializedBinding;
        if (floating(w)) {
            if (!std.mem.eql(usize, shape, w.tensor.shape)) return error.WeightShapeMismatch;
            return w;
        }
        if (self.group_size == 0 or shape.len < 2 or shape.len != w.tensor.shape.len or !std.mem.endsWith(u8, name, ".weight")) return error.InvalidQuantizedWeight;
        const last = shape.len - 1;
        if (!std.mem.eql(usize, shape[0..last], w.tensor.shape[0..last])) return error.WeightShapeMismatch;
        const row_bytes = w.tensor.shape[last] * @as(usize, if (w.tensor.dtype == .u8) 1 else 4);
        const bits = row_bytes * 8 / shape[last];
        if ((bits != 4 and bits != 8) or row_bytes * 8 != shape[last] * bits) return error.InvalidQuantizedWeight;
        var buf: [256]u8 = undefined;
        const prefix = name[0 .. name.len - ".weight".len];
        const scales = (try self.find(try std.fmt.bufPrint(&buf, "{s}.scales", .{prefix}))) orelse return error.MissingQuantizationScales;
        const biases = (try self.find(try std.fmt.bufPrint(&buf, "{s}.biases", .{prefix}))) orelse return error.MissingQuantizationBiases;
        if (!floating(scales) or !floating(biases) or scales.tensor.shape.len != shape.len or !std.mem.eql(usize, scales.tensor.shape, biases.tensor.shape) or
            !std.mem.eql(usize, shape[0..last], scales.tensor.shape[0..last])) return error.InvalidQuantizationScales;
        const n_groups = scales.tensor.shape[last];
        if (n_groups == 0 or shape[last] % n_groups != 0) return error.InvalidQuantizationScales;
        const group_size = std.math.cast(u32, shape[last] / n_groups) orelse return error.InvalidQuantizationScales;
        if (group_size != 32 and group_size != 64 and group_size != 128) return error.InvalidQuantizationScales;
        w.quant = .{
            .scales = scales.buffer,
            .biases = biases.buffer,
            .scale_offset = scales.tensor.offset,
            .bias_offset = biases.tensor.offset,
            .scale_dtype = @backingInt(scales.tensor.dtype),
            .bias_dtype = @backingInt(biases.tensor.dtype),
            .bits = @intCast(bits),
            .group_size = group_size,
        };
        w.tensor.shape = try self.allocator.dupe(usize, shape);
        return w;
    }
};
