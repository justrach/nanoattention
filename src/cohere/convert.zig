//! Pure-Zig converter for `CohereLabs/cohere-transcribe-2.0` / `2.0-nano`
//! HuggingFace checkpoints -> affine Q8_0 (`model.safetensors` + `config.json`),
//! folding Conformer depthwise batch norms, dropping unused `preprocessor`
//! tensors, keeping the word-timestamp alignment heads (`aux_ctc.*`) in float32,
//! embedding the 16,384-token SentencePiece vocab, and copying `tokenizer.json`
//! and `alignment_tokenizer/tokenizer.json` (as `alignment_tokenizer.json`).
const std = @import("std");
const weights = @import("weights");
const metal = weights.metal;
const st = weights.st;

pub const ConvertOptions = struct {
    group_size: u32 = 64,
    source_revision: []const u8 = "",
    source_url: ?[]const u8 = null,
};

const EntryKind = enum { f32_copy, f32_owned, q8_codes, q8_scales, q8_biases };

const QuantData = struct {
    codes: []u8,
    scales: []u16,
    biases: []u16,
};

const Entry = struct {
    name: []const u8,
    kind: EntryKind,
    shape: [4]u64,
    rank: u8,
    src_dtype: st.DType = .f32,
    src_bytes: []const u8 = &.{},
    f32_owned: []f32 = &.{},
    quant: ?*QuantData = null,
    byte_len: u64,
};

const HfTensorInfo = struct {
    dtype: st.DType,
    shape: []const usize,
    offset: usize,
    len: usize,
};

fn parseHfHeader(a: std.mem.Allocator, file_bytes: []const u8) !std.StringHashMapUnmanaged(HfTensorInfo) {
    if (file_bytes.len < 8) return error.TruncatedFile;
    const header_len: usize = @intCast(std.mem.readInt(u64, file_bytes[0..8], .little));
    const data_start = 8 + header_len;
    if (data_start > file_bytes.len) return error.TruncatedFile;
    const root = try std.json.parseFromSliceLeaky(std.json.Value, a, file_bytes[8..data_start], .{ .allocate = .alloc_always });
    if (root != .object) return error.InvalidHeader;
    var map: std.StringHashMapUnmanaged(HfTensorInfo) = .empty;
    var it = root.object.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        if (std.mem.eql(u8, name, "__metadata__")) continue;
        if (std.mem.startsWith(u8, name, "preprocessor.")) continue;
        if (std.mem.endsWith(u8, name, ".num_batches_tracked")) continue;
        const val = kv.value_ptr.*;
        if (val != .object) return error.InvalidTensor;
        const dt_str = (val.object.get("dtype") orelse return error.InvalidTensor).string;
        const dtype: st.DType = if (std.mem.eql(u8, dt_str, "F32")) .f32 else if (std.mem.eql(u8, dt_str, "F16")) .f16 else if (std.mem.eql(u8, dt_str, "BF16")) .bf16 else return error.UnsupportedDType;
        const shape_arr = (val.object.get("shape") orelse return error.InvalidTensor).array.items;
        const shape = try a.alloc(usize, shape_arr.len);
        for (shape_arr, 0..) |d, i| shape[i] = @intCast(d.integer);
        const off_arr = (val.object.get("data_offsets") orelse return error.InvalidTensor).array.items;
        const b0: usize = @intCast(off_arr[0].integer);
        const b1: usize = @intCast(off_arr[1].integer);
        if (b1 < b0 or data_start + b1 > file_bytes.len) return error.InvalidOffsets;
        try map.put(a, name, .{ .dtype = dtype, .shape = shape, .offset = data_start + b0, .len = b1 - b0 });
    }
    return map;
}

pub fn convert(gpa: std.mem.Allocator, io: std.Io, hf_dir: []const u8, out_dir: []const u8, opts: ConvertOptions) !void {
    if (opts.group_size != 32 and opts.group_size != 64) return error.UnsupportedQuantization;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const hf_cfg_path = try std.fs.path.join(a, &.{ hf_dir, "config.json" });
    const hf_cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, hf_cfg_path, a, .limited(4 << 20));
    const hf_cfg_root = try std.json.parseFromSliceLeaky(std.json.Value, a, hf_cfg_bytes, .{ .allocate = .alloc_always });
    if (hf_cfg_root != .object) return error.InvalidConfig;
    const enc_cfg = (hf_cfg_root.object.get("encoder_config") orelse return error.InvalidConfig);
    if (enc_cfg != .object) return error.InvalidConfig;
    const enc_hidden: usize = @intCast((enc_cfg.object.get("hidden_size") orelse return error.InvalidConfig).integer);
    const enc_layers: usize = @intCast((enc_cfg.object.get("num_hidden_layers") orelse return error.InvalidConfig).integer);
    const conv_kernel: usize = @intCast((enc_cfg.object.get("conv_kernel_size") orelse return error.InvalidConfig).integer);
    const source_url = opts.source_url orelse if (enc_hidden >= 1024 or enc_layers >= 32)
        "https://huggingface.co/CohereLabs/cohere-transcribe-2.0"
    else
        "https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano";

    const tok_path = try std.fs.path.join(a, &.{ hf_dir, "tokenizer.json" });
    const tok_bytes = try std.Io.Dir.cwd().readFileAlloc(io, tok_path, a, .limited(32 << 20));
    const vocab = try parseVocab(a, tok_bytes);

    const st_path = try std.fs.path.join(a, &.{ hf_dir, "model.safetensors" });
    const mapping = try metal.Mapping.open(gpa, st_path);
    defer mapping.deinit();
    var header = try parseHfHeader(a, mapping.bytes);

    // Collect & deterministically sort input tensor names
    var names: std.ArrayList([]const u8) = .empty;
    var it = header.iterator();
    while (it.next()) |kv| try names.append(a, kv.key_ptr.*);
    std.mem.sort([]const u8, names.items, {}, struct {
        fn less(_: void, lhs: []const u8, rhs: []const u8) bool {
            return std.mem.order(u8, lhs, rhs) == .lt;
        }
    }.less);

    var entries: std.ArrayList(Entry) = .empty;
    const grp: usize = opts.group_size;

    for (names.items) |name| {
        if (std.mem.startsWith(u8, name, "preprocessor.")) continue;
        if (std.mem.indexOf(u8, name, ".conv.batch_norm.") != null) continue;

        const info = header.get(name) orelse unreachable;
        const src_bytes = mapping.bytes[info.offset..][0..info.len];

        // Fold batch_norm into encoder layer depthwise conv
        if (std.mem.startsWith(u8, name, "encoder.layers.") and std.mem.endsWith(u8, name, ".conv.depthwise_conv.weight")) {
            const prefix = name[0 .. name.len - ".depthwise_conv.weight".len];
            const dw_w = try toF32Slice(gpa, src_bytes, info.dtype, enc_hidden * conv_kernel);
            defer gpa.free(dw_w);
            const dw_b = try loadTensorF32(gpa, mapping.bytes, &header, try std.fmt.allocPrint(a, "{s}.depthwise_conv.bias", .{prefix}), enc_hidden);
            defer gpa.free(dw_b);
            const bn_w = try loadTensorF32(gpa, mapping.bytes, &header, try std.fmt.allocPrint(a, "{s}.batch_norm.weight", .{prefix}), enc_hidden);
            defer gpa.free(bn_w);
            const bn_b = try loadTensorF32(gpa, mapping.bytes, &header, try std.fmt.allocPrint(a, "{s}.batch_norm.bias", .{prefix}), enc_hidden);
            defer gpa.free(bn_b);
            const bn_m = try loadTensorF32(gpa, mapping.bytes, &header, try std.fmt.allocPrint(a, "{s}.batch_norm.running_mean", .{prefix}), enc_hidden);
            defer gpa.free(bn_m);
            const bn_v = try loadTensorF32(gpa, mapping.bytes, &header, try std.fmt.allocPrint(a, "{s}.batch_norm.running_var", .{prefix}), enc_hidden);
            defer gpa.free(bn_v);

            const wf = try a.alloc(f32, enc_hidden * conv_kernel);
            const bf = try a.alloc(f32, enc_hidden);
            for (0..enc_hidden) |ch| {
                const s: f64 = @as(f64, bn_w[ch]) / @sqrt(@as(f64, bn_v[ch]) + 1e-5);
                bf[ch] = @floatCast((@as(f64, dw_b[ch]) - @as(f64, bn_m[ch])) * s + @as(f64, bn_b[ch]));
                for (0..conv_kernel) |k| wf[ch * conv_kernel + k] = @floatCast(@as(f64, dw_w[ch * conv_kernel + k]) * s);
            }
            try entries.append(a, .{
                .name = name,
                .kind = .f32_owned,
                .shape = .{ enc_hidden, conv_kernel, 1, 1 },
                .rank = 2,
                .f32_owned = wf,
                .byte_len = enc_hidden * conv_kernel * 4,
            });
            try entries.append(a, .{
                .name = try std.fmt.allocPrint(a, "{s}.depthwise_conv.bias", .{prefix}),
                .kind = .f32_owned,
                .shape = .{ enc_hidden, 1, 1, 1 },
                .rank = 1,
                .f32_owned = bf,
                .byte_len = enc_hidden * 4,
            });
            continue;
        }
        if (std.mem.startsWith(u8, name, "encoder.layers.") and std.mem.endsWith(u8, name, ".conv.depthwise_conv.bias")) {
            continue; // emitted alongside weight above
        }

        // Determine logical shape (squeezing trailing singleton kernel dims on pointwise convs)
        var shape: [4]u64 = .{ 1, 1, 1, 1 };
        var rank: u8 = @intCast(info.shape.len);
        for (info.shape, 0..) |d, i| shape[i] = d;
        if (rank == 4 and (std.mem.endsWith(u8, name, "conv.3.weight") or std.mem.endsWith(u8, name, "conv.6.weight")) and shape[2] == 1 and shape[3] == 1) {
            rank = 2;
        } else if (rank == 3 and std.mem.indexOf(u8, name, ".conv.pointwise_conv") != null and shape[2] == 1) {
            rank = 2;
        }

        // The alignment heads (word timestamps) stay float32 with their upstream shapes.
        const alignment_head = std.mem.startsWith(u8, name, "aux_ctc.");
        if (alignment_head) {
            rank = @intCast(info.shape.len);
            for (info.shape, 0..) |d, i| shape[i] = d;
        }
        const should_quant = !alignment_head and (rank == 2) and
            !std.mem.endsWith(u8, name, "conv.3.weight") and
            !std.mem.endsWith(u8, name, "conv.6.weight") and
            (shape[1] % grp == 0) and
            ((shape[0] * (shape[1] / grp)) % 2 == 0);

        if (should_quant and std.mem.endsWith(u8, name, ".weight")) {
            const rows: usize = @intCast(shape[0]);
            const cols: usize = @intCast(shape[1]);
            const count = rows * cols;
            const floats = try toF32Slice(gpa, src_bytes, info.dtype, count);
            defer gpa.free(floats);
            const groups_total = count / grp;
            const qd = try a.create(QuantData);
            qd.* = .{
                .codes = try a.alloc(u8, count),
                .scales = try a.alloc(u16, groups_total),
                .biases = try a.alloc(u16, groups_total),
            };
            quantizeAffineQ8(floats, grp, qd);

            const prefix = name[0 .. name.len - ".weight".len];
            try entries.append(a, .{
                .name = name,
                .kind = .q8_codes,
                .shape = .{ rows, cols, 1, 1 },
                .rank = 2,
                .quant = qd,
                .byte_len = count,
            });
            try entries.append(a, .{
                .name = try std.fmt.allocPrint(a, "{s}.scales", .{prefix}),
                .kind = .q8_scales,
                .shape = .{ rows, cols / grp, 1, 1 },
                .rank = 2,
                .quant = qd,
                .byte_len = groups_total * 2,
            });
            try entries.append(a, .{
                .name = try std.fmt.allocPrint(a, "{s}.biases", .{prefix}),
                .kind = .q8_biases,
                .shape = .{ rows, cols / grp, 1, 1 },
                .rank = 2,
                .quant = qd,
                .byte_len = groups_total * 2,
            });
        } else {
            var count: usize = 1;
            for (shape[0..rank]) |d| count *= @intCast(d);
            if (info.dtype == .f32) {
                try entries.append(a, .{
                    .name = name,
                    .kind = .f32_copy,
                    .shape = shape,
                    .rank = rank,
                    .src_bytes = src_bytes,
                    .byte_len = count * 4,
                });
            } else {
                const f32s = try toF32Slice(a, src_bytes, info.dtype, count);
                try entries.append(a, .{
                    .name = name,
                    .kind = .f32_owned,
                    .shape = shape,
                    .rank = rank,
                    .f32_owned = f32s,
                    .byte_len = count * 4,
                });
            }
        }
    }

    var hdr_buf: std.Io.Writer.Allocating = .init(a);
    const hw = &hdr_buf.writer;
    try hw.writeByte('{');
    var cursor: u64 = 0;
    for (entries.items) |e| {
        if (e.byte_len % 4 != 0) return error.UnsupportedTensorAlignment;
        const dt_str = switch (e.kind) {
            .f32_copy, .f32_owned => "F32",
            .q8_codes => "U8",
            .q8_scales, .q8_biases => "F16",
        };
        try hw.print("{f}:{{\"dtype\":\"{s}\",\"shape\":[", .{ std.json.fmt(e.name, .{}), dt_str });
        for (e.shape[0..e.rank], 0..) |d, i| try hw.print("{s}{d}", .{ if (i == 0) "" else ",", d });
        try hw.print("],\"data_offsets\":[{d},{d}]}},", .{ cursor, cursor + e.byte_len });
        cursor += e.byte_len;
    }
    try hw.print(
        "\"__metadata__\":{{\"format\":\"pt\",\"source\":{f},\"revision\":{f},\"converter\":\"nanoattention src/cohere/convert.zig\"}}}}",
        .{ std.json.fmt(source_url, .{}), std.json.fmt(opts.source_revision, .{}) },
    );
    while ((8 + hdr_buf.written().len) % 64 != 0) try hw.writeByte(' ');

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const st_final = try std.fs.path.join(a, &.{ out_dir, "model.safetensors" });
    const st_part = try std.fmt.allocPrint(a, "{s}.part", .{st_final});
    {
        const file = try std.Io.Dir.cwd().createFile(io, st_part, .{});
        defer file.close(io);
        const buf = try a.alloc(u8, 1 << 20);
        var fw = file.writer(io, buf);
        const o = &fw.interface;
        try o.writeInt(u64, hdr_buf.written().len, .little);
        try o.writeAll(hdr_buf.written());
        for (entries.items) |e| switch (e.kind) {
            .f32_copy => try o.writeAll(e.src_bytes),
            .f32_owned => try o.writeAll(std.mem.sliceAsBytes(e.f32_owned)),
            .q8_codes => try o.writeAll(e.quant.?.codes),
            .q8_scales => try o.writeAll(std.mem.sliceAsBytes(e.quant.?.scales)),
            .q8_biases => try o.writeAll(std.mem.sliceAsBytes(e.quant.?.biases)),
        };
        try o.flush();
    }
    try std.Io.Dir.cwd().rename(st_part, std.Io.Dir.cwd(), st_final, io);

    // Word timestamps: the alignment tokenizer's blank (its word-start marker) and the
    // processor's boundary-placement settings. Older snapshots without them convert
    // without timestamp support.
    const align_tok_path = try std.fs.path.join(a, &.{ hf_dir, "alignment_tokenizer", "tokenizer.json" });
    const align_tok_bytes: ?[]const u8 = std.Io.Dir.cwd().readFileAlloc(io, align_tok_path, a, .limited(32 << 20)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    const blank_id: ?u32 = if (align_tok_bytes) |bytes| try findTokenId(a, bytes, "\xe2\x96\x81") else null;
    const proc_cfg_path = try std.fs.path.join(a, &.{ hf_dir, "processor_config.json" });
    const proc_cfg: ?std.json.Value = if (std.Io.Dir.cwd().readFileAlloc(io, proc_cfg_path, a, .limited(4 << 20))) |bytes|
        try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{ .allocate = .alloc_always })
    else |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    const has_heads = header.get("aux_ctc.boundary_head.out.weight") != null;
    const alignment: ?AlignmentInfo = if (has_heads and blank_id != null and hf_cfg_root.object.get("alignment_head_config") != null) .{
        .head_config = hf_cfg_root.object.get("alignment_head_config").?,
        .blank_id = blank_id.?,
        .window = procNumber(proc_cfg, "word_boundary_window_frames") orelse 48,
        .penalty = procNumber(proc_cfg, "word_boundary_penalty") orelse 0.05,
        .min_duration = procNumber(proc_cfg, "word_boundary_min_duration_frames") orelse 6,
        .subsampling = procNumber(proc_cfg, "subsampling_factor") orelse 8,
    } else null;

    try copyVerbatim(io, tok_bytes, out_dir, "tokenizer.json", a);
    if (align_tok_bytes) |bytes| try copyVerbatim(io, bytes, out_dir, "alignment_tokenizer.json", a);

    const cfg_out = try buildConfigJson(a, hf_cfg_root.object, vocab, opts, source_url, alignment);
    const cfg_final = try std.fs.path.join(a, &.{ out_dir, "config.json" });
    const cfg_part = try std.fmt.allocPrint(a, "{s}.part", .{cfg_final});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_part, .data = cfg_out });
    try std.Io.Dir.cwd().rename(cfg_part, std.Io.Dir.cwd(), cfg_final, io);
}

fn quantizeAffineQ8(floats: []const f32, grp: usize, out: *QuantData) void {
    const groups_total = floats.len / grp;
    for (0..groups_total) |g| {
        const block = floats[g * grp ..][0..grp];
        var mn = block[0];
        var mx = block[0];
        for (block[1..]) |v| {
            mn = @min(mn, v);
            mx = @max(mx, v);
        }
        const bias_f16: f16 = @floatCast(mn);
        const bias_f32: f32 = @floatCast(bias_f16);
        const span = mx - bias_f32;
        const scale_f16: f16 = if (span <= 0) 0 else @floatCast(span / 255.0);
        const scale_f32: f32 = @floatCast(scale_f16);
        out.scales[g] = @bitCast(scale_f16);
        out.biases[g] = @bitCast(bias_f16);
        const dst = out.codes[g * grp ..][0..grp];
        if (scale_f32 <= 0) {
            @memset(dst, 0);
        } else {
            const inv_scale = 1.0 / scale_f32;
            for (block, dst) |v, *c| {
                const q = @round((v - bias_f32) * inv_scale);
                const clamped = std.math.clamp(q, 0.0, 255.0);
                c.* = @intFromFloat(clamped);
            }
        }
    }
}

fn toF32Slice(a: std.mem.Allocator, bytes: []const u8, dtype: st.DType, count: usize) ![]f32 {
    const out = try a.alloc(f32, count);
    switch (dtype) {
        .f32 => {
            if (bytes.len != count * 4) return error.TensorSizeMismatch;
            for (out, 0..) |*o, i| o.* = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
        },
        .f16 => {
            if (bytes.len != count * 2) return error.TensorSizeMismatch;
            for (out, 0..) |*o, i| o.* = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little))));
        },
        .bf16 => {
            if (bytes.len != count * 2) return error.TensorSizeMismatch;
            for (out, 0..) |*o, i| o.* = @bitCast(@as(u32, std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)) << 16);
        },
        else => return error.UnsupportedDType,
    }
    return out;
}

fn loadTensorF32(a: std.mem.Allocator, file_bytes: []const u8, hdr: *const std.StringHashMapUnmanaged(HfTensorInfo), name: []const u8, expected: usize) ![]f32 {
    const info = hdr.get(name) orelse return error.MissingWeight;
    return toF32Slice(a, file_bytes[info.offset..][0..info.len], info.dtype, expected);
}

fn parseVocab(a: std.mem.Allocator, tok_bytes: []const u8) ![][]const u8 {
    const root = try std.json.parseFromSliceLeaky(std.json.Value, a, tok_bytes, .{ .allocate = .alloc_always });
    if (root != .object) return error.InvalidTokenizer;
    const model = root.object.get("model") orelse return error.InvalidTokenizer;
    if (model != .object) return error.InvalidTokenizer;
    const vval = model.object.get("vocab") orelse return error.InvalidTokenizer;
    switch (vval) {
        .object => |obj| {
            var max_id: usize = 0;
            var it = obj.iterator();
            while (it.next()) |kv| {
                if (kv.value_ptr.* != .integer or kv.value_ptr.integer < 0) return error.InvalidTokenizer;
                max_id = @max(max_id, @as(usize, @intCast(kv.value_ptr.integer)));
            }
            const vocab = try a.alloc([]const u8, max_id + 1);
            @memset(vocab, "");
            var it2 = obj.iterator();
            while (it2.next()) |kv| {
                vocab[@intCast(kv.value_ptr.integer)] = kv.key_ptr.*;
            }
            return vocab;
        },
        .array => |arr| {
            const vocab = try a.alloc([]const u8, arr.items.len);
            for (arr.items, 0..) |item, i| {
                if (item != .array or item.array.items.len < 1 or item.array.items[0] != .string) return error.InvalidTokenizer;
                vocab[i] = item.array.items[0].string;
            }
            return vocab;
        },
        else => return error.InvalidTokenizer,
    }
}

const AlignmentInfo = struct {
    head_config: std.json.Value,
    blank_id: u32,
    window: f64,
    penalty: f64,
    min_duration: f64,
    subsampling: f64,
};

fn procNumber(cfg: ?std.json.Value, key: []const u8) ?f64 {
    const root = cfg orelse return null;
    if (root != .object) return null;
    const v = root.object.get(key) orelse return null;
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

/// The id of `token` in a HuggingFace `tokenizer.json` (`model.vocab` object or list), or an error.
fn findTokenId(a: std.mem.Allocator, tok_bytes: []const u8, token: []const u8) !u32 {
    const vocab = try parseVocab(a, tok_bytes);
    for (vocab, 0..) |piece, i| if (std.mem.eql(u8, piece, token)) return @intCast(i);
    return error.InvalidTokenizer;
}

/// Writes `bytes` to `out_dir/name` through a `.part` file, as the weights are.
fn copyVerbatim(io: std.Io, bytes: []const u8, out_dir: []const u8, name: []const u8, a: std.mem.Allocator) !void {
    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const final = try std.fs.path.join(a, &.{ out_dir, name });
    const part = try std.fmt.allocPrint(a, "{s}.part", .{final});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = part, .data = bytes });
    try std.Io.Dir.cwd().rename(part, std.Io.Dir.cwd(), final, io);
}

fn buildConfigJson(a: std.mem.Allocator, hf_obj: std.json.ObjectMap, vocab: []const []const u8, opts: ConvertOptions, source_url: []const u8, alignment: ?AlignmentInfo) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    const enc = hf_obj.get("encoder_config") orelse return error.InvalidConfig;
    const dec = hf_obj.get("decoder_config") orelse return error.InvalidConfig;

    try w.print(
        \\{{
        \\  "model_type": "cohere_asr_v2",
        \\  "source": {f},
        \\  "source_revision": {f},
        \\  "license": "Apache-2.0",
        \\  "quantization": {{ "bits": 8, "group_size": {d} }},
        \\  "vocab_size": {d},
        \\  "tie_word_embeddings": true,
        \\  "pad_token_id": 2,
        \\  "bos_token_id": 4,
        \\  "eos_token_id": 3,
        \\  "decoder_start_token_id": 13764,
        \\  "max_length": 512,
        \\  "encoder_config": {f},
        \\  "decoder_config": {f},
        \\  "frontend": {{
        \\    "sampling_rate": 16000,
        \\    "n_fft": 512,
        \\    "win_length": 400,
        \\    "hop_length": 160,
        \\    "preemphasis": 0.97,
        \\    "f_min": 0.0,
        \\    "f_max": 8000.0,
        \\    "max_audio_clip_s": 35.0,
        \\    "overlap_chunk_second": 5.0,
        \\    "min_energy_window_samples": 1600
        \\  }},
        \\
    , .{
        std.json.fmt(source_url, .{}),
        std.json.fmt(opts.source_revision, .{}),
        opts.group_size,
        vocab.len,
        std.json.fmt(enc, .{}),
        std.json.fmt(dec, .{}),
    });
    if (alignment) |al| {
        try w.print(
            \\  "alignment_head_config": {f},
            \\  "alignment": {{ "blank_id": {d}, "subsampling_factor": {d}, "word_boundary_window_frames": {d}, "word_boundary_penalty": {d}, "word_boundary_min_duration_frames": {d} }},
            \\
        , .{ std.json.fmt(al.head_config, .{}), al.blank_id, al.subsampling, al.window, al.penalty, al.min_duration });
    }
    try w.print(
        \\  "vocab": {f}
        \\}}
        \\
    , .{std.json.fmt(vocab, .{})});
    return out.toOwnedSlice();
}

test "affine Q8 quantization round-trips within half step" {
    var vals: [64]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i)) - 32.0) * 0.025;
    var codes: [64]u8 = undefined;
    var scales: [1]u16 = undefined;
    var biases: [1]u16 = undefined;
    var qd: QuantData = .{ .codes = &codes, .scales = &scales, .biases = &biases };
    quantizeAffineQ8(&vals, 64, &qd);
    const s: f32 = @floatCast(@as(f16, @bitCast(scales[0])));
    const b: f32 = @floatCast(@as(f16, @bitCast(biases[0])));
    for (vals, codes) |orig, c| {
        const rec = s * @as(f32, @floatFromInt(c)) + b;
        try std.testing.expectApproxEqAbs(orig, rec, 0.01);
    }
}
