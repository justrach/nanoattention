//! Binary persistent KV/ring cartridge export & import (`NANOKV01`).
//! Stores persistent state rows in chronological logical order (`first_pos .. first_pos + rows - 1`)
//! so cartridges are independent of engine batch size and rebuild derived caches on load.
//! `format_version = 1` uses uniform file-level `dtype` (40 B directory records);
//! `format_version_v2 = 2` adds per-state `elem_bytes` (48 B directory records) for mixed BF16 + FP32 engines.
const std = @import("std");
const builtin = @import("builtin");
const exec = @import("exec.zig");
const io = @import("io.zig");
const ir = @import("ir.zig");
const weights = @import("weights");
const metal = weights.metal;

extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn close(c_int) c_int;
extern "c" fn rename([*:0]const u8, [*:0]const u8) c_int;
extern "c" fn unlink([*:0]const u8) c_int;
extern "c" fn pthread_mutex_lock(*std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_mutex_unlock(*std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_cond_wait(*std.c.pthread_cond_t, *std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_cond_signal(*std.c.pthread_cond_t) c_int;
extern "c" fn pthread_cond_broadcast(*std.c.pthread_cond_t) c_int;

pub const magic = "NANOKV01";
pub const format_version: u32 = 1;
pub const format_version_v2: u32 = 2;
const header_bytes: usize = 64;
const dir_fixed_bytes_v1: usize = 40;
const dir_fixed_bytes_v2: usize = 48;
const zero_pad: [8]u8 = @splat(0);

pub const DType = enum(u32) {
    f32 = 0,
    bf16 = 1,

    pub fn elemBytes(self: DType) u64 {
        return switch (self) {
            .f32 => 4,
            .bf16 => 2,
        };
    }

    pub fn name(self: DType) []const u8 {
        return switch (self) {
            .f32 => "f32",
            .bf16 => "bf16",
        };
    }
};

pub fn parseDType(s: []const u8) ?DType {
    if (std.mem.eql(u8, s, "f32")) return .f32;
    if (std.mem.eql(u8, s, "bf16")) return .bf16;
    return null;
}

pub const SaveSummary = struct {
    position: u32,
    states: u32,
    bytes: u64,
    dtype: DType,
};

pub const LoadSummary = struct {
    position: u32,
    states: u32,
    bytes: u64,
    dtype: DType,
};

pub fn headerDigest(nkv_bytes: []const u8) u64 {
    return std.hash.Wyhash.hash(0, nkv_bytes[0..@min(nkv_bytes.len, 4096)]);
}

pub fn fileHeaderDigest(a: std.mem.Allocator, path: []const u8) !u64 {
    const map = try metal.Mapping.open(a, path);
    defer map.deinit();
    return headerDigest(map.bytes);
}

fn align8(v: u64) u64 {
    return (v + 7) & ~@as(u64, 7);
}

fn padBytes(len: u64) []const u8 {
    const p: usize = @intCast(align8(len) - len);
    return zero_pad[0..p];
}

const SaveEntry = struct {
    state_id: usize,
    s: ir.State,
    first_pos: u32,
    rows: u32,
    src_elem_bytes: u8,
    rec_elem_bytes: u8,
    data_offset: u64,
    data_bytes: u64,
};

fn hasMixedBf16(engine: *const exec.Engine) !bool {
    var has_bf16 = false;
    for (engine.program.states, 0..) |s, id| {
        if (!s.persistent()) continue;
        const eb = engine.cacheElemBytes(@intCast(id));
        if (eb != 2 and eb != 4) return error.UnsupportedStateElemBytes;
        if (eb == 2) has_bf16 = true;
    }
    return has_bf16;
}

fn saveRecordElemBytes(is_v2: bool, state_elem_bytes: u8, kind: ir.StateKind, dtype: DType) u8 {
    if (!is_v2) return @intCast(dtype.elemBytes());
    if (state_elem_bytes == 2) return 2;
    // Preserve FP32 recurrent/ring states losslessly in mixed-precision v2 cartridges
    // so resume stays bit-exact even when callers request `dtype = .bf16`.
    return switch (kind) {
        .recurrent, .ring => 4,
        else => @intCast(dtype.elemBytes()),
    };
}

fn writeDirRecord(out: []u8, e: SaveEntry, is_v2: bool) void {
    @memset(out, 0);
    std.mem.writeInt(u32, out[0..4], @intCast(e.s.name.len), .little);
    std.mem.writeInt(u32, out[4..8], @backingInt(e.s.kind), .little);
    std.mem.writeInt(u32, out[8..12], e.s.width, .little);
    std.mem.writeInt(u32, out[12..16], e.s.horizon, .little);
    std.mem.writeInt(u32, out[16..20], e.first_pos, .little);
    std.mem.writeInt(u32, out[20..24], e.rows, .little);
    std.mem.writeInt(u64, out[24..32], e.data_offset, .little);
    std.mem.writeInt(u64, out[32..40], e.data_bytes, .little);
    if (is_v2) {
        std.mem.writeInt(u32, out[40..44], e.rec_elem_bytes, .little);
        std.mem.writeInt(u32, out[44..48], 0, .little);
    }
}

fn packF32RowToBf16(dst_row: []u8, src_row: []const u8, width: usize) void {
    for (0..width) |ci| {
        const bits = std.mem.readInt(u32, src_row[ci * 4 ..][0..4], .little);
        std.mem.writeInt(u16, dst_row[ci * 2 ..][0..2], @truncate(bits >> 16), .little);
    }
}

fn unpackBf16RowToF32(dst_row: []u8, src_row: []const u8, width: usize) void {
    for (0..width) |ci| {
        const h = std.mem.readInt(u16, src_row[ci * 2 ..][0..2], .little);
        std.mem.writeInt(u32, dst_row[ci * 4 ..][0..4], @as(u32, h) << 16, .little);
    }
}

/// Atomically write `bytes` to `path` via `path.tmp` + `rename`.
pub fn writeFileAtomic(a: std.mem.Allocator, path: []const u8, bytes: []const u8) !void {
    const tmp = try std.fmt.allocPrintSentinel(a, "{s}.tmp", .{path}, 0);
    defer a.free(tmp);
    const final = try a.dupeSentinel(u8, path, 0);
    defer a.free(final);
    const flags: c_int = if (builtin.os.tag == .linux) (0x1 | 0x40 | 0x200) else (0x1 | 0x200 | 0x400);
    const fd = open(tmp, flags, @as(c_uint, 0o644));
    if (fd < 0) return error.CannotCreateFile;
    errdefer {
        _ = close(fd);
        _ = unlink(tmp);
    }
    try io.writeAll(fd, bytes);
    if (close(fd) != 0) return error.OutputFailed;
    if (rename(tmp, final) != 0) return error.CannotRenameFile;
}

pub const SerializedCartridge = struct {
    bytes: []u8,
    summary: SaveSummary,
};

/// Serialize all persistent `.sequence`, `.ring`, and `.recurrent` states from `engine` into a
/// contiguous RAM buffer (Metal-safe on the inference thread) suitable for async background writes.
pub fn serializeToBytes(engine: *exec.Engine, a: std.mem.Allocator, dtype: DType, meta_json: []const u8) !SerializedCartridge {
    const is_v2 = try hasMixedBf16(engine);
    const version: u32 = if (is_v2) format_version_v2 else format_version;
    const dir_fixed: usize = if (is_v2) dir_fixed_bytes_v2 else dir_fixed_bytes_v1;
    try engine.d2Settle();
    if (engine.gdn_tape_active) try engine.flushGdnTape();
    const pos = engine.position;
    const model_type = engine.program.meta.model_type;

    var entries: std.ArrayList(SaveEntry) = .empty;
    defer entries.deinit(a);

    var header_cursor: u64 = header_bytes;
    header_cursor += align8(model_type.len);
    header_cursor += align8(meta_json.len);

    for (engine.program.states, 0..) |s, id| {
        if (!s.persistent()) continue;
        const src_elem_bytes = engine.cacheElemBytes(@intCast(id));
        const rec_elem_bytes = saveRecordElemBytes(is_v2, src_elem_bytes, s.kind, dtype);
        const rows: u32 = switch (s.kind) {
            .sequence => if (s.cap_div > 1) pos / s.cap_div else pos,
            .ring => @min(pos, s.horizon),
            .recurrent => if (pos > 0) 1 else 0,
            else => unreachable,
        };
        const first_pos: u32 = switch (s.kind) {
            .sequence, .recurrent => 0,
            .ring => pos - rows,
            else => unreachable,
        };
        const elems = try std.math.mul(u64, rows, s.width);
        const data_bytes = try std.math.mul(u64, elems, rec_elem_bytes);
        try entries.append(a, .{
            .state_id = id,
            .s = s,
            .first_pos = first_pos,
            .rows = rows,
            .src_elem_bytes = src_elem_bytes,
            .rec_elem_bytes = rec_elem_bytes,
            .data_offset = 0,
            .data_bytes = data_bytes,
        });
        header_cursor += dir_fixed + align8(s.name.len);
    }

    var data_cursor: u64 = align8(header_cursor);
    for (entries.items) |*e| {
        e.data_offset = data_cursor;
        data_cursor += align8(e.data_bytes);
    }

    const out = try a.alloc(u8, @intCast(data_cursor));
    errdefer a.free(out);
    @memset(out[0..@intCast(align8(header_cursor))], 0);

    @memcpy(out[0..8], magic);
    std.mem.writeInt(u32, out[8..12], version, .little);
    std.mem.writeInt(u32, out[12..16], @intFromEnum(dtype), .little);
    std.mem.writeInt(u32, out[16..20], pos, .little);
    std.mem.writeInt(u32, out[20..24], @intCast(entries.items.len), .little);
    std.mem.writeInt(u32, out[24..28], @intCast(model_type.len), .little);
    std.mem.writeInt(u32, out[28..32], @intCast(meta_json.len), .little);
    std.mem.writeInt(u32, out[32..36], 0, .little);

    var cur: usize = header_bytes;
    @memcpy(out[cur..][0..model_type.len], model_type);
    cur += @intCast(align8(model_type.len));
    @memcpy(out[cur..][0..meta_json.len], meta_json);
    cur += @intCast(align8(meta_json.len));

    for (entries.items) |e| {
        writeDirRecord(out[cur..][0..dir_fixed], e, is_v2);
        cur += dir_fixed;
        @memcpy(out[cur..][0..e.s.name.len], e.s.name);
        cur += @intCast(align8(e.s.name.len));
    }

    for (entries.items) |e| {
        if (e.rows == 0) continue;
        const buf = engine.caches[e.state_id] orelse return error.MissingBackingCache;
        const raw_bytes = if (metal.is_cuda) blk: {
            const tmp_b = try a.alloc(u8, buf.len);
            try buf.download(engine.ctx, 0, tmp_b);
            break :blk tmp_b;
        } else buf.structs(u8);
        defer if (metal.is_cuda) a.free(raw_bytes);
        const cap = engine.stateCapacity(@intCast(e.state_id));
        const width: usize = e.s.width;
        if (e.rows > cap) return error.CartridgeCapacityExceeded;
        const src_row_bytes = width * e.src_elem_bytes;
        const dst_row_bytes = width * e.rec_elem_bytes;
        if (@as(usize, cap) * src_row_bytes > raw_bytes.len) return error.CartridgeCapacityExceeded;
        const dst_off: usize = @intCast(e.data_offset);
        const dst_slice = out[dst_off..][0..@intCast(e.data_bytes)];
        if (e.src_elem_bytes == e.rec_elem_bytes) {
            if ((e.s.kind == .sequence or e.s.kind == .recurrent) and e.first_pos == 0) {
                @memcpy(dst_slice, raw_bytes[0..@intCast(e.data_bytes)]);
            } else {
                for (0..e.rows) |r| {
                    const slot: usize = (e.first_pos + @as(u32, @intCast(r))) % cap;
                    @memcpy(dst_slice[r * dst_row_bytes ..][0..dst_row_bytes], raw_bytes[slot * src_row_bytes ..][0..src_row_bytes]);
                }
            }
        } else {
            for (0..e.rows) |r| {
                const slot: usize = (e.first_pos + @as(u32, @intCast(r))) % cap;
                const src_row = raw_bytes[slot * src_row_bytes ..][0..src_row_bytes];
                const dst_row = dst_slice[r * dst_row_bytes ..][0..dst_row_bytes];
                packF32RowToBf16(dst_row, src_row, width);
            }
        }
        const pad_len: usize = @intCast(align8(e.data_bytes) - e.data_bytes);
        if (pad_len > 0) @memset(out[dst_off + @as(usize, @intCast(e.data_bytes)) ..][0..pad_len], 0);
    }

    return .{
        .bytes = out,
        .summary = .{
            .position = pos,
            .states = @intCast(entries.items.len),
            .bytes = data_cursor,
            .dtype = dtype,
        },
    };
}

/// Async background KV+DFlash2 cartridge writer with pending-write RAM read-back.
/// Adapted from jundot/omlx (`omlx/cache/boundary_snapshot_store.py`, Apache-2.0):
/// States are serialized into RAM on the inference thread (Metal-safe), buffered in
/// the pending queue (and kept readable while the background thread writes `tmp -> rename`)
/// so immediate loads/forks never stall on or race with SSD flushes.
pub const AsyncWriter = struct {
    pub const Job = struct {
        path: []u8,
        nkv_bytes: []u8,
        df2_path: ?[]u8,
        df2_bytes: ?[]u8,
        total_bytes: u64,
        readers: u32 = 0,
    };

    gpa: std.mem.Allocator,
    mutex: std.c.pthread_mutex_t = .{},
    cond: std.c.pthread_cond_t = .{},
    queue: std.ArrayList(*Job) = .empty,
    active: ?*Job = null,
    queued_bytes: u64 = 0,
    max_pending_bytes: u64,
    closing: bool = false,
    thread: ?std.Thread = null,
    write_errors: u64 = 0,

    pub fn init(gpa: std.mem.Allocator) AsyncWriter {
        var max_mb: u64 = 3072; // 3 GiB default pending RAM cap (safe on 64 GiB Mac Studio)
        if (std.c.getenv("NANO_KV_ASYNC_MB")) |v| {
            max_mb = std.fmt.parseInt(u64, std.mem.span(v), 10) catch 3072;
        }
        return .{
            .gpa = gpa,
            .max_pending_bytes = max_mb * 1024 * 1024,
        };
    }

    fn ensureStartedLocked(self: *AsyncWriter) !void {
        if (self.thread == null and !self.closing) {
            self.thread = try std.Thread.spawn(.{}, workerMain, .{self});
        }
    }

    fn freeJob(self: *AsyncWriter, job: *Job) void {
        self.gpa.free(job.path);
        self.gpa.free(job.nkv_bytes);
        if (job.df2_path) |p| self.gpa.free(p);
        if (job.df2_bytes) |b| self.gpa.free(b);
        self.gpa.destroy(job);
    }

    fn workerMain(self: *AsyncWriter) void {
        while (true) {
            _ = pthread_mutex_lock(&self.mutex);
            while (self.queue.items.len == 0 and !self.closing) {
                _ = pthread_cond_wait(&self.cond, &self.mutex);
            }
            if (self.queue.items.len == 0 and self.closing) {
                _ = pthread_mutex_unlock(&self.mutex);
                return;
            }
            const job = self.queue.orderedRemove(0);
            self.active = job;
            _ = pthread_mutex_unlock(&self.mutex);

            // Write sidecar first so a crash or concurrent reader never sees `.nkv` without its sidecar.
            var ok = true;
            if (job.df2_path) |dp| {
                if (job.df2_bytes) |db| {
                    writeFileAtomic(self.gpa, dp, db) catch {
                        ok = false;
                    };
                }
            }
            if (ok) {
                writeFileAtomic(self.gpa, job.path, job.nkv_bytes) catch {
                    ok = false;
                };
            }

            _ = pthread_mutex_lock(&self.mutex);
            if (!ok) self.write_errors += 1;
            self.active = null;
            while (job.readers > 0) {
                _ = pthread_cond_wait(&self.cond, &self.mutex);
            }
            self.queued_bytes -= job.total_bytes;
            _ = pthread_cond_broadcast(&self.cond);
            _ = pthread_mutex_unlock(&self.mutex);

            self.freeJob(job);
        }
    }

    /// Wait until all queued and active writes have finished flushing to disk.
    pub fn drain(self: *AsyncWriter) void {
        _ = pthread_mutex_lock(&self.mutex);
        while (self.queue.items.len > 0 or self.active != null) {
            _ = pthread_cond_wait(&self.cond, &self.mutex);
        }
        _ = pthread_mutex_unlock(&self.mutex);
    }

    /// Enqueue serialized `.nkv` (and optional `.df2`) buffers for background SSD write.
    /// Takes ownership of `nkv_bytes` and `df2_bytes` (allocated with `self.gpa`) on success only.
    /// On error, caller retains ownership of both buffers.
    /// Falls back to synchronous disk write if the single job exceeds `max_pending_bytes`.
    pub fn enqueue(self: *AsyncWriter, path: []const u8, nkv_bytes: []u8, df2_path: ?[]const u8, df2_bytes: ?[]u8) !void {
        const total_bytes: u64 = nkv_bytes.len + (if (df2_bytes) |b| b.len else 0);
        if (self.max_pending_bytes == 0 or total_bytes > self.max_pending_bytes) {
            self.drain();
            if (df2_path) |dp| {
                if (df2_bytes) |db| try writeFileAtomic(self.gpa, dp, db);
            }
            try writeFileAtomic(self.gpa, path, nkv_bytes);
            self.gpa.free(nkv_bytes);
            if (df2_bytes) |b| self.gpa.free(b);
            return;
        }
        const job = try self.gpa.create(Job);
        errdefer self.gpa.destroy(job);
        const path_copy = try self.gpa.dupe(u8, path);
        errdefer self.gpa.free(path_copy);
        const df2_path_copy: ?[]u8 = if (df2_path) |dp| try self.gpa.dupe(u8, dp) else null;
        errdefer if (df2_path_copy) |p| self.gpa.free(p);
        job.* = .{
            .path = path_copy,
            .nkv_bytes = nkv_bytes,
            .df2_path = df2_path_copy,
            .df2_bytes = df2_bytes,
            .total_bytes = total_bytes,
        };

        _ = pthread_mutex_lock(&self.mutex);
        self.ensureStartedLocked() catch |err| {
            _ = pthread_mutex_unlock(&self.mutex);
            return err;
        };
        while (self.queued_bytes + total_bytes > self.max_pending_bytes and (self.queue.items.len > 0 or self.active != null)) {
            _ = pthread_cond_wait(&self.cond, &self.mutex);
        }
        // Drop any older queued (not-yet-active) write for the same path.
        var idx: usize = 0;
        var dropped: ?*Job = null;
        while (idx < self.queue.items.len) {
            if (std.mem.eql(u8, self.queue.items[idx].path, path) and self.queue.items[idx].readers == 0) {
                dropped = self.queue.orderedRemove(idx);
                self.queued_bytes -= dropped.?.total_bytes;
                break;
            }
            idx += 1;
        }
        self.queue.append(self.gpa, job) catch |err| {
            _ = pthread_mutex_unlock(&self.mutex);
            if (dropped) |d| self.freeJob(d);
            return err;
        };
        self.queued_bytes += total_bytes;
        _ = pthread_cond_signal(&self.cond);
        _ = pthread_mutex_unlock(&self.mutex);
        if (dropped) |d| self.freeJob(d);
    }

    /// Pending-write RAM read-back: if `path` is still queued or actively flushing to disk,
    /// load directly from its in-RAM buffer without touching the filesystem.
    pub fn loadPending(
        self: *AsyncWriter,
        path: []const u8,
        engine: *exec.Engine,
        a: std.mem.Allocator,
        draft_loader: anytype,
    ) !?LoadSummary {
        _ = pthread_mutex_lock(&self.mutex);
        var found: ?*Job = null;
        var i: usize = self.queue.items.len;
        while (i > 0) {
            i -= 1;
            if (std.mem.eql(u8, self.queue.items[i].path, path)) {
                found = self.queue.items[i];
                break;
            }
        }
        if (found == null) {
            if (self.active) |act| {
                if (std.mem.eql(u8, act.path, path)) found = act;
            }
        }
        const job = found orelse {
            _ = pthread_mutex_unlock(&self.mutex);
            return null;
        };
        job.readers += 1;
        _ = pthread_mutex_unlock(&self.mutex);

        defer {
            _ = pthread_mutex_lock(&self.mutex);
            job.readers -= 1;
            if (job.readers == 0) _ = pthread_cond_broadcast(&self.cond);
            _ = pthread_mutex_unlock(&self.mutex);
        }

        const summary = try loadFromBytes(engine, a, job.nkv_bytes);
        if (job.df2_bytes) |db| {
            if (@hasDecl(@TypeOf(draft_loader), "loadWithDigest")) {
                try draft_loader.loadWithDigest(db, engine.position, headerDigest(job.nkv_bytes));
            } else {
                try draft_loader.load(db, engine.position);
            }
        } else if (@hasDecl(@TypeOf(draft_loader), "onMissing")) {
            try draft_loader.onMissing();
        }
        return summary;
    }

    pub fn deinit(self: *AsyncWriter) void {
        _ = pthread_mutex_lock(&self.mutex);
        self.closing = true;
        _ = pthread_cond_broadcast(&self.cond);
        const th = self.thread;
        self.thread = null;
        _ = pthread_mutex_unlock(&self.mutex);
        if (th) |t| t.join();
        self.queue.deinit(self.gpa);
    }
};

/// Atomically save all persistent `.sequence`, `.ring`, and `.recurrent` states from `engine` to `path`.
pub fn save(engine: *exec.Engine, a: std.mem.Allocator, path: []const u8, dtype: DType, meta_json: []const u8) !SaveSummary {
    const is_v2 = try hasMixedBf16(engine);
    const version: u32 = if (is_v2) format_version_v2 else format_version;
    const dir_fixed: usize = if (is_v2) dir_fixed_bytes_v2 else dir_fixed_bytes_v1;
    try engine.d2Settle();
    if (engine.gdn_tape_active) try engine.flushGdnTape();
    const pos = engine.position;
    const model_type = engine.program.meta.model_type;

    var entries: std.ArrayList(SaveEntry) = .empty;
    defer entries.deinit(a);

    var header_cursor: u64 = header_bytes;
    header_cursor += align8(model_type.len);
    header_cursor += align8(meta_json.len);

    for (engine.program.states, 0..) |s, id| {
        if (!s.persistent()) continue;
        const src_elem_bytes = engine.cacheElemBytes(@intCast(id));
        const rec_elem_bytes = saveRecordElemBytes(is_v2, src_elem_bytes, s.kind, dtype);
        const rows: u32 = switch (s.kind) {
            .sequence => if (s.cap_div > 1) pos / s.cap_div else pos,
            .ring => @min(pos, s.horizon),
            .recurrent => if (pos > 0) 1 else 0,
            else => unreachable,
        };
        const first_pos: u32 = switch (s.kind) {
            .sequence, .recurrent => 0,
            .ring => pos - rows,
            else => unreachable,
        };
        const elems = try std.math.mul(u64, rows, s.width);
        const data_bytes = try std.math.mul(u64, elems, rec_elem_bytes);
        try entries.append(a, .{
            .state_id = id,
            .s = s,
            .first_pos = first_pos,
            .rows = rows,
            .src_elem_bytes = src_elem_bytes,
            .rec_elem_bytes = rec_elem_bytes,
            .data_offset = 0,
            .data_bytes = data_bytes,
        });
        header_cursor += dir_fixed + align8(s.name.len);
    }

    var data_cursor: u64 = align8(header_cursor);
    for (entries.items) |*e| {
        e.data_offset = data_cursor;
        data_cursor += align8(e.data_bytes);
    }

    const tmp = try std.fmt.allocPrintSentinel(a, "{s}.tmp", .{path}, 0);
    const final = try a.dupeSentinel(u8, path, 0);
    // POSIX: O_WRONLY | O_CREAT | O_TRUNC differs between Darwin and Linux.
    const flags: c_int = if (builtin.os.tag == .linux) (0x1 | 0x40 | 0x200) else (0x1 | 0x200 | 0x400);
    const fd = open(tmp, flags, @as(c_uint, 0o644));
    if (fd < 0) return error.CannotCreateFile;
    errdefer {
        _ = close(fd);
        _ = unlink(tmp);
    }

    var hdr: [header_bytes]u8 = @splat(0);
    @memcpy(hdr[0..8], magic);
    std.mem.writeInt(u32, hdr[8..12], version, .little);
    std.mem.writeInt(u32, hdr[12..16], @intFromEnum(dtype), .little);
    std.mem.writeInt(u32, hdr[16..20], pos, .little);
    std.mem.writeInt(u32, hdr[20..24], @intCast(entries.items.len), .little);
    std.mem.writeInt(u32, hdr[24..28], @intCast(model_type.len), .little);
    std.mem.writeInt(u32, hdr[28..32], @intCast(meta_json.len), .little);
    std.mem.writeInt(u32, hdr[32..36], 0, .little);
    try io.writeAll(fd, &hdr);
    try io.writeAll(fd, model_type);
    try io.writeAll(fd, padBytes(model_type.len));
    try io.writeAll(fd, meta_json);
    try io.writeAll(fd, padBytes(meta_json.len));

    for (entries.items) |e| {
        var rec: [dir_fixed_bytes_v2]u8 = undefined;
        writeDirRecord(rec[0..dir_fixed], e, is_v2);
        try io.writeAll(fd, rec[0..dir_fixed]);
        try io.writeAll(fd, e.s.name);
        try io.writeAll(fd, padBytes(e.s.name.len));
    }

    var stage_u16: std.ArrayList(u16) = .empty;
    defer stage_u16.deinit(a);
    const max_stage_elems: usize = 32768;

    for (entries.items) |e| {
        if (e.rows > 0) {
            const buf = engine.caches[e.state_id] orelse return error.MissingBackingCache;
            const raw_bytes = if (metal.is_cuda) blk: {
                const tmp_b = try a.alloc(u8, buf.len);
                try buf.download(engine.ctx, 0, tmp_b);
                break :blk tmp_b;
            } else buf.structs(u8);
            defer if (metal.is_cuda) a.free(raw_bytes);
            const cap = engine.stateCapacity(@intCast(e.state_id));
            const width: usize = e.s.width;
            if (e.rows > cap) return error.CartridgeCapacityExceeded;
            const src_row_bytes = width * e.src_elem_bytes;
            if (@as(usize, cap) * src_row_bytes > raw_bytes.len) return error.CartridgeCapacityExceeded;
            if (e.src_elem_bytes == e.rec_elem_bytes) {
                if ((e.s.kind == .sequence or e.s.kind == .recurrent) and e.first_pos == 0) {
                    try io.writeAll(fd, raw_bytes[0..@intCast(e.data_bytes)]);
                } else {
                    for (0..e.rows) |r| {
                        const slot: usize = (e.first_pos + @as(u32, @intCast(r))) % cap;
                        try io.writeAll(fd, raw_bytes[slot * src_row_bytes ..][0..src_row_bytes]);
                    }
                }
            } else {
                const dst_row_bytes = width * 2;
                const chunk_rows: u32 = @max(@as(u32, 1), @as(u32, @intCast(max_stage_elems / @max(width, 1))));
                try stage_u16.resize(a, @as(usize, @min(e.rows, chunk_rows)) * width);
                const stage_bytes = std.mem.sliceAsBytes(stage_u16.items);
                var r: u32 = 0;
                while (r < e.rows) {
                    const take = @min(chunk_rows, e.rows - r);
                    for (0..take) |dr| {
                        const slot: usize = (e.first_pos + r + @as(u32, @intCast(dr))) % cap;
                        const src_row = raw_bytes[slot * src_row_bytes ..][0..src_row_bytes];
                        const dst_row = stage_bytes[dr * dst_row_bytes ..][0..dst_row_bytes];
                        packF32RowToBf16(dst_row, src_row, width);
                    }
                    try io.writeAll(fd, stage_bytes[0 .. @as(usize, take) * dst_row_bytes]);
                    r += take;
                }
            }
            try io.writeAll(fd, padBytes(e.data_bytes));
        }
    }

    if (close(fd) != 0) return error.OutputFailed;
    if (rename(tmp, final) != 0) return error.CannotRenameFile;

    return .{
        .position = pos,
        .states = @intCast(entries.items.len),
        .bytes = data_cursor,
        .dtype = dtype,
    };
}

const LoadEntry = struct {
    state_id: usize,
    s: ir.State,
    first_pos: u32,
    rows: u32,
    dst_elem_bytes: u8,
    rec_elem_bytes: u8,
    data_offset: usize,
    data_bytes: usize,
};

/// Memory-map `path`, validate against `engine.program`, load state rows into physical
/// cache slots, and rebuild derived BF16 mirrors / LSA Q4 pooled blocks.
pub fn load(engine: *exec.Engine, a: std.mem.Allocator, path: []const u8) !LoadSummary {
    const map = try metal.Mapping.open(a, path);
    defer map.deinit();
    return loadFromBytes(engine, a, map.bytes);
}

/// Load a validated `NANOKV01` cartridge image directly from an in-memory byte slice.
pub fn loadFromBytes(engine: *exec.Engine, a: std.mem.Allocator, raw: []const u8) !LoadSummary {
    try engine.d2Settle();
    if (raw.len < header_bytes) return error.TruncatedCartridge;
    if (!std.mem.eql(u8, raw[0..8], magic)) return error.InvalidCartridgeMagic;
    const version = std.mem.readInt(u32, raw[8..12], .little);
    if (version != format_version and version != format_version_v2) return error.UnsupportedCartridgeVersion;
    const dir_fixed: usize = if (version == format_version_v2) dir_fixed_bytes_v2 else dir_fixed_bytes_v1;
    const dtype_raw = std.mem.readInt(u32, raw[12..16], .little);
    const dtype: DType = switch (dtype_raw) {
        0 => .f32,
        1 => .bf16,
        else => return error.InvalidCartridgeDType,
    };
    const pos = std.mem.readInt(u32, raw[16..20], .little);
    const state_count = std.mem.readInt(u32, raw[20..24], .little);
    const model_type_len = std.mem.readInt(u32, raw[24..28], .little);
    const meta_json_len = std.mem.readInt(u32, raw[28..32], .little);
    if (pos > engine.context) return error.ContextExhausted;

    var cursor: usize = header_bytes;
    const model_padded_u64 = align8(model_type_len);
    if (model_padded_u64 > raw.len - cursor) return error.TruncatedCartridge;
    const model_padded: usize = @intCast(model_padded_u64);
    const model_type = raw[cursor..][0..model_type_len];
    if (!std.mem.eql(u8, model_type, engine.program.meta.model_type)) return error.CartridgeModelMismatch;
    cursor += model_padded;

    const meta_padded_u64 = align8(meta_json_len);
    if (meta_padded_u64 > raw.len - cursor) return error.TruncatedCartridge;
    cursor += @intCast(meta_padded_u64);

    if (@as(u64, state_count) * dir_fixed > raw.len - cursor) return error.TruncatedCartridge;

    const states = engine.program.states;
    const seen = try a.alloc(bool, states.len);
    defer a.free(seen);
    @memset(seen, false);

    const entries = try a.alloc(LoadEntry, state_count);
    defer a.free(entries);

    for (0..state_count) |i| {
        if (raw.len - cursor < dir_fixed) return error.TruncatedCartridge;
        const rec = raw[cursor..][0..dir_fixed];
        const name_len = std.mem.readInt(u32, rec[0..4], .little);
        const kind_raw = std.mem.readInt(u32, rec[4..8], .little);
        const width = std.mem.readInt(u32, rec[8..12], .little);
        const horizon = std.mem.readInt(u32, rec[12..16], .little);
        const first_pos = std.mem.readInt(u32, rec[16..20], .little);
        const rows = std.mem.readInt(u32, rec[20..24], .little);
        const data_offset = std.mem.readInt(u64, rec[24..32], .little);
        const data_bytes = std.mem.readInt(u64, rec[32..40], .little);

        const rec_elem_bytes_u32: u32 = if (version == format_version_v2) blk: {
            const eb = std.mem.readInt(u32, rec[40..44], .little);
            const reserved = std.mem.readInt(u32, rec[44..48], .little);
            if (reserved != 0) return error.InvalidCartridgeEntry;
            if (eb != 2 and eb != 4) return error.UnsupportedStateElemBytes;
            break :blk eb;
        } else @intCast(dtype.elemBytes());

        const name_padded_u64 = align8(name_len);
        if (name_padded_u64 > raw.len - (cursor + dir_fixed)) return error.TruncatedCartridge;
        const name_padded: usize = @intCast(name_padded_u64);
        const name = raw[cursor + dir_fixed ..][0..name_len];
        cursor += dir_fixed + name_padded;

        var matched_id: ?usize = null;
        for (states, 0..) |s, sid| {
            if (std.mem.eql(u8, s.name, name)) {
                matched_id = sid;
                break;
            }
        }
        const sid = matched_id orelse return error.UnknownCartridgeState;
        const s = states[sid];
        if (!s.persistent()) return error.UnknownCartridgeState;
        if (seen[sid]) return error.DuplicateCartridgeState;
        seen[sid] = true;

        const dst_elem_bytes = engine.cacheElemBytes(@intCast(sid));
        if (dst_elem_bytes != 2 and dst_elem_bytes != 4) return error.UnsupportedStateElemBytes;
        if (version == format_version) {
            if (dst_elem_bytes != 4) return error.UnsupportedBf16Cartridge;
        } else if (dst_elem_bytes == 2 and rec_elem_bytes_u32 != 2) {
            return error.CartridgeElemBytesMismatch;
        }

        if (kind_raw != @backingInt(s.kind) or width != s.width or horizon != s.horizon) return error.CartridgeStateMismatch;
        const max_rows: u32 = switch (s.kind) {
            .sequence => if (s.cap_div > 1) pos / s.cap_div else pos,
            .ring => pos,
            .recurrent => if (pos > 0) 1 else 0,
            else => unreachable,
        };
        if (first_pos > max_rows or @as(u64, first_pos) + rows > max_rows) return error.InvalidCartridgeRange;
        const cap = if (s.kind == .sequence) s.capacity(engine.batch, engine.context) else engine.stateCapacity(@intCast(sid));
        if (rows > cap) return error.CartridgeCapacityExceeded;
        const expected_elems = std.math.mul(u64, rows, width) catch return error.CartridgeDataSizeMismatch;
        const expected_bytes = std.math.mul(u64, expected_elems, rec_elem_bytes_u32) catch return error.CartridgeDataSizeMismatch;
        if (data_bytes != expected_bytes) return error.CartridgeDataSizeMismatch;
        if (data_offset > raw.len or data_bytes > raw.len - data_offset) return error.TruncatedCartridge;

        entries[i] = .{
            .state_id = sid,
            .s = s,
            .first_pos = first_pos,
            .rows = rows,
            .dst_elem_bytes = dst_elem_bytes,
            .rec_elem_bytes = @intCast(rec_elem_bytes_u32),
            .data_offset = @intCast(data_offset),
            .data_bytes = @intCast(data_bytes),
        };
    }

    for (states, seen) |s, was_seen| {
        if (s.persistent() and !was_seen) return error.MissingCartridgeState;
    }

    engine.reset();
    try engine.ensureSequenceCapacity(pos);
    for (engine.caches) |c| if (c) |buf| try buf.zero(engine.ctx);

    for (entries) |e| {
        if (e.rows == 0) continue;
        const buf = engine.caches[e.state_id] orelse return error.MissingBackingCache;
        const dst = if (metal.is_cuda) try a.alloc(u8, buf.len) else buf.structs(u8);
        defer if (metal.is_cuda) a.free(dst);
        if (metal.is_cuda) @memset(dst, 0);
        const cap = engine.stateCapacity(@intCast(e.state_id));
        const width: usize = e.s.width;
        if (e.rows > cap) return error.CartridgeCapacityExceeded;
        const dst_row_bytes = width * e.dst_elem_bytes;
        const src_row_bytes = width * e.rec_elem_bytes;
        if (@as(usize, cap) * dst_row_bytes > dst.len) return error.CartridgeCapacityExceeded;
        const src_bytes = raw[e.data_offset..][0..e.data_bytes];
        if (e.dst_elem_bytes == e.rec_elem_bytes) {
            if ((e.s.kind == .sequence or e.s.kind == .recurrent) and e.first_pos == 0) {
                @memcpy(dst[0..e.data_bytes], src_bytes);
            } else {
                for (0..e.rows) |r| {
                    const slot: usize = (e.first_pos + @as(u32, @intCast(r))) % cap;
                    @memcpy(dst[slot * dst_row_bytes ..][0..dst_row_bytes], src_bytes[r * src_row_bytes ..][0..src_row_bytes]);
                }
            }
        } else {
            for (0..e.rows) |r| {
                const slot: usize = (e.first_pos + @as(u32, @intCast(r))) % cap;
                const d_row = dst[slot * dst_row_bytes ..][0..dst_row_bytes];
                const s_row = src_bytes[r * src_row_bytes ..][0..src_row_bytes];
                unpackBf16RowToF32(d_row, s_row, width);
            }
        }
        if (metal.is_cuda) try buf.upload(engine.ctx, 0, dst);
    }

    try engine.syncDerivedCaches(pos);

    return .{
        .position = pos,
        .states = state_count,
        .bytes = raw.len,
        .dtype = dtype,
    };
}

extern "c" fn mkdtemp([*:0]u8) ?[*:0]u8;
extern "c" fn rmdir([*:0]const u8) c_int;

test "nkv cartridge round-trips cross-batch f32, bf16+stripes+LSA, and error cases" {
    const inkling = @import("inkling2_loop.zig");
    const gpu = @import("gpu.zig");
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var c = try inkling.parse(a, inkling.test_config);
    c.hidden = 128;
    c.intermediate = 128;
    c.heads = 3;
    c.kv_heads = 1;
    c.head_dim = 128;
    c.rel_dim = 4;
    c.rel_extent = 4;
    c.window = 4;
    c.log_scaling_floor = 3;
    c.vocab = 16;
    c.unpadded_vocab = 14;
    c.eos = try a.dupe(u32, &.{13});
    c.gate_rank = 4;
    c.max_context = 48;

    var p = try inkling.lower(gpa, c);
    defer p.deinit();

    var tmp = "/tmp/nano-nkv-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const weights_path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(weights_path);
    const kv_f32_path = try std.fmt.allocPrintSentinel(a, "{s}/cart_f32.nkv", .{dir}, 0);
    defer _ = unlink(kv_f32_path);
    const kv_bf16_path = try std.fmt.allocPrintSentinel(a, "{s}/cart_bf16.nkv", .{dir}, 0);
    defer _ = unlink(kv_bf16_path);
    try inkling.writeFixture(a, &p, weights_path);

    const ctx = try gpu.open();
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();

    const tokens = [_]u32{ 1, 4, 11, 2, 3, 6, 9, 1, 5, 7, 10, 2, 8, 3, 12, 0, 4, 6, 2, 9, 1, 7, 11, 3, 5, 8, 10, 4 };
    const Engine = exec.Engine;

    var eng_a = try Engine.init(gpa, &p, ctx, &store, .{ .batch = 16 }, 48);
    defer eng_a.deinit();
    try eng_a.forward(tokens[0..16], 16);
    try eng_a.forward(tokens[16..20], 4);
    const saved_f32 = try save(&eng_a, a, kv_f32_path, .f32, "{\"doc\":\"test\"}");
    try std.testing.expectEqual(@as(u32, 20), saved_f32.position);
    const saved_bf16 = try save(&eng_a, a, kv_bf16_path, .bf16, "{}");
    try std.testing.expectEqual(@as(u32, 20), saved_bf16.position);
    try std.testing.expect(saved_bf16.bytes < saved_f32.bytes);

    var eng_ref = try Engine.init(gpa, &p, ctx, &store, .{ .batch = 8 }, 48);
    defer eng_ref.deinit();
    try eng_ref.forward(tokens[0..8], 8);
    try eng_ref.forward(tokens[8..16], 8);
    try eng_ref.forward(tokens[16..24], 8);
    try eng_ref.forward(tokens[24..28], 3);

    var eng_b = try Engine.init(gpa, &p, ctx, &store, .{ .batch = 4 }, 48);
    defer eng_b.deinit();
    const loaded_f32 = try load(&eng_b, a, kv_f32_path);
    try std.testing.expectEqual(@as(u32, 20), loaded_f32.position);
    try std.testing.expectEqual(@as(u32, 20), eng_b.position);
    try eng_b.forward(tokens[20..24], 4);
    try eng_b.forward(tokens[24..28], 3);
    try std.testing.expectEqualSlices(f32, try eng_ref.logits(3), try eng_b.logits(3));
    try std.testing.expectEqual(try eng_ref.next(3), try eng_b.next(3));

    for (0..4) |_| {
        const tok_ref = try eng_ref.next(if (eng_ref.out_end == 1) 0 else 3);
        const tok_b = try eng_b.next(if (eng_b.out_end == 1) 0 else 3);
        try std.testing.expectEqual(tok_ref, tok_b);
        try eng_ref.forward(&.{tok_ref}, 0);
        try eng_b.forward(&.{tok_b}, 0);
        try std.testing.expectEqualSlices(f32, try eng_ref.logits(0), try eng_b.logits(0));
    }

    // BF16 cartridge load into smaller context? Check ContextExhausted error path.
    var eng_small = try Engine.init(gpa, &p, ctx, &store, .{ .batch = 4 }, 16);
    defer eng_small.deinit();
    try std.testing.expectError(error.ContextExhausted, load(&eng_small, a, kv_f32_path));

    // BF16 load with relative_stripes + store_pack_bf16 + LSA enabled exercises derived cache rebuild.
    var eng_lsa = try Engine.init(gpa, &p, ctx, &store, .{
        .batch = 8,
        .relative_stripes = true,
        .store_pack_bf16 = true,
        .lsa = true,
        .lsa_budget = 8,
        .lsa_window = 8,
        .lsa_coarse_threshold = 0,
    }, 48);
    defer eng_lsa.deinit();
    try std.testing.expect(eng_lsa.relative_half != null);
    try std.testing.expect(eng_lsa.lsa_layers != null);
    const loaded_bf16 = try load(&eng_lsa, a, kv_bf16_path);
    try std.testing.expectEqual(@as(u32, 20), loaded_bf16.position);
    try eng_lsa.forward(tokens[20..28], 7);
    for (try eng_lsa.logits(7)) |v| try std.testing.expect(std.math.isFinite(v));

    // Also test direct 1-token decode right after cartridge load (uses striped/LSA decode kernels).
    try eng_lsa.forward(&.{1}, 0);
    for (try eng_lsa.logits(0)) |v| try std.testing.expect(std.math.isFinite(v));

    // Corrupt magic fails cleanly.
    const bad_path = try std.fmt.allocPrintSentinel(a, "{s}/bad.nkv", .{dir}, 0);
    defer _ = unlink(bad_path);
    var bad_bytes: [72]u8 = @splat(0);
    @memcpy(bad_bytes[0..8], "NOTAKV01");
    try io.writeFile(a, bad_path, &bad_bytes);
    try std.testing.expectError(error.InvalidCartridgeMagic, load(&eng_b, a, bad_path));
}
