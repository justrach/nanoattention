//! Persistent JSONL session over the megakernel, the `flint session` protocol:
//! request {id, tokens, max_tokens, reset, return_logits}; tokens are only the
//! new suffix; every generated token (EOS included) is committed to state.
const std = @import("std");
const exec = @import("exec.zig");
const dflash2 = @import("dflash2.zig");
const vision_mod = @import("vision.zig");
const io = @import("io.zig");
const kv_cartridge = @import("kv_cartridge.zig");
const sample_mod = @import("sample.zig");
const mongrelkv = @import("mongrelkv");
const mongrelkv_hydrate = @import("mongrelkv_hydrate.zig");
const Allocator = std.mem.Allocator;

extern "c" fn read(c_int, [*]u8, usize) isize;

/// Soft-cancellation flag set by SIGUSR1 so an adapter can stop an in-flight decode
/// (client abort or stop-sequence match) without killing the session process or losing
/// loaded weights / GPU pipelines.
var cancel_requested = std.atomic.Value(bool).init(false);

fn onCancel(_: std.posix.SIG) callconv(.c) void {
    cancel_requested.store(true, .seq_cst);
}

fn catchCancel() void {
    var act: std.posix.Sigaction = .{
        .handler = .{ .handler = onCancel },
        .mask = std.posix.sigemptyset(),
        .flags = std.posix.SA.RESTART,
    };
    std.posix.sigaction(.USR1, &act, null);
}

pub const max_line_bytes = 64 * 1024 * 1024;

pub const Request = struct {
    id: u32 = 0,
    tokens: []const u32,
    images: []const []const u8 = &.{},
    max_image_tokens: u32 = vision_mod.default_max_image_tokens,
    max_tokens: u32 = 128,
    reset: bool = false,
    return_logits: bool = false,
    stream: bool = false,
    kv_in: ?[]const u8 = null,
    kv_out: ?[]const u8 = null,
    kv_dtype: ?[]const u8 = null,
    kv_async: bool = false,
    temperature: f32 = 0,
    top_p: f32 = 1,
    top_k: u32 = 0,
    min_p: f32 = 0,
    presence_penalty: f32 = 0,
    frequency_penalty: f32 = 0,
    repetition_penalty: f32 = 1,
    seed: ?u64 = null,
    max_thinking_tokens: u32 = 0,
    think_end_token: u32 = 0,
    enable_thinking: ?bool = null,
    system_prompt: ?[]const u8 = null,
    cache_salt: ?[]const u8 = null,
    mongrel_kv_page: ?[]const u8 = null,
    mongrel_kv_page_b64: ?[]const u8 = null,
    mongrel_kv_pos_offset: ?u32 = null,
    mongrel_kv_system_prompt_sha256: ?[]const u8 = null,
    mongrel_kv_base_fingerprint: ?[]const u8 = null,
    mongrel_kv_expected_crc32: ?u32 = null,
    mongrel_kv_expected_sha256: ?[]const u8 = null,
    mongrel_kv_tenant_id: ?[]const u8 = null,
    mongrel_kv_manifest_json: ?[]const u8 = null,

    pub fn hasMongrelKvFields(self: Request) bool {
        return self.mongrel_kv_page != null or
            self.mongrel_kv_page_b64 != null or
            self.mongrel_kv_pos_offset != null or
            self.mongrel_kv_system_prompt_sha256 != null or
            self.mongrel_kv_base_fingerprint != null or
            self.mongrel_kv_expected_crc32 != null or
            self.mongrel_kv_expected_sha256 != null or
            self.mongrel_kv_tenant_id != null or
            self.mongrel_kv_manifest_json != null;
    }
};

pub const Response = struct {
    id: u32,
    tokens: []const u32,
    eos: bool,
    cancelled: bool = false,
    cache_before: u32,
    cache_after: u32,
    prefill_tokens: usize,
    decode_forward_tokens: usize,
    reused_prefix_tokens: u32,
    prefill_seconds: f64,
    decode_seconds: f64,
    kv_allocated_bytes: u64,
    kv_valid_bytes: u64,
    kv_out_bytes: u64 = 0,
    kv_storage: []const u8 = "fp32",
    speculative_batches: usize = 0,
    speculative_proposed: usize = 0,
    speculative_accepted: usize = 0,
    prefill_forwards: usize,
    dispatches: u64,
    prefill_logits: ?[]const f32,
    final_logits: ?[]const f32,
    image_token_counts: ?[]const u32 = null,
};

/// Bounded framing; same rules as src/session.zig's LineBuffer.
pub const LineBuffer = struct {
    storage: []u8,
    len: usize = 0,

    pub fn push(self: *LineBuffer, byte: u8) !?[]const u8 {
        if (byte == '\n') {
            const line = self.storage[0..self.len];
            self.len = 0;
            return line;
        }
        if (self.len >= @min(self.storage.len, max_line_bytes)) return error.LineTooLong;
        self.storage[self.len] = byte;
        self.len += 1;
        return null;
    }
    pub fn finish(self: *LineBuffer) ?[]const u8 {
        if (self.len == 0) return null;
        const line = self.storage[0..self.len];
        self.len = 0;
        return line;
    }
};

fn jsonU32(value: std.json.Value) !u32 {
    return switch (value) {
        .integer => |n| std.math.cast(u32, n) orelse error.InvalidRequestInteger,
        else => error.InvalidRequestInteger,
    };
}
fn jsonBool(value: std.json.Value) !bool {
    return switch (value) {
        .bool => |b| b,
        else => error.InvalidRequestBoolean,
    };
}
fn jsonString(value: std.json.Value) ![]const u8 {
    return switch (value) {
        .string => |s| s,
        else => error.InvalidRequestString,
    };
}
fn jsonF32(value: std.json.Value) !f32 {
    return switch (value) {
        .integer => |n| @floatFromInt(n),
        .float => |f| @floatCast(f),
        else => error.InvalidRequestNumber,
    };
}
fn jsonU64(value: std.json.Value) !u64 {
    return switch (value) {
        .integer => |n| std.math.cast(u64, n) orelse error.InvalidRequestInteger,
        else => error.InvalidRequestInteger,
    };
}

/// Rejects coercions, duplicate and unknown fields, and missing tokens.
pub fn parse(a: Allocator, line: []const u8) !Request {
    if (line.len > max_line_bytes) return error.LineTooLong;
    const value = try std.json.parseFromSliceLeaky(std.json.Value, a, line, .{
        .allocate = .alloc_always,
        .duplicate_field_behavior = .@"error",
        .max_value_len = max_line_bytes,
    });
    const object = switch (value) {
        .object => |object| object,
        else => return error.InvalidRequestObject,
    };
    var fields = object.iterator();
    while (fields.next()) |field| {
        const name = field.key_ptr.*;
        inline for (.{
            "id",
            "tokens",
            "images",
            "max_image_tokens",
            "max_tokens",
            "reset",
            "return_logits",
            "stream",
            "kv_in",
            "kv_out",
            "kv_dtype",
            "kv_async",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "presence_penalty",
            "frequency_penalty",
            "repetition_penalty",
            "seed",
            "max_thinking_tokens",
            "think_end_token",
            "enable_thinking",
            "system_prompt",
            "cache_salt",
            "mongrel_kv_page",
            "mongrel_kv_page_b64",
            "mongrel_kv_pos_offset",
            "mongrel_kv_system_prompt_sha256",
            "mongrel_kv_base_fingerprint",
            "mongrel_kv_expected_crc32",
            "mongrel_kv_expected_sha256",
            "mongrel_kv_tenant_id",
            "mongrel_kv_manifest_json",
        }) |known| {
            if (std.mem.eql(u8, name, known)) break;
        } else return error.UnknownRequestField;
    }
    const token_value = object.get("tokens") orelse return error.MissingTokens;
    const items = switch (token_value) {
        .array => |array| array.items,
        else => return error.InvalidTokens,
    };
    if (items.len == 0 and object.get("kv_out") == null) return error.EmptyPrompt;
    const tokens = try a.alloc(u32, items.len);
    for (items, tokens) |item, *token| token.* = try jsonU32(item);
    var images: []const []const u8 = &.{};
    if (object.get("images")) |iv| {
        const arr = switch (iv) {
            .array => |array| array.items,
            else => return error.InvalidImages,
        };
        const out = try a.alloc([]const u8, arr.len);
        for (arr, out) |item, *dst| dst.* = try jsonString(item);
        images = out;
    }
    return .{
        .id = if (object.get("id")) |v| try jsonU32(v) else 0,
        .tokens = tokens,
        .images = images,
        .max_image_tokens = if (object.get("max_image_tokens")) |v| try jsonU32(v) else vision_mod.default_max_image_tokens,
        .max_tokens = if (object.get("max_tokens")) |v| try jsonU32(v) else 128,
        .reset = if (object.get("reset")) |v| try jsonBool(v) else false,
        .return_logits = if (object.get("return_logits")) |v| try jsonBool(v) else false,
        .stream = if (object.get("stream")) |v| try jsonBool(v) else false,
        .kv_in = if (object.get("kv_in")) |v| try jsonString(v) else null,
        .kv_out = if (object.get("kv_out")) |v| try jsonString(v) else null,
        .kv_dtype = if (object.get("kv_dtype")) |v| try jsonString(v) else null,
        .kv_async = if (object.get("kv_async")) |v| try jsonBool(v) else false,
        .temperature = if (object.get("temperature")) |v| try jsonF32(v) else 0,
        .top_p = if (object.get("top_p")) |v| try jsonF32(v) else 1,
        .top_k = if (object.get("top_k")) |v| try jsonU32(v) else 0,
        .min_p = if (object.get("min_p")) |v| try jsonF32(v) else 0,
        .presence_penalty = if (object.get("presence_penalty")) |v| try jsonF32(v) else 0,
        .frequency_penalty = if (object.get("frequency_penalty")) |v| try jsonF32(v) else 0,
        .repetition_penalty = if (object.get("repetition_penalty")) |v| try jsonF32(v) else 1,
        .seed = if (object.get("seed")) |v| try jsonU64(v) else null,
        .max_thinking_tokens = if (object.get("max_thinking_tokens")) |v| try jsonU32(v) else 0,
        .think_end_token = if (object.get("think_end_token")) |v| try jsonU32(v) else 0,
        .enable_thinking = if (object.get("enable_thinking")) |v| try jsonBool(v) else null,
        .system_prompt = if (object.get("system_prompt")) |v| try jsonString(v) else null,
        .cache_salt = if (object.get("cache_salt")) |v| try jsonString(v) else null,
        .mongrel_kv_page = if (object.get("mongrel_kv_page")) |v| try jsonString(v) else null,
        .mongrel_kv_page_b64 = if (object.get("mongrel_kv_page_b64")) |v| try jsonString(v) else null,
        .mongrel_kv_pos_offset = if (object.get("mongrel_kv_pos_offset")) |v| try jsonU32(v) else null,
        .mongrel_kv_system_prompt_sha256 = if (object.get("mongrel_kv_system_prompt_sha256")) |v| try jsonString(v) else null,
        .mongrel_kv_base_fingerprint = if (object.get("mongrel_kv_base_fingerprint")) |v| try jsonString(v) else null,
        .mongrel_kv_expected_crc32 = if (object.get("mongrel_kv_expected_crc32")) |v| try jsonU32(v) else null,
        .mongrel_kv_expected_sha256 = if (object.get("mongrel_kv_expected_sha256")) |v| try jsonString(v) else null,
        .mongrel_kv_tenant_id = if (object.get("mongrel_kv_tenant_id")) |v| try jsonString(v) else null,
        .mongrel_kv_manifest_json = if (object.get("mongrel_kv_manifest_json")) |v| try jsonString(v) else null,
    };
}

/// Compute the effective prefix-cache isolation salt for a session request per `spec/SECURITY.md` §5:
/// MongrelKV requests use their normative `"mongrelkv:" || sha256` salt; standard requests escape
/// any `"mongrelkv:"`-prefixed client salt to `"standard:mongrelkv:..."`.
pub fn effectiveCacheSalt(a: Allocator, req: Request, prepared: ?*const mongrelkv.PreparedRequest) !?[]u8 {
    if (prepared) |p| {
        return try a.dupe(u8, &p.staged.isolation_salt);
    }
    if (req.cache_salt) |raw| {
        return try mongrelkv.request.escapeStandardCacheSalt(a, raw);
    }
    return null;
}

/// Persistent cross-turn prefix-cache & MongrelKV isolation tracker (`spec/SECURITY.md` §5).
/// Prevents standard turns from executing on top of MongrelKV-hydrated KV state without `reset: true`,
/// prevents cross-tenant continuation across mismatched `cache_salt` values, and blocks `.nkv` export,
/// multimodal vision, and thinking on MongrelKV-isolated state.
pub const SessionIsolation = struct {
    active_salt: ?[]u8 = null,
    mongrel_kv: bool = false,

    pub fn deinit(self: *SessionIsolation, gpa: Allocator) void {
        if (self.active_salt) |s| gpa.free(s);
        self.* = .{};
    }

    pub fn reset(self: *SessionIsolation, gpa: Allocator) void {
        self.deinit(gpa);
    }

    pub fn setSalt(self: *SessionIsolation, gpa: Allocator, salt: ?[]const u8, is_mk: bool) !void {
        const copy: ?[]u8 = if (salt) |s| try gpa.dupe(u8, s) else null;
        if (self.active_salt) |old| gpa.free(old);
        self.active_salt = copy;
        self.mongrel_kv = is_mk;
    }

    pub fn checkTurn(
        self: *const SessionIsolation,
        engine_pos: u32,
        engine_mk_isolated: bool,
        request: Request,
        req_has_mk: bool,
        req_effective_salt: ?[]const u8,
    ) error{
        MongrelKvExportForbidden,
        MongrelKvCartridgeConflict,
        MongrelKvMultimodalUnsupported,
        MongrelKvThinkingEnabled,
        MongrelKvIsolationViolation,
        CacheSaltMismatch,
    }!void {
        const live_mk = engine_mk_isolated or self.mongrel_kv;
        if (request.kv_out != null and (req_has_mk or (live_mk and !request.reset))) {
            return error.MongrelKvExportForbidden;
        }
        if (req_has_mk and request.kv_in != null) {
            return error.MongrelKvCartridgeConflict;
        }
        if (req_has_mk) {
            if (request.images.len > 0) return error.MongrelKvMultimodalUnsupported;
            if (request.enable_thinking == true or request.max_thinking_tokens > 0) return error.MongrelKvThinkingEnabled;
            return;
        }
        if (request.reset) {
            return;
        }
        if (live_mk) {
            if (request.kv_in != null) return error.MongrelKvCartridgeConflict;
            if (request.images.len > 0) return error.MongrelKvMultimodalUnsupported;
            if (request.enable_thinking == true or request.max_thinking_tokens > 0) return error.MongrelKvThinkingEnabled;
            return error.MongrelKvIsolationViolation;
        }
        if (engine_pos > 0 or self.active_salt != null) {
            const same = if (self.active_salt == null and req_effective_salt == null)
                true
            else if (self.active_salt != null and req_effective_salt != null)
                std.mem.eql(u8, self.active_salt.?, req_effective_salt.?)
            else
                false;
            if (!same) return error.CacheSaltMismatch;
        }
    }
};

pub const Preflight = struct { cache_before: u32, required: u64 };

/// Reserve a forward for every generated token, including EOS and the last.
pub fn validate(request: Request, position: u32, context: u32, vocab: u32) !Preflight {
    if (request.tokens.len == 0) return error.EmptyPrompt;
    for (request.tokens) |token| if (token >= vocab) return error.InvalidToken;
    const before = if (request.reset) @as(u32, 0) else position;
    const required = @as(u64, before) + request.tokens.len + request.max_tokens;
    if (required > context) return error.ContextExhausted;
    return .{ .cache_before = before, .required = required };
}

fn finite(logits: []const f32) !void {
    for (logits) |v| if (!std.math.isFinite(v)) return error.NonFiniteLogits;
}

/// Expand single `<|unused_200054|>` image placeholders into `counts[k]` copies if
/// `tokens` has one placeholder per image; otherwise verify exact total count match.
pub fn expandImagePlaceholders(a: Allocator, tokens: []const u32, counts: []const u32, total_vis: u32, token_id: u32) ![]const u32 {
    var placeholders: usize = 0;
    for (tokens) |t| if (t == token_id) {
        placeholders += 1;
    };
    if (placeholders == total_vis) return tokens;
    if (placeholders != counts.len) return error.VisionTokenCountMismatch;
    var out: std.ArrayList(u32) = .empty;
    try out.ensureTotalCapacity(a, tokens.len - placeholders + total_vis);
    var img_i: usize = 0;
    for (tokens) |t| {
        if (t == token_id) {
            for (0..counts[img_i]) |_| try out.append(a, token_id);
            img_i += 1;
        } else {
            try out.append(a, t);
        }
    }
    return out.items;
}

fn saveCartridgeOut(
    engine: *exec.Engine,
    gpa: Allocator,
    a: Allocator,
    draft: ?*dflash2.Draft,
    kv_writer: *kv_cartridge.AsyncWriter,
    out_path: []const u8,
    dtype: kv_cartridge.DType,
    async_write: bool,
) !u64 {
    if (async_write) {
        const ser = try kv_cartridge.serializeToBytes(engine, gpa, dtype, "{}");
        errdefer gpa.free(ser.bytes);
        var df_path_opt: ?[]const u8 = null;
        var df_bytes_opt: ?[]u8 = null;
        errdefer if (df_bytes_opt) |b| gpa.free(b);
        if (draft) |d| {
            try engine.ctx.finish();
            df_path_opt = try std.fmt.allocPrint(a, "{s}.df2", .{out_path});
            df_bytes_opt = try d.serializeCartridge(gpa);
        }
        const total_bytes: u64 = ser.bytes.len + (if (df_bytes_opt) |b| b.len else 0);
        try kv_writer.enqueue(out_path, ser.bytes, df_path_opt, df_bytes_opt);
        return total_bytes;
    } else {
        kv_writer.drain();
        const sum = try kv_cartridge.save(engine, a, out_path, dtype, "{}");
        var total_bytes: u64 = sum.bytes;
        if (draft) |d| {
            try engine.ctx.finish();
            const df_path = try std.fmt.allocPrint(a, "{s}.df2", .{out_path});
            try d.saveCartridge(a, df_path);
            const kv_dim = d.cfg.num_key_value_heads * d.cfg.head_dim;
            const ring_words: u64 = (@as(u64, d.ring_cap) * kv_dim + 1) / 2;
            total_bytes += 32 + @as(u64, d.layers.len) * 2 * ring_words * 4;
        }
        return total_bytes;
    }
}

fn handle(
    engine: *exec.Engine,
    gpa: Allocator,
    line: []const u8,
    draft: ?*dflash2.Draft,
    vision: ?*const vision_mod.VisionEncoder,
    kv_writer: *kv_cartridge.AsyncWriter,
    launch_cfg: ?*const mongrelkv.LaunchConfig,
    model_dir: ?[]const u8,
    isolation: *SessionIsolation,
) !void {
    cancel_requested.store(false, .seq_cst);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const request = try parse(a, line);
    const has_mk = request.hasMongrelKvFields();

    const std_salt: ?[]u8 = if (!has_mk) try effectiveCacheSalt(a, request, null) else null;
    try isolation.checkTurn(engine.position, engine.mongrel_kv_isolated, request, has_mk, std_salt);

    // Wave 21: Fast save-only flush (tokens=[], max_tokens=0, kv_out!=null) + full DFlash2 cartridge support.
    if (request.tokens.len == 0 and request.max_tokens == 0 and request.kv_out != null and request.kv_in == null and !request.reset) {
        if (engine.failed) return error.ModelNeedsReset;
        const dtype = if (request.kv_dtype) |ds| kv_cartridge.parseDType(ds) orelse return error.InvalidKvDType else .f32;
        const out_path = request.kv_out.?;
        const out_bytes = try saveCartridgeOut(engine, gpa, a, draft, kv_writer, out_path, dtype, request.kv_async);
        const bytes = engine.stateBytes(engine.position);
        const response: Response = .{
            .id = request.id,
            .tokens = &.{},
            .eos = false,
            .cache_before = engine.position,
            .cache_after = engine.position,
            .prefill_tokens = 0,
            .decode_forward_tokens = 0,
            .reused_prefix_tokens = engine.position,
            .prefill_seconds = 0,
            .decode_seconds = 0,
            .kv_allocated_bytes = bytes.allocated,
            .kv_valid_bytes = bytes.valid,
            .kv_out_bytes = out_bytes,
            .speculative_batches = 0,
            .speculative_proposed = 0,
            .speculative_accepted = 0,
            .prefill_forwards = 0,
            .dispatches = 0,
            .prefill_logits = null,
            .final_logits = null,
            .image_token_counts = null,
        };
        const json = try std.json.Stringify.valueAlloc(a, response, .{});
        try io.out(json);
        try io.out("\n");
        return;
    }

    var encoded_batch: ?vision_mod.EncodedBatch = null;
    defer if (encoded_batch) |*eb| eb.deinit(gpa);
    var prompt_tokens: []const u32 = request.tokens;
    if (request.images.len > 0) {
        if (request.max_image_tokens == 0) return error.InvalidRequestInteger;
        const enc = vision orelse return error.VisionUnsupported;
        encoded_batch = try enc.encodeFiles(a, request.images, request.max_image_tokens);
        prompt_tokens = try expandImagePlaceholders(a, request.tokens, encoded_batch.?.counts, encoded_batch.?.total_tokens, enc.imageTokenId());
    }

    var mk_prepared: ?*mongrelkv.PreparedRequest = null;
    defer if (mk_prepared) |p| p.deinit();
    var mk_prefix_tokens: []const u32 = &.{};
    var mk_hydrated_end: u32 = 0;
    if (has_mk) {
        var lbuf: [mongrelkv_hydrate.max_layers]mongrelkv.LayerSpec = undefined;
        const derived = mongrelkv_hydrate.deriveGeometry(engine, &lbuf);
        const direct: mongrelkv.DirectRequest = .{
            .page_path = request.mongrel_kv_page,
            .page_b64 = request.mongrel_kv_page_b64,
            .manifest_json = request.mongrel_kv_manifest_json,
            .pos_offset = request.mongrel_kv_pos_offset orelse 0,
            .tenant_id = request.mongrel_kv_tenant_id orelse "",
            .expected_system_prompt_sha256 = request.mongrel_kv_system_prompt_sha256,
            .expected_base_fingerprint = request.mongrel_kv_base_fingerprint,
            .expected_crc32 = request.mongrel_kv_expected_crc32,
            .expected_sha256 = request.mongrel_kv_expected_sha256,
            .effective_system_prompt = request.system_prompt,
            .enable_thinking = request.enable_thinking orelse false,
            .has_media = request.images.len > 0,
        };
        if (mongrelkv.request.prepareDirect(gpa, direct, launch_cfg, &derived.geo, model_dir, &mk_prepared)) |rej| {
            std.debug.print("MongrelKV rejected: {s}\n", .{rej.msg});
            return error.MongrelKvRejected;
        }
        const p = mk_prepared orelse return error.MongrelKvRejected;
        if (p.staged.pos_offset >= prompt_tokens.len) return error.PrefixTooShort;
        // Phase-1 preflight BEFORE mutating live GPU state: validate every token (prefix + suffix)
        // and verify `hydrated_end + suffix.len + max_tokens <= engine.context`.
        const vocab_limit = engine.program.meta.vocab;
        for (prompt_tokens) |tok| if (tok >= vocab_limit) return error.InvalidToken;
        const planned_end_u64 = @as(u64, p.staged.pos_offset) + p.staged.n_tokens;
        const suffix_tokens = prompt_tokens[p.staged.pos_offset..];
        if (planned_end_u64 + suffix_tokens.len + request.max_tokens > engine.context) return error.ContextExhausted;
        mk_prefix_tokens = prompt_tokens[0..p.staged.pos_offset];
        prompt_tokens = suffix_tokens;
        mk_hydrated_end = try mongrelkv_hydrate.hydrateEngine(engine, gpa, p, mk_prefix_tokens, false, draft);
        const mk_salt = (try effectiveCacheSalt(a, request, p)).?;
        try isolation.setSalt(gpa, mk_salt, true);
    }

    if (request.kv_in) |kv_path| {
        if (request.reset) {
            engine.reset();
            if (draft) |d| d.reset();
            isolation.reset(gpa);
        }
        const DraftLoader = struct {
            d: ?*dflash2.Draft,
            pub fn load(self: @This(), raw: []const u8, expected_pos: u32) !void {
                if (self.d) |dr| try dr.loadCartridgeFromBytes(raw, expected_pos);
            }
        };
        const pending_hit = try kv_writer.loadPending(kv_path, engine, a, DraftLoader{ .d = draft });
        if (pending_hit == null) {
            _ = try kv_cartridge.load(engine, a, kv_path);
            if (draft) |d| {
                const df_path = try std.fmt.allocPrint(a, "{s}.df2", .{kv_path});
                try d.loadCartridge(a, df_path, engine.position);
            }
        }
        try isolation.setSalt(gpa, std_salt, false);
    }

    var check_req = request;
    check_req.tokens = prompt_tokens;
    if (request.kv_in != null or has_mk) check_req.reset = false;
    const preflight = try validate(check_req, if (has_mk) mk_hydrated_end else engine.position, engine.context, engine.program.meta.vocab);
    if (engine.failed and !check_req.reset and request.kv_in == null and !has_mk) return error.ModelNeedsReset;
    const vocab = engine.program.meta.vocab;
    const generated = try a.alloc(u32, request.max_tokens);
    const prefill_copy: ?[]f32 = if (request.return_logits) try a.alloc(f32, vocab) else null;
    const final_copy: ?[]f32 = if (request.return_logits) try a.alloc(f32, vocab) else null;
    if (request.kv_in == null and !has_mk) {
        if (request.reset) {
            engine.reset();
            if (draft) |d| d.reset();
            isolation.reset(gpa);
        }
        try isolation.setSalt(gpa, std_salt, false);
    }
    const active_draft = if (has_mk or engine.mongrel_kv_isolated) null else draft;
    if (encoded_batch) |eb| {
        if (eb.uses_mrope) try engine.enableMrope();
    }

    var vis_stream: ?exec.VisionStream = if (encoded_batch) |eb|
        try eb.openStream(gpa, engine.ctx, engine.batch)
    else
        null;
    defer if (vis_stream) |*vs| vs.deinit();

    var dispatches: u64 = 0;
    var forwards: usize = 0;
    const prefill_start = try io.now();
    var row: u32 = 0;
    if (active_draft) |d| {
        const pf = try d.prefillWithVision(engine, prompt_tokens, if (vis_stream) |*vs| vs else null);
        dispatches += pf.dispatches;
        forwards += pf.forwards;
        row = pf.last_row;
    } else {
        var i: usize = 0;
        while (i < prompt_tokens.len) {
            const n = @min(engine.batch, prompt_tokens.len - i);
            const chunk = prompt_tokens[i..][0..n];
            const last = i + n == prompt_tokens.len;
            var ov_val: ?exec.EmbedOverride = if (vis_stream) |*vs| try vs.prepareChunk(chunk) else null;
            engine.embed_override = if (ov_val) |*ov| ov else null;
            defer engine.embed_override = null;
            try engine.forward(chunk, if (last) @intCast(n - 1) else @intCast(n));
            dispatches += engine.last.dispatches;
            forwards += 1;
            row = @intCast(n - 1);
            i += n;
        }
        if (vis_stream) |*vs| try vs.finish();
    }
    try finite(try engine.logits(row));
    const prefill_seconds = try io.now() - prefill_start;
    if (prefill_copy) |c| @memcpy(c, try engine.logits(row));

    const decode_start = try io.now();
    var count: usize = 0;
    var eos = false;
    var spec_batches: usize = 0;
    var spec_proposed: usize = 0;
    var spec_accepted: usize = 0;
    const StreamEmitter = struct {
        id: u32,
        emit_deltas: bool,
        fn onToken(ctx: *anyopaque, tok: u32, is_eos: bool) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (!self.emit_deltas) return;
            var buf: [96]u8 = undefined;
            const out_line = try std.fmt.bufPrint(&buf, "{{\"id\":{d},\"delta\":{d},\"eos\":{s}}}\n", .{
                self.id,
                tok,
                if (is_eos) "true" else "false",
            });
            try io.out(out_line);
        }
        fn shouldStop(_: *anyopaque) bool {
            return cancel_requested.load(.seq_cst);
        }
    };
    const sample_seed: u64 = request.seed orelse (@as(u64, @bitCast(try io.now())) ^ (@as(u64, request.id) *% 0x9e3779b97f4a7c15));
    const sample_params: sample_mod.Params = .{
        .temperature = request.temperature,
        .top_p = request.top_p,
        .top_k = request.top_k,
        .min_p = request.min_p,
        .presence_penalty = request.presence_penalty,
        .frequency_penalty = request.frequency_penalty,
        .repetition_penalty = request.repetition_penalty,
        .seed = sample_seed,
    };
    try sample_params.validate();
    var sampler_val: ?sample_mod.Sampler = if (!sample_params.greedy() and request.max_tokens > 0)
        try sample_mod.Sampler.init(gpa, sample_params, engine.program.meta.vocab)
    else
        null;
    defer if (sampler_val) |*s| s.deinit(gpa);
    if (sampler_val) |*s| s.observe(prompt_tokens);

    var emitter = StreamEmitter{ .id = request.id, .emit_deltas = request.stream };
    const stream_hook: dflash2.StreamHook = .{
        .ctx = @ptrCast(&emitter),
        .on_token = StreamEmitter.onToken,
        .should_stop = StreamEmitter.shouldStop,
    };
    const use_think_cap = request.max_thinking_tokens > 0 and request.think_end_token > 0 and request.think_end_token < engine.program.meta.vocab and request.max_tokens > 0;
    var cancelled = cancel_requested.load(.seq_cst);

    // Two-phase decode when `max_thinking_tokens` is set:
    // Phase 0: decode up to `max_thinking_tokens` stopping early on `think_end_token` (or EOS).
    //          If the budget is exhausted without emitting `think_end_token`, inject `think_end_token`.
    // Phase 1: continue decoding the final answer for the remaining `max_tokens - count` budget.
    const phases: usize = if (use_think_cap) 2 else 1;
    var phase: usize = 0;
    while (phase < phases and !eos and !cancelled and count < request.max_tokens) : (phase += 1) {
        const is_think_phase = use_think_cap and phase == 0;
        const phase_end: usize = if (is_think_phase)
            @min(@as(usize, request.max_tokens), @as(usize, request.max_thinking_tokens))
        else
            request.max_tokens;
        const stop_tok: ?u32 = if (is_think_phase) request.think_end_token else null;

        if (count < phase_end) {
            if (active_draft) |d| {
                const first_tok = if (sampler_val) |*s|
                    try s.sample(gpa, try engine.logits(row))
                else
                    try engine.next(row);
                const res = try d.decodeGreedy(engine, first_tok, generated[count..phase_end], .{
                    .stop_on_eos = true,
                    .commit_all = true,
                    .stream = stream_hook,
                    .stop_token = stop_tok,
                    .sampler = if (sampler_val) |*s| s else null,
                    .sampler_gpa = gpa,
                });
                count += res.count;
                eos = res.eos;
                if (res.interrupted) cancelled = true;
                row = res.last_row;
                spec_batches += res.batches;
                spec_proposed += res.proposed;
                spec_accepted += res.accepted;
                dispatches += res.dispatches;
            } else {
                while (count < phase_end) {
                    if (cancel_requested.load(.seq_cst)) {
                        cancelled = true;
                        break;
                    }
                    const token = if (sampler_val) |*s|
                        try s.sample(gpa, try engine.logits(row))
                    else
                        try engine.next(row);
                    if (sampler_val) |*s| s.observeGenerated(&.{token});
                    const is_eos = std.mem.indexOfScalar(u32, engine.program.meta.eos, token) != null;
                    if (request.stream) try StreamEmitter.onToken(@ptrCast(&emitter), token, is_eos);
                    try engine.forward(&.{token}, 0);
                    dispatches += engine.last.dispatches;
                    row = 0;
                    generated[count] = token;
                    count += 1;
                    if (is_eos) {
                        eos = true;
                        break;
                    }
                    if (stop_tok != null and token == stop_tok.?) break;
                }
            }
        }
        if (!cancelled and cancel_requested.load(.seq_cst)) cancelled = true;

        // If Phase 0 exhausted `max_thinking_tokens` without closing `</think>`, inject `think_end_token` now.
        if (is_think_phase and !eos and !cancelled and count < request.max_tokens) {
            const closed_think = (count > 0 and generated[count - 1] == request.think_end_token);
            if (!closed_think) {
                const end_tok = request.think_end_token;
                if (sampler_val) |*s| s.observeGenerated(&.{end_tok});
                if (request.stream) try StreamEmitter.onToken(@ptrCast(&emitter), end_tok, false);
                if (active_draft) |d| {
                    var cap = d.makeCapture(0, 1, 0);
                    engine.capture = &cap;
                    defer engine.capture = null;
                    try engine.forward(&.{end_tok}, 0);
                    try d.commitContext(engine.ctx, 1, true);
                } else {
                    try engine.forward(&.{end_tok}, 0);
                }
                dispatches += engine.last.dispatches;
                row = 0;
                generated[count] = end_tok;
                count += 1;
            }
        }
    }
    try finite(try engine.logits(row));
    const decode_seconds = try io.now() - decode_start;
    if (final_copy) |c| @memcpy(c, try engine.logits(row));
    if (engine.position != preflight.cache_before + prompt_tokens.len + count) return error.CachePositionMismatch;
    var kv_out_bytes: u64 = 0;
    if (request.kv_out) |out_path| {
        const dtype = if (request.kv_dtype) |ds| kv_cartridge.parseDType(ds) orelse return error.InvalidKvDType else .f32;
        kv_out_bytes = try saveCartridgeOut(engine, gpa, a, draft, kv_writer, out_path, dtype, request.kv_async);
    }
    const bytes = engine.stateBytes(engine.position);
    const response: Response = .{
        .id = request.id,
        .tokens = generated[0..count],
        .eos = eos,
        .cancelled = cancelled,
        .cache_before = preflight.cache_before,
        .cache_after = engine.position,
        .prefill_tokens = prompt_tokens.len,
        .decode_forward_tokens = count,
        .reused_prefix_tokens = preflight.cache_before,
        .prefill_seconds = prefill_seconds,
        .decode_seconds = decode_seconds,
        .kv_allocated_bytes = bytes.allocated,
        .kv_valid_bytes = bytes.valid,
        .kv_out_bytes = kv_out_bytes,
        .speculative_batches = spec_batches,
        .speculative_proposed = spec_proposed,
        .speculative_accepted = spec_accepted,
        .prefill_forwards = forwards,
        .dispatches = dispatches,
        .prefill_logits = prefill_copy,
        .final_logits = final_copy,
        .image_token_counts = if (encoded_batch) |eb| eb.counts else null,
    };
    const json = try std.json.Stringify.valueAlloc(a, response, .{});
    try io.out(json);
    try io.out("\n");
}

pub fn run(engine: *exec.Engine, gpa: Allocator) !void {
    return runWithVision(engine, gpa, null, null);
}

pub fn runWithDraft(engine: *exec.Engine, gpa: Allocator, draft: ?*dflash2.Draft) !void {
    return runWithVision(engine, gpa, draft, null);
}

pub fn runWithVision(engine: *exec.Engine, gpa: Allocator, draft: ?*dflash2.Draft, vision: ?*const vision_mod.VisionEncoder) !void {
    return runWithConfig(engine, gpa, draft, vision, null, null);
}

pub fn runWithConfig(
    engine: *exec.Engine,
    gpa: Allocator,
    draft: ?*dflash2.Draft,
    vision: ?*const vision_mod.VisionEncoder,
    launch_cfg: ?*const mongrelkv.LaunchConfig,
    model_dir: ?[]const u8,
) !void {
    return runImpl(engine, gpa, draft, vision, launch_cfg, model_dir) catch |err| {
        std.debug.print("Session failed: {s}\n", .{@errorName(err)});
        return err;
    };
}

fn runImpl(
    engine: *exec.Engine,
    gpa: Allocator,
    draft: ?*dflash2.Draft,
    vision: ?*const vision_mod.VisionEncoder,
    launch_cfg: ?*const mongrelkv.LaunchConfig,
    model_dir: ?[]const u8,
) !void {
    catchCancel();
    var kv_writer = kv_cartridge.AsyncWriter.init(gpa);
    defer kv_writer.deinit();
    var isolation: SessionIsolation = .{};
    defer isolation.deinit(gpa);
    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(gpa);
    try line_buf.ensureTotalCapacity(gpa, 64 * 1024);
    var chunk: [65536]u8 = undefined;
    while (true) {
        const n = read(0, &chunk, chunk.len);
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return error.InputFailed;
        }
        if (n == 0) {
            if (line_buf.items.len > 0) {
                try handle(engine, gpa, line_buf.items, draft, vision, &kv_writer, launch_cfg, model_dir, &isolation);
                line_buf.clearRetainingCapacity();
            }
            return;
        }
        const data = chunk[0..@intCast(n)];
        var start: usize = 0;
        while (std.mem.indexOfScalarPos(u8, data, start, '\n')) |nl| {
            const part = data[start..nl];
            if (line_buf.items.len + part.len > max_line_bytes) return error.LineTooLong;
            try line_buf.appendSlice(gpa, part);
            try handle(engine, gpa, line_buf.items, draft, vision, &kv_writer, launch_cfg, model_dir, &isolation);
            line_buf.clearRetainingCapacity();
            start = nl + 1;
        }
        const tail = data[start..];
        if (tail.len > 0) {
            if (line_buf.items.len + tail.len > max_line_bytes) return error.LineTooLong;
            try line_buf.appendSlice(gpa, tail);
        }
    }
}

test "session request parsing matches the Flint protocol" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const r = try parse(a, "{\"tokens\":[2,3]}");
    try std.testing.expectEqual(@as(u32, 128), r.max_tokens);
    try std.testing.expect(!r.reset and !r.return_logits);
    try std.testing.expectError(error.UnknownRequestField, parse(a, "{\"tokens\":[1],\"typo\":0}"));
    try std.testing.expectError(error.InvalidRequestInteger, parse(a, "{\"tokens\":[1.0]}"));
    try std.testing.expectError(error.EmptyPrompt, parse(a, "{\"tokens\":[]}"));
    try std.testing.expectError(error.DuplicateField, parse(a, "{\"tokens\":[1],\"tokens\":[2]}"));
}

test "session preflight reserves every generated token and checks tokens first" {
    const req: Request = .{ .tokens = &.{1}, .max_tokens = 2 };
    try std.testing.expectEqual(@as(u64, 10), (try validate(req, 7, 10, 4)).required);
    try std.testing.expectError(error.ContextExhausted, validate(req, 8, 10, 4));
    try std.testing.expectError(error.InvalidToken, validate(.{ .tokens = &.{ 1, 4 }, .reset = true }, 9, 100, 4));
    try std.testing.expectEqual(@as(u32, 0), (try validate(.{ .tokens = &.{1}, .max_tokens = 0, .reset = true }, 10, 10, 4)).cache_before);
}

test "session framing keeps a final unterminated line" {
    var storage: [16]u8 = undefined;
    var lines: LineBuffer = .{ .storage = &storage };
    for ("one\ntwo") |byte| if (try lines.push(byte)) |line| try std.testing.expectEqualStrings("one", line);
    try std.testing.expectEqualStrings("two", lines.finish().?);
    try std.testing.expect(lines.finish() == null);
}

test "session request parses images and expands image placeholders" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const r = try parse(a, "{\"tokens\":[1,200054,2,200054,3],\"images\":[\"a.png\",\"b.jpg\"],\"max_image_tokens\":512}");
    try std.testing.expectEqual(@as(usize, 2), r.images.len);
    try std.testing.expectEqualStrings("a.png", r.images[0]);
    try std.testing.expectEqualStrings("b.jpg", r.images[1]);
    try std.testing.expectEqual(@as(u32, 512), r.max_image_tokens);
    try std.testing.expectError(error.InvalidImages, parse(a, "{\"tokens\":[1],\"images\":\"a.png\"}"));

    const expanded = try expandImagePlaceholders(a, r.tokens, &.{ 3, 2 }, 5, 200054);
    try std.testing.expectEqualSlices(u32, &.{ 1, 200054, 200054, 200054, 2, 200054, 200054, 3 }, expanded);
    const passthrough = try expandImagePlaceholders(a, expanded, &.{ 3, 2 }, 5, 200054);
    try std.testing.expectEqualSlices(u32, expanded, passthrough);
    try std.testing.expectError(error.VisionTokenCountMismatch, expandImagePlaceholders(a, &.{ 1, 200054, 2 }, &.{ 3, 2 }, 5, 200054));
}

test "session request parses mongrel_kv fields and escapes mongrelkv: cache_salt" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const r = try parse(a, "{\"tokens\":[1,2],\"mongrel_kv_page\":\"a.mkkv\",\"mongrel_kv_pos_offset\":4,\"mongrel_kv_tenant_id\":\"t1\",\"system_prompt\":\"sys\",\"enable_thinking\":false}");
    try std.testing.expect(r.hasMongrelKvFields());
    try std.testing.expectEqualStrings("a.mkkv", r.mongrel_kv_page.?);
    try std.testing.expectEqual(@as(u32, 4), r.mongrel_kv_pos_offset.?);
    try std.testing.expectEqualStrings("t1", r.mongrel_kv_tenant_id.?);
    try std.testing.expectEqualStrings("sys", r.system_prompt.?);
    try std.testing.expectEqual(false, r.enable_thinking.?);

    const std_req = try parse(a, "{\"tokens\":[1],\"cache_salt\":\"mongrelkv:spoofed\"}");
    try std.testing.expect(!std_req.hasMongrelKvFields());
    const escaped = (try effectiveCacheSalt(a, std_req, null)).?;
    try std.testing.expectEqualStrings("standard:mongrelkv:spoofed", escaped);

    const normal_req = try parse(a, "{\"tokens\":[1],\"cache_salt\":\"tenant-a\"}");
    const unescaped = (try effectiveCacheSalt(a, normal_req, null)).?;
    try std.testing.expectEqualStrings("tenant-a", unescaped);
}

test "session isolation enforces MongrelKV-vs-standard and cross-tenant salt separation" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var iso: SessionIsolation = .{};
    defer iso.deinit(gpa);

    // 1. After MongrelKV hydration, standard turn with reset=false MUST fail closed (even with different salt, images, thinking, kv_out, kv_in).
    try iso.setSalt(gpa, "mongrelkv:deadbeef", true);
    const std_no_reset = try parse(a, "{\"tokens\":[1,2]}");
    try std.testing.expectError(error.MongrelKvIsolationViolation, iso.checkTurn(8, true, std_no_reset, false, null));
    const std_other_salt = try parse(a, "{\"tokens\":[1,2],\"cache_salt\":\"tenant-b\"}");
    try std.testing.expectError(error.MongrelKvIsolationViolation, iso.checkTurn(8, true, std_other_salt, false, "tenant-b"));
    const std_spoof_salt = try parse(a, "{\"tokens\":[1,2],\"cache_salt\":\"mongrelkv:deadbeef\"}");
    const spoof_eff = (try effectiveCacheSalt(a, std_spoof_salt, null)).?;
    try std.testing.expectEqualStrings("standard:mongrelkv:deadbeef", spoof_eff);
    try std.testing.expectError(error.MongrelKvIsolationViolation, iso.checkTurn(8, true, std_spoof_salt, false, spoof_eff));
    const std_img = try parse(a, "{\"tokens\":[1,2],\"images\":[\"a.png\"]}");
    try std.testing.expectError(error.MongrelKvMultimodalUnsupported, iso.checkTurn(8, true, std_img, false, null));
    const std_think = try parse(a, "{\"tokens\":[1,2],\"enable_thinking\":true}");
    try std.testing.expectError(error.MongrelKvThinkingEnabled, iso.checkTurn(8, true, std_think, false, null));
    const std_export = try parse(a, "{\"tokens\":[1,2],\"kv_out\":\"/tmp/out.nkv\"}");
    try std.testing.expectError(error.MongrelKvExportForbidden, iso.checkTurn(8, true, std_export, false, null));
    const std_import = try parse(a, "{\"tokens\":[1,2],\"kv_in\":\"/tmp/in.nkv\"}");
    try std.testing.expectError(error.MongrelKvCartridgeConflict, iso.checkTurn(8, true, std_import, false, null));

    // 2. Explicit reset=true cleanly clears MongrelKV isolation and transitions to standard tenant-a.
    const std_reset_a = try parse(a, "{\"tokens\":[1,2],\"reset\":true,\"cache_salt\":\"tenant-a\"}");
    try iso.checkTurn(8, true, std_reset_a, false, "tenant-a");
    iso.reset(gpa);
    try iso.setSalt(gpa, "tenant-a", false);

    // 3. Standard-to-standard continuation: same salt passes; mismatched or omitted salt fails closed without reset=true.
    const cont_a = try parse(a, "{\"tokens\":[3],\"cache_salt\":\"tenant-a\"}");
    try iso.checkTurn(4, false, cont_a, false, "tenant-a");
    const cont_b = try parse(a, "{\"tokens\":[3],\"cache_salt\":\"tenant-b\"}");
    try std.testing.expectError(error.CacheSaltMismatch, iso.checkTurn(4, false, cont_b, false, "tenant-b"));
    const cont_none = try parse(a, "{\"tokens\":[3]}");
    try std.testing.expectError(error.CacheSaltMismatch, iso.checkTurn(4, false, cont_none, false, null));
    const reset_b = try parse(a, "{\"tokens\":[3],\"reset\":true,\"cache_salt\":\"tenant-b\"}");
    try iso.checkTurn(4, false, reset_b, false, "tenant-b");
}
