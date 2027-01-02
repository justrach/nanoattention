//! C ABI for embedding `nano` (LFM / Inkling / megakernel) in iOS and macOS apps.
const std = @import("std");
const builtin = @import("builtin");
const exec = @import("exec.zig");
const loader = @import("loader.zig");
const frontend = @import("frontend.zig");
const chat = @import("chat.zig");
const tokenizer = @import("tokenizer.zig");
const inkling2_loop = @import("inkling2_loop.zig");
const qwen4_moe = @import("qwen4_moe.zig");
const vision_mod = @import("vision.zig");
const dflash2 = @import("dflash2.zig");
const session_mod = @import("session.zig");
const io = @import("io.zig");
const presets = @import("presets.zig");
const Knobs = @import("knobs.zig").Knobs;
const metal = @import("weights").metal;
const mongrelkv = @import("mongrelkv");
const mongrelkv_hydrate = @import("mongrelkv_hydrate.zig");

pub const std_options_debug_threaded_io: ?*std.Io.Threaded = if (builtin.os.tag == .ios) null else std.Io.Threaded.global_single_threaded;
pub const std_options_debug_io: std.Io = if (builtin.os.tag == .ios) io.ios_debug_io else std.Io.Threaded.global_single_threaded.io();

const version_str: [*:0]const u8 = "0.3.96";

threadlocal var last_error_buf: [2048]u8 = @splat(0);

fn clearError() void {
    last_error_buf[0] = 0;
}

fn setError(msg: []const u8) void {
    const n = @min(msg.len, last_error_buf.len - 1);
    @memcpy(last_error_buf[0..n], msg[0..n]);
    last_error_buf[n] = 0;
}

fn setErrorFmt(comptime fmt: []const u8, args: anytype) void {
    const s = std.fmt.bufPrint(last_error_buf[0 .. last_error_buf.len - 1], fmt, args) catch last_error_buf[0 .. last_error_buf.len - 1];
    last_error_buf[s.len] = 0;
}

pub const NanoConfig = extern struct {
    context: u32 = 0,
    batch: u32 = 0,
    preset: ?[*:0]const u8 = null,
    use_tokenizer: i32 = 1,
};

pub const NanoStats = extern struct {
    prompt_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    position: u32 = 0,
    load_ms: f64 = 0,
    prefill_ms: f64 = 0,
    decode_ms: f64 = 0,
    dispatches: u64 = 0,
};

pub const NanoImageInput = extern struct {
    source: ?[*:0]const u8 = null,
    bytes: ?[*]const u8 = null,
    bytes_len: usize = 0,
};

pub const NanoTokenCallback = ?*const fn (u32, ?[*]const u8, usize, ?*anyopaque) callconv(.c) c_int;

pub const NanoMongrelKvPolicy = extern struct {
    allowed_dirs: ?[*]const ?[*:0]const u8 = null,
    allowed_dir_count: usize = 0,
    hmac_key_file: ?[*:0]const u8 = null,
    expected_system_prompt_sha256: ?[*:0]const u8 = null,
    expected_base_fingerprint: ?[*:0]const u8 = null,
    allow_inline_pages: i32 = 0,
};

pub const NanoMongrelKvRequest = extern struct {
    page_path: ?[*:0]const u8 = null,
    page_b64: ?[*:0]const u8 = null,
    manifest_json: ?[*:0]const u8 = null,
    pos_offset: u32 = 0,
    tenant_id: ?[*:0]const u8 = null,
    expected_system_prompt_sha256: ?[*:0]const u8 = null,
    expected_base_fingerprint: ?[*:0]const u8 = null,
    system_prompt: ?[*:0]const u8 = null,
    prefix_tokens: ?[*]const u32 = null,
    prefix_len: usize = 0,
};

pub const NanoMongrelKvCapabilities = extern struct {
    enabled: i32 = 0,
    supports_mongrel_kv: i32 = 0,
    supports_hybrid: i32 = 0,
    format: [16]u8 = @splat(0),
    num_layers: u32 = 0,
    attn_layer_count: u32 = 0,
    recr_layer_count: u32 = 0,
    attn_layers: [256]u16 = @splat(0),
    recr_layers: [256]u16 = @splat(0),
};

pub const NanoSession = struct {
    gpa: std.mem.Allocator,
    load_arena: *std.heap.ArenaAllocator,
    loaded: *loader.Loaded,
    model_dir: []u8,
    mongrel_kv_policy: ?mongrelkv.LaunchConfig = null,
    mongrel_kv_req_cache: mongrelkv.RequestCache,
    vision: ?vision_mod.VisionEncoder = null,
    draft: ?*dflash2.Draft = null,
    tok: ?tokenizer.Tokenizer,
    template: ?chat.Template,
    model_type: [:0]u8,
    device_name: [:0]u8,
    load_ms: f64,
};

pub export fn nano_version() callconv(.c) [*:0]const u8 {
    return version_str;
}

pub export fn nano_last_error() callconv(.c) [*:0]const u8 {
    return @ptrCast(&last_error_buf);
}

fn selectKnobs(a: std.mem.Allocator, dir: []const u8, config: ?*const NanoConfig) !Knobs {
    const explicit_preset: ?[]const u8 = if (config) |c| (if (c.preset) |p| std.mem.span(p) else null) else null;
    var preset_name: []const u8 = explicit_preset orelse if (builtin.os.tag == .ios) "lfm-ios" else "exact";
    if (explicit_preset == null and builtin.os.tag != .ios) {
        if (std.fs.path.join(a, &.{ dir, "config.json" })) |cfg_path| {
            if (loader.readFile(a, cfg_path)) |cfg_bytes| {
                if (exec.modelType(a, cfg_bytes)) |mt| {
                    preset_name = presets.defaultNameForModel(mt);
                } else |_| {}
            } else |_| {}
        } else |_| {}
    }
    const json_bytes: []const u8 = presets.byName(preset_name) orelse if (preset_name.len > 0 and preset_name[0] == '{')
        preset_name
    else {
        setErrorFmt("unknown preset \"{s}\"", .{preset_name});
        return error.InvalidPreset;
    };
    var knobs = try Knobs.parseJson(a, json_bytes);
    if (config) |c| {
        if (c.batch != 0) knobs.batch = c.batch;
    }
    try knobs.validate();
    return knobs;
}

pub export fn nano_open(checkpoint_dir: ?[*:0]const u8, config: ?*const NanoConfig) callconv(.c) ?*NanoSession {
    clearError();
    const dir_ptr = checkpoint_dir orelse {
        setError("checkpoint_dir is null");
        return null;
    };
    const dir = std.mem.span(dir_ptr);
    if (dir.len == 0) {
        setError("checkpoint_dir is empty");
        return null;
    }

    const gpa = std.heap.c_allocator;
    const load_arena = gpa.create(std.heap.ArenaAllocator) catch {
        setError("out of memory allocating load_arena");
        return null;
    };
    load_arena.* = std.heap.ArenaAllocator.init(gpa);
    errdefer {
        load_arena.deinit();
        gpa.destroy(load_arena);
    }
    const a = load_arena.allocator();

    const default_ctx: u32 = if (builtin.os.tag == .ios) 2048 else 4096;
    const context: u32 = if (config) |c| (if (c.context != 0) c.context else default_ctx) else default_ctx;
    const use_tokenizer: bool = if (config) |c| c.use_tokenizer != 0 else true;

    const knobs = selectKnobs(a, dir, config) catch |err| {
        if (last_error_buf[0] == 0) setErrorFmt("knobs error: {s}", .{@errorName(err)});
        return null;
    };

    const t0 = io.now() catch 0;
    const loaded = loader.load(gpa, a, dir, knobs, context, .{}) catch |err| {
        if (err == error.MetalFailure) {
            setErrorFmt("cannot load checkpoint \"{s}\": MetalFailure ({s})", .{ dir, metal.lastError() });
        } else {
            setErrorFmt("cannot load checkpoint \"{s}\": {s}", .{ dir, @errorName(err) });
        }
        return null;
    };
    errdefer {
        loaded.deinit();
        gpa.destroy(loaded);
    }
    const t1 = io.now() catch t0;

    var tok: ?tokenizer.Tokenizer = null;
    errdefer if (tok) |*t| t.deinit();
    if (use_tokenizer) {
        const tok_primary = std.fs.path.join(a, &.{ dir, "tokenizer.json" }) catch {
            setError("out of memory joining tokenizer path");
            return null;
        };
        const tok_compat = std.fs.path.join(a, &.{ dir, "tokenizer-compat", "tokenizer.json" }) catch {
            setError("out of memory joining compat tokenizer path");
            return null;
        };
        const map = metal.Mapping.open(a, tok_primary) catch metal.Mapping.open(a, tok_compat) catch |err| {
            setErrorFmt("cannot read tokenizer \"{s}\": {s}", .{ tok_primary, @errorName(err) });
            return null;
        };
        defer map.deinit();
        var diag: tokenizer.Diagnostic = .{};
        tok = tokenizer.Tokenizer.init(gpa, map.bytes, &diag) catch |err| {
            if (err == error.UnsupportedTokenizer) {
                setError(diag.message());
            } else {
                setErrorFmt("cannot initialize tokenizer: {s}", .{@errorName(err)});
            }
            return null;
        };
    }

    const mt = gpa.dupeSentinel(u8, loaded.program.meta.model_type, 0) catch {
        setError("out of memory duplicating model_type");
        return null;
    };
    errdefer gpa.free(mt);

    const dev = gpa.dupeSentinel(u8, loaded.ctx.deviceName(), 0) catch {
        setError("out of memory duplicating device_name");
        return null;
    };
    errdefer gpa.free(dev);

    var vision: ?vision_mod.VisionEncoder = null;
    errdefer if (vision) |*v| v.deinit();
    if (!metal.is_cuda and (std.mem.eql(u8, mt, "inkling2_loop") or std.mem.eql(u8, mt, "qwen4_moe") or std.mem.eql(u8, mt, "qwen4_moe_text"))) {
        const cfg_path = std.fs.path.join(a, &.{ dir, "config.json" }) catch null;
        if (cfg_path) |cp| {
            if (loader.readFile(a, cp)) |cfg_bytes| {
                if (vision_mod.hasVisionConfig(a, cfg_bytes)) {
                    vision = vision_mod.VisionEncoder.init(gpa, loaded.ctx, loaded.store, cfg_bytes) catch |err| {
                        setErrorFmt("cannot load vision tower: {s}", .{@errorName(err)});
                        return null;
                    };
                }
            } else |_| {}
        }
    }

    const model_dir = gpa.dupe(u8, dir) catch {
        setError("out of memory duplicating checkpoint_dir");
        return null;
    };
    errdefer gpa.free(model_dir);

    const session = gpa.create(NanoSession) catch {
        setError("out of memory creating NanoSession");
        return null;
    };
    session.* = .{
        .gpa = gpa,
        .load_arena = load_arena,
        .loaded = loaded,
        .model_dir = model_dir,
        .mongrel_kv_req_cache = mongrelkv.RequestCache.init(gpa, .{}),
        .vision = vision,
        .tok = tok,
        .template = frontend.chatTemplate(loaded.program.meta.model_type),
        .model_type = mt,
        .device_name = dev,
        .load_ms = (t1 - t0) * 1000.0,
    };
    return session;
}

pub export fn nano_close(session: ?*NanoSession) callconv(.c) void {
    const s = session orelse return;
    const gpa = s.gpa;
    const load_arena = s.load_arena;
    if (s.mongrel_kv_policy) |*p| p.deinit();
    s.mongrel_kv_req_cache.deinit();
    if (s.draft) |d| d.deinit();
    if (s.vision) |*v| v.deinit();
    if (s.tok) |*t| t.deinit();
    gpa.free(s.model_dir);
    gpa.free(s.model_type);
    gpa.free(s.device_name);
    s.loaded.deinit();
    gpa.destroy(s.loaded);
    load_arena.deinit();
    gpa.destroy(load_arena);
    gpa.destroy(s);
}

pub export fn nano_device_name(session: ?*const NanoSession) callconv(.c) [*:0]const u8 {
    const s = session orelse return "none";
    return s.device_name.ptr;
}

pub export fn nano_model_type(session: ?*const NanoSession) callconv(.c) [*:0]const u8 {
    const s = session orelse return "none";
    return s.model_type.ptr;
}

pub export fn nano_has_vision(session: ?*const NanoSession) callconv(.c) c_int {
    const s = session orelse return 0;
    return if (s.vision != null) 1 else 0;
}

pub export fn nano_attach_draft(session: ?*NanoSession, draft_dir: ?[*:0]const u8) callconv(.c) c_int {
    clearError();
    const s = session orelse {
        setError("session is null");
        return -1;
    };
    const raw_ptr = draft_dir orelse {
        if (s.draft) |d| {
            d.deinit();
            s.draft = null;
        }
        return 0;
    };
    const dir = std.mem.span(raw_ptr);
    if (dir.len == 0) {
        if (s.draft) |d| {
            d.deinit();
            s.draft = null;
        }
        return 0;
    }
    if (s.loaded.engine.batch < 8 and s.loaded.engine.context >= 8) {
        setError("draft requires batch >= 8");
        return -1;
    }
    s.loaded.engine.d2Settle() catch |err| {
        setErrorFmt("engine settle failed: {s}", .{@errorName(err)});
        return -1;
    };
    const new_draft = dflash2.Draft.init(s.gpa, &s.loaded.engine, dir) catch |err| {
        if (err == error.MetalFailure) {
            setErrorFmt("cannot load draft \"{s}\": MetalFailure ({s})", .{ dir, metal.lastError() });
        } else {
            setErrorFmt("cannot load draft \"{s}\": {s}", .{ dir, @errorName(err) });
        }
        return -1;
    };
    if (s.draft) |old| old.deinit();
    s.draft = new_draft;
    return 0;
}

pub export fn nano_has_draft(session: ?*const NanoSession) callconv(.c) c_int {
    const s = session orelse return 0;
    return if (s.draft != null) 1 else 0;
}

pub export fn nano_reset(session: ?*NanoSession) callconv(.c) c_int {
    clearError();
    const s = session orelse {
        setError("session is null");
        return -1;
    };
    s.loaded.engine.reset();
    if (s.draft) |d| d.reset();
    return 0;
}

fn isEos(s: *const NanoSession, id: u32) bool {
    return std.mem.indexOfScalar(u32, s.loaded.program.meta.eos, id) != null;
}

fn convertImageInputs(a: std.mem.Allocator, images: [*]const NanoImageInput, image_count: usize) ![]vision_mod.ImageInput {
    const out = try a.alloc(vision_mod.ImageInput, image_count);
    for (images[0..image_count], out) |inp, *dst| {
        const has_src = inp.source != null;
        const has_bytes = inp.bytes != null and inp.bytes_len > 0;
        if (has_src == has_bytes) return error.InvalidImageInput;
        dst.* = if (has_src)
            .{ .source = std.mem.span(inp.source.?) }
        else
            .{ .bytes = inp.bytes.?[0..inp.bytes_len] };
    }
    return out;
}

fn generateWithVision(
    s: *NanoSession,
    prompt: []const u32,
    vis: ?*exec.VisionStream,
    max_tokens: u32,
    cb: NanoTokenCallback,
    user_data: ?*anyopaque,
    out_stats: ?*NanoStats,
) c_int {
    const engine = &s.loaded.engine;
    const disp_before = s.loaded.ctx.stats().dispatches;
    const t_start = io.now() catch 0;

    // Never run unhydrated DFlash2 speculative draft over MongrelKV-hydrated state.
    const active_draft = if (engine.mongrel_kv_isolated) null else s.draft;
    if (active_draft) |d| {
        const DraftStreamCtx = struct {
            s: *NanoSession,
            stream: *tokenizer.Stream,
            piece: *std.ArrayList(u8),
            cb: NanoTokenCallback,
            user_data: ?*anyopaque,
            generated: u32 = 0,
            stopped: bool = false,
            failed: bool = false,

            fn onToken(ctx_ptr: *anyopaque, tok: u32, is_eos: bool) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
                if (self.stopped or self.failed) return;
                self.generated += 1;
                self.piece.clearRetainingCapacity();
                if (!is_eos) {
                    if (self.s.tok) |*t| {
                        self.stream.push(self.s.gpa, t, tok, true, self.piece) catch |err| {
                            self.failed = true;
                            return err;
                        };
                    }
                } else {
                    self.stream.finish(self.s.gpa, self.piece) catch |err| {
                        self.failed = true;
                        return err;
                    };
                }
                if (self.cb) |callback| {
                    const p_ptr: [*]const u8 = if (self.piece.items.len > 0) self.piece.items.ptr else "".ptr;
                    if (callback(tok, p_ptr, self.piece.items.len, self.user_data) != 0) {
                        self.stopped = true;
                    }
                }
            }

            fn shouldStop(ctx_ptr: *anyopaque) bool {
                const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
                return self.stopped or self.failed;
            }
        };

        const pf = d.prefillWithVision(engine, prompt, vis) catch |err| {
            setErrorFmt("draft prefill failed: {s}", .{@errorName(err)});
            return -1;
        };
        const t_prefill = io.now() catch t_start;

        var stream: tokenizer.Stream = .{};
        defer stream.deinit(s.gpa);
        var piece: std.ArrayList(u8) = .empty;
        defer piece.deinit(s.gpa);

        var dctx: DraftStreamCtx = .{
            .s = s,
            .stream = &stream,
            .piece = &piece,
            .cb = cb,
            .user_data = user_data,
        };
        var t_first = t_prefill;
        var t_last = t_prefill;

        if (max_tokens > 0) {
            const first_id = engine.next(pf.last_row) catch |err| {
                setErrorFmt("decode next failed: {s}", .{@errorName(err)});
                return -1;
            };
            const out_buf = s.gpa.alloc(u32, max_tokens) catch {
                setError("out of memory allocating draft output");
                return -1;
            };
            defer s.gpa.free(out_buf);
            t_first = io.now() catch t_prefill;
            const res = d.decodeGreedy(engine, first_id, out_buf, .{
                .stop_on_eos = true,
                .commit_all = true,
                .stream = .{ .ctx = &dctx, .on_token = DraftStreamCtx.onToken, .should_stop = DraftStreamCtx.shouldStop },
            }) catch |err| {
                setErrorFmt("draft decode failed: {s}", .{@errorName(err)});
                return -1;
            };
            t_last = io.now() catch t_first;
            if (!res.eos and !res.interrupted and !dctx.stopped and dctx.generated == max_tokens) {
                piece.clearRetainingCapacity();
                stream.finish(s.gpa, &piece) catch {};
                if (piece.items.len > 0) {
                    if (cb) |callback| {
                        _ = callback(0, piece.items.ptr, piece.items.len, user_data);
                    }
                }
            }
        }

        if (out_stats) |st| {
            const disp_after = s.loaded.ctx.stats().dispatches;
            st.* = .{
                .prompt_tokens = @intCast(prompt.len),
                .generated_tokens = dctx.generated,
                .position = engine.position,
                .load_ms = s.load_ms,
                .prefill_ms = (t_prefill - t_start) * 1000.0,
                .decode_ms = if (dctx.generated > 1) (t_last - t_first) * 1000.0 else 0.0,
                .dispatches = disp_after - disp_before,
            };
        }
        return 0;
    }

    var i: usize = 0;
    var row: u32 = 0;
    while (i < prompt.len) {
        const n = @min(engine.batch, prompt.len - i);
        const chunk = prompt[i..][0..n];
        const last = i + n == prompt.len;
        const out_first: u32 = if (last and max_tokens > 0) @intCast(n - 1) else @intCast(n);
        var ov_val: ?exec.EmbedOverride = if (vis) |vs| vs.prepareChunk(chunk) catch |err| {
            setErrorFmt("vision chunk prepare failed: {s}", .{@errorName(err)});
            return -1;
        } else null;
        engine.embed_override = if (ov_val) |*ov| ov else null;
        defer engine.embed_override = null;
        engine.forward(chunk, out_first) catch |err| {
            setErrorFmt("prefill failed: {s}", .{@errorName(err)});
            return -1;
        };
        row = @intCast(n - 1);
        i += n;
    }
    if (vis) |vs| {
        vs.finish() catch |err| {
            setErrorFmt("vision token mismatch: {s}", .{@errorName(err)});
            return -1;
        };
    }
    const t_prefill = io.now() catch t_start;

    var stream: tokenizer.Stream = .{};
    defer stream.deinit(s.gpa);
    var piece: std.ArrayList(u8) = .empty;
    defer piece.deinit(s.gpa);

    var generated: u32 = 0;
    var t_first = t_prefill;
    var t_last = t_prefill;

    while (generated < max_tokens) {
        const id = engine.next(row) catch |err| {
            setErrorFmt("decode next failed: {s}", .{@errorName(err)});
            return -1;
        };
        const t_now = io.now() catch t_last;
        if (generated == 0) t_first = t_now;
        t_last = t_now;
        generated += 1;

        const stop = isEos(s, id);
        var user_stop = false;
        piece.clearRetainingCapacity();
        if (!stop) {
            if (s.tok) |*tok| {
                stream.push(s.gpa, tok, id, true, &piece) catch |err| {
                    setErrorFmt("tokenizer stream failed: {s}", .{@errorName(err)});
                    return -1;
                };
            }
        } else {
            stream.finish(s.gpa, &piece) catch |err| {
                setErrorFmt("tokenizer flush failed: {s}", .{@errorName(err)});
                return -1;
            };
        }

        if (cb) |callback| {
            const p_ptr: [*]const u8 = if (piece.items.len > 0) piece.items.ptr else "".ptr;
            if (callback(id, p_ptr, piece.items.len, user_data) != 0) user_stop = true;
        }

        const done = stop or user_stop or generated == max_tokens;
        if (engine.position >= engine.context) break;
        engine.forward(&.{id}, 0) catch |err| {
            setErrorFmt("decode forward failed: {s}", .{@errorName(err)});
            return -1;
        };
        row = 0;
        if (done) break;
    }

    if (generated == max_tokens) {
        piece.clearRetainingCapacity();
        stream.finish(s.gpa, &piece) catch {};
        if (piece.items.len > 0) {
            if (cb) |callback| {
                _ = callback(0, piece.items.ptr, piece.items.len, user_data);
            }
        }
    }

    if (out_stats) |st| {
        const disp_after = s.loaded.ctx.stats().dispatches;
        st.* = .{
            .prompt_tokens = @intCast(prompt.len),
            .generated_tokens = generated,
            .position = engine.position,
            .load_ms = s.load_ms,
            .prefill_ms = (t_prefill - t_start) * 1000.0,
            .decode_ms = if (generated > 1) (t_last - t_first) * 1000.0 else 0.0,
            .dispatches = disp_after - disp_before,
        };
    }
    return 0;
}

pub export fn nano_generate_tokens(
    session: ?*NanoSession,
    prompt_tokens: ?[*]const u32,
    prompt_len: usize,
    max_tokens: u32,
    cb: NanoTokenCallback,
    user_data: ?*anyopaque,
    out_stats: ?*NanoStats,
) callconv(.c) c_int {
    clearError();
    if (out_stats) |st| st.* = .{};
    const s = session orelse {
        setError("session is null");
        return -1;
    };
    const tok_ptr = prompt_tokens orelse {
        setError("prompt_tokens is null");
        return -1;
    };
    if (prompt_len == 0) {
        setError("prompt_len must be > 0");
        return -1;
    }
    return generateWithVision(s, tok_ptr[0..prompt_len], null, max_tokens, cb, user_data, out_stats);
}

pub export fn nano_generate_tokens_with_images(
    session: ?*NanoSession,
    prompt_tokens: ?[*]const u32,
    prompt_len: usize,
    images: ?[*]const NanoImageInput,
    image_count: usize,
    max_image_tokens: u32,
    max_tokens: u32,
    cb: NanoTokenCallback,
    user_data: ?*anyopaque,
    out_stats: ?*NanoStats,
) callconv(.c) c_int {
    if (image_count == 0) {
        return nano_generate_tokens(session, prompt_tokens, prompt_len, max_tokens, cb, user_data, out_stats);
    }
    clearError();
    if (out_stats) |st| st.* = .{};
    const s = session orelse {
        setError("session is null");
        return -1;
    };
    if (s.loaded.engine.mongrel_kv_isolated) {
        setError("multimodal image generation is unsupported on MongrelKV-hydrated state (call nano_reset first)");
        return -1;
    }
    const tok_ptr = prompt_tokens orelse {
        setError("prompt_tokens is null");
        return -1;
    };
    if (prompt_len == 0) {
        setError("prompt_len must be > 0");
        return -1;
    }
    const img_ptr = images orelse {
        setError("images is null");
        return -1;
    };
    const enc = if (s.vision) |*v| v else {
        setError("session does not have a vision encoder");
        return -1;
    };

    var arena = std.heap.ArenaAllocator.init(s.gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const inputs = convertImageInputs(a, img_ptr, image_count) catch {
        setError("each NanoImageInput must set exactly one of source or bytes/bytes_len");
        return -1;
    };
    const budget: u32 = if (max_image_tokens != 0) max_image_tokens else vision_mod.default_max_image_tokens;
    var batch = enc.encodeInputs(a, inputs, budget) catch |err| {
        setErrorFmt("vision encode failed: {s}", .{@errorName(err)});
        return -1;
    };
    defer batch.deinit(s.gpa);

    const prompt = session_mod.expandImagePlaceholders(a, tok_ptr[0..prompt_len], batch.counts, batch.total_tokens, enc.imageTokenId()) catch |err| {
        setErrorFmt("image placeholder mismatch: {s}", .{@errorName(err)});
        return -1;
    };
    if (batch.uses_mrope) {
        s.loaded.engine.enableMrope() catch |err| {
            setErrorFmt("mrope enable failed: {s}", .{@errorName(err)});
            return -1;
        };
    }
    var vis_stream = batch.openStream(s.gpa, s.loaded.ctx, s.loaded.engine.batch) catch |err| {
        setErrorFmt("vision stream init failed: {s}", .{@errorName(err)});
        return -1;
    };
    defer vis_stream.deinit();
    return generateWithVision(s, prompt, &vis_stream, max_tokens, cb, user_data, out_stats);
}

pub export fn nano_generate_text(
    session: ?*NanoSession,
    system_prompt: ?[*:0]const u8,
    user_prompt: ?[*:0]const u8,
    raw_prompt: i32,
    max_tokens: u32,
    cb: NanoTokenCallback,
    user_data: ?*anyopaque,
    out_stats: ?*NanoStats,
) callconv(.c) c_int {
    clearError();
    if (out_stats) |st| st.* = .{};
    const s = session orelse {
        setError("session is null");
        return -1;
    };
    const tok = if (s.tok) |*t| t else {
        setError("session initialized with use_tokenizer=0");
        return -1;
    };
    const user_ptr = user_prompt orelse {
        setError("user_prompt is null");
        return -1;
    };
    const user_slice = std.mem.span(user_ptr);

    var arena = std.heap.ArenaAllocator.init(s.gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var prompt_text: []const u8 = user_slice;
    if (raw_prompt == 0) {
        const tmpl = s.template orelse {
            setErrorFmt("no native chat template for model_type \"{s}\"; pass raw_prompt=1", .{s.model_type});
            return -1;
        };
        var msgs: std.ArrayList(chat.Message) = .empty;
        if (system_prompt) |sp| {
            const sys_slice = std.mem.span(sp);
            if (sys_slice.len > 0) {
                var clean_sys: std.ArrayList(u8) = .empty;
                _ = tokenizer.appendLossy(a, &clean_sys, sys_slice, true) catch {
                    setError("out of memory sanitizing system_prompt");
                    return -1;
                };
                msgs.append(a, .{ .role = .system, .content = clean_sys.items }) catch {
                    setError("out of memory building messages");
                    return -1;
                };
            }
        }
        var clean_user: std.ArrayList(u8) = .empty;
        _ = tokenizer.appendLossy(a, &clean_user, user_slice, true) catch {
            setError("out of memory sanitizing user_prompt");
            return -1;
        };
        msgs.append(a, .{ .role = .user, .content = clean_user.items }) catch {
            setError("out of memory building messages");
            return -1;
        };
        prompt_text = tmpl.render(a, msgs.items, .{ .thinking = false, .generate = true }) catch |err| {
            setErrorFmt("chat template render failed: {s}", .{@errorName(err)});
            return -1;
        };
    }

    var ids: std.ArrayList(u32) = .empty;
    tok.encode(a, prompt_text, &ids) catch |err| {
        setErrorFmt("tokenize failed: {s}", .{@errorName(err)});
        return -1;
    };
    if (ids.items.len == 0) {
        setError("tokenized prompt is empty");
        return -1;
    }
    return nano_generate_tokens(s, ids.items.ptr, ids.items.len, max_tokens, cb, user_data, out_stats);
}

pub export fn nano_generate_multimodal(
    session: ?*NanoSession,
    system_prompt: ?[*:0]const u8,
    user_prompt: ?[*:0]const u8,
    images: ?[*]const NanoImageInput,
    image_count: usize,
    max_image_tokens: u32,
    max_tokens: u32,
    cb: NanoTokenCallback,
    user_data: ?*anyopaque,
    out_stats: ?*NanoStats,
) callconv(.c) c_int {
    if (image_count == 0) {
        return nano_generate_text(session, system_prompt, user_prompt, 0, max_tokens, cb, user_data, out_stats);
    }
    clearError();
    if (out_stats) |st| st.* = .{};
    const s = session orelse {
        setError("session is null");
        return -1;
    };
    if (s.loaded.engine.mongrel_kv_isolated) {
        setError("multimodal image generation is unsupported on MongrelKV-hydrated state (call nano_reset first)");
        return -1;
    }
    const tok = if (s.tok) |*t| t else {
        setError("session initialized with use_tokenizer=0");
        return -1;
    };
    const enc = if (s.vision) |*v| v else {
        setError("session does not have a vision encoder");
        return -1;
    };
    const img_ptr = images orelse {
        setError("images is null");
        return -1;
    };
    const user_slice: []const u8 = if (user_prompt) |up| std.mem.span(up) else "";

    var arena = std.heap.ArenaAllocator.init(s.gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const inputs = convertImageInputs(a, img_ptr, image_count) catch {
        setError("each NanoImageInput must set exactly one of source or bytes/bytes_len");
        return -1;
    };
    const budget: u32 = if (max_image_tokens != 0) max_image_tokens else vision_mod.default_max_image_tokens;
    var batch = enc.encodeInputs(a, inputs, budget) catch |err| {
        setErrorFmt("vision encode failed: {s}", .{@errorName(err)});
        return -1;
    };
    defer batch.deinit(s.gpa);

    var clean_sys_opt: ?[]const u8 = null;
    if (system_prompt) |sp| {
        const sys_slice = std.mem.span(sp);
        if (sys_slice.len > 0) {
            var clean_sys: std.ArrayList(u8) = .empty;
            _ = tokenizer.appendLossy(a, &clean_sys, sys_slice, true) catch {
                setError("out of memory sanitizing system_prompt");
                return -1;
            };
            clean_sys_opt = clean_sys.items;
        }
    }
    var clean_user: std.ArrayList(u8) = .empty;
    _ = tokenizer.appendLossy(a, &clean_user, user_slice, true) catch {
        setError("out of memory sanitizing user_prompt");
        return -1;
    };

    const prompt_text = if (s.loaded.engine.position == 0)
        (if (batch.uses_mrope)
            qwen4_moe.renderImageTurn(a, clean_sys_opt, clean_user.items, batch.counts, false)
        else
            inkling2_loop.renderImageTurn(a, clean_sys_opt, clean_user.items, batch.counts, false)) catch |err| {
            setErrorFmt("image chat template render failed: {s}", .{@errorName(err)});
            return -1;
        }
    else
        (if (batch.uses_mrope)
            qwen4_moe.renderImageNextTurn(a, true, clean_user.items, batch.counts, false)
        else
            inkling2_loop.renderImageNextTurn(a, true, clean_user.items, batch.counts)) catch |err| {
            setErrorFmt("image next-turn template render failed: {s}", .{@errorName(err)});
            return -1;
        };

    var ids: std.ArrayList(u32) = .empty;
    tok.encode(a, prompt_text, &ids) catch |err| {
        setErrorFmt("tokenize failed: {s}", .{@errorName(err)});
        return -1;
    };
    if (ids.items.len == 0) {
        setError("tokenized prompt is empty");
        return -1;
    }

    if (batch.uses_mrope) {
        s.loaded.engine.enableMrope() catch |err| {
            setErrorFmt("mrope enable failed: {s}", .{@errorName(err)});
            return -1;
        };
    }
    var vis_stream = batch.openStream(s.gpa, s.loaded.ctx, s.loaded.engine.batch) catch |err| {
        setErrorFmt("vision stream init failed: {s}", .{@errorName(err)});
        return -1;
    };
    defer vis_stream.deinit();
    return generateWithVision(s, ids.items, &vis_stream, max_tokens, cb, user_data, out_stats);
}

pub export fn nano_mongrel_kv_capabilities(
    session: ?*const NanoSession,
    out_caps: ?*NanoMongrelKvCapabilities,
) callconv(.c) c_int {
    clearError();
    const out = out_caps orelse {
        setError("out_caps is null");
        return -1;
    };
    out.* = .{};
    const s = session orelse {
        setError("session is null");
        return -1;
    };
    const caps = mongrelkv_hydrate.capabilities(&s.loaded.engine);
    const enabled = s.mongrel_kv_policy != null;
    out.enabled = if (enabled) 1 else 0;
    out.supports_mongrel_kv = if (caps.supports_mongrel_kv) 1 else 0;
    out.supports_hybrid = if (caps.supports_hybrid) 1 else 0;
    const fn_len = @min(caps.format.len, out.format.len - 1);
    @memcpy(out.format[0..fn_len], caps.format[0..fn_len]);
    out.format[fn_len] = 0;
    out.num_layers = caps.num_layers;
    out.attn_layer_count = @intCast(caps.attn_count);
    out.recr_layer_count = @intCast(caps.recr_count);
    for (0..caps.attn_count) |i| out.attn_layers[i] = caps.attn_layers[i];
    for (0..caps.recr_count) |i| out.recr_layers[i] = caps.recr_layers[i];
    return 0;
}

pub export fn nano_set_mongrel_kv_policy(
    session: ?*NanoSession,
    policy: ?*const NanoMongrelKvPolicy,
) callconv(.c) c_int {
    clearError();
    const s = session orelse {
        setError("session is null");
        return -1;
    };
    if (policy == null) {
        if (s.mongrel_kv_policy) |*old| old.deinit();
        s.mongrel_kv_policy = null;
        s.mongrel_kv_req_cache.invalidateAll();
        if (s.loaded.engine.mongrel_kv_gpu_cache) |ptr| {
            const gc: *mongrelkv_hydrate.GpuHydratedCache = @ptrCast(@alignCast(ptr));
            gc.invalidate();
        }
        return 0;
    }
    const p = policy.?;
    var arena = std.heap.ArenaAllocator.init(s.gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var dirs: []const []const u8 = &.{};
    if (p.allowed_dir_count > 0) {
        const ptrs = p.allowed_dirs orelse {
            setError("allowed_dirs is null with non-zero allowed_dir_count");
            return -1;
        };
        if (p.allowed_dir_count > 16) {
            setError("allowed_dir_count exceeds maximum (16)");
            return -1;
        }
        const slice = a.alloc([]const u8, p.allowed_dir_count) catch {
            setError("out of memory copying allowed_dirs");
            return -1;
        };
        for (0..p.allowed_dir_count) |i| {
            const cstr = ptrs[i] orelse {
                setError("allowed_dirs contains a null entry");
                return -1;
            };
            slice[i] = std.mem.span(cstr);
        }
        dirs = slice;
    }

    const flags: mongrelkv.LaunchFlags = .{
        .dirs = dirs,
        .hmac_key_file = if (p.hmac_key_file) |c| std.mem.span(c) else null,
        .system_prompt_sha256 = if (p.expected_system_prompt_sha256) |c| std.mem.span(c) else null,
        .base_fingerprint = if (p.expected_base_fingerprint) |c| std.mem.span(c) else null,
        .allow_inline = p.allow_inline_pages != 0,
    };

    const built = mongrelkv.host.buildLaunchConfig(s.gpa, flags) catch |err| {
        setErrorFmt("mongrelkv policy refused: {s}", .{@errorName(err)});
        return -1;
    };
    if (s.mongrel_kv_policy) |*old| old.deinit();
    s.mongrel_kv_policy = built;
    s.mongrel_kv_req_cache.invalidateAll();
    if (s.loaded.engine.mongrel_kv_gpu_cache) |ptr| {
        const gc: *mongrelkv_hydrate.GpuHydratedCache = @ptrCast(@alignCast(ptr));
        gc.invalidate();
    }
    return 0;
}

pub export fn nano_hydrate_mongrel_kv_page(
    session: ?*NanoSession,
    request: ?*const NanoMongrelKvRequest,
    out_position: ?*u32,
) callconv(.c) c_int {
    clearError();
    if (out_position) |op| op.* = 0;
    const s = session orelse {
        setError("session is null");
        return -1;
    };
    const r = request orelse {
        setError("request is null");
        return -1;
    };
    const prefix: []const u32 = if (r.prefix_len > 0) blk: {
        const ptr = r.prefix_tokens orelse {
            setError("prefix_tokens is null with non-zero prefix_len");
            return -1;
        };
        break :blk ptr[0..r.prefix_len];
    } else &.{};

    const direct: mongrelkv.DirectRequest = .{
        .page_path = if (r.page_path) |c| std.mem.span(c) else null,
        .page_b64 = if (r.page_b64) |c| std.mem.span(c) else null,
        .manifest_json = if (r.manifest_json) |c| std.mem.span(c) else null,
        .pos_offset = r.pos_offset,
        .tenant_id = if (r.tenant_id) |c| std.mem.span(c) else "",
        .expected_system_prompt_sha256 = if (r.expected_system_prompt_sha256) |c| std.mem.span(c) else null,
        .expected_base_fingerprint = if (r.expected_base_fingerprint) |c| std.mem.span(c) else null,
        .effective_system_prompt = if (r.system_prompt) |c| std.mem.span(c) else null,
        .enable_thinking = false,
        .has_media = false,
    };

    const engine = &s.loaded.engine;
    const policy_ptr: ?*const mongrelkv.LaunchConfig = if (s.mongrel_kv_policy) |*p| p else null;
    const gpu_cache = mongrelkv_hydrate.getOrAttachGpuCache(engine) catch {
        setError("out of memory initializing MongrelKV GPU cache");
        return -1;
    };
    const res = mongrelkv_hydrate.hydrateDirectCached(
        engine,
        s.gpa,
        &s.mongrel_kv_req_cache,
        gpu_cache,
        direct,
        policy_ptr,
        s.model_dir,
        prefix,
        false,
        s.draft,
        .{ .allow_prefix_reuse = true },
    );
    switch (res) {
        .ok => |outcome| {
            if (out_position) |op| op.* = outcome.hydrated_end;
            return 0;
        },
        .rejected => |rej| {
            setError(rej.msg);
            return -1;
        },
        .none => {
            setError("mongrelkv request requires page_path or page_b64");
            return -1;
        },
        .err => |err| {
            setErrorFmt("mongrelkv hydration failed: {s}", .{@errorName(err)});
            return -1;
        },
    }
}
