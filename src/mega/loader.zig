//! Checkpoint directory -> Metal context, mapped weights, program and engine.
const std = @import("std");
const ir = @import("ir.zig");
const gpu = @import("gpu.zig");
const exec = @import("exec.zig");
const frontend = @import("frontend.zig");
const Knobs = @import("knobs.zig").Knobs;
const weights = @import("weights");
const metal = weights.metal;

pub fn readFile(a: std.mem.Allocator, path: []const u8) ![]u8 {
    const map = try metal.Mapping.open(a, path);
    defer map.deinit();
    return a.dupe(u8, map.bytes);
}

fn storeHas(context: *const anyopaque, name: []const u8) bool {
    const store: *const weights.Store = @ptrCast(@alignCast(context));
    return store.has(name);
}

fn wantStreamPle(model_type: []const u8, ctx: metal.Context, knobs: Knobs) bool {
    if (metal.is_cuda) return false;
    if (std.c.getenv("NANO_STREAM_PLE")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
    }
    if (knobs.stream_ple) return true;
    // Auto-enable on <= 36 GiB Macs (GPU memory budget < 34 GiB) for Qwen4-35B-A3B so 32 GB M2 Pro works out of the box.
    if (std.mem.eql(u8, model_type, "qwen4_moe")) {
        const budget = ctx.availableMemoryBytes();
        if (budget > 0 and budget < @as(u64, 34) * 1024 * 1024 * 1024) return true;
    }
    return false;
}

pub const Loaded = struct {
    gpa: std.mem.Allocator,
    ctx: metal.Context,
    store: *weights.Store,
    program: *ir.Program,
    engine: exec.Engine,

    pub fn deinit(self: *Loaded) void {
        self.engine.deinit();
        self.program.deinit();
        self.gpa.destroy(self.program);
        self.store.deinit();
        self.gpa.destroy(self.store);
        self.ctx.deinit();
    }
};

/// The program is also returned unbound by `buildProgram`, for `inspect`.
pub fn buildProgram(gpa: std.mem.Allocator, a: std.mem.Allocator, directory: []const u8, store: *const weights.Store, options: frontend.Options) !ir.Program {
    const config = try readFile(a, try std.fs.path.join(a, &.{ directory, "config.json" }));
    const model_type = try exec.modelType(a, config);
    return frontend.build(gpa, model_type, config, .{ .context = store, .has = storeHas }, options);
}

pub fn load(gpa: std.mem.Allocator, a: std.mem.Allocator, directory: []const u8, knobs: Knobs, context: u32, options: frontend.Options) !*Loaded {
    return loadWithSlots(gpa, a, directory, knobs, context, options, 1);
}

pub fn loadWithSlots(gpa: std.mem.Allocator, a: std.mem.Allocator, directory: []const u8, knobs: Knobs, context: u32, options: frontend.Options, slots: u32) !*Loaded {
    const config = try readFile(a, try std.fs.path.join(a, &.{ directory, "config.json" }));
    const model_type = try exec.modelType(a, config);
    const ctx = try gpu.openForModel(model_type);
    errdefer ctx.deinit();
    const store = try gpa.create(weights.Store);
    errdefer gpa.destroy(store);
    store.* = try weights.Store.initOpts(a, ctx, directory, try exec.quantGroup(a, config), .{ .stream_ple = wantStreamPle(model_type, ctx, knobs) });
    errdefer store.deinit();
    const program = try gpa.create(ir.Program);
    errdefer gpa.destroy(program);
    program.* = try buildProgram(gpa, a, directory, store, options);
    errdefer program.deinit();
    const loaded = try gpa.create(Loaded);
    errdefer gpa.destroy(loaded);
    loaded.* = .{ .gpa = gpa, .ctx = ctx, .store = store, .program = program, .engine = undefined };
    loaded.engine = try exec.Engine.initWithSlots(gpa, program, ctx, store, knobs, context, slots);
    return loaded;
}
