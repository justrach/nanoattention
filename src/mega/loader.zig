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
    return (store.find(name) catch return false) != null;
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

pub const ModelConfig = struct {
    bytes: []u8,
    model_type: []const u8,
    is_params: bool,
};

pub fn readModelConfig(a: std.mem.Allocator, directory: []const u8) !ModelConfig {
    const config_path = try std.fs.path.join(a, &.{ directory, "config.json" });
    defer a.free(config_path);
    const config = readFile(a, config_path) catch |err| {
        if (err != error.FileMappingFailed) return err;
        // Native Mistral 5 release checkpoints ship params.json (BF16 + explicit raw MXFP4).
        const params_path = try std.fs.path.join(a, &.{ directory, "params.json" });
        defer a.free(params_path);
        const params = try readFile(a, params_path);
        return .{ .bytes = params, .model_type = "mistral_large5", .is_params = true };
    };
    errdefer a.free(config);
    return .{
        .bytes = config,
        .model_type = try exec.modelType(a, config),
        .is_params = false,
    };
}

/// The program is also returned unbound by `buildProgram`, for `inspect`.
pub fn buildProgram(gpa: std.mem.Allocator, a: std.mem.Allocator, directory: []const u8, store: *const weights.Store, options: frontend.Options) !ir.Program {
    const cfg = try readModelConfig(a, directory);
    return frontend.build(gpa, cfg.model_type, cfg.bytes, .{ .context = store, .has = storeHas }, options);
}

pub fn load(gpa: std.mem.Allocator, a: std.mem.Allocator, directory: []const u8, knobs: Knobs, context: u32, options: frontend.Options) !*Loaded {
    return loadWithSlots(gpa, a, directory, knobs, context, options, 1);
}

pub fn loadWithSlots(gpa: std.mem.Allocator, a: std.mem.Allocator, directory: []const u8, knobs: Knobs, context: u32, options: frontend.Options, slots: u32) !*Loaded {
    const cfg = try readModelConfig(a, directory);
    const quant_group: u32 = if (cfg.is_params) 0 else try exec.quantGroup(a, cfg.bytes);
    const ctx = try gpu.openForModel(cfg.model_type);
    errdefer ctx.deinit();
    const store = try gpa.create(weights.Store);
    errdefer gpa.destroy(store);
    store.* = try weights.Store.init(a, ctx, directory, quant_group);
    errdefer store.deinit();
    const program = try gpa.create(ir.Program);
    errdefer gpa.destroy(program);
    program.* = try frontend.build(gpa, cfg.model_type, cfg.bytes, .{ .context = store, .has = storeHas }, options);
    errdefer program.deinit();
    const loaded = try gpa.create(Loaded);
    errdefer gpa.destroy(loaded);
    loaded.* = .{ .gpa = gpa, .ctx = ctx, .store = store, .program = program, .engine = undefined };
    loaded.engine = try exec.Engine.initWithSlots(gpa, program, ctx, store, knobs, context, slots);
    return loaded;
}
