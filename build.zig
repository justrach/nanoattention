const std = @import("std");

const FireDeps = struct {
    options_mod: *std.Build.Module,
    resident_plan_mod: ?*std.Build.Module,
    objs: [4]std.Build.LazyPath,
    has_fire: bool,

    fn attach(self: @This(), mod: *std.Build.Module, b: *std.Build) void {
        mod.addCSourceFile(.{ .file = b.path("src/metal.m"), .flags = &.{ "-std=c11", "-fno-objc-arc" } });
        mod.linkFramework("Foundation", .{});
        mod.linkFramework("Metal", .{});
        mod.addImport("build_options", self.options_mod);
        if (self.has_fire) {
            mod.addImport("fire_resident_plan", self.resident_plan_mod.?);
            for (self.objs) |obj| mod.addObjectFile(obj);
        }
    }
};

fn compileFireSystem(
    b: *std.Build,
    firec: []const u8,
    symbol: []const u8,
    src_rel: []const u8,
    out_name: []const u8,
) std.Build.LazyPath {
    const cmd = b.addSystemCommand(&.{"python3"});
    cmd.addFileArg(b.path("tools/compile_fire.py"));
    cmd.addArgs(&.{ "system", "--firec" });
    cmd.addFileArg(b.graph.cwdRelativePath(firec));
    cmd.addArgs(&.{ "--symbol", symbol, "--src" });
    cmd.addFileArg(b.path(src_rel));
    cmd.addArg("--out");
    return cmd.addOutputFileArg(out_name);
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    if (target.result.os.tag != .macos or target.result.cpu.arch != .aarch64)
        @panic("Flint Metal currently requires Apple Silicon macOS");

    const firec_opt = b.option([]const u8, "firec", "Path to firec compiler binary");
    const fire_cli_opt = b.option([]const u8, "fire", "Path to fire CLI script (for zig-lib)");
    const fire_baseline = b.option(bool, "fire-baseline", "Compile baseline .fire kernels (pre-PRs)") orelse false;
    const has_fire = firec_opt != null;

    const options = b.addOptions();
    options.addOption(bool, "has_fire", has_fire);
    options.addOption(bool, "fire_baseline", fire_baseline);
    const options_mod = options.createModule();

    var fire_deps: FireDeps = .{
        .options_mod = options_mod,
        .resident_plan_mod = null,
        .objs = undefined,
        .has_fire = has_fire,
    };

    if (firec_opt) |firec| {
        const fire_cli = fire_cli_opt orelse @panic("Pass -Dfire=/path/to/fire alongside -Dfirec=...");
        const rp = b.addSystemCommand(&.{"python3"});
        rp.addFileArg(b.path("tools/compile_fire.py"));
        rp.addArgs(&.{ "zig-lib", "--fire" });
        rp.addFileArg(b.graph.cwdRelativePath(fire_cli));
        rp.addArg("--src");
        rp.addFileArg(b.path("fire/resident_plan.fire"));
        rp.addArg("--out-obj");
        const rp_obj = rp.addOutputFileArg("fire_resident_plan.o");
        rp.addArg("--out-zig");
        const rp_zig = rp.addOutputFileArg("fire_resident_plan.zig");

        const rp_mod = b.createModule(.{
            .root_source_file = rp_zig,
            .target = target,
            .optimize = optimize,
        });
        rp_mod.addObjectFile(rp_obj);
        fire_deps.resident_plan_mod = rp_mod;

        const greedy_src = if (fire_baseline) "fire/baseline/greedy_baseline.fire" else "fire/greedy.fire";
        const propose_src = if (fire_baseline) "fire/baseline/speculative_propose_baseline.fire" else "fire/speculative_propose.fire";
        const accept_src = if (fire_baseline) "fire/baseline/speculative_accept_baseline.fire" else "fire/speculative_accept.fire";
        const forward_src = if (fire_baseline) "fire/baseline/forward_baseline.fire" else "fire/forward.fire";

        fire_deps.objs = .{
            compileFireSystem(b, firec, "fire_greedy_f32", greedy_src, "fire_greedy.o"),
            compileFireSystem(b, firec, "fire_propose", propose_src, "fire_propose.o"),
            compileFireSystem(b, firec, "fire_accept", accept_src, "fire_accept.o"),
            compileFireSystem(b, firec, "fire_forward_token", forward_src, "fire_forward.o"),
        };
    }

    const module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    fire_deps.attach(module, b);

    const proofs = b.addSystemCommand(&.{"python3"});
    proofs.addFileArg(b.path("tools/check_resident_proofs.py"));
    b.step("proofs", "Build Lean proofs and check exact Zig/Metal plan bindings").dependOn(&proofs.step);

    const exe = b.addExecutable(.{ .name = "flint", .root_module = module });
    exe.step.dependOn(&proofs.step);
    b.installArtifact(exe);

    const bench_module = b.createModule(.{
        .root_source_file = b.path("src/benchmark.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    fire_deps.attach(bench_module, b);
    const bench = b.addExecutable(.{ .name = "flint-bench", .root_module = bench_module });
    bench.step.dependOn(&proofs.step);
    b.installArtifact(bench);

    const speculative_module = b.createModule(.{
        .root_source_file = b.path("src/speculative_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    fire_deps.attach(speculative_module, b);
    const speculative_bench = b.addExecutable(.{ .name = "flint-speculative-bench", .root_module = speculative_module });
    speculative_bench.step.dependOn(&proofs.step);
    b.installArtifact(speculative_bench);

    const fire_bench_module = b.createModule(.{
        .root_source_file = b.path("src/fire_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    fire_deps.attach(fire_bench_module, b);
    const fire_bench = b.addExecutable(.{ .name = "flint-fire-bench", .root_module = fire_bench_module });
    fire_bench.step.dependOn(&proofs.step);
    b.installArtifact(fire_bench);

    const tests = b.addTest(.{ .root_module = module });
    tests.step.dependOn(&proofs.step);
    const run_tests = b.addRunArtifact(tests);
    b.step("test", "Run checkpoint and headless Metal kernel tests").dependOn(&run_tests.step);

    const fire_test_step = b.step("fire-test", "Run Fire/Zig parity and headless Metal kernel tests (requires -Dfirec=... -Dfire=...)");
    if (has_fire) {
        fire_test_step.dependOn(&run_tests.step);
    } else {
        const fail = b.addSystemCommand(&.{ "sh", "-c", "echo 'Pass -Dfirec=/path/to/firec -Dfire=/path/to/fire to run fire-test' >&2; exit 1" });
        fire_test_step.dependOn(&fail.step);
    }

    const parity = b.addSystemCommand(&.{"python3"});
    parity.addFileArg(b.path("tools/verify.py"));
    parity.addArtifactArg(exe);
    const verify = b.step("verify", "Run unit tests and synthetic Flint Metal/NumPy parity (requires numpy)");
    verify.dependOn(&run_tests.step);
    verify.dependOn(&parity.step);

    const resident_one = b.addSystemCommand(&.{"python3"});
    resident_one.addFileArg(b.path("tools/verify.py"));
    resident_one.addArtifactArg(exe);
    resident_one.addArgs(&.{ "--resident-workers", "1" });
    resident_one.step.dependOn(&run_tests.step);
    const resident_four = b.addSystemCommand(&.{"python3"});
    resident_four.addFileArg(b.path("tools/verify.py"));
    resident_four.addArtifactArg(exe);
    resident_four.addArgs(&.{ "--resident-workers", "4" });
    resident_four.step.dependOn(&resident_one.step);
    b.step("verify-resident", "Check one-dispatch certified resident execution with one and four workers").dependOn(&resident_four.step);
}
