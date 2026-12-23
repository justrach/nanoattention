//! `nano-ideogram`: standalone Ideogram 4.6 dev inference, benchmarking, and parity CLI.
const std = @import("std");
const config = @import("config.zig");
const dit = @import("dit.zig");
const gpu = @import("gpu.zig");
const image = @import("image.zig");
const pipeline = @import("pipeline.zig");
const tokenizer_mod = @import("tokenizer.zig");
const vae = @import("vae.zig");
const weights = @import("weights.zig");

const usage =
    \\usage: nano-ideogram <command> [options]
    \\
    \\commands:
    \\  generate   --model DIR --prompt TEXT [--output out.png] [--width W] [--height H]
    \\             [--reference-image PATH ...] [--steps 12] [--mu 1.25] [--std 2.25]
    \\             [--alpha 0.25] [--seed 0] [--snapback | --no-snapback]
    \\             [--z0-file PATH] [--dump-dir DIR] [--tokens-file PATH]
    \\             [--llm-file PATH] [--min-image-side 256]
    \\  inspect    --model DIR
    \\  bench-dit  [--layers 34] [--width 1024] [--height 1024] [--steps 12]
    \\             [--text-tokens 64] [--ref-tokens 0] [--fp8] [--profile]
    \\  bench-vae  [--width 1024] [--height 1024] [--f32]
    \\  tokenize   --tokenizer PATH --prompt TEXT [--chat] [--add-gen-prompt] [--out-json PATH]
    \\  snapback   --output-img PATH --ref-img PATH --out PATH [--no-shade-match]
    \\
;

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len <= 1) return fail("{s}", .{usage});
    const cmd = args[1];
    const rest = args[2..];

    if (isHelp(cmd)) return print(init.io, "{s}", .{usage});
    if (std.mem.eql(u8, cmd, "generate")) return cmdGenerate(init, rest);
    if (std.mem.eql(u8, cmd, "inspect")) return cmdInspect(init, rest);
    if (std.mem.eql(u8, cmd, "bench-dit")) return cmdBenchDit(init, rest);
    if (std.mem.eql(u8, cmd, "bench-vae")) return cmdBenchVae(init, rest);
    if (std.mem.eql(u8, cmd, "tokenize")) return cmdTokenize(init, rest);
    if (std.mem.eql(u8, cmd, "snapback")) return cmdSnapback(init, rest);
    return fail("unknown command: {s}\n{s}", .{ cmd, usage });
}

fn cmdGenerate(init: std.process.Init, args: []const []const u8) !void {
    const gpa = init.gpa;
    var model_dir: ?[]const u8 = null;
    var prompt: ?[]const u8 = null;
    var output_path: []const u8 = "out.png";
    var ref_paths: std.ArrayList([]const u8) = .empty;
    defer ref_paths.deinit(gpa);
    var opts: pipeline.Options = .{};
    var pipe_cfg: config.PipelineConfig = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (isHelp(arg)) return print(init.io, "{s}", .{usage});
        if (std.mem.eql(u8, arg, "--model")) {
            model_dir = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--prompt")) {
            prompt = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--output")) {
            output_path = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--width")) {
            opts.width = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--height")) {
            opts.height = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--reference-image")) {
            try ref_paths.append(gpa, nextVal(args, &i, arg));
        } else if (std.mem.eql(u8, arg, "--steps")) {
            opts.num_steps = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--mu")) {
            opts.mu = parseF64(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--std")) {
            opts.std = parseF64(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--alpha")) {
            opts.alpha = parseF64(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--seed")) {
            opts.seed = parseU64(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--snapback")) {
            opts.snapback = true;
        } else if (std.mem.eql(u8, arg, "--no-snapback")) {
            opts.snapback = false;
        } else if (std.mem.eql(u8, arg, "--z0-file")) {
            opts.z0_file = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--dump-dir")) {
            opts.dump_dir = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--tokens-file")) {
            opts.override_tokens_file = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--llm-file")) {
            opts.override_llm_file = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--min-image-side")) {
            pipe_cfg.min_image_side = parseU32(nextVal(args, &i, arg), arg);
        } else {
            return fail("generate: unknown flag '{s}'\n{s}", .{ arg, usage });
        }
    }

    if (pipe_cfg.min_image_side == 0) {
        return fail("generate: --min-image-side must be > 0\n", .{});
    }
    if (!std.math.isFinite(opts.mu) or !std.math.isFinite(opts.std) or !std.math.isFinite(opts.alpha) or opts.std <= 0.0) {
        return fail("generate: --mu/--std/--alpha must be finite and --std must be > 0\n", .{});
    }

    const mdir = model_dir orelse return fail("generate: --model is required\n", .{});
    const pr = prompt orelse return fail("generate: --prompt is required\n", .{});
    if (opts.dump_dir) |dd| {
        std.Io.Dir.cwd().createDirPath(init.io, dd) catch |err|
            return fail("generate: cannot create --dump-dir '{s}': {s}\n", .{ dd, @errorName(err) });
    }

    var refs: std.ArrayList(image.ImageRGB) = .empty;
    defer {
        for (refs.items) |*r| r.deinit(gpa);
        refs.deinit(gpa);
    }
    for (ref_paths.items) |rp| {
        const img = image.loadRgb(gpa, rp) catch |err|
            return fail("generate: failed to load reference image '{s}': {s}\n", .{ rp, @errorName(err) });
        try refs.append(gpa, img);
    }

    const ctx = try gpu.open();
    defer ctx.deinit();

    var pipe = try pipeline.Ideogram4_6Pipeline.load(gpa, ctx, mdir, pipe_cfg);
    defer pipe.deinit();

    var res = try pipe.generate(gpa, pr, refs.items, opts);
    defer res.deinit(gpa);

    try image.savePng(gpa, output_path, res.image);
    try print(init.io, "saved {s} ({d}x{d})\n", .{ output_path, res.image.width, res.image.height });
}

fn cmdInspect(init: std.process.Init, args: []const []const u8) !void {
    const gpa = init.gpa;
    var model_dir: ?[]const u8 = null;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (isHelp(arg)) return print(init.io, "{s}", .{usage});
        if (std.mem.eql(u8, arg, "--model")) {
            model_dir = nextVal(args, &i, arg);
        } else {
            return fail("inspect: unknown flag '{s}'\n{s}", .{ arg, usage });
        }
    }
    const mdir = model_dir orelse return fail("inspect: --model is required\n", .{});

    const ctx = try gpu.open();
    defer ctx.deinit();
    defer gpu.finish(ctx) catch {};

    const backend = if (gpu.useM4(ctx)) "Metal 4 NAX" else "Metal 3.2";
    try print(init.io, "gpu: {s} | backend={s} | m4={} mpp_mode={d} apple10={}\n", .{
        ctx.deviceName(), backend, gpu.isMetal4(ctx), gpu.mppMode(ctx), gpu.isApple10(ctx),
    });

    const dit_dir = try std.fs.path.join(gpa, &.{ mdir, "transformer" });
    defer gpa.free(dit_dir);
    const vae_dir = try std.fs.path.join(gpa, &.{ mdir, "vae" });
    defer gpa.free(vae_dir);
    const text_dir = try std.fs.path.join(gpa, &.{ mdir, "text_encoder" });
    defer gpa.free(text_dir);

    const dit_cfg = try loadJsonConfig(config.Ideogram4_6Config, gpa, dit_dir, config.parseTransformerConfig);
    const vae_cfg = try loadJsonConfig(config.AutoEncoderParams, gpa, vae_dir, config.parseAutoEncoderConfig);
    const text_cfg = try loadJsonConfig(config.Qwen3VLTextConfig, gpa, text_dir, config.parseQwen3VLTextConfig);

    var dit_store = try weights.Store.openIndexedOrSingle(
        gpa,
        ctx,
        dit_dir,
        "diffusion_pytorch_model.safetensors.index.json",
        "diffusion_pytorch_model.safetensors",
    );
    defer dit_store.deinit();
    var vae_store = try weights.Store.openIndexedOrSingle(
        gpa,
        ctx,
        vae_dir,
        "diffusion_pytorch_model.safetensors.index.json",
        "diffusion_pytorch_model.safetensors",
    );
    defer vae_store.deinit();
    var text_store = try weights.Store.openIndexedOrSingle(
        gpa,
        ctx,
        text_dir,
        "model.safetensors.index.json",
        "model.safetensors",
    );
    defer text_store.deinit();

    const dit_stats = inspectStore(&dit_store);
    const vae_stats = inspectStore(&vae_store);
    const text_stats = inspectStore(&text_store);

    try print(
        init.io,
        "transformer: layers={d} emb={d} heads={d} inter={d} llm_dim={d} | shards={d} tensors={d} size={d}MB | f32={d} f16={d} bf16={d} fp8={d} other={d} | split_qkv={}\n",
        .{
            dit_cfg.num_layers,
            dit_cfg.emb_dim,
            dit_cfg.num_heads,
            dit_cfg.intermediate_size,
            dit_cfg.llm_features_dim,
            dit_store.shards.items.len,
            dit_stats.count,
            dit_store.total_bytes >> 20,
            dit_stats.f32_n,
            dit_stats.f16_n,
            dit_stats.bf16_n,
            dit_stats.fp8_n,
            dit_stats.other_n,
            dit_stats.split_qkv,
        },
    );
    try print(
        init.io,
        "vae: ch={d} z={d} mult={d},{d},{d},{d} res_blocks={d} | shards={d} tensors={d} size={d}MB | f32={d} f16={d} bf16={d} fp8={d} other={d} | diffusers_vae={}\n",
        .{
            vae_cfg.ch,
            vae_cfg.z_channels,
            vae_cfg.ch_mult[0],
            vae_cfg.ch_mult[1],
            vae_cfg.ch_mult[2],
            vae_cfg.ch_mult[3],
            vae_cfg.num_res_blocks,
            vae_store.shards.items.len,
            vae_stats.count,
            vae_store.total_bytes >> 20,
            vae_stats.f32_n,
            vae_stats.f16_n,
            vae_stats.bf16_n,
            vae_stats.fp8_n,
            vae_stats.other_n,
            vae_stats.diffusers_vae,
        },
    );
    try print(
        init.io,
        "text_encoder: layers={d} hidden={d} heads={d}/{d} head_dim={d} inter={d} vocab={d} | shards={d} tensors={d} size={d}MB | f32={d} f16={d} bf16={d} fp8={d} other={d}\n",
        .{
            text_cfg.num_hidden_layers,
            text_cfg.hidden_size,
            text_cfg.num_attention_heads,
            text_cfg.num_key_value_heads,
            text_cfg.head_dim,
            text_cfg.intermediate_size,
            text_cfg.vocab_size,
            text_store.shards.items.len,
            text_stats.count,
            text_store.total_bytes >> 20,
            text_stats.f32_n,
            text_stats.f16_n,
            text_stats.bf16_n,
            text_stats.fp8_n,
            text_stats.other_n,
        },
    );
}

fn cmdBenchDit(init: std.process.Init, args: []const []const u8) !void {
    const gpa = init.gpa;
    var layers: u32 = 34;
    var width: u32 = 1024;
    var height: u32 = 1024;
    var steps: u32 = 12;
    var text_tokens: u32 = 64;
    var ref_tokens: u32 = 0;
    var fp8 = false;
    var profile = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (isHelp(arg)) return print(init.io, "{s}", .{usage});
        if (std.mem.eql(u8, arg, "--layers")) {
            layers = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--width")) {
            width = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--height")) {
            height = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--steps")) {
            steps = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--text-tokens")) {
            text_tokens = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--ref-tokens")) {
            ref_tokens = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--fp8")) {
            fp8 = true;
        } else if (std.mem.eql(u8, arg, "--profile")) {
            profile = true;
        } else {
            return fail("bench-dit: unknown flag '{s}'\n{s}", .{ arg, usage });
        }
    }

    if (layers == 0 or steps == 0 or width == 0 or height == 0) {
        return fail("bench-dit: layers, steps, width, height must be > 0\n", .{});
    }
    if (width % 16 != 0 or height % 16 != 0) {
        return fail("bench-dit: width and height must be multiples of 16\n", .{});
    }

    const num_img: u32 = std.math.mul(u32, width / 16, height / 16) catch
        return fail("bench-dit: image grid dimensions overflow u32\n", .{});
    const cond_len: u32 = std.math.add(u32, text_tokens, ref_tokens) catch
        return fail("bench-dit: text_tokens + ref_tokens overflows u32\n", .{});
    const seq_len: u32 = std.math.add(u32, cond_len, num_img) catch
        return fail("bench-dit: sequence length overflows u32\n", .{});

    const ctx = try gpu.open();
    defer ctx.deinit();

    var cfg: config.Ideogram4_6Config = .{};
    cfg.num_layers = layers;
    try cfg.validate();

    var model = try dit.Ideogram4_6Transformer.initSynthetic(gpa, ctx, cfg, fp8);
    defer {
        gpu.finish(ctx) catch {};
        model.deinit();
    }

    var ws = try model.createWorkspace(ctx, seq_len);
    defer ws.deinit();

    const llm_bytes = try std.math.mul(usize, try std.math.mul(usize, seq_len, cfg.llm_features_dim), 4);
    const x_bytes = try std.math.mul(usize, try std.math.mul(usize, seq_len, cfg.in_channels), 4);
    const has_refs = ref_tokens > 0;
    const ref_bytes: usize = if (has_refs)
        try std.math.mul(usize, try std.math.mul(usize, seq_len, cfg.ref_in_channels), 4)
    else
        16;
    const pos_bytes = try std.math.mul(usize, seq_len, 3 * @sizeOf(i32));
    const ind_bytes = try std.math.mul(usize, seq_len, @sizeOf(i32));

    const llm_buf = try ctx.allocBytes(llm_bytes);
    defer llm_buf.deinit();
    const x_buf = try ctx.allocBytes(x_bytes);
    defer x_buf.deinit();
    const ref_buf = try ctx.allocBytes(ref_bytes);
    defer ref_buf.deinit();
    const pos_buf = try ctx.allocBytes(pos_bytes);
    defer pos_buf.deinit();
    const ind_buf = try ctx.allocBytes(ind_bytes);
    defer ind_buf.deinit();
    const out_buf = try ctx.allocBytes(x_bytes);
    defer out_buf.deinit();
    defer gpu.finish(ctx) catch {};

    try llm_buf.zero(ctx);
    try x_buf.zero(ctx);
    try ref_buf.zero(ctx);

    const pos_ids = pos_buf.structs(i32);
    const ind = ind_buf.structs(i32);
    for (0..text_tokens) |idx| {
        const p: i32 = @intCast(idx);
        pos_ids[idx * 3 + 0] = p;
        pos_ids[idx * 3 + 1] = p;
        pos_ids[idx * 3 + 2] = p;
        ind[idx] = config.LLM_TOKEN_INDICATOR;
    }
    for (text_tokens..cond_len) |idx| {
        const p: i32 = @intCast(idx);
        pos_ids[idx * 3 + 0] = @intCast(text_tokens);
        pos_ids[idx * 3 + 1] = p;
        pos_ids[idx * 3 + 2] = p;
        ind[idx] = config.INPUT_IMAGE_LATENT_INDICATOR;
    }
    const gw: u32 = width / 16;
    for (0..num_img) |idx| {
        const h: i32 = @intCast(idx / gw);
        const w: i32 = @intCast(idx % gw);
        const row = cond_len + idx;
        pos_ids[row * 3 + 0] = config.IMAGE_POSITION_OFFSET;
        pos_ids[row * 3 + 1] = config.IMAGE_POSITION_OFFSET + h;
        pos_ids[row * 3 + 2] = config.IMAGE_POSITION_OFFSET + w;
        ind[row] = config.OUTPUT_IMAGE_INDICATOR;
    }

    const fwd_in: dit.ForwardInputs = .{
        .x_buf = x_buf,
        .llm_buf = llm_buf,
        .ref_buf = if (has_refs) ref_buf else null,
        .ind_buf = ind_buf,
        .pos_buf = pos_buf,
        .out_f32_buf = out_buf,
        .seq_len = seq_len,
        .t_val = 0.5,
        .has_refs = has_refs,
        .text_rows = text_tokens,
    };

    // Warmup.
    try model.forward(ctx, &ws, fwd_in);
    try gpu.finish(ctx);

    if (profile) {
        const prof = try model.forwardProfile(ctx, &ws, fwd_in);
        try gpu.finish(ctx);
        try print(
            init.io,
            "bench-dit profile: pack={d:.2}ms cond={d:.2}ms qkv={d:.2}ms attn={d:.2}ms mlp={d:.2}ms final={d:.2}ms total={d:.2}ms\n",
            .{ prof.pack_ms, prof.cond_ms, prof.qkv_ms, prof.attn_ms, prof.mlp_ms, prof.final_ms, prof.total_ms },
        );
    }

    const img_elems: u32 = std.math.mul(u32, num_img, cfg.in_channels) catch
        return fail("bench-dit: image element count overflows u32\n", .{});
    const cond_z_bytes: usize = @as(usize, cond_len) * @as(usize, cfg.in_channels) * 4;
    const step_groups: usize = (@as(usize, img_elems) + 255) / 256;

    const t0 = pipeline.monoMs();
    for (0..steps) |s| {
        var step_in = fwd_in;
        step_in.t_val = 1.0 - @as(f32, @floatFromInt(s)) / @as(f32, @floatFromInt(steps));
        step_in.reuse_cond = s > 0;
        try model.forward(ctx, &ws, step_in);
        const ep: gpu.IdParams = .{ .a_off = cond_z_bytes, .b_off = cond_z_bytes, .m = img_elems, .scale = -0.05, .flags = 0 };
        try gpu.dispatchGroups(ctx, "id_euler_step", &.{ x_buf, out_buf }, &ep, step_groups, 256);
    }
    try gpu.finish(ctx);
    const total_ms = pipeline.monoMs() - t0;
    const ms_per_step = total_ms / @as(f64, @floatFromInt(steps));

    // Approximate active FLOPs/step: active input projections + L*(QKV+O+SwiGLU+Attn) + final_proj.
    const sf: f64 = @floatFromInt(seq_len);
    const ef: f64 = @floatFromInt(cfg.emb_dim);
    const inter: f64 = @floatFromInt(cfg.intermediate_size);
    const lf: f64 = @floatFromInt(layers);
    const in_proj_flops = 2.0 * (@as(f64, @floatFromInt(num_img)) * @as(f64, @floatFromInt(cfg.in_channels)) * ef +
        @as(f64, @floatFromInt(text_tokens)) * @as(f64, @floatFromInt(cfg.llm_features_dim)) * ef +
        @as(f64, @floatFromInt(ref_tokens)) * @as(f64, @floatFromInt(cfg.ref_in_channels)) * ef);
    const layer_lin_flops = 2.0 * sf * (4.0 * ef * ef + 3.0 * ef * inter);
    const layer_attn_flops = 4.0 * sf * sf * ef;
    const out_proj_flops = 2.0 * sf * ef * @as(f64, @floatFromInt(cfg.in_channels));
    const flops_per_step = in_proj_flops + lf * (layer_lin_flops + layer_attn_flops) + out_proj_flops;
    const tflops = (flops_per_step / (ms_per_step / 1000.0)) / 1e12;

    const backend = if (gpu.useM4(ctx)) "M4 NAX" else "M3.2";
    try print(
        init.io,
        "bench-dit: gpu={s} backend={s} weight={s} layers={d} {d}x{d} seq={d} (text={d} ref={d} img={d}) steps={d} | {d:.2} ms/step | {d:.3} s total | est {d:.2} TFLOP/s ({d:.2} TFLOP/step: active_proj + L*(QKV+O+SwiGLU+4*S^2*D) + out_proj)\n",
        .{
            ctx.deviceName(),
            backend,
            if (fp8) "fp8" else "bf16",
            layers,
            width,
            height,
            seq_len,
            text_tokens,
            ref_tokens,
            num_img,
            steps,
            ms_per_step,
            total_ms / 1000.0,
            tflops,
            flops_per_step / 1e12,
        },
    );
}

fn cmdBenchVae(init: std.process.Init, args: []const []const u8) !void {
    const gpa = init.gpa;
    var width: u32 = 1024;
    var height: u32 = 1024;
    var f32_mode = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (isHelp(arg)) return print(init.io, "{s}", .{usage});
        if (std.mem.eql(u8, arg, "--width")) {
            width = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--height")) {
            height = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--f32")) {
            f32_mode = true;
        } else {
            return fail("bench-vae: unknown flag '{s}'\n{s}", .{ arg, usage });
        }
    }
    if (width == 0 or height == 0 or width % 16 != 0 or height % 16 != 0) {
        return fail("bench-vae: width and height must be positive multiples of 16\n", .{});
    }

    const ctx = try gpu.open();
    defer ctx.deinit();

    const cfg: config.AutoEncoderParams = .{};
    var model = try vae.Flux2VAE.initSynthetic(gpa, ctx, cfg, !f32_mode);
    defer {
        gpu.finish(ctx) catch {};
        model.deinit();
    }

    const grid_h = height / 16;
    const grid_w = width / 16;
    const z_bytes = try std.math.mul(usize, try std.math.mul(usize, grid_h, grid_w), 128 * 4);
    const z_buf = try ctx.allocBytes(z_bytes);
    defer z_buf.deinit();
    try z_buf.zero(ctx);

    const rgb_len = try std.math.mul(usize, try std.math.mul(usize, width, height), 3);
    const rgb = try gpa.alloc(u8, rgb_len);
    defer gpa.free(rgb);

    // Warmup + timed decode.
    try model.decode(ctx, z_buf, 0, grid_h, grid_w, rgb);
    try gpu.finish(ctx);

    const t0 = pipeline.monoMs();
    try model.decode(ctx, z_buf, 0, grid_h, grid_w, rgb);
    try gpu.finish(ctx);
    const decode_ms = pipeline.monoMs() - t0;

    const backend = if (gpu.useM4(ctx)) "M4 NAX" else "M3.2";
    try print(init.io, "bench-vae: gpu={s} backend={s} dtype={s} {d}x{d} | decode={d:.2} ms\n", .{
        ctx.deviceName(), backend, if (f32_mode) "f32" else "bf16", width, height, decode_ms,
    });
}

fn cmdTokenize(init: std.process.Init, args: []const []const u8) !void {
    const gpa = init.gpa;
    var tok_path: ?[]const u8 = null;
    var prompt: ?[]const u8 = null;
    var out_json: ?[]const u8 = null;
    var chat = false;
    var add_gen_prompt = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (isHelp(arg)) return print(init.io, "{s}", .{usage});
        if (std.mem.eql(u8, arg, "--tokenizer")) {
            tok_path = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--prompt")) {
            prompt = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--chat")) {
            chat = true;
        } else if (std.mem.eql(u8, arg, "--add-gen-prompt")) {
            add_gen_prompt = true;
            chat = true;
        } else if (std.mem.eql(u8, arg, "--out-json")) {
            out_json = nextVal(args, &i, arg);
        } else {
            return fail("tokenize: unknown flag '{s}'\n{s}", .{ arg, usage });
        }
    }

    const tp = tok_path orelse return fail("tokenize: --tokenizer is required\n", .{});
    const pr = prompt orelse return fail("tokenize: --prompt is required\n", .{});

    const tok_bytes = std.Io.Dir.cwd().readFileAlloc(init.io, tp, gpa, .limited(64 << 20)) catch |err|
        return fail("tokenize: cannot read '{s}': {s}\n", .{ tp, @errorName(err) });
    defer gpa.free(tok_bytes);

    var tok = try tokenizer_mod.Tokenizer.init(gpa, tok_bytes);
    defer tok.deinit();

    const ids = if (chat)
        try tok.encodeChatPrompt(gpa, pr, add_gen_prompt)
    else
        try tok.encode(gpa, pr);
    defer gpa.free(ids);

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try out.append(gpa, '[');
    for (ids, 0..) |id, idx| {
        if (idx > 0) try out.append(gpa, ',');
        const seg = try std.fmt.allocPrint(gpa, "{d}", .{id});
        defer gpa.free(seg);
        try out.appendSlice(gpa, seg);
    }
    try out.appendSlice(gpa, "]\n");

    if (out_json) |op| {
        try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = op, .data = out.items });
    } else {
        try print(init.io, "{s}", .{out.items});
    }
}

fn cmdSnapback(init: std.process.Init, args: []const []const u8) !void {
    const gpa = init.gpa;
    var out_img_path: ?[]const u8 = null;
    var ref_img_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var shade_match = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (isHelp(arg)) return print(init.io, "{s}", .{usage});
        if (std.mem.eql(u8, arg, "--output-img")) {
            out_img_path = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--ref-img")) {
            ref_img_path = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--out")) {
            out_path = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--no-shade-match")) {
            shade_match = false;
        } else {
            return fail("snapback: unknown flag '{s}'\n{s}", .{ arg, usage });
        }
    }

    const op = out_img_path orelse return fail("snapback: --output-img is required\n", .{});
    const rp = ref_img_path orelse return fail("snapback: --ref-img is required\n", .{});
    const dst = out_path orelse return fail("snapback: --out is required\n", .{});

    var out_img = try image.loadRgb(gpa, op);
    defer out_img.deinit(gpa);
    var ref_img = try image.loadRgb(gpa, rp);
    defer ref_img.deinit(gpa);

    var snapped = try image.diffSnapback(gpa, out_img, ref_img, null, .{ .shade_match = shade_match });
    defer snapped.deinit(gpa);

    try image.savePng(gpa, dst, snapped);
}

const StoreStats = struct {
    count: usize = 0,
    f32_n: usize = 0,
    f16_n: usize = 0,
    bf16_n: usize = 0,
    fp8_n: usize = 0,
    other_n: usize = 0,
    split_qkv: bool = false,
    diffusers_vae: bool = false,
};

fn inspectStore(store: *const weights.Store) StoreStats {
    var st_info: StoreStats = .{};
    var it = store.index.iterator();
    while (it.next()) |entry| {
        st_info.count += 1;
        const name = entry.key_ptr.*;
        if (std.mem.indexOf(u8, name, ".to_q.weight") != null or
            std.mem.indexOf(u8, name, ".to_k.weight") != null or
            std.mem.indexOf(u8, name, ".to_v.weight") != null)
        {
            st_info.split_qkv = true;
        }
        if (std.mem.indexOf(u8, name, "up_blocks.") != null or
            std.mem.indexOf(u8, name, "down_blocks.") != null or
            std.mem.indexOf(u8, name, "mid_block.") != null)
        {
            st_info.diffusers_vae = true;
        }
        switch (entry.value_ptr.tensor.dtype) {
            .f32 => st_info.f32_n += 1,
            .f16 => st_info.f16_n += 1,
            .bf16 => st_info.bf16_n += 1,
            .f8_e4m3 => st_info.fp8_n += 1,
            else => st_info.other_n += 1,
        }
    }
    return st_info;
}

fn loadJsonConfig(
    comptime T: type,
    gpa: std.mem.Allocator,
    dir: []const u8,
    comptime parse_fn: anytype,
) !T {
    const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(cfg_path);
    const map = try weights.metal.Mapping.open(gpa, cfg_path);
    defer map.deinit();
    return try parse_fn(gpa, map.bytes);
}

fn nextVal(args: []const []const u8, i: *usize, flag: []const u8) []const u8 {
    if (i.* + 1 >= args.len) {
        std.debug.print("missing value for {s}\n", .{flag});
        std.process.exit(2);
    }
    i.* += 1;
    return args[i.*];
}

fn parseU32(s: []const u8, flag: []const u8) u32 {
    return std.fmt.parseInt(u32, s, 10) catch {
        std.debug.print("invalid u32 for {s}: '{s}'\n", .{ flag, s });
        std.process.exit(2);
    };
}

fn parseU64(s: []const u8, flag: []const u8) u64 {
    return std.fmt.parseInt(u64, s, 10) catch {
        std.debug.print("invalid u64 for {s}: '{s}'\n", .{ flag, s });
        std.process.exit(2);
    };
}

fn parseF64(s: []const u8, flag: []const u8) f64 {
    return std.fmt.parseFloat(f64, s) catch {
        std.debug.print("invalid float for {s}: '{s}'\n", .{ flag, s });
        std.process.exit(2);
    };
}

fn isHelp(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h");
}

fn print(io: std.Io, comptime fmt: []const u8, args: anytype) !void {
    var buf: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writerStreaming(io, &buf);
    try out.interface.print(fmt, args);
    try out.interface.flush();
}

fn fail(comptime fmt: []const u8, args: anytype) void {
    std.debug.print(fmt, args);
    std.process.exit(2);
}
