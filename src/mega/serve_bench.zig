//! Multi-slot continuous-batching & long-context serving benchmark (`nano serve-bench`).
const std = @import("std");
const exec = @import("exec.zig");
const loader = @import("loader.zig");
const io = @import("io.zig");
const knobs_mod = @import("knobs.zig");
const Knobs = knobs_mod.Knobs;
const metal = @import("weights").metal;
const presets = @import("presets.zig");

const qwen4_cuda_preset = presets.qwen4_cuda;

fn makeStream(a: std.mem.Allocator, n: usize, vocab: u32, seed: u64) ![]u32 {
    const out = try a.alloc(u32, n);
    var state: u64 = seed;
    const span = @min(vocab, 100_000);
    for (out) |*t| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        t.* = @intCast((state >> 33) % span);
    }
    return out;
}

fn parseKvDTypeName(s: []const u8) !u32 {
    if (std.mem.eql(u8, s, "f32") or std.mem.eql(u8, s, "fp32") or std.mem.eql(u8, s, "0")) return 0;
    if (std.mem.eql(u8, s, "bf16") or std.mem.eql(u8, s, "1")) return 1;
    if (std.mem.eql(u8, s, "fp8") or std.mem.eql(u8, s, "2")) return 2;
    if (std.mem.eql(u8, s, "nvfp4") or std.mem.eql(u8, s, "fp4") or std.mem.eql(u8, s, "3")) return 3;
    return error.InvalidKvDType;
}

fn kvDTypeName(mode: u32) []const u8 {
    return switch (mode) {
        0 => "f32",
        1 => "bf16",
        2 => "fp8",
        3 => "nvfp4",
        else => "unknown",
    };
}

fn parseGdnDTypeName(s: []const u8) !u32 {
    if (std.mem.eql(u8, s, "f32") or std.mem.eql(u8, s, "fp32") or std.mem.eql(u8, s, "0")) return 0;
    if (std.mem.eql(u8, s, "f16") or std.mem.eql(u8, s, "fp16") or std.mem.eql(u8, s, "1")) return 1;
    return error.InvalidGdnDType;
}

fn gdnDTypeName(mode: u32) []const u8 {
    return switch (mode) {
        0 => "f32",
        1 => "f16",
        else => "unknown",
    };
}

fn runSingleSlotRef(
    gpa: std.mem.Allocator,
    a: std.mem.Allocator,
    directory: []const u8,
    knobs: Knobs,
    context: u32,
    prompt: []const u32,
    gen_out: []u32,
) !void {
    const loaded = try loader.loadWithSlots(gpa, a, directory, knobs, context, .{}, 1);
    defer {
        loaded.deinit();
        gpa.destroy(loaded);
    }
    const eng = &loaded.engine;
    var tok: [1]u32 = .{0};
    var pos: [1]u32 = .{0};
    for (prompt, 0..) |pt, t| {
        tok[0] = pt;
        pos[0] = @intCast(t);
        try eng.forwardSlots(&tok, &pos);
    }
    var cur_tok = try eng.next(0);
    for (gen_out, 0..) |*dst, step| {
        dst.* = cur_tok;
        if (step + 1 == gen_out.len) break;
        tok[0] = cur_tok;
        pos[0] = @intCast(prompt.len + step);
        try eng.forwardSlots(&tok, &pos);
        cur_tok = try eng.next(0);
    }
}

pub fn run(gpa: std.mem.Allocator, a: std.mem.Allocator, argv: []const []const u8) !void {
    if (argv.len == 0) return error.MissingCheckpoint;
    const directory = argv[0];

    var knobs_path: ?[]const u8 = null;
    var knob_flags: std.ArrayList([]const u8) = .empty;
    var slots: u32 = 32;
    var context: u32 = 4096;
    var batch_override: ?u32 = null;
    var kv_dtype_opt: ?u32 = null;
    var gdn_dtype_opt: ?u32 = null;
    var prompt_tokens: u32 = 64;
    var decode_tokens: u32 = 128;
    var warmup_tokens: u32 = 4;
    var seed_context: u32 = 0;
    var check_parity: bool = false;
    var simulate_clients: u32 = 0;
    var client_decode_tokens: u32 = 128;

    var idx: usize = 1;
    while (idx < argv.len) {
        const flag = argv[idx];
        idx += 1;
        if (idx >= argv.len) return error.MissingFlagValue;
        const val = argv[idx];
        idx += 1;
        if (std.mem.eql(u8, flag, "--knobs")) {
            knobs_path = val;
        } else if (std.mem.eql(u8, flag, "--knob")) {
            try knob_flags.append(a, val);
        } else if (std.mem.eql(u8, flag, "--slots")) {
            slots = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--context")) {
            context = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--batch")) {
            batch_override = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--kv-dtype")) {
            kv_dtype_opt = try parseKvDTypeName(val);
        } else if (std.mem.eql(u8, flag, "--gdn-dtype")) {
            gdn_dtype_opt = try parseGdnDTypeName(val);
        } else if (std.mem.eql(u8, flag, "--prompt-tokens")) {
            prompt_tokens = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--decode-tokens")) {
            decode_tokens = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--warmup-tokens")) {
            warmup_tokens = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--seed-context")) {
            seed_context = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--check-parity")) {
            check_parity = (try std.fmt.parseInt(u32, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--simulate-clients")) {
            simulate_clients = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, flag, "--client-decode-tokens")) {
            client_decode_tokens = try std.fmt.parseInt(u32, val, 10);
        } else {
            std.debug.print("serve-bench: unknown flag {s}\n", .{flag});
            return error.UnknownFlag;
        }
    }

    var knobs: Knobs = if (knobs_path) |kp|
        try Knobs.parseJson(a, try loader.readFile(a, kp))
    else if (metal.is_cuda)
        try Knobs.parseJson(a, qwen4_cuda_preset)
    else
        .{};

    for (knob_flags.items) |kf| {
        const eq = std.mem.indexOfScalar(u8, kf, '=') orelse return error.InvalidKnob;
        try knobs.set(kf[0..eq], kf[eq + 1 ..]);
    }
    if (kv_dtype_opt) |dt| {
        knobs.kv_dtype = dt;
    } else if (knobs.kv_dtype == 0) {
        knobs.kv_dtype = 1; // Default serve-bench to BF16 KV cache
    }
    if (gdn_dtype_opt) |gd| {
        knobs.gdn_dtype = gd;
    }
    if (batch_override) |b| {
        knobs.batch = b;
    } else if (seed_context > 0) {
        knobs.batch = @max(slots, 8);
    }
    knobs.d2_gate = false;
    try knobs.validate();

    if (slots == 0 or slots > context) return error.InvalidContextLength;
    if (prompt_tokens == 0) return error.EmptyPrompt;
    if (seed_context > 0) {
        if (prompt_tokens >= seed_context) return error.ContextExhausted;
        if (@as(u64, seed_context) + warmup_tokens + decode_tokens > context) return error.ContextExhausted;
    } else if (simulate_clients == 0) {
        if (@as(u64, prompt_tokens) + warmup_tokens + decode_tokens > context) return error.ContextExhausted;
    } else {
        if (@as(u64, prompt_tokens) + client_decode_tokens > context) return error.ContextExhausted;
    }

    const loaded = try loader.loadWithSlots(gpa, a, directory, knobs, context, .{}, slots);
    var loaded_alive = true;
    defer if (loaded_alive) {
        loaded.deinit();
        gpa.destroy(loaded);
    };
    const engine = &loaded.engine;
    const vocab = engine.program.meta.vocab;
    const model_type = try a.dupe(u8, engine.program.meta.model_type);
    const kv_dtype_used = engine.kv_dtype;
    const kv_gib = @as(f64, @floatFromInt(engine.stateBytes(0).allocated)) / (1024.0 * 1024.0 * 1024.0);
    const sec_per_month: f64 = 30.0 * 24.0 * 3600.0;

    if (simulate_clients > 0) {
        if (client_decode_tokens == 0) return error.InvalidBenchmark;
        const pool_len: usize = 4096;
        const pool = try makeStream(a, pool_len, vocab, 0x9e3779b97f4a7c15);

        const cur_toks = try a.alloc(u32, slots);
        const cur_pos = try a.alloc(u32, slots);
        const next_toks = try a.alloc(u32, slots);

        // Warmup CUDA graph before timing clients
        const warm_steps = @max(warmup_tokens, 3);
        @memset(cur_toks, 100);
        for (0..warm_steps) |wi| {
            @memset(cur_pos, @intCast(wi));
            try engine.forwardSlots(cur_toks, cur_pos);
            try engine.nextBatch(slots, cur_toks);
        }
        engine.reset();

        const slot_cid = try a.alloc(u32, slots);
        const slot_plen = try a.alloc(u32, slots);
        const slot_gen = try a.alloc(u32, slots);
        const slot_active = try a.alloc(bool, slots);

        var next_client: u32 = 0;
        const assign = struct {
            fn go(
                b: usize,
                next_c: *u32,
                total_c: u32,
                max_p: u32,
                cids: []u32,
                plens: []u32,
                gens: []u32,
                poss: []u32,
                acts: []bool,
            ) void {
                if (next_c.* < total_c) {
                    const cid = next_c.*;
                    next_c.* += 1;
                    cids[b] = cid;
                    // Vary prompt length slightly when max_p >= 32 so slots stagger asynchronously
                    const plen: u32 = if (max_p >= 32)
                        @max(@as(u32, 16), (max_p / 2) + (cid % (max_p - max_p / 2 + 1)))
                    else
                        max_p;
                    plens[b] = plen;
                    gens[b] = 0;
                    poss[b] = 0;
                    acts[b] = true;
                } else {
                    cids[b] = 0;
                    plens[b] = 1;
                    gens[b] = 0;
                    poss[b] = 0;
                    acts[b] = false;
                }
            }
        }.go;

        for (0..slots) |b| {
            assign(b, &next_client, simulate_clients, prompt_tokens, slot_cid, slot_plen, slot_gen, cur_pos, slot_active);
        }

        var completed: u32 = 0;
        var total_out_tokens: u64 = 0;
        var total_in_tokens: u64 = 0;
        var total_steps: u64 = 0;

        const t0 = try io.now();
        while (completed < simulate_clients) {
            for (0..slots) |b| {
                if (!slot_active[b]) {
                    cur_toks[b] = 1;
                    cur_pos[b] = 0;
                } else if (cur_pos[b] < slot_plen[b]) {
                    const off = (@as(usize, slot_cid[b]) * 29 + cur_pos[b]) % pool_len;
                    cur_toks[b] = pool[off];
                    total_in_tokens += 1;
                }
            }
            try engine.forwardSlots(cur_toks, cur_pos);
            try engine.nextBatch(slots, next_toks);
            total_steps += 1;

            for (0..slots) |b| {
                if (!slot_active[b]) continue;
                if (cur_pos[b] + 1 < slot_plen[b]) {
                    cur_pos[b] += 1;
                } else {
                    cur_toks[b] = next_toks[b];
                    cur_pos[b] += 1;
                    slot_gen[b] += 1;
                    total_out_tokens += 1;
                    if (slot_gen[b] >= client_decode_tokens) {
                        completed += 1;
                        try engine.resetSlot(@intCast(b));
                        assign(b, &next_client, simulate_clients, prompt_tokens, slot_cid, slot_plen, slot_gen, cur_pos, slot_active);
                    }
                }
            }
        }
        const elapsed_s = (try io.now()) - t0;
        const sustained_tps = @as(f64, @floatFromInt(total_out_tokens)) / elapsed_s;
        const clients_per_sec = @as(f64, @floatFromInt(completed)) / elapsed_s;
        const monthly_50pct = sustained_tps * 0.5 * sec_per_month;
        const cost_per_mtok = 533.0 / (monthly_50pct / 1e6);

        const out_json = .{
            .type = "nano_serve_bench",
            .mode = "simulate_clients",
            .model_type = engine.program.meta.model_type,
            .slots = slots,
            .context = context,
            .kv_dtype = kvDTypeName(engine.kv_dtype),
            .gdn_dtype = gdnDTypeName(engine.gdn_dtype),
            .clients_completed = completed,
            .client_decode_tokens = client_decode_tokens,
            .total_input_tokens = total_in_tokens,
            .total_output_tokens = total_out_tokens,
            .total_steps = total_steps,
            .elapsed_seconds = elapsed_s,
            .sustained_output_tps = sustained_tps,
            .mean_per_user_tps = sustained_tps / @as(f64, @floatFromInt(slots)),
            .clients_per_second = clients_per_sec,
            .monthly_tokens_50pct_busy = monthly_50pct,
            .cost_per_mtok_at_533 = cost_per_mtok,
            .kv_allocated_gib = kv_gib,
        };
        try io.out(try std.json.Stringify.valueAlloc(a, out_json, .{}));
        try io.out("\n");
        return;
    }

    // Standard multi-slot or seeded 1M-context throughput benchmark
    const prompts = try a.alloc([]u32, slots);
    for (prompts, 0..) |*p, b| {
        const seed: u64 = if (b == 0) 0x9e3779b97f4a7c15 else 0x9e3779b97f4a7c15 +% @as(u64, b) *% 0xbf58476d1ce4e5b9;
        p.* = try makeStream(a, prompt_tokens, vocab, seed);
    }

    const cur_toks = try a.alloc(u32, slots);
    const cur_pos = try a.alloc(u32, slots);
    const total_gen = @as(usize, warmup_tokens) + decode_tokens;
    const slot0_all = try a.alloc(u32, @max(total_gen, 1));

    const t_pf0 = try io.now();
    for (0..prompt_tokens) |t| {
        for (0..slots) |b| {
            cur_toks[b] = prompts[b][t];
            cur_pos[b] = @intCast(t);
        }
        try engine.forwardSlots(cur_toks, cur_pos);
    }
    try engine.nextBatch(slots, cur_toks);
    const prefill_s = (try io.now()) - t_pf0;
    const prefill_tps = @as(f64, @floatFromInt(@as(u64, slots) * prompt_tokens)) / prefill_s;

    if (seed_context > 0) {
        try engine.seedKvBuffers();
        @memset(cur_pos, seed_context);
    } else {
        @memset(cur_pos, prompt_tokens);
    }

    var gen_idx: usize = 0;
    for (0..warmup_tokens) |_| {
        if (gen_idx < slot0_all.len) {
            slot0_all[gen_idx] = cur_toks[0];
            gen_idx += 1;
        }
        try engine.forwardSlots(cur_toks, cur_pos);
        try engine.nextBatch(slots, cur_toks);
        for (cur_pos) |*p| p.* += 1;
    }

    const t_dec0 = try io.now();
    for (0..decode_tokens) |_| {
        if (gen_idx < slot0_all.len) {
            slot0_all[gen_idx] = cur_toks[0];
            gen_idx += 1;
        }
        try engine.forwardSlots(cur_toks, cur_pos);
        try engine.nextBatch(slots, cur_toks);
        for (cur_pos) |*p| p.* += 1;
    }
    const decode_s = (try io.now()) - t_dec0;

    var parity_match: ?bool = null;
    var first_diff: ?usize = null;
    if (check_parity and total_gen > 0 and seed_context == 0) {
        if (loaded_alive) {
            loaded.deinit();
            gpa.destroy(loaded);
            loaded_alive = false;
        }
        const ref_out = try a.alloc(u32, total_gen);
        try runSingleSlotRef(gpa, a, directory, knobs, context, prompts[0], ref_out);
        var ok = true;
        for (slot0_all[0..total_gen], ref_out, 0..) |gv, rv, k| {
            if (gv != rv) {
                ok = false;
                first_diff = k;
                break;
            }
        }
        parity_match = ok;
    }

    const total_dec_tokens = @as(u64, slots) * decode_tokens;
    const agg_tps = if (decode_s > 0) @as(f64, @floatFromInt(total_dec_tokens)) / decode_s else 0.0;
    const per_user_tps = agg_tps / @as(f64, @floatFromInt(slots));
    const ms_per_step = if (decode_tokens > 0) (decode_s * 1000.0) / @as(f64, @floatFromInt(decode_tokens)) else 0.0;
    const monthly_50pct = agg_tps * 0.5 * sec_per_month;
    const cost_per_mtok = if (monthly_50pct > 0) 533.0 / (monthly_50pct / 1e6) else 0.0;

    const sample_n = @min(decode_tokens, 16);
    const out_json = .{
        .type = "nano_serve_bench",
        .mode = if (seed_context > 0) "seeded_long_context" else "multi_slot",
        .model_type = model_type,
        .slots = slots,
        .context = context,
        .kv_dtype = kvDTypeName(kv_dtype_used),
        .gdn_dtype = gdnDTypeName(engine.gdn_dtype),
        .seed_context = seed_context,
        .prompt_tokens = prompt_tokens,
        .decode_tokens = decode_tokens,
        .warmup_tokens = warmup_tokens,
        .prefill_seconds = prefill_s,
        .prefill_tps = prefill_tps,
        .decode_seconds = decode_s,
        .aggregate_decode_tps = agg_tps,
        .per_user_decode_tps = per_user_tps,
        .ms_per_step = ms_per_step,
        .monthly_tokens_50pct_busy = monthly_50pct,
        .cost_per_mtok_at_533 = cost_per_mtok,
        .kv_allocated_gib = kv_gib,
        .parity_match = parity_match,
        .parity_first_diff = first_diff,
        .slot0_tokens = slot0_all[warmup_tokens .. warmup_tokens + sample_n],
    };
    try io.out(try std.json.Stringify.valueAlloc(a, out_json, .{}));
    try io.out("\n");
}
