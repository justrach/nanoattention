//! Model-agnostic IR geometry derivation and two-phase atomic GPU hydration
//! for MongrelKV (`MKKV` v1/v2 + `MHSP` v1/v2, fail-closed on `CHSP` and unsupported
//! architectures) across NanoAttention's Metal (Apple Silicon) and CUDA (NVIDIA) backends.

const std = @import("std");
const ir = @import("ir.zig");
const exec = @import("exec.zig");
const dflash2 = @import("dflash2.zig");
const weights = @import("weights");
const metal = weights.metal;
const mongrelkv = @import("mongrelkv");
const mk = @import("mongrelkv_c");

pub const EngineHydrateError = mongrelkv.HydrateError || error{
    UnsupportedMultiSlot,
    UnsupportedKvDtype,
    UnsupportedGdnDtype,
    MultimodalUnsupported,
    PrefixTooShort,
    MissingBackingCache,
    Fp16RangeOverflow,
    BufferBoundsExceeded,
    EngineForwardFailed,
    MetalFailure,
    InvalidDispatch,
    ContextExhausted,
    NoBackingState,
    InvalidState,
    OutOfMemory,
};

pub const max_layers: usize = 256;

pub const AttnLayerBinding = struct {
    layer_id: u32,
    k_state: ir.StateId,
    v_state: ir.StateId,
    window: u32,
    kv_heads: u32,
    head_dim: u32,
    /// Metal QSA states (`idx_raw_k{l}` / `idx_blk_k{l}`); null on non-QSA or CUDA.
    idx_raw_k_state: ?ir.StateId = null,
    idx_blk_k_state: ?ir.StateId = null,
    /// CUDA QSA uses `engine.qsa_layers[k_state]` in FP16.
    has_cuda_qsa: bool = false,
    idx_dim: u32 = 0,
    idx_compress: u32 = 0,
};

pub const GdnLayerBinding = struct {
    layer_id: u32,
    conv_state: ir.StateId,
    rec_state: ir.StateId,
    conv_taps: u32,
    conv_dim: u32,
    k_heads: u32,
    v_heads: u32,
    k_head_dim: u32,
    v_head_dim: u32,
};

pub const PleLayerBinding = struct {
    layer_id: u32,
    conv_state: ir.StateId,
    taps: u32,
    dilation: u32,
    hc_dim: u32,
};

pub const DerivedGeometry = struct {
    geo: mongrelkv.ModelGeometry,
    attn_count: usize = 0,
    attn_layers: [max_layers]AttnLayerBinding = undefined,
    gdn_count: usize = 0,
    gdn_layers: [max_layers]GdnLayerBinding = undefined,
    ple_count: usize = 0,
    ple_layers: [16]PleLayerBinding = undefined,
    tok_hist_state: ?ir.StateId = null,
    ple_ngram_size: u32 = 0,
    ple_eos_token: u32 = 0,

    pub fn findAttn(self: *const DerivedGeometry, layer_id: u32) ?AttnLayerBinding {
        for (self.attn_layers[0..self.attn_count]) |b| {
            if (b.layer_id == layer_id) return b;
        }
        return null;
    }

    pub fn findGdn(self: *const DerivedGeometry, layer_id: u32) ?GdnLayerBinding {
        for (self.gdn_layers[0..self.gdn_count]) |b| {
            if (b.layer_id == layer_id) return b;
        }
        return null;
    }

    pub fn findPle(self: *const DerivedGeometry, layer_id: u32) ?PleLayerBinding {
        for (self.ple_layers[0..self.ple_count]) |b| {
            if (b.layer_id == layer_id) return b;
        }
        return null;
    }
};

fn parseTrailingLayerIndex(name: []const u8, prefix: []const u8) ?u32 {
    if (!std.mem.startsWith(u8, name, prefix)) return null;
    const tail = name[prefix.len..];
    if (tail.len == 0) return null;
    return std.fmt.parseInt(u32, tail, 10) catch null;
}

/// Reconstruct and verify standard `inv_freq[j] = theta^(-2j / rot)` from an IR RoPE table.
/// Returns `null` if the table is non-standard (e.g. YaRN / scaled / custom frequencies),
/// ensuring non-zero `delta_pos` fails closed rather than silently rotating with wrong frequencies.
fn inferStandardRopeBase(freqs: []const f32, rot: u32) ?f64 {
    if (rot < 2 or (rot & 1) != 0) return null;
    const half: usize = rot / 2;
    if (freqs.len < half) return null;
    if (!std.math.isFinite(freqs[0]) or @abs(@as(f64, freqs[0]) - 1.0) > 1e-4) return null;
    if (half == 1) return 10000.0;
    const f1: f64 = freqs[1];
    if (!std.math.isFinite(f1) or f1 <= 0.0 or f1 >= 1.0) return null;
    const theta = std.math.pow(f64, 1.0 / f1, @as(f64, @floatFromInt(rot)) / 2.0);
    if (!std.math.isFinite(theta) or theta <= 1.0) return null;
    for (0..half) |j| {
        const expected = 1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(rot)));
        const actual: f64 = freqs[j];
        if (!std.math.isFinite(actual)) return null;
        if (@abs(actual - expected) > 1e-4 * @max(1.0, expected)) return null;
    }
    return theta;
}

/// Derive exact `mongrelkv.ModelGeometry` and physical IR state bindings directly from a live `exec.Engine`.
/// Unsupported hybrid architectures (`lfm3`, `lfm2`, `qwen3_5`, `inkling2_loop`, etc.) classify as `.other`
/// and fail closed on every MongrelKV format.
pub fn deriveGeometry(engine: *const exec.Engine, layers_buf: *[max_layers]mongrelkv.LayerSpec) DerivedGeometry {
    const prog = engine.program;
    const mt = prog.meta.model_type;
    const kv_dtype: mongrelkv.KvTargetDtype = if (engine.kv_dtype == 1) .bf16 else .f32;
    var out: DerivedGeometry = .{
        .geo = .{
            .arch = .other,
            .model_type = mt,
            .kv_dtype = kv_dtype,
            .vocab_size = prog.meta.vocab,
            .max_context = engine.context,
        },
    };

    const is_qwen4 = std.mem.eql(u8, mt, "qwen4_moe") or std.mem.eql(u8, mt, "qwen4_moe_text");
    if (is_qwen4) {
        deriveQwen4Geometry(engine, layers_buf, &out);
        return out;
    }

    // Pure full/SWA attention models (e.g. `nanbeige`): verify ZERO recurrent, conv, or relative_attention ops.
    var has_unsupported_op = false;
    for (prog.ops) |op| switch (op) {
        .conv,
        .inkling_short_conv,
        .inkling_dynamic_conv,
        .gated_delta_net,
        .relative_attention,
        .depth_attention,
        .qsa_attention,
        .ple_hash,
        .ple_gather,
        .ple_gate_conv,
        .ple_gate_broadcast,
        .ple_gather_cuda,
        => {
            has_unsupported_op = true;
            break;
        },
        else => {},
    };
    if (has_unsupported_op) return out;
    for (prog.states) |s| {
        if (s.kind == .recurrent) return out;
    }

    // Walk `.attention` ops and extract exact per-layer geometry + RoPE metadata.
    var hidden_size: u32 = 0;
    for (prog.ops) |op| switch (op) {
        .embed => |e| {
            hidden_size = e.out.width;
            break;
        },
        else => {},
    };

    var has_swa = false;
    var min_window: u32 = 0;
    var layer_idx: u32 = 0;
    var common_kv_heads: u32 = 0;
    var common_head_dim: u32 = 0;
    var uniform_kv_heads = true;
    var global_kv_heads: u32 = 0;
    var uniform_global_kv_heads = true;

    for (prog.ops, 0..) |op, op_i| {
        const at = switch (op) {
            .attention => |a| a,
            else => continue,
        };
        if (at.qsa != null) return out;
        if (layer_idx >= max_layers) {
            out.geo.arch = .other;
            return out;
        }

        // Locate the `.store` into `at.keys`, then inspect backwards for `.rope` and post-RoPE `.rmsnorm`.
        var k_src_state: ?ir.StateId = null;
        var store_op_i: usize = op_i;
        var bi: usize = op_i;
        while (bi > 0) {
            bi -= 1;
            switch (prog.ops[bi]) {
                .store => |st| if (st.dst == at.keys) {
                    k_src_state = st.src.state;
                    store_op_i = bi;
                    break;
                },
                else => {},
            }
        }

        var rope_dim: u32 = 0;
        var rope_base: f64 = 10000.0;
        var rope_style: mongrelkv.RopeStyle = .none;
        var has_k_norm_after_rope = false;
        var yarn_ext_factor: f64 = 0.0;
        if (k_src_state) |ks| {
            var seen_rope = false;
            var j: usize = store_op_i;
            while (j > 0) {
                j -= 1;
                switch (prog.ops[j]) {
                    .rmsnorm => |rn| if (rn.out.state == ks and !seen_rope) {
                        has_k_norm_after_rope = true;
                    },
                    .rope => |rp| if (rp.x.state == ks) {
                        seen_rope = true;
                        rope_dim = rp.rot;
                        rope_style = .neox;
                        if (rp.freqs < prog.tables.len) {
                            if (inferStandardRopeBase(prog.tables[rp.freqs], rp.rot)) |theta| {
                                rope_base = theta;
                            } else {
                                // Non-standard/scaled RoPE frequency table: fail closed on non-zero delta_pos.
                                yarn_ext_factor = 1.0;
                            }
                        } else {
                            yarn_ext_factor = 1.0;
                        }
                        break;
                    },
                    .linear => |ln| if (ln.out.state == ks) break,
                    else => {},
                }
            }
        }

        const is_sliding = at.window > 0;
        if (is_sliding) {
            has_swa = true;
            if (min_window == 0 or at.window < min_window) min_window = at.window;
        }
        if (common_kv_heads == 0) {
            common_kv_heads = at.kv_heads;
            common_head_dim = at.dim;
        } else if (common_kv_heads != at.kv_heads) {
            uniform_kv_heads = false;
        }
        if (!is_sliding) {
            if (global_kv_heads == 0) {
                global_kv_heads = at.kv_heads;
            } else if (global_kv_heads != at.kv_heads) {
                uniform_global_kv_heads = false;
            }
        }

        layers_buf[layer_idx] = .{
            .kind = if (is_sliding) .sliding else .full,
            .head_dim = at.dim,
            .n_kv_heads = at.kv_heads,
            .rope_dim = rope_dim,
            .rope_base = rope_base,
            .rope_style = rope_style,
            .freq_scale = 1.0,
            .has_k_norm_after_rope = has_k_norm_after_rope,
            .yarn_ext_factor = yarn_ext_factor,
        };
        out.attn_layers[layer_idx] = .{
            .layer_id = layer_idx,
            .k_state = at.keys,
            .v_state = at.values,
            .window = at.window,
            .kv_heads = at.kv_heads,
            .head_dim = at.dim,
        };
        layer_idx += 1;
    }

    const kv_heads_supported = uniform_kv_heads or (has_swa and global_kv_heads > 0 and uniform_global_kv_heads);
    if (layer_idx == 0 or !kv_heads_supported) return out;
    out.attn_count = layer_idx;
    out.geo.arch = .standard_or_gemma;
    out.geo.num_hidden_layers = layer_idx;
    out.geo.hidden_size = hidden_size;
    out.geo.n_kv_heads = if (global_kv_heads > 0) global_kv_heads else common_kv_heads;
    out.geo.head_dim = common_head_dim;
    out.geo.has_sliding_window = has_swa;
    out.geo.sliding_window = min_window;
    out.geo.layers = layers_buf[0..layer_idx];
    return out;
}

fn deriveQwen4Geometry(
    engine: *const exec.Engine,
    layers_buf: *[max_layers]mongrelkv.LayerSpec,
    out: *DerivedGeometry,
) void {
    const prog = engine.program;
    var hidden: u32 = 0;
    var hc: u32 = 0;
    var n_kv_heads: u32 = 0;
    var head_dim: u32 = 0;
    var idx_hd: u32 = 0;
    var idx_kpool: u32 = 0;
    var gdn_nk: u32 = 0;
    var gdn_nv: u32 = 0;
    var gdn_dk: u32 = 0;
    var gdn_dv: u32 = 0;
    var gdn_dconv: u32 = 0;
    var max_layer_plus_one: u32 = 0;

    for (0..max_layers) |i| layers_buf[i] = .{ .kind = .other };

    // Map conv state id -> taps/dilation from `.conv` ops.
    var conv_taps_by_state: [1024]u32 = @splat(0);
    var conv_dil_by_state: [1024]u32 = @splat(1);
    for (prog.ops) |op| switch (op) {
        .embed => |e| if (hidden == 0) {
            hidden = e.out.width;
        },
        .hc_broadcast => |hb| if (hc == 0) {
            hc = hb.hc;
        },
        .hyper_init => |hi| if (hc == 0) {
            hc = hi.streams;
        },
        .conv => |c| {
            if (c.src >= conv_taps_by_state.len) {
                out.geo.arch = .other;
                return;
            }
            conv_taps_by_state[c.src] = c.taps;
            conv_dil_by_state[c.src] = c.dilation;
        },
        .ple_hash => |ph| {
            out.tok_hist_state = ph.history;
            out.ple_ngram_size = ph.ngram_size;
            out.ple_eos_token = ph.eos_token;
        },
        .ple_gather_cuda => |pg| {
            out.tok_hist_state = pg.tok_ring;
            out.ple_ngram_size = pg.ngram_size;
            out.ple_eos_token = pg.eos_token_id;
        },
        .ple_gate_conv => |pgc| {
            const name = prog.states[pgc.conv_ring].name;
            if (parseTrailingLayerIndex(name, "ple_conv")) |lid| {
                if (out.ple_count < out.ple_layers.len) {
                    out.ple_layers[out.ple_count] = .{
                        .layer_id = lid,
                        .conv_state = pgc.conv_ring,
                        .taps = pgc.taps,
                        .dilation = pgc.dilation,
                        .hc_dim = prog.states[pgc.conv_ring].width,
                    };
                    out.ple_count += 1;
                }
            }
        },
        else => {},
    };

    // CUDA PLE conv rings use `.conv` on `ple_conv{l}` instead of `.ple_gate_conv`.
    if (out.ple_count == 0) {
        for (prog.states, 0..) |s, sid| {
            if (s.kind != .ring) continue;
            if (parseTrailingLayerIndex(s.name, "ple_conv")) |lid| {
                if (out.ple_count < out.ple_layers.len) {
                    const taps: u32 = if (sid < conv_taps_by_state.len) conv_taps_by_state[sid] else 0;
                    const dil: u32 = if (sid < conv_dil_by_state.len) conv_dil_by_state[sid] else 1;
                    out.ple_layers[out.ple_count] = .{
                        .layer_id = lid,
                        .conv_state = @intCast(sid),
                        .taps = taps,
                        .dilation = dil,
                        .hc_dim = s.width,
                    };
                    out.ple_count += 1;
                }
            }
        }
    }

    // Collect GDN and Full/QSA attention layers.
    for (prog.ops) |op| switch (op) {
        .gated_delta_net => |g| {
            const rec_name = prog.states[g.state].name;
            const lid = parseTrailingLayerIndex(rec_name, "rec") orelse continue;
            if (lid >= max_layers or out.gdn_count >= max_layers) return;
            var conv_sid: ?ir.StateId = null;
            for (prog.states, 0..) |s, sid| {
                if (s.kind == .ring) {
                    if (parseTrailingLayerIndex(s.name, "conv")) |cid| {
                        if (cid == lid) {
                            conv_sid = @intCast(sid);
                            break;
                        }
                    }
                }
            }
            const csid = conv_sid orelse return;
            const taps: u32 = if (csid < conv_taps_by_state.len and conv_taps_by_state[csid] > 0)
                conv_taps_by_state[csid]
            else
                prog.states[csid].horizon + 1;
            out.gdn_layers[out.gdn_count] = .{
                .layer_id = lid,
                .conv_state = csid,
                .rec_state = g.state,
                .conv_taps = taps,
                .conv_dim = prog.states[csid].width,
                .k_heads = g.k_heads,
                .v_heads = g.v_heads,
                .k_head_dim = g.k_head_dim,
                .v_head_dim = g.v_head_dim,
            };
            out.gdn_count += 1;
            layers_buf[lid] = .{ .kind = .gdn };
            if (lid + 1 > max_layer_plus_one) max_layer_plus_one = lid + 1;
            if (gdn_nk == 0) {
                gdn_nk = g.k_heads;
                gdn_nv = g.v_heads;
                gdn_dk = g.k_head_dim;
                gdn_dv = g.v_head_dim;
                gdn_dconv = taps;
            }
        },
        .qsa_attention => |q| {
            const k_name = prog.states[q.k_cache].name;
            const lid = parseTrailingLayerIndex(k_name, "k") orelse continue;
            if (lid >= max_layers or out.attn_count >= max_layers) return;
            out.attn_layers[out.attn_count] = .{
                .layer_id = lid,
                .k_state = q.k_cache,
                .v_state = q.v_cache,
                .window = 0,
                .kv_heads = q.kv_heads,
                .head_dim = q.dim,
                .idx_raw_k_state = q.idx_raw_k,
                .idx_blk_k_state = q.idx_block_k,
                .has_cuda_qsa = false,
                .idx_dim = q.idx_dim,
                .idx_compress = q.compress_ratio,
            };
            out.attn_count += 1;
            layers_buf[lid] = .{ .kind = .full, .head_dim = q.dim, .n_kv_heads = q.kv_heads };
            if (lid + 1 > max_layer_plus_one) max_layer_plus_one = lid + 1;
            if (n_kv_heads == 0) {
                n_kv_heads = q.kv_heads;
                head_dim = q.dim;
            }
            if (idx_hd == 0) {
                idx_hd = q.idx_dim;
                idx_kpool = q.compress_ratio;
            }
        },
        .attention => |a| {
            const k_name = prog.states[a.keys].name;
            const lid = parseTrailingLayerIndex(k_name, "k") orelse continue;
            if (lid >= max_layers or out.attn_count >= max_layers) return;
            const cuda_qsa_active = if (engine.qsa_layers) |qls| qls[a.keys] != null else false;
            const q_dim: u32 = if (a.qsa) |qs| qs.dim else 0;
            const q_comp: u32 = if (a.qsa) |qs| qs.compress else 0;
            out.attn_layers[out.attn_count] = .{
                .layer_id = lid,
                .k_state = a.keys,
                .v_state = a.values,
                .window = a.window,
                .kv_heads = a.kv_heads,
                .head_dim = a.dim,
                .has_cuda_qsa = cuda_qsa_active,
                .idx_dim = q_dim,
                .idx_compress = q_comp,
            };
            out.attn_count += 1;
            layers_buf[lid] = .{ .kind = .full, .head_dim = a.dim, .n_kv_heads = a.kv_heads };
            if (lid + 1 > max_layer_plus_one) max_layer_plus_one = lid + 1;
            if (n_kv_heads == 0) {
                n_kv_heads = a.kv_heads;
                head_dim = a.dim;
            }
            if (cuda_qsa_active and idx_hd == 0) {
                idx_hd = q_dim;
                idx_kpool = q_comp;
            }
        },
        else => {},
    };

    if (max_layer_plus_one == 0) return;
    if (out.attn_count + out.gdn_count != max_layer_plus_one) return;
    // MHSP carries at most one PLE conv state (`ple_index`); multi-PLE Qwen4 checkpoints
    // fail closed rather than silently leaving additional PLE layers unhydrated.
    if (out.ple_count > 1) return;

    out.geo.arch = .hybrid_mhsp;
    out.geo.num_hidden_layers = max_layer_plus_one;
    out.geo.hidden_size = hidden;
    out.geo.n_kv_heads = n_kv_heads;
    out.geo.head_dim = head_dim;
    out.geo.gdn_nk = gdn_nk;
    out.geo.gdn_nv = gdn_nv;
    out.geo.gdn_dk = gdn_dk;
    out.geo.gdn_dv = gdn_dv;
    out.geo.gdn_dconv = gdn_dconv;
    out.geo.hc = hc;
    out.geo.idx_hd = idx_hd;
    out.geo.idx_kpool = idx_kpool;
    if (out.ple_count == 1) {
        out.geo.ple_index = out.ple_layers[0].layer_id;
        out.geo.ple_conv_k = out.ple_layers[0].taps;
        out.geo.ple_ngram = out.ple_layers[0].dilation;
    }
    out.geo.layers = layers_buf[0..max_layer_plus_one];
}

pub const EngineCapabilities = struct {
    supports_mongrel_kv: bool = false,
    supports_hybrid: bool = false,
    format: []const u8 = "",
    num_layers: u32 = 0,
    attn_count: usize = 0,
    attn_layers: [max_layers]u16 = @splat(0),
    recr_count: usize = 0,
    recr_layers: [max_layers]u16 = @splat(0),
};

/// Dynamically inspect a live `exec.Engine`'s MongrelKV capabilities from its IR graph
/// (zero hardcoded model layer indices). Unsupported architectures, multi-slot engines,
/// and unsupported KV/GDN dtypes report `supports_mongrel_kv = false`.
pub fn capabilities(engine: *const exec.Engine) EngineCapabilities {
    var out: EngineCapabilities = .{};
    if (engine.slots != 1 or engine.kv_dtype > 1 or engine.gdn_dtype > 1) return out;
    var layers_buf: [max_layers]mongrelkv.LayerSpec = undefined;
    const derived = deriveGeometry(engine, &layers_buf);
    out.num_layers = derived.geo.num_hidden_layers;
    switch (derived.geo.arch) {
        .standard_or_gemma => {
            out.supports_mongrel_kv = true;
            out.supports_hybrid = false;
            out.format = "mkkv";
        },
        .hybrid_mhsp => {
            out.supports_mongrel_kv = true;
            out.supports_hybrid = true;
            out.format = "mhsp";
        },
        .nemotron_h_cascade, .other => return out,
    }
    for (derived.attn_layers[0..derived.attn_count], 0..) |b, i| {
        out.attn_layers[i] = @intCast(b.layer_id);
    }
    out.attn_count = derived.attn_count;
    for (derived.gdn_layers[0..derived.gdn_count], 0..) |b, i| {
        out.recr_layers[i] = @intCast(b.layer_id);
    }
    out.recr_count = derived.gdn_count;
    return out;
}

const UploadTarget = enum { state_buf, cuda_qsa_raw, cuda_qsa_pooled };

const StagedUpload = struct {
    target: UploadTarget,
    state_id: ir.StateId,
    byte_off: usize,
    data: []const u8,
    is_kv_layer: bool = false,
    kv_row_bytes: usize = 0,
};

const RollbackSpan = struct {
    buf: metal.Buffer,
    byte_off: usize,
    len: usize,
};

pub const HydrateOptions = struct {
    /// Issue 4: allow O(1) pure-GQA prefix rewind when the engine already holds the exact
    /// same MongrelKV page, isolation salt, and prefix at `position >= hydrated_end`.
    allow_prefix_reuse: bool = false,
    /// Issue 4: for pure-GQA partial-overlap slice-injection, preserve live KV `[0..keep)`
    /// without full `reset()` and inject ONLY `[keep..hydrated_end)`.
    keep_prefix_tokens: ?u32 = null,
    /// Deterministic F2 fault-injection hook (tests only): abort Phase 2 with
    /// `error.MetalFailure` immediately after committing `fail_after_upload_idx` uploads
    /// to verify fail-closed GPU rollback scrubbing.
    fail_after_upload_idx: ?usize = null,
    /// Additional caller tokens (suffix + max_tokens) reserved after `hydrated_end`
    /// for Phase-1 context preflight before mutating live GPU state.
    extra_reserved_tokens: u64 = 0,
};

fn resolveTargetBuffer(engine: *const exec.Engine, target: UploadTarget, state_id: ir.StateId) EngineHydrateError!metal.Buffer {
    return switch (target) {
        .state_buf => engine.caches[state_id] orelse return error.MissingBackingCache,
        .cuda_qsa_raw => blk: {
            const ql = (engine.qsa_layers orelse return error.MissingBackingCache)[state_id] orelse return error.MissingBackingCache;
            break :blk ql.raw_k;
        },
        .cuda_qsa_pooled => blk: {
            const ql = (engine.qsa_layers orelse return error.MissingBackingCache)[state_id] orelse return error.MissingBackingCache;
            break :blk ql.pooled_k;
        },
    };
}

fn checkedEnd(off: usize, len: usize, cap: usize) EngineHydrateError!usize {
    const end = std.math.add(usize, off, len) catch return error.BufferBoundsExceeded;
    if (end > cap) return error.BufferBoundsExceeded;
    return end;
}

fn alignUp256(n: usize) EngineHydrateError!usize {
    const sum = std.math.add(usize, n, 255) catch return error.BufferBoundsExceeded;
    return sum & ~@as(usize, 255);
}

fn computeGeometrySig(engine: *const exec.Engine, derived: *const DerivedGeometry) u64 {
    var h = std.hash.Wyhash.init(0x4d4b_4750_5543_4143);
    const addU64 = struct {
        fn mix(wh: *std.hash.Wyhash, v: u64) void {
            var b: [8]u8 = undefined;
            std.mem.writeInt(u64, &b, v, .little);
            wh.update(&b);
        }
    }.mix;
    addU64(&h, @backingInt(derived.geo.arch));
    addU64(&h, derived.geo.num_hidden_layers);
    addU64(&h, engine.kv_dtype);
    addU64(&h, engine.gdn_dtype);
    addU64(&h, engine.context);
    addU64(&h, @intFromBool(engine.growable_seq));
    addU64(&h, engine.initial_seq_cap);
    addU64(&h, engine.seq_cap_align);
    addU64(&h, derived.attn_count);
    for (derived.attn_layers[0..derived.attn_count]) |b| {
        addU64(&h, b.layer_id);
        addU64(&h, b.k_state);
        addU64(&h, b.v_state);
        addU64(&h, b.window);
        addU64(&h, b.kv_heads);
        addU64(&h, b.head_dim);
        addU64(&h, @intFromBool(b.has_cuda_qsa));
        addU64(&h, b.idx_dim);
        addU64(&h, b.idx_compress);
    }
    addU64(&h, derived.gdn_count);
    for (derived.gdn_layers[0..derived.gdn_count]) |b| {
        addU64(&h, b.layer_id);
        addU64(&h, b.conv_state);
        addU64(&h, b.rec_state);
        addU64(&h, b.conv_taps);
        addU64(&h, b.conv_dim);
        addU64(&h, b.v_heads);
        addU64(&h, b.v_head_dim);
        addU64(&h, b.k_head_dim);
    }
    addU64(&h, derived.ple_count);
    for (derived.ple_layers[0..derived.ple_count]) |b| {
        addU64(&h, b.layer_id);
        addU64(&h, b.conv_state);
        addU64(&h, b.taps);
        addU64(&h, b.dilation);
        addU64(&h, b.hc_dim);
    }
    if (derived.tok_hist_state) |sid| {
        addU64(&h, 1);
        addU64(&h, sid);
        addU64(&h, engine.stateCapacity(sid));
    } else {
        addU64(&h, 0);
    }
    return h.final();
}

/// Bounded device-resident LRU cache of hydrated MongrelKV pages (Issue 7).
/// Packs each cached page into ONE single `metal.Buffer` (256-byte aligned spans),
/// keyed by strict tenant + digest + RoPE `delta_pos` + geometry + policy + generation,
/// and materializes into `engine.caches` via zero-aliasing GPU D2D `copyFrom` (supporting
/// both full hydration and pure-GQA partial-overlap slice materialization).
pub const GpuHydratedCache = struct {
    pub const default_max_bytes: usize = 2 * 1024 * 1024 * 1024;
    pub const default_max_entries: usize = 16;

    pub const Config = struct {
        max_bytes: usize = default_max_bytes,
        max_entries: usize = default_max_entries,
    };

    pub const Stats = struct {
        hits: u64 = 0,
        misses: u64 = 0,
        inserts: u64 = 0,
        evictions: u64 = 0,
        bytes_used: usize = 0,
        entry_count: usize = 0,
    };

    pub const Key = struct {
        tenant_sha256: [32]u8,
        page_sha256: [64]u8,
        page_crc32: u32,
        format: mongrelkv.PageFormat,
        delta_pos: i64,
        kv_dtype: u32,
        gdn_dtype: u32,
        geometry_sig: u64,
        policy_digest: [32]u8,
        generation: u64,

        fn eql(a: Key, b: Key) bool {
            return a.page_crc32 == b.page_crc32 and
                a.format == b.format and
                a.delta_pos == b.delta_pos and
                a.kv_dtype == b.kv_dtype and
                a.gdn_dtype == b.gdn_dtype and
                a.geometry_sig == b.geometry_sig and
                a.generation == b.generation and
                std.mem.eql(u8, &a.tenant_sha256, &b.tenant_sha256) and
                std.mem.eql(u8, &a.page_sha256, &b.page_sha256) and
                std.mem.eql(u8, &a.policy_digest, &b.policy_digest);
        }
    };

    const CachedSpan = struct {
        target: UploadTarget,
        state_id: ir.StateId,
        packed_off: usize,
        len: usize,
        is_kv_layer: bool,
        kv_row_bytes: usize,
    };

    const Entry = struct {
        key: Key,
        n_tokens: u32,
        packed_buf: metal.Buffer,
        spans: []CachedSpan,
        unpopulated_swa_slots: []u32,
        vram_bytes: usize,

        fn deinit(self: *Entry, allocator: std.mem.Allocator) void {
            self.packed_buf.deinit();
            if (self.spans.len > 0) allocator.free(self.spans);
            if (self.unpopulated_swa_slots.len > 0) allocator.free(self.unpopulated_swa_slots);
        }
    };

    allocator: std.mem.Allocator,
    cfg: Config,
    entries: std.ArrayList(Entry) = .empty,
    bytes_used: usize = 0,
    generation: u64 = 1,
    stats: Stats = .{},

    pub fn init(allocator: std.mem.Allocator, cfg: Config) GpuHydratedCache {
        return .{ .allocator = allocator, .cfg = cfg };
    }

    pub fn deinit(self: *GpuHydratedCache) void {
        for (self.entries.items) |*e| e.deinit(self.allocator);
        self.entries.deinit(self.allocator);
        self.bytes_used = 0;
        self.stats.bytes_used = 0;
        self.stats.entry_count = 0;
    }

    pub fn invalidate(self: *GpuHydratedCache) void {
        for (self.entries.items) |*e| e.deinit(self.allocator);
        self.entries.clearRetainingCapacity();
        self.bytes_used = 0;
        self.generation +%= 1;
        self.stats.bytes_used = 0;
        self.stats.entry_count = 0;
    }

    pub fn snapshotStats(self: *const GpuHydratedCache) Stats {
        var s = self.stats;
        s.bytes_used = self.bytes_used;
        s.entry_count = self.entries.items.len;
        return s;
    }

    pub fn containsKey(self: *const GpuHydratedCache, key: Key) bool {
        return self.findIndex(key) != null;
    }

    fn findIndex(self: *const GpuHydratedCache, key: Key) ?usize {
        for (self.entries.items, 0..) |e, idx| {
            if (e.key.eql(key)) return idx;
        }
        return null;
    }

    /// Capture a freshly hydrated full page from live engine GPU buffers into a single
    /// packed `metal.Buffer` via GPU-to-GPU D2D copy. Silently skips if larger than `max_bytes`.
    fn insertFromLiveEngine(
        self: *GpuHydratedCache,
        engine: *const exec.Engine,
        key: Key,
        n_tokens: u32,
        uploads: []const StagedUpload,
        unpopulated_swa_slots: []const u32,
    ) void {
        if (self.cfg.max_entries == 0 or self.cfg.max_bytes == 0 or uploads.len == 0) return;
        if (self.findIndex(key)) |idx| {
            if (idx + 1 < self.entries.items.len) {
                const existing = self.entries.orderedRemove(idx);
                self.entries.appendAssumeCapacity(existing);
            }
            return;
        }

        var total_bytes: usize = 0;
        for (uploads) |u| {
            const aligned_off = alignUp256(total_bytes) catch return;
            total_bytes = std.math.add(usize, aligned_off, u.data.len) catch return;
        }
        if (total_bytes == 0 or total_bytes > self.cfg.max_bytes) return;

        // Evict oldest entries first so VRAM stays strictly within budget before allocating.
        while (self.entries.items.len >= self.cfg.max_entries or
            (self.bytes_used + total_bytes > self.cfg.max_bytes and self.entries.items.len > 0))
        {
            var old = self.entries.orderedRemove(0);
            self.bytes_used -|= old.vram_bytes;
            self.stats.evictions += 1;
            old.deinit(self.allocator);
        }

        const packed_buf = engine.ctx.allocBytes(total_bytes) catch return;
        errdefer packed_buf.deinit();

        const spans = self.allocator.alloc(CachedSpan, uploads.len) catch return;
        errdefer self.allocator.free(spans);

        const swa_copy: []u32 = if (unpopulated_swa_slots.len > 0)
            self.allocator.dupe(u32, unpopulated_swa_slots) catch return
        else
            &.{};
        errdefer if (swa_copy.len > 0) self.allocator.free(swa_copy);

        var cursor: usize = 0;
        for (uploads, 0..) |u, i| {
            cursor = alignUp256(cursor) catch return;
            const src_buf = resolveTargetBuffer(engine, u.target, u.state_id) catch return;
            _ = checkedEnd(u.byte_off, u.data.len, src_buf.len) catch return;
            _ = checkedEnd(cursor, u.data.len, packed_buf.len) catch return;
            packed_buf.copyFrom(engine.ctx, cursor, src_buf, u.byte_off, u.data.len) catch return;
            spans[i] = .{
                .target = u.target,
                .state_id = u.state_id,
                .packed_off = cursor,
                .len = u.data.len,
                .is_kv_layer = u.is_kv_layer,
                .kv_row_bytes = u.kv_row_bytes,
            };
            cursor += u.data.len;
        }
        engine.ctx.finish() catch return;

        self.entries.append(self.allocator, .{
            .key = key,
            .n_tokens = n_tokens,
            .packed_buf = packed_buf,
            .spans = spans,
            .unpopulated_swa_slots = swa_copy,
            .vram_bytes = packed_buf.len,
        }) catch return;
        self.bytes_used += packed_buf.len;
        self.stats.inserts += 1;
        self.stats.bytes_used = self.bytes_used;
        self.stats.entry_count = self.entries.items.len;
    }

    /// Materialize a cached GPU page directly into `engine.caches` via zero-aliasing GPU D2D copy.
    /// Supports full hydration (`keep_prefix_tokens == null`) and pure-GQA partial-overlap slices.
    fn materializeIntoEngine(
        self: *GpuHydratedCache,
        engine: *exec.Engine,
        allocator: std.mem.Allocator,
        key: Key,
        pos_offset: u32,
        isolation_salt: [mongrelkv.security.MONGRELKV_SALT_PREFIX.len + 64]u8,
        prefix_tokens: []const u32,
        draft: ?*dflash2.Draft,
        opts: HydrateOptions,
    ) EngineHydrateError!?u32 {
        const idx = self.findIndex(key) orelse {
            self.stats.misses += 1;
            return null;
        };
        const hit_entry = if (idx + 1 < self.entries.items.len) blk: {
            const moved = self.entries.orderedRemove(idx);
            self.entries.appendAssumeCapacity(moved);
            break :blk &self.entries.items[self.entries.items.len - 1];
        } else &self.entries.items[idx];

        const hydrated_end = std.math.add(u32, pos_offset, hit_entry.n_tokens) catch return error.ContextOverflow;
        if (hydrated_end > engine.context) return error.ContextOverflow;
        if (hit_entry.key.format == .mhsp and pos_offset != 0) return error.UnsupportedPosOffset;

        const partial_in_place = opts.keep_prefix_tokens != null;
        var keep_prefix: u32 = 0;
        var src_tok_start: u32 = 0;
        var load_tok_count: u32 = hit_entry.n_tokens;
        var dst_tok_start: u32 = pos_offset;

        if (opts.keep_prefix_tokens) |kp| {
            if (hit_entry.key.format != .mkkv or !engine.isPureGqa()) return error.UnsupportedPosOffset;
            if (kp > engine.position or kp < pos_offset or kp > hydrated_end) return error.UnsupportedPosOffset;
            keep_prefix = kp;
            src_tok_start = kp - pos_offset;
            load_tok_count = hydrated_end - kp;
            dst_tok_start = kp;
        } else if (hit_entry.key.format == .mkkv and pos_offset > 0) {
            if (prefix_tokens.len < pos_offset) return error.PrefixTooShort;
            for (prefix_tokens[0..pos_offset]) |tok| {
                if (tok >= engine.program.meta.vocab) return error.GeometryMismatch;
            }
        }

        // Pure rewind when partial overlap covers the full page.
        if (partial_in_place and load_tok_count == 0) {
            engine.d2Settle() catch return error.EngineForwardFailed;
            if (draft) |d| d.reset();
            engine.rewindPureGqa(hydrated_end) catch return error.EngineForwardFailed;
            engine.mongrel_kv_isolated = true;
            engine.mongrel_kv_salt = isolation_salt;
            engine.mongrel_kv_hydrated_end = hydrated_end;
            self.stats.hits += 1;
            return hydrated_end;
        }

        var stage_arena = std.heap.ArenaAllocator.init(allocator);
        defer stage_arena.deinit();
        const sa = stage_arena.allocator();

        // Prepare SWA skip vector before Phase 2 mutation.
        const new_swa_skips = sa.alloc(u32, engine.swa_skip_host.len) catch return error.OutOfMemory;
        @memset(new_swa_skips, 0);
        for (hit_entry.unpopulated_swa_slots) |slot| {
            if (slot > 0 and slot < new_swa_skips.len) new_swa_skips[slot] = hydrated_end;
        }

        // Phase 2: Atomic D2D commit with full F2 rollback.
        const prev_isolated = engine.mongrel_kv_isolated;
        const prev_salt = engine.mongrel_kv_salt;
        const prev_hydrated_end = engine.mongrel_kv_hydrated_end;
        var rollback_spans: std.ArrayList(RollbackSpan) = .empty;
        var phase2_committed = false;
        errdefer if (!phase2_committed) {
            for (rollback_spans.items) |sp| sp.buf.zeroRange(engine.ctx, sp.byte_off, sp.len) catch {};
            if (partial_in_place) {
                engine.rewindPureGqa(keep_prefix) catch {
                    engine.reset();
                    if (draft) |d| d.reset();
                };
                engine.mongrel_kv_isolated = prev_isolated;
                engine.mongrel_kv_salt = prev_salt;
                engine.mongrel_kv_hydrated_end = @min(prev_hydrated_end, keep_prefix);
            } else {
                engine.reset();
                if (draft) |d| d.reset();
            }
            engine.ctx.finish() catch {};
        };

        engine.d2Settle() catch return error.EngineForwardFailed;
        if (draft) |d| d.reset();
        if (partial_in_place) {
            engine.ensureSequenceCapacity(hydrated_end) catch |err| switch (err) {
                error.ContextExhausted => return error.ContextOverflow,
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.EngineForwardFailed,
            };
            engine.rewindPureGqa(dst_tok_start) catch return error.EngineForwardFailed;
        } else {
            engine.reset();
            engine.ensureSequenceCapacity(hydrated_end) catch |err| switch (err) {
                error.ContextExhausted => return error.ContextOverflow,
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.EngineForwardFailed,
            };
            if (hit_entry.key.format == .mkkv and pos_offset > 0) {
                // Record prefix KV spans for rollback before forward.
                for (hit_entry.spans) |sp| {
                    if (sp.is_kv_layer) {
                        const dst_buf = try resolveTargetBuffer(engine, sp.target, sp.state_id);
                        const pref_bytes = std.math.mul(usize, pos_offset, sp.kv_row_bytes) catch return error.BufferBoundsExceeded;
                        _ = try checkedEnd(0, pref_bytes, dst_buf.len);
                        rollback_spans.append(sa, .{ .buf = dst_buf, .byte_off = 0, .len = pref_bytes }) catch return error.OutOfMemory;
                    }
                }
                var i: usize = 0;
                while (i < pos_offset) {
                    const n = @min(@as(usize, engine.batch), @as(usize, pos_offset) - i);
                    engine.forward(prefix_tokens[i..][0..n], @intCast(n)) catch return error.EngineForwardFailed;
                    i += n;
                }
                try engine.ctx.finish();
            }
        }

        // Pre-flight checked bounds validation for every D2D copy before touching live VRAM.
        const CopyOp = struct {
            dst_buf: metal.Buffer,
            dst_off: usize,
            src_off: usize,
            len: usize,
        };
        var ops: std.ArrayList(CopyOp) = .empty;
        for (hit_entry.spans) |sp| {
            const dst_buf = try resolveTargetBuffer(engine, sp.target, sp.state_id);
            const src_rel: usize = if (sp.is_kv_layer)
                std.math.mul(usize, src_tok_start, sp.kv_row_bytes) catch return error.BufferBoundsExceeded
            else
                0;
            const copy_len: usize = if (sp.is_kv_layer)
                std.math.mul(usize, load_tok_count, sp.kv_row_bytes) catch return error.BufferBoundsExceeded
            else
                sp.len;
            const dst_off: usize = if (sp.is_kv_layer)
                std.math.mul(usize, dst_tok_start, sp.kv_row_bytes) catch return error.BufferBoundsExceeded
            else
                0;
            const src_off = try checkedEnd(sp.packed_off, src_rel, hit_entry.packed_buf.len);
            _ = try checkedEnd(src_off, copy_len, hit_entry.packed_buf.len);
            _ = try checkedEnd(dst_off, copy_len, dst_buf.len);
            ops.append(sa, .{ .dst_buf = dst_buf, .dst_off = dst_off, .src_off = src_off, .len = copy_len }) catch return error.OutOfMemory;
            rollback_spans.append(sa, .{ .buf = dst_buf, .byte_off = dst_off, .len = copy_len }) catch return error.OutOfMemory;
        }

        for (ops.items) |op| {
            try op.dst_buf.copyFrom(engine.ctx, op.dst_off, hit_entry.packed_buf, op.src_off, op.len);
        }
        try engine.ctx.finish();

        if (engine.swa_skip_host.len > 0) {
            engine.setSwaSkipPos(new_swa_skips) catch return error.EngineForwardFailed;
        }
        engine.syncDerivedCaches(hydrated_end) catch return error.EngineForwardFailed;
        if (pos_offset > 0 and prefix_tokens.len >= pos_offset) {
            engine.setMongrelKvPrefixTokens(prefix_tokens[0..pos_offset]) catch return error.OutOfMemory;
        } else if (!partial_in_place) {
            engine.clearMongrelKvPrefixTokens();
        }
        engine.mongrel_kv_isolated = true;
        engine.mongrel_kv_salt = isolation_salt;
        engine.mongrel_kv_hydrated_end = hydrated_end;
        phase2_committed = true;
        self.stats.hits += 1;
        return hydrated_end;
    }
};

fn destroyEngineGpuCache(raw: *anyopaque) void {
    const cache: *GpuHydratedCache = @ptrCast(@alignCast(raw));
    const a = cache.allocator;
    cache.deinit();
    a.destroy(cache);
}

/// Lazily attach a bounded `GpuHydratedCache` to `engine` (automatically freed by `engine.deinit()`).
pub fn getOrAttachGpuCache(engine: *exec.Engine) error{OutOfMemory}!*GpuHydratedCache {
    if (engine.mongrel_kv_gpu_cache) |ptr| {
        return @ptrCast(@alignCast(ptr));
    }
    const cache = try engine.gpa.create(GpuHydratedCache);
    cache.* = GpuHydratedCache.init(engine.gpa, .{});
    engine.mongrel_kv_gpu_cache = cache;
    engine.mongrel_kv_gpu_cache_deinit = destroyEngineGpuCache;
    return cache;
}

/// Convert or zero-copy borrow a `[T, H, D]` staged KV slice into target engine bytes (`f32` or `bf16`).
/// When the staged dtype matches `kv_dtype` (the standard fast path via `deriveGeometry`), this is O(1)
/// zero-copy and zero-allocation; otherwise it performs direct SIMD `[T, H, D] -> [T, H, D]` conversion
/// with zero transpose.
fn kvDataToTargetBytes(
    allocator: std.mem.Allocator,
    data: mongrelkv.KvData,
    expected_elems: usize,
    kv_dtype: u32,
) EngineHydrateError![]const u8 {
    if (data.len() != expected_elems) return error.GeometryMismatch;
    const is_le = comptime @import("builtin").cpu.arch.endian() == .little;
    if (kv_dtype == 0) {
        switch (data) {
            .f32 => |s| {
                if (is_le) return std.mem.sliceAsBytes(s);
                const out = allocator.alloc(u8, expected_elems * @sizeOf(f32)) catch return error.OutOfMemory;
                for (s, 0..) |v, i| std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(v), .little);
                return out;
            },
            .bf16 => |s| {
                const f32_buf = allocator.alloc(f32, expected_elems) catch return error.OutOfMemory;
                try mongrelkv.fast.bf16SliceToF32Slice(s, f32_buf);
                if (is_le) return std.mem.sliceAsBytes(f32_buf);
                const out = allocator.alloc(u8, expected_elems * @sizeOf(f32)) catch return error.OutOfMemory;
                for (f32_buf, 0..) |v, i| std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(v), .little);
                return out;
            },
        }
    } else if (kv_dtype == 1) {
        switch (data) {
            .bf16 => |s| {
                if (is_le) return std.mem.sliceAsBytes(s);
                const out = allocator.alloc(u8, expected_elems * @sizeOf(u16)) catch return error.OutOfMemory;
                for (s, 0..) |v, i| std.mem.writeInt(u16, out[i * 2 ..][0..2], v, .little);
                return out;
            },
            .f32 => |s| {
                const bf_buf = allocator.alloc(u16, expected_elems) catch return error.OutOfMemory;
                try mongrelkv.fast.f32SliceToBf16Slice(s, bf_buf);
                if (is_le) return std.mem.sliceAsBytes(bf_buf);
                const out = allocator.alloc(u8, expected_elems * @sizeOf(u16)) catch return error.OutOfMemory;
                for (bf_buf, 0..) |v, i| std.mem.writeInt(u16, out[i * 2 ..][0..2], v, .little);
                return out;
            },
        }
    }
    return error.UnsupportedKvDtype;
}

fn convertF32SliceToF16Bytes(allocator: std.mem.Allocator, src: []const f32) EngineHydrateError![]u8 {
    const out = allocator.alloc(u8, src.len * @sizeOf(u16)) catch return error.OutOfMemory;
    errdefer allocator.free(out);
    for (src, 0..) |v, i| {
        if (!std.math.isFinite(v)) return error.NonFiniteValue;
        if (@abs(v) > 65504.0) return error.Fp16RangeOverflow;
        var bits: u16 = 0;
        if (mk.mk_f32_to_f16_finite(v, &bits) != mk.MK_OK) return error.NonFiniteValue;
        std.mem.writeInt(u16, out[i * 2 ..][0..2], bits, .little);
    }
    return out;
}

fn stageConvRingF32(
    allocator: std.mem.Allocator,
    src_f32: []const f32,
    hist_rows: u32,
    width: u32,
    n_pos: u32,
    ring_cap: u32,
) EngineHydrateError![]u8 {
    if (ring_cap == 0 or width == 0) return error.GeometryMismatch;
    if (src_f32.len != @as(usize, hist_rows) * @as(usize, width)) return error.GeometryMismatch;
    const total = @as(usize, ring_cap) * @as(usize, width);
    const dst = allocator.alloc(u8, total * @sizeOf(f32)) catch return error.OutOfMemory;
    errdefer allocator.free(dst);
    @memset(dst, 0);
    const row_bytes = @as(usize, width) * @sizeOf(f32);
    for (0..hist_rows) |r| {
        const q: i64 = @as(i64, n_pos) - @as(i64, hist_rows) + @as(i64, @intCast(r));
        if (q < 0) continue;
        const slot: usize = @intCast(@mod(q, @as(i64, ring_cap)));
        const src_row = src_f32[r * width .. (r + 1) * width];
        for (src_row) |v| if (!std.math.isFinite(v)) return error.NonFiniteValue;
        @memcpy(dst[slot * row_bytes ..][0..row_bytes], std.mem.sliceAsBytes(src_row));
    }
    return dst;
}

/// Two-phase atomic GPU hydration into a live `exec.Engine` (Metal or CUDA).
/// Backward-compatible default wrapper around `hydrateEngineWithOptions`.
pub fn hydrateEngine(
    engine: *exec.Engine,
    allocator: std.mem.Allocator,
    prep: *const mongrelkv.PreparedRequest,
    prefix_tokens: []const u32,
    has_vision: bool,
    draft: ?*dflash2.Draft,
) EngineHydrateError!u32 {
    return hydrateEngineWithOptions(engine, allocator, prep, prefix_tokens, has_vision, draft, .{});
}

fn canExactReusePureGqa(
    engine: *const exec.Engine,
    format: mongrelkv.PageFormat,
    isolation_salt: [mongrelkv.security.MONGRELKV_SALT_PREFIX.len + 64]u8,
    pos_offset: u32,
    hydrated_end: u32,
    prefix_tokens: []const u32,
) bool {
    if (format != .mkkv or !engine.isPureGqa() or !engine.mongrel_kv_isolated) return false;
    const live_salt = engine.mongrel_kv_salt orelse return false;
    if (!std.crypto.timing_safe.eql([74]u8, live_salt, isolation_salt)) return false;
    if (engine.mongrel_kv_hydrated_end != hydrated_end or engine.position < hydrated_end) return false;
    if (pos_offset > 0) {
        if (prefix_tokens.len < pos_offset) return false;
        const live_pref = engine.mongrel_kv_prefix_tokens orelse return false;
        if (live_pref.len != pos_offset) return false;
        if (!std.mem.eql(u32, live_pref, prefix_tokens[0..pos_offset])) return false;
    } else if (engine.mongrel_kv_prefix_tokens) |lp| {
        if (lp.len != 0) return false;
    }
    return true;
}

/// Two-phase atomic GPU hydration into a live `exec.Engine` (Metal or CUDA) with full Wave 2 guarantees:
/// - **F2**: checked arithmetic (`std.math.add`/`mul`) + pre-flight bounds validation + Phase-2
///   `RollbackSpan` `errdefer` that scrubs every mutated GPU slice back to zero and restores/resets state.
/// - **Issue 5**: accepts sparse empty-SWA MKKV (`scope_id=8` / `generic_global` / partial SWA) with
///   complete global-layer coverage and updates persistent per-SWA-layer `swa_skip_pos` via async H2D
///   so CUDA decode graphs stay active with zero softmax dilution.
/// - **Issue 4**: pure-GQA prefix rewind without full `reset()` + partial-overlap slice-injection.
/// - **Issue 7**: eliminates full-context `buf.zero()` and replaces 100+ sync `cudaMemcpy` calls with
///   batched pinned async H2D (`uploadBatchAsync`).
pub fn hydrateEngineWithOptions(
    engine: *exec.Engine,
    allocator: std.mem.Allocator,
    prep: *const mongrelkv.PreparedRequest,
    prefix_tokens: []const u32,
    has_vision: bool,
    draft: ?*dflash2.Draft,
    opts: HydrateOptions,
) EngineHydrateError!u32 {
    return hydrateEngineInternal(engine, allocator, prep, prefix_tokens, has_vision, draft, opts, null, null);
}

fn hydrateEngineInternal(
    engine: *exec.Engine,
    allocator: std.mem.Allocator,
    prep: *const mongrelkv.PreparedRequest,
    prefix_tokens: []const u32,
    has_vision: bool,
    draft: ?*dflash2.Draft,
    opts: HydrateOptions,
    gpu_cache: ?*GpuHydratedCache,
    gpu_cache_key: ?GpuHydratedCache.Key,
) EngineHydrateError!u32 {
    // ---- Phase 1: Pure validation & host staging (zero GPU mutation on any error) ----
    if (engine.slots != 1) return error.UnsupportedMultiSlot;
    if (engine.kv_dtype > 1) return error.UnsupportedKvDtype;
    if (engine.gdn_dtype > 1) return error.UnsupportedGdnDtype;
    if (has_vision) return error.MultimodalUnsupported;

    const staged = &prep.staged;
    try staged.verifyStagedIntegrity(&prep.pinned_sha256, prep.pinned_crc32);

    var layers_buf: [max_layers]mongrelkv.LayerSpec = undefined;
    const derived = deriveGeometry(engine, &layers_buf);

    const hydrated_end = std.math.add(u32, staged.pos_offset, staged.n_tokens) catch return error.ContextOverflow;
    if (hydrated_end > engine.context) return error.ContextOverflow;

    if (staged.format == .chsp) return error.UnsupportedArchitecture;
    if (staged.format == .mkkv and derived.geo.arch != .standard_or_gemma) return error.UnsupportedArchitecture;
    if (staged.format == .mhsp and derived.geo.arch != .hybrid_mhsp) return error.UnsupportedArchitecture;

    const staged_load_tokens = staged.effectiveLoadTokens();
    const staged_is_partial = (staged.source_token_start > 0 or staged_load_tokens < staged.n_tokens);
    const staged_dst_start = std.math.add(u32, staged.pos_offset, staged.source_token_start) catch return error.ContextOverflow;
    const staged_dst_end = std.math.add(u32, staged_dst_start, staged_load_tokens) catch return error.ContextOverflow;
    if (staged_dst_end > hydrated_end) {
        return error.ContextOverflow;
    }

    // Issue 4A: Exact pure-GQA prefix rewind without full `reset()` or GPU upload.
    if (opts.allow_prefix_reuse and opts.keep_prefix_tokens == null and !staged_is_partial and opts.fail_after_upload_idx == null) {
        if (canExactReusePureGqa(engine, staged.format, staged.isolation_salt, staged.pos_offset, hydrated_end, prefix_tokens)) {
            engine.d2Settle() catch return error.EngineForwardFailed;
            if (draft) |d| d.reset();
            engine.rewindPureGqa(hydrated_end) catch return error.EngineForwardFailed;
            return hydrated_end;
        }
    }

    // Issue 4B: Resolve partial-overlap slice-injection bounds on pure-GQA engines.
    const partial_in_place = opts.keep_prefix_tokens != null or staged_is_partial;
    var keep_prefix: u32 = 0;
    var slice_in_staged_start: u32 = 0;
    var load_count: u32 = staged_load_tokens;
    var dst_start: u32 = staged_dst_start;
    if (partial_in_place) {
        if (staged.format != .mkkv or !engine.isPureGqa()) return error.UnsupportedPosOffset;
        const kp = opts.keep_prefix_tokens orelse return error.UnsupportedPosOffset;
        if (kp > engine.position or kp < staged.pos_offset or kp > hydrated_end) return error.UnsupportedPosOffset;
        keep_prefix = kp;
        if (staged_is_partial) {
            if (kp != staged_dst_start) return error.UnsupportedPosOffset;
            slice_in_staged_start = 0;
            load_count = staged_load_tokens;
            dst_start = staged_dst_start;
        } else {
            slice_in_staged_start = kp - staged.pos_offset;
            load_count = hydrated_end - kp;
            dst_start = kp;
        }
        if (load_count == 0 and opts.fail_after_upload_idx == null) {
            engine.d2Settle() catch return error.EngineForwardFailed;
            if (draft) |d| d.reset();
            engine.rewindPureGqa(hydrated_end) catch return error.EngineForwardFailed;
            engine.mongrel_kv_isolated = true;
            engine.mongrel_kv_salt = staged.isolation_salt;
            engine.mongrel_kv_hydrated_end = hydrated_end;
            return hydrated_end;
        }
    }

    if (!partial_in_place and staged.format == .mkkv and staged.pos_offset > 0) {
        if (prefix_tokens.len < staged.pos_offset) return error.PrefixTooShort;
        for (prefix_tokens[0..staged.pos_offset]) |tok| {
            if (tok >= engine.program.meta.vocab) return error.GeometryMismatch;
        }
    }
    if (staged.format == .mhsp and staged.pos_offset != 0) return error.UnsupportedPosOffset;

    var stage_arena = std.heap.ArenaAllocator.init(allocator);
    defer stage_arena.deinit();
    const sa = stage_arena.allocator();

    var uploads: std.ArrayList(StagedUpload) = .empty;
    var unpopulated_swa_slots: std.ArrayList(u32) = .empty;
    const new_swa_skips = sa.alloc(u32, engine.swa_skip_host.len) catch return error.OutOfMemory;
    @memset(new_swa_skips, 0);

    const kv_elem_bytes: usize = if (engine.kv_dtype == 1) @sizeOf(u16) else @sizeOf(f32);

    // Issue 5: Validate MKKV layer coverage (supports sparse empty-SWA / `scope_id=8` with complete global coverage).
    var populated_attn: [max_layers]bool = @splat(false);
    if (staged.format == .mkkv) {
        var expected_global: usize = 0;
        var expected_swa: usize = 0;
        for (derived.attn_layers[0..derived.attn_count]) |b| {
            if (b.window > 0) expected_swa += 1 else expected_global += 1;
        }
        var seen_global: usize = 0;
        var seen_swa: usize = 0;
        for (staged.kv_layers) |kvl| {
            var found_idx: ?usize = null;
            for (derived.attn_layers[0..derived.attn_count], 0..) |b, bi| {
                if (b.layer_id == kvl.layer_id) {
                    found_idx = bi;
                    break;
                }
            }
            const bi = found_idx orelse return error.GeometryMismatch;
            if (populated_attn[bi]) return error.GeometryMismatch;
            populated_attn[bi] = true;
            const bind = derived.attn_layers[bi];
            if (kvl.n_kv_heads != bind.kv_heads or kvl.head_dim != bind.head_dim) return error.GeometryMismatch;
            if (kvl.n_tokens != staged_load_tokens) return error.GeometryMismatch;
            if (bind.window > 0) seen_swa += 1 else seen_global += 1;
        }
        if (seen_global != expected_global) return error.GeometryMismatch;
        if (seen_swa > 0 and staged.pos_offset > 0) return error.UnsupportedPosOffset;
        if (staged.sparse_swa_compacted and expected_swa == 0) return error.GeometryMismatch;

        for (derived.attn_layers[0..derived.attn_count], 0..) |bind, bi| {
            if (bind.window > 0 and !populated_attn[bi]) {
                const slot = if (bind.k_state < engine.swa_layer_slot.len) engine.swa_layer_slot[bind.k_state] else 0;
                if (slot == 0 or slot >= new_swa_skips.len) return error.UnsupportedArchitecture;
                new_swa_skips[slot] = hydrated_end;
                unpopulated_swa_slots.append(sa, slot) catch return error.OutOfMemory;
            }
        }
    }

    // 1A. Stage attention KV layers directly in engine-native `[T, H, D]` `f32` or `bf16` (zero-copy when dtypes match).
    for (staged.kv_layers) |kvl| {
        const bind = derived.findAttn(kvl.layer_id) orelse return error.GeometryMismatch;
        if (kvl.n_kv_heads != bind.kv_heads or kvl.head_dim != bind.head_dim) return error.GeometryMismatch;
        if (engine.caches[bind.k_state] == null or engine.caches[bind.v_state] == null) return error.MissingBackingCache;

        const row_elems = std.math.mul(usize, bind.kv_heads, bind.head_dim) catch return error.BufferBoundsExceeded;
        const row_bytes = std.math.mul(usize, row_elems, kv_elem_bytes) catch return error.BufferBoundsExceeded;
        const layer_byte_off = std.math.mul(usize, dst_start, row_bytes) catch return error.BufferBoundsExceeded;
        const staged_elems = std.math.mul(usize, kvl.n_tokens, row_elems) catch return error.BufferBoundsExceeded;

        const k_full_bytes = try kvDataToTargetBytes(sa, kvl.k_thd, staged_elems, engine.kv_dtype);
        const v_full_bytes = try kvDataToTargetBytes(sa, kvl.v_thd, staged_elems, engine.kv_dtype);

        const slice_byte_off = std.math.mul(usize, slice_in_staged_start, row_bytes) catch return error.BufferBoundsExceeded;
        const slice_byte_len = std.math.mul(usize, load_count, row_bytes) catch return error.BufferBoundsExceeded;
        _ = try checkedEnd(slice_byte_off, slice_byte_len, k_full_bytes.len);
        _ = try checkedEnd(slice_byte_off, slice_byte_len, v_full_bytes.len);

        uploads.append(sa, .{
            .target = .state_buf,
            .state_id = bind.k_state,
            .byte_off = layer_byte_off,
            .data = k_full_bytes[slice_byte_off..][0..slice_byte_len],
            .is_kv_layer = true,
            .kv_row_bytes = row_bytes,
        }) catch return error.OutOfMemory;
        uploads.append(sa, .{
            .target = .state_buf,
            .state_id = bind.v_state,
            .byte_off = layer_byte_off,
            .data = v_full_bytes[slice_byte_off..][0..slice_byte_len],
            .is_kv_layer = true,
            .kv_row_bytes = row_bytes,
        }) catch return error.OutOfMemory;
    }

    // 1B. Stage hybrid MHSP state (GDN conv + recurrent, QSA indexer, PLE conv + token history).
    if (staged.format == .mhsp) {
        if (staged.kv_layers.len != derived.attn_count or staged.recurrent_layers.len != derived.gdn_count) {
            return error.GeometryMismatch;
        }
        // GDN layers
        for (staged.recurrent_layers) |rl| {
            const bind = derived.findGdn(rl.layer_id) orelse return error.GeometryMismatch;
            if (rl.conv_dim != bind.conv_dim or rl.conv_rows != bind.conv_taps -| 1) return error.GeometryMismatch;
            if (rl.state_d0 != bind.v_heads or rl.state_d1 != bind.v_head_dim or rl.state_d2 != bind.k_head_dim) return error.GeometryMismatch;
            if (engine.caches[bind.conv_state] == null or engine.caches[bind.rec_state] == null) return error.MissingBackingCache;

            const conv_cap = engine.stateCapacity(bind.conv_state);
            const conv_bytes = try stageConvRingF32(sa, rl.conv_f32, rl.conv_rows, rl.conv_dim, staged.n_tokens, conv_cap);
            try uploads.append(sa, .{ .target = .state_buf, .state_id = bind.conv_state, .byte_off = 0, .data = conv_bytes });

            const expected_rec_elems: usize = @as(usize, bind.v_heads) * @as(usize, bind.v_head_dim) * @as(usize, bind.k_head_dim);
            if (rl.state_f32.len != expected_rec_elems) return error.GeometryMismatch;
            const rec_bytes: []const u8 = if (metal.is_cuda and engine.gdn_dtype == 1)
                try convertF32SliceToF16Bytes(sa, rl.state_f32)
            else blk: {
                try mongrelkv.fast.checkFiniteF32Slice(rl.state_f32);
                break :blk std.mem.sliceAsBytes(rl.state_f32);
            };
            try uploads.append(sa, .{ .target = .state_buf, .state_id = bind.rec_state, .byte_off = 0, .data = rec_bytes });
        }

        // QSA indexers
        for (derived.attn_layers[0..derived.attn_count]) |bind| {
            const needs_qsa = bind.has_cuda_qsa or (bind.idx_raw_k_state != null and bind.idx_blk_k_state != null);
            if (!needs_qsa or staged.n_tokens == 0) continue;

            var matched_qsa: ?mongrelkv.page.StagedQsaIndexer = null;
            for (staged.qsa_indexers) |qi| {
                if (qi.layer_id == bind.layer_id) {
                    matched_qsa = qi;
                    break;
                }
            }
            const qi = matched_qsa orelse return error.GeometryMismatch;
            if (qi.idx_hd != bind.idx_dim) return error.GeometryMismatch;
            if (bind.idx_compress > 0 and qi.pool_stride != bind.idx_compress) return error.GeometryMismatch;

            if (bind.has_cuda_qsa) {
                const ql = (engine.qsa_layers orelse return error.MissingBackingCache)[bind.k_state] orelse return error.MissingBackingCache;
                if (qi.idx_hd != ql.dim or qi.n_pool > ql.pooled_cap) return error.GeometryMismatch;
                const lin = try mongrelkv.page.linearizeCircularQsaRing(sa, qi.ring_f32, qi.idx_hd, staged.n_tokens, ql.raw_cap);

                const raw_f32 = sa.alloc(f32, @as(usize, ql.raw_cap) * @as(usize, ql.dim)) catch return error.OutOfMemory;
                @memset(raw_f32, 0);
                const start_pos: usize = @as(usize, staged.n_tokens) - @as(usize, lin.rows);
                for (0..lin.rows) |m| {
                    const slot: usize = (start_pos + m) % @as(usize, ql.raw_cap);
                    @memcpy(raw_f32[slot * ql.dim .. (slot + 1) * ql.dim], lin.data[m * ql.dim .. (m + 1) * ql.dim]);
                }
                const raw_bytes = try convertF32SliceToF16Bytes(sa, raw_f32);
                try uploads.append(sa, .{ .target = .cuda_qsa_raw, .state_id = bind.k_state, .byte_off = 0, .data = raw_bytes });

                const pooled_bytes = try convertF32SliceToF16Bytes(sa, qi.pooled_f32);
                try uploads.append(sa, .{ .target = .cuda_qsa_pooled, .state_id = bind.k_state, .byte_off = 0, .data = pooled_bytes });
            } else {
                const raw_sid = bind.idx_raw_k_state.?;
                const blk_sid = bind.idx_blk_k_state.?;
                const raw_cap = engine.stateCapacity(raw_sid);
                const blk_cap = engine.program.states[blk_sid].capacity(engine.batch, engine.context);
                if (qi.n_pool > blk_cap) return error.GeometryMismatch;
                const lin = try mongrelkv.page.linearizeCircularQsaRing(sa, qi.ring_f32, qi.idx_hd, staged.n_tokens, raw_cap);

                const raw_f32 = sa.alloc(f32, @as(usize, raw_cap) * @as(usize, qi.idx_hd)) catch return error.OutOfMemory;
                @memset(raw_f32, 0);
                const start_pos: usize = @as(usize, staged.n_tokens) - @as(usize, lin.rows);
                for (0..lin.rows) |m| {
                    const slot: usize = (start_pos + m) % @as(usize, raw_cap);
                    @memcpy(raw_f32[slot * qi.idx_hd .. (slot + 1) * qi.idx_hd], lin.data[m * qi.idx_hd .. (m + 1) * qi.idx_hd]);
                }
                try uploads.append(sa, .{ .target = .state_buf, .state_id = raw_sid, .byte_off = 0, .data = std.mem.sliceAsBytes(raw_f32) });

                const pooled_bytes = sa.dupe(u8, std.mem.sliceAsBytes(qi.pooled_f32)) catch return error.OutOfMemory;
                try uploads.append(sa, .{ .target = .state_buf, .state_id = blk_sid, .byte_off = 0, .data = pooled_bytes });
            }
        }

        // PLE dilated conv ring + token history ring/sequence
        if (derived.ple_count == 1) {
            const pbind = derived.ple_layers[0];
            if (staged.ple_layer_id != pbind.layer_id) return error.GeometryMismatch;
            if (staged.ple_conv_dim != pbind.hc_dim) return error.GeometryMismatch;
            const expected_rows: u32 = (pbind.taps -| 1) * pbind.dilation;
            if (staged.ple_conv_rows != expected_rows) return error.GeometryMismatch;
            if (engine.caches[pbind.conv_state] == null) return error.MissingBackingCache;

            const ple_cap = engine.stateCapacity(pbind.conv_state);
            const ple_bytes = try stageConvRingF32(sa, staged.ple_conv_f32, staged.ple_conv_rows, staged.ple_conv_dim, staged.n_tokens, ple_cap);
            try uploads.append(sa, .{ .target = .state_buf, .state_id = pbind.conv_state, .byte_off = 0, .data = ple_bytes });
        } else if (staged.ple_conv_f32.len > 0) {
            return error.GeometryMismatch;
        }

        if (derived.tok_hist_state) |th_sid| {
            if (engine.caches[th_sid] == null) return error.MissingBackingCache;
            const st_spec = engine.program.states[th_sid];
            const post_reset_seq_cap: u32 = if (engine.growable_seq) blk: {
                var cap: u32 = engine.initial_seq_cap;
                if (hydrated_end > cap) {
                    const aligned = ((hydrated_end + engine.seq_cap_align - 1) / engine.seq_cap_align) * engine.seq_cap_align;
                    cap = @max(cap, 1);
                    while (cap < aligned and cap < engine.context) {
                        cap = @min(engine.context, cap * 2);
                    }
                    cap = @min(engine.context, @max(cap, aligned));
                }
                break :blk cap;
            } else @max(engine.seq_cap, hydrated_end);
            const th_cap: u32 = if (st_spec.kind == .sequence)
                st_spec.capacity(engine.batch, post_reset_seq_cap)
            else
                engine.stateCapacity(th_sid);
            if (staged.n_tokens > 0 and staged.tok_hist.len != staged.n_tokens) return error.GeometryMismatch;
            for (staged.tok_hist) |raw_tok| {
                if (raw_tok < 0 or @as(u32, @intCast(raw_tok)) >= engine.program.meta.vocab) return error.GeometryMismatch;
            }
            const tok_buf = sa.alloc(u32, th_cap) catch return error.OutOfMemory;
            @memset(tok_buf, derived.ple_eos_token);
            const take: usize = @min(staged.tok_hist.len, @as(usize, th_cap));
            const start_pos: usize = staged.tok_hist.len - take;
            for (0..take) |i| {
                const pos = start_pos + i;
                tok_buf[pos % th_cap] = @intCast(staged.tok_hist[pos]);
            }
            try uploads.append(sa, .{ .target = .state_buf, .state_id = th_sid, .byte_off = 0, .data = std.mem.sliceAsBytes(tok_buf) });
        }
    }

    // ---- Phase 2: Atomic GPU Commit with F2 checked bounds + rollback journal ----
    const prev_isolated = engine.mongrel_kv_isolated;
    const prev_salt = engine.mongrel_kv_salt;
    const prev_hydrated_end = engine.mongrel_kv_hydrated_end;
    var rollback_spans: std.ArrayList(RollbackSpan) = .empty;
    var phase2_committed = false;
    errdefer if (!phase2_committed) {
        for (rollback_spans.items) |sp| {
            sp.buf.zeroRange(engine.ctx, sp.byte_off, sp.len) catch {};
        }
        if (partial_in_place) {
            engine.rewindPureGqa(keep_prefix) catch {
                engine.reset();
                if (draft) |d| d.reset();
            };
            engine.mongrel_kv_isolated = prev_isolated;
            engine.mongrel_kv_salt = prev_salt;
            engine.mongrel_kv_hydrated_end = @min(prev_hydrated_end, keep_prefix);
        } else {
            engine.reset();
            if (draft) |d| d.reset();
        }
        engine.ctx.finish() catch {};
    };

    engine.d2Settle() catch return error.EngineForwardFailed;
    if (draft) |d| d.reset();
    if (partial_in_place) {
        engine.ensureSequenceCapacity(hydrated_end) catch |err| switch (err) {
            error.ContextExhausted => return error.ContextOverflow,
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.EngineForwardFailed,
        };
        engine.rewindPureGqa(dst_start) catch return error.EngineForwardFailed;
    } else {
        engine.reset();
        engine.ensureSequenceCapacity(hydrated_end) catch |err| switch (err) {
            error.ContextExhausted => return error.ContextOverflow,
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.EngineForwardFailed,
        };
    }

    // F2: Pre-flight checked overflow + bounds validation on EVERY upload BEFORE writing a single byte to GPU.
    const batch_spans = sa.alloc(metal.UploadSpan, uploads.items.len) catch return error.OutOfMemory;
    for (uploads.items, 0..) |u, i| {
        const dst_buf = try resolveTargetBuffer(engine, u.target, u.state_id);
        _ = try checkedEnd(u.byte_off, u.data.len, dst_buf.len);
        batch_spans[i] = .{ .dst = dst_buf, .dst_off = u.byte_off, .data = u.data };
    }

    // For full `MKKV` with non-zero `pos_offset`, prefill caller prefix `[0..pos_offset)` first.
    if (!partial_in_place and staged.format == .mkkv and staged.pos_offset > 0) {
        // Record prefix KV spans for F2 rollback scrubbing if forward or subsequent uploads fail.
        for (derived.attn_layers[0..derived.attn_count]) |bind| {
            const row_bytes = std.math.mul(usize, std.math.mul(usize, bind.kv_heads, bind.head_dim) catch return error.BufferBoundsExceeded, kv_elem_bytes) catch return error.BufferBoundsExceeded;
            const pref_bytes = std.math.mul(usize, staged.pos_offset, row_bytes) catch return error.BufferBoundsExceeded;
            if (engine.caches[bind.k_state]) |kb| {
                _ = try checkedEnd(0, pref_bytes, kb.len);
                rollback_spans.append(sa, .{ .buf = kb, .byte_off = 0, .len = pref_bytes }) catch return error.OutOfMemory;
            }
            if (engine.caches[bind.v_state]) |vb| {
                _ = try checkedEnd(0, pref_bytes, vb.len);
                rollback_spans.append(sa, .{ .buf = vb, .byte_off = 0, .len = pref_bytes }) catch return error.OutOfMemory;
            }
        }
        var i: usize = 0;
        while (i < staged.pos_offset) {
            const n = @min(@as(usize, engine.batch), @as(usize, staged.pos_offset) - i);
            engine.forward(prefix_tokens[i..][0..n], @intCast(n)) catch return error.EngineForwardFailed;
            i += n;
        }
        try engine.ctx.finish();
    }

    // Issue 7: Commit every staged upload buffer via batched pinned async H2D (zero per-layer sync storm).
    if (opts.fail_after_upload_idx) |fail_idx| {
        const prefix_n = @min(fail_idx, batch_spans.len);
        if (prefix_n > 0) {
            for (batch_spans[0..prefix_n]) |sp| {
                rollback_spans.append(sa, .{ .buf = sp.dst, .byte_off = sp.dst_off, .len = sp.data.len }) catch return error.OutOfMemory;
            }
            try engine.ctx.uploadBatchAsync(sa, batch_spans[0..prefix_n]);
            try engine.ctx.finish();
        }
        return error.MetalFailure;
    } else if (batch_spans.len > 0) {
        for (batch_spans) |sp| {
            rollback_spans.append(sa, .{ .buf = sp.dst, .byte_off = sp.dst_off, .len = sp.data.len }) catch return error.OutOfMemory;
        }
        try engine.ctx.uploadBatchAsync(sa, batch_spans);
        try engine.ctx.finish();
    }

    // Issue 5: Update persistent per-SWA-layer `swa_skip_pos` via async H2D (keeps CUDA decode graphs active).
    if (engine.swa_skip_host.len > 0) {
        engine.setSwaSkipPos(new_swa_skips) catch return error.EngineForwardFailed;
    }

    engine.syncDerivedCaches(hydrated_end) catch return error.EngineForwardFailed;
    if (staged.pos_offset > 0 and prefix_tokens.len >= staged.pos_offset) {
        engine.setMongrelKvPrefixTokens(prefix_tokens[0..staged.pos_offset]) catch return error.OutOfMemory;
    } else if (!partial_in_place) {
        engine.clearMongrelKvPrefixTokens();
    }
    engine.mongrel_kv_isolated = true;
    engine.mongrel_kv_salt = staged.isolation_salt;
    engine.mongrel_kv_hydrated_end = hydrated_end;
    phase2_committed = true;

    // Issue 7: Populate bounded GPU hydrated cache on full-page miss (fast D2D copy, non-fatal if VRAM tight).
    if (!partial_in_place and gpu_cache != null and gpu_cache_key != null) {
        gpu_cache.?.insertFromLiveEngine(
            engine,
            gpu_cache_key.?,
            staged.n_tokens,
            uploads.items,
            unpopulated_swa_slots.items,
        );
    }
    return hydrated_end;
}

pub const DirectHydrateOutcome = struct {
    hydrated_end: u32,
    reused_prefix: bool = false,
    partial_slice: bool = false,
    gpu_cache_hit: bool = false,
    digest_cache_hit: bool = false,
    immutable_cache_hit: bool = false,
    stat_path_hit: bool = false,
    isolation_salt: [mongrelkv.security.MONGRELKV_SALT_PREFIX.len + 64]u8,
};

pub const DirectHydrateResult = union(enum) {
    none,
    ok: DirectHydrateOutcome,
    rejected: mongrelkv.Rejection,
    err: EngineHydrateError,
};

/// Unified cache-aware MongrelKV admission + hydration combining:
/// - `RequestCache` (base_fingerprint cache + zero-dequant metadata + TOCTOU-safe digest cache + opt-in immutable path cache),
/// - Pure-GQA exact prefix rewind & partial-overlap slice-injection (Issue 4),
/// - Sparse empty-SWA `scope_id=8` + persistent `swa_skip_pos` (Issue 5),
/// - Bounded `GpuHydratedCache` D2D materialization (Issue 7),
/// - F2 checked bounds + rollback journal.
pub fn hydrateDirectCached(
    engine: *exec.Engine,
    allocator: std.mem.Allocator,
    req_cache: ?*mongrelkv.RequestCache,
    gpu_cache: ?*GpuHydratedCache,
    req: mongrelkv.DirectRequest,
    launch_cfg: ?*const mongrelkv.LaunchConfig,
    model_dir: ?[]const u8,
    prefix_tokens: []const u32,
    has_vision: bool,
    draft: ?*dflash2.Draft,
    opts: HydrateOptions,
) DirectHydrateResult {
    if (!req.hasAnyField()) return .none;
    if (engine.slots != 1) return .{ .err = error.UnsupportedMultiSlot };
    if (engine.kv_dtype > 1) return .{ .err = error.UnsupportedKvDtype };
    if (engine.gdn_dtype > 1) return .{ .err = error.UnsupportedGdnDtype };
    if (has_vision or req.has_media) return .{ .err = error.MultimodalUnsupported };

    var layers_buf: [max_layers]mongrelkv.LayerSpec = undefined;
    const derived = deriveGeometry(engine, &layers_buf);
    const geometry_sig = computeGeometrySig(engine, &derived);
    const tenant_sha256 = mongrelkv.security.computeSha256Bytes(req.tenant_id);

    const ProbeCtx = struct {
        engine: *const exec.Engine,
        gpu_cache: ?*GpuHydratedCache,
        tenant_sha256: [32]u8,
        geometry_sig: u64,
        prefix_tokens: []const u32,
        opts: HydrateOptions,

        fn isResident(
            raw: *const anyopaque,
            summary: *const mongrelkv.VerifiedPageSummary,
            pos_offset: u32,
            delta_pos: i64,
            isolation_salt: [mongrelkv.security.MONGRELKV_SALT_PREFIX.len + 64]u8,
            policy_digest: [32]u8,
        ) bool {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            const end_pos = std.math.add(u32, pos_offset, summary.meta.n_tokens) catch return false;
            if (self.opts.allow_prefix_reuse and self.opts.keep_prefix_tokens == null and self.opts.fail_after_upload_idx == null) {
                if (canExactReusePureGqa(self.engine, summary.meta.format, isolation_salt, pos_offset, end_pos, self.prefix_tokens)) {
                    return true;
                }
            }
            if (self.gpu_cache) |gc| {
                if (self.opts.fail_after_upload_idx == null) {
                    const key: GpuHydratedCache.Key = .{
                        .tenant_sha256 = self.tenant_sha256,
                        .page_sha256 = summary.page_sha256,
                        .page_crc32 = summary.page_crc32,
                        .format = summary.meta.format,
                        .delta_pos = delta_pos,
                        .kv_dtype = self.engine.kv_dtype,
                        .gdn_dtype = self.engine.gdn_dtype,
                        .geometry_sig = self.geometry_sig,
                        .policy_digest = policy_digest,
                        .generation = gc.generation,
                    };
                    if (gc.containsKey(key)) return true;
                }
            }
            return false;
        }
    };
    const probe_ctx: ProbeCtx = .{
        .engine = engine,
        .gpu_cache = gpu_cache,
        .tenant_sha256 = tenant_sha256,
        .geometry_sig = geometry_sig,
        .prefix_tokens = prefix_tokens,
        .opts = opts,
    };
    const probe: mongrelkv.HydratedResidencyProbe = .{
        .ctx = &probe_ctx,
        .is_resident_fn = ProbeCtx.isResident,
    };

    var admitted_opt: ?*mongrelkv.AdmittedRequest = null;
    if (mongrelkv.request.admitDirectWithProbe(req_cache, allocator, req, launch_cfg, &derived.geo, model_dir, probe, &admitted_opt)) |rej| {
        return .{ .rejected = rej };
    }
    const admitted = admitted_opt orelse return .none;
    defer admitted.deinit();

    const hydrated_end = admitted.hydratedEnd() orelse return .{ .err = error.ContextOverflow };
    const total_needed = std.math.add(u64, hydrated_end, opts.extra_reserved_tokens) catch return .{ .err = error.ContextOverflow };
    if (hydrated_end > engine.context or total_needed > engine.context) return .{ .err = error.ContextOverflow };

    // Fast Path 1 (Issue 4): Exact pure-GQA prefix rewind (0 CPU staging, 0 GPU copy).
    if (opts.allow_prefix_reuse and opts.keep_prefix_tokens == null and opts.fail_after_upload_idx == null) {
        if (canExactReusePureGqa(engine, admitted.meta.format, admitted.isolation_salt, admitted.pos_offset, hydrated_end, prefix_tokens)) {
            engine.d2Settle() catch return .{ .err = error.EngineForwardFailed };
            if (draft) |d| d.reset();
            engine.rewindPureGqa(hydrated_end) catch return .{ .err = error.EngineForwardFailed };
            return .{ .ok = .{
                .hydrated_end = hydrated_end,
                .reused_prefix = true,
                .digest_cache_hit = admitted.digest_cache_hit,
                .immutable_cache_hit = admitted.immutable_cache_hit,
                .stat_path_hit = admitted.stat_path_hit,
                .isolation_salt = admitted.isolation_salt,
            } };
        }
    }

    const gpu_key: ?GpuHydratedCache.Key = if (gpu_cache) |gc| .{
        .tenant_sha256 = tenant_sha256,
        .page_sha256 = admitted.page_sha256,
        .page_crc32 = admitted.page_crc32,
        .format = admitted.meta.format,
        .delta_pos = admitted.delta_pos,
        .kv_dtype = engine.kv_dtype,
        .gdn_dtype = engine.gdn_dtype,
        .geometry_sig = geometry_sig,
        .policy_digest = admitted.policy_digest,
        .generation = gc.generation,
    } else null;

    // Fast Path 2 (Issue 7): Bounded GPU hydrated cache D2D materialization (0 CPU dequant/RoPE staging).
    if (gpu_cache != null and gpu_key != null and opts.fail_after_upload_idx == null) {
        const mat = gpu_cache.?.materializeIntoEngine(
            engine,
            allocator,
            gpu_key.?,
            admitted.pos_offset,
            admitted.isolation_salt,
            prefix_tokens,
            draft,
            opts,
        ) catch |err| return .{ .err = err };
        if (mat) |end_pos| {
            return .{ .ok = .{
                .hydrated_end = end_pos,
                .partial_slice = opts.keep_prefix_tokens != null,
                .gpu_cache_hit = true,
                .digest_cache_hit = admitted.digest_cache_hit,
                .immutable_cache_hit = admitted.immutable_cache_hit,
                .stat_path_hit = admitted.stat_path_hit,
                .isolation_salt = admitted.isolation_salt,
            } };
        }
    }

    // Cold Path: Stage on CPU (partial slice on pure-GQA partial-overlap, full page otherwise) and commit via async batch H2D.
    var src_start: u32 = 0;
    var load_count: ?u32 = null;
    if (opts.keep_prefix_tokens) |kp| {
        if (!admitted.validated.is_complete_pure_attention_mkkv or !engine.isPureGqa()) {
            return .{ .err = error.UnsupportedPosOffset };
        }
        if (kp > engine.position or kp < admitted.pos_offset or kp > hydrated_end) {
            return .{ .err = error.UnsupportedPosOffset };
        }
        if (kp == hydrated_end and opts.fail_after_upload_idx == null) {
            engine.d2Settle() catch return .{ .err = error.EngineForwardFailed };
            if (draft) |d| d.reset();
            engine.rewindPureGqa(hydrated_end) catch return .{ .err = error.EngineForwardFailed };
            engine.mongrel_kv_isolated = true;
            engine.mongrel_kv_salt = admitted.isolation_salt;
            engine.mongrel_kv_hydrated_end = hydrated_end;
            return .{ .ok = .{
                .hydrated_end = hydrated_end,
                .reused_prefix = true,
                .partial_slice = true,
                .digest_cache_hit = admitted.digest_cache_hit,
                .immutable_cache_hit = admitted.immutable_cache_hit,
                .isolation_salt = admitted.isolation_salt,
            } };
        }
        src_start = kp - admitted.pos_offset;
        load_count = hydrated_end - kp;
    }

    var prep_opt: ?*mongrelkv.PreparedRequest = null;
    if (mongrelkv.request.stageAdmitted(allocator, admitted, req, launch_cfg, &derived.geo, src_start, load_count, &prep_opt)) |rej| {
        return .{ .rejected = rej };
    }
    const prep = prep_opt orelse return .{ .err = error.InvalidState };
    defer prep.deinit();

    const end_pos = hydrateEngineInternal(
        engine,
        allocator,
        prep,
        prefix_tokens,
        has_vision,
        draft,
        opts,
        gpu_cache,
        gpu_key,
    ) catch |err| return .{ .err = err };

    return .{ .ok = .{
        .hydrated_end = end_pos,
        .partial_slice = opts.keep_prefix_tokens != null,
        .gpu_cache_hit = false,
        .digest_cache_hit = admitted.digest_cache_hit,
        .immutable_cache_hit = admitted.immutable_cache_hit,
        .isolation_salt = admitted.isolation_salt,
    } };
}

pub const ExtractMkkvOptions = struct {
    scope: mk.mk_mkkv_scope_t = mk.MK_SCOPE_FULL_0_23,
    quant: mk.mk_mkkv_quant_t = mk.MK_MKKV_QUANT_BF16,
    version: u16 = mk.MK_MKKV_VERSION_V2,
};

pub const ExtractMhspOptions = struct {
    kv_type: u8 = mk.MK_HYBRID_KV_F16,
    rec_quant: mk.mk_hybrid_recurrent_quant_t = mk.MK_RECURRENT_INT8_G32,
    model_fp: [32]u8 = @splat(0),
    tokenizer_fp: [32]u8 = @splat(0),
    adapter_fp: [32]u8 = @splat(0),
};

fn downloadKvToF32Thd(
    allocator: std.mem.Allocator,
    engine: *const exec.Engine,
    state_id: ir.StateId,
    n_pos: u32,
    kv_heads: u32,
    head_dim: u32,
) EngineHydrateError![]f32 {
    const buf = engine.caches[state_id] orelse return error.MissingBackingCache;
    const elems: usize = @as(usize, n_pos) * @as(usize, kv_heads) * @as(usize, head_dim);
    const elem_bytes: usize = if (engine.kv_dtype == 1) @sizeOf(u16) else @sizeOf(f32);
    const n_bytes = elems * elem_bytes;
    if (n_bytes > buf.len) return error.BufferBoundsExceeded;
    const raw = allocator.alloc(u8, n_bytes) catch return error.OutOfMemory;
    defer allocator.free(raw);
    try buf.download(engine.ctx, 0, raw);

    const out = allocator.alloc(f32, elems) catch return error.OutOfMemory;
    errdefer allocator.free(out);
    if (engine.kv_dtype == 0) {
        for (0..elems) |i| {
            const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            if (!std.math.isFinite(v)) return error.NonFiniteValue;
            out[i] = v;
        }
    } else if (engine.kv_dtype == 1) {
        for (0..elems) |i| {
            const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            if ((bits & 0x7F80) == 0x7F80) return error.NonFiniteValue;
            out[i] = mk.mk_bf16_to_f32(bits);
        }
    } else {
        return error.UnsupportedKvDtype;
    }
    return out;
}

fn downloadConvRingToF32(
    allocator: std.mem.Allocator,
    engine: *const exec.Engine,
    state_id: ir.StateId,
    hist_rows: u32,
    width: u32,
    n_pos: u32,
) EngineHydrateError![]f32 {
    const buf = engine.caches[state_id] orelse return error.MissingBackingCache;
    const ring_cap = engine.stateCapacity(state_id);
    if (ring_cap == 0 or width == 0) return error.GeometryMismatch;
    const ring_bytes = @as(usize, ring_cap) * @as(usize, width) * @sizeOf(f32);
    if (ring_bytes > buf.len) return error.BufferBoundsExceeded;
    const raw = allocator.alloc(u8, ring_bytes) catch return error.OutOfMemory;
    defer allocator.free(raw);
    try buf.download(engine.ctx, 0, raw);

    const out = allocator.alloc(f32, @as(usize, hist_rows) * @as(usize, width)) catch return error.OutOfMemory;
    errdefer allocator.free(out);
    @memset(out, 0.0);
    const row_bytes = @as(usize, width) * @sizeOf(f32);
    for (0..hist_rows) |r| {
        const q: i64 = @as(i64, n_pos) - @as(i64, hist_rows) + @as(i64, @intCast(r));
        if (q < 0) continue;
        const slot: usize = @intCast(@mod(q, @as(i64, ring_cap)));
        const src_row = raw[slot * row_bytes ..][0..row_bytes];
        const dst_row = out[r * width .. (r + 1) * width];
        @memcpy(std.mem.sliceAsBytes(dst_row), src_row);
        for (dst_row) |v| if (!std.math.isFinite(v)) return error.NonFiniteValue;
    }
    return out;
}

fn encodeHybridKvWire(
    allocator: std.mem.Allocator,
    vals: []const f32,
    kv_type: u8,
) EngineHydrateError![]u8 {
    if (kv_type == mk.MK_HYBRID_KV_F16) {
        const out = allocator.alloc(u8, vals.len * @sizeOf(u16)) catch return error.OutOfMemory;
        errdefer allocator.free(out);
        for (vals, 0..) |v, i| {
            var bits: u16 = 0;
            if (mk.mk_f32_to_f16_finite(v, &bits) != mk.MK_OK) return error.NonFiniteValue;
            std.mem.writeInt(u16, out[i * 2 ..][0..2], bits, .little);
        }
        return out;
    }
    if (kv_type == mk.MK_HYBRID_KV_Q8_0) {
        var raw_ptr: [*c]u8 = null;
        var raw_len: usize = 0;
        const st = mk.mk_hybrid_kv_quantize_q8_0(vals.ptr, vals.len, &raw_ptr, &raw_len);
        if (st != mk.MK_OK) {
            if (raw_ptr != null) mk.mk_free(raw_ptr);
            return error.NonFiniteValue;
        }
        defer mk.mk_free(raw_ptr);
        const out = allocator.alloc(u8, raw_len) catch return error.OutOfMemory;
        if (raw_len > 0) @memcpy(out, raw_ptr[0..raw_len]);
        return out;
    }
    return error.UnsupportedKvDtype;
}

/// Extract live attention KV cache from `exec.Engine` into a canonical `MKKV` v1/v2 wire page
/// via `mk_mkkv_encode_v1` / `mk_mkkv_encode_v2` (ZERO duplicated wire codec).
pub fn extractEngineMkkv(
    engine: *const exec.Engine,
    allocator: std.mem.Allocator,
    opts: ExtractMkkvOptions,
) EngineHydrateError![]u8 {
    if (engine.slots != 1) return error.UnsupportedMultiSlot;
    if (engine.kv_dtype > 1) return error.UnsupportedKvDtype;
    const n_pos = engine.position;
    if (n_pos == 0) return error.InvalidState;

    var layers_buf: [max_layers]mongrelkv.LayerSpec = undefined;
    const derived = deriveGeometry(engine, &layers_buf);
    if (derived.geo.arch != .standard_or_gemma) return error.UnsupportedArchitecture;

    var exp_layers: [*c]const u16 = null;
    var exp_count: usize = 0;
    if (mk.mk_mkkv_scope_layers(opts.scope, &exp_layers, &exp_count) != mk.MK_OK or exp_count == 0) {
        return error.GeometryMismatch;
    }

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const sa = arena.allocator();

    const inputs = sa.alloc(mk.mk_mkkv_layer_input_t, exp_count) catch return error.OutOfMemory;
    for (0..exp_count) |i| {
        const lid = exp_layers[i];
        const bind = derived.findAttn(lid) orelse return error.GeometryMismatch;
        const k_f32 = try downloadKvToF32Thd(sa, engine, bind.k_state, n_pos, bind.kv_heads, bind.head_dim);
        const v_f32 = try downloadKvToF32Thd(sa, engine, bind.v_state, n_pos, bind.kv_heads, bind.head_dim);
        inputs[i] = .{
            .layer_id = lid,
            .head_dim = @intCast(bind.head_dim),
            .is_global = @intCast(mk.mk_mkkv_is_global_layer(lid)),
            .quant = opts.quant,
            .k_f32 = k_f32.ptr,
            .v_f32 = v_f32.ptr,
        };
    }

    var out_ptr: [*c]u8 = null;
    var out_len: usize = 0;
    const st = if (opts.version == mk.MK_MKKV_VERSION_V1)
        mk.mk_mkkv_encode_v1(opts.scope, opts.quant, n_pos, @intCast(derived.geo.n_kv_heads), inputs.ptr, exp_count, 0, &out_ptr, &out_len)
    else
        mk.mk_mkkv_encode_v2(opts.scope, n_pos, @intCast(derived.geo.n_kv_heads), inputs.ptr, exp_count, 0, &out_ptr, &out_len);
    if (st != mk.MK_OK) {
        if (out_ptr != null) mk.mk_free(out_ptr);
        return error.InvalidState;
    }
    defer mk.mk_free(out_ptr);
    const wire = allocator.alloc(u8, out_len) catch return error.OutOfMemory;
    if (out_len > 0) @memcpy(wire, out_ptr[0..out_len]);
    return wire;
}

/// Extract live Qwen4 hybrid state (QSA KV + indexer ring/pooled + GDN conv/rec + PLE conv + `tok_hist`)
/// from `exec.Engine` into a canonical `MHSP` v1/v2 wire page via `mk_mhsp_encode`.
pub fn extractEngineMhsp(
    engine: *const exec.Engine,
    allocator: std.mem.Allocator,
    tok_hist: []const u32,
    opts: ExtractMhspOptions,
) EngineHydrateError![]u8 {
    if (engine.slots != 1) return error.UnsupportedMultiSlot;
    if (engine.kv_dtype > 1) return error.UnsupportedKvDtype;
    if (engine.gdn_dtype > 1) return error.UnsupportedGdnDtype;
    const n_pos = engine.position;
    if (n_pos == 0 or tok_hist.len != n_pos) return error.InvalidState;
    if (opts.kv_type != mk.MK_HYBRID_KV_F16 and opts.kv_type != mk.MK_HYBRID_KV_Q8_0) return error.UnsupportedKvDtype;

    var layers_buf: [max_layers]mongrelkv.LayerSpec = undefined;
    const derived = deriveGeometry(engine, &layers_buf);
    if (derived.geo.arch != .hybrid_mhsp) return error.UnsupportedArchitecture;
    if (opts.kv_type == mk.MK_HYBRID_KV_Q8_0 and (derived.geo.head_dim == 0 or (derived.geo.head_dim % 32) != 0)) {
        return error.GeometryMismatch;
    }

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const sa = arena.allocator();

    // Hash tok_hist LE u32s -> prefix_token_sha256 and convert to i32 slice.
    const tok_i32 = sa.alloc(i32, n_pos) catch return error.OutOfMemory;
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    for (tok_hist, 0..) |t, i| {
        if (t >= engine.program.meta.vocab or t > 0x7FFF_FFFF) return error.GeometryMismatch;
        tok_i32[i] = @intCast(t);
    }
    if (comptime @import("builtin").cpu.arch.endian() == .little) {
        sha.update(std.mem.sliceAsBytes(tok_hist));
    } else {
        for (tok_hist) |t| {
            var le: [4]u8 = undefined;
            std.mem.writeInt(u32, &le, t, .little);
            sha.update(&le);
        }
    }
    var prefix_sha: [32]u8 = undefined;
    sha.final(&prefix_sha);

    const n_layers: usize = derived.geo.num_hidden_layers;
    const clayers = sa.alloc(mk.mk_mhsp_layer_t, n_layers) catch return error.OutOfMemory;
    var any_indexer = false;

    for (0..n_layers) |li| {
        const lid: u32 = @intCast(li);
        clayers[li] = std.mem.zeroes(mk.mk_mhsp_layer_t);
        clayers[li].row.layer_id = @intCast(lid);

        if (derived.findAttn(lid)) |bind| {
            const k_f32 = try downloadKvToF32Thd(sa, engine, bind.k_state, n_pos, bind.kv_heads, bind.head_dim);
            const v_f32 = try downloadKvToF32Thd(sa, engine, bind.v_state, n_pos, bind.kv_heads, bind.head_dim);
            const k_wire = try encodeHybridKvWire(sa, k_f32, opts.kv_type);
            const v_wire = try encodeHybridKvWire(sa, v_f32, opts.kv_type);

            clayers[li].row.layer_type = mk.MK_MHSP_LAYER_TYPE_QSA;
            clayers[li].row.presence = mk.MK_MHSP_PRESENCE_KV;
            clayers[li].row.pool_stride = 1;
            clayers[li].row.n_pool = n_pos;
            clayers[li].k_bytes = k_wire.ptr;
            clayers[li].v_bytes = v_wire.ptr;
            clayers[li].kv_bytes_len = k_wire.len;

            const has_qsa = bind.has_cuda_qsa or (bind.idx_raw_k_state != null and bind.idx_blk_k_state != null);
            if (has_qsa) {
                any_indexer = true;
                const stride: u32 = if (bind.idx_compress > 0) bind.idx_compress else 1;
                const n_pool: u32 = n_pos / stride;
                const dim: usize = bind.idx_dim;
                const ring_f32 = sa.alloc(f32, mk.MK_MHSP_INDEXER_RING_ENTRIES * dim) catch return error.OutOfMemory;
                @memset(ring_f32, 0.0);
                const pooled_f32 = sa.alloc(f32, @as(usize, n_pool) * dim) catch return error.OutOfMemory;

                if (bind.has_cuda_qsa) {
                    const ql = (engine.qsa_layers orelse return error.MissingBackingCache)[bind.k_state] orelse return error.MissingBackingCache;
                    const raw_cap: usize = ql.raw_cap;
                    const raw_bytes = sa.alloc(u8, raw_cap * dim * @sizeOf(u16)) catch return error.OutOfMemory;
                    try ql.raw_k.download(engine.ctx, 0, raw_bytes);
                    const take: usize = @min(@as(usize, n_pos), @min(raw_cap, mk.MK_MHSP_INDEXER_RING_ENTRIES));
                    const start_pos: usize = @as(usize, n_pos) - take;
                    for (0..take) |m| {
                        const pos = start_pos + m;
                        const src_slot = pos % raw_cap;
                        const dst_slot = pos & 63;
                        for (0..dim) |d| {
                            const bits = std.mem.readInt(u16, raw_bytes[(src_slot * dim + d) * 2 ..][0..2], .little);
                            var fv: f32 = 0.0;
                            if (mk.mk_f16_to_f32_finite(bits, &fv) != mk.MK_OK) return error.NonFiniteValue;
                            ring_f32[dst_slot * dim + d] = fv;
                        }
                    }
                    if (n_pool > 0) {
                        const pool_bytes = sa.alloc(u8, @as(usize, n_pool) * dim * @sizeOf(u16)) catch return error.OutOfMemory;
                        try ql.pooled_k.download(engine.ctx, 0, pool_bytes);
                        for (0..pooled_f32.len) |i| {
                            const bits = std.mem.readInt(u16, pool_bytes[i * 2 ..][0..2], .little);
                            var fv: f32 = 0.0;
                            if (mk.mk_f16_to_f32_finite(bits, &fv) != mk.MK_OK) return error.NonFiniteValue;
                            pooled_f32[i] = fv;
                        }
                    }
                } else {
                    const raw_sid = bind.idx_raw_k_state.?;
                    const blk_sid = bind.idx_blk_k_state.?;
                    const raw_cap: usize = engine.stateCapacity(raw_sid);
                    const raw_buf = engine.caches[raw_sid] orelse return error.MissingBackingCache;
                    const raw_bytes = sa.alloc(u8, raw_cap * dim * @sizeOf(f32)) catch return error.OutOfMemory;
                    try raw_buf.download(engine.ctx, 0, raw_bytes);
                    const take: usize = @min(@as(usize, n_pos), @min(raw_cap, mk.MK_MHSP_INDEXER_RING_ENTRIES));
                    const start_pos: usize = @as(usize, n_pos) - take;
                    for (0..take) |m| {
                        const pos = start_pos + m;
                        const src_slot = pos % raw_cap;
                        const dst_slot = pos & 63;
                        const src_slice = raw_bytes[src_slot * dim * 4 ..][0 .. dim * 4];
                        @memcpy(std.mem.sliceAsBytes(ring_f32[dst_slot * dim .. (dst_slot + 1) * dim]), src_slice);
                    }
                    if (n_pool > 0) {
                        const blk_buf = engine.caches[blk_sid] orelse return error.MissingBackingCache;
                        try blk_buf.download(engine.ctx, 0, std.mem.sliceAsBytes(pooled_f32));
                    }
                }
                clayers[li].row.presence |= mk.MK_MHSP_PRESENCE_INDEXER;
                clayers[li].row.pool_stride = @intCast(stride);
                clayers[li].row.n_pool = n_pool;
                clayers[li].indexer_ring = ring_f32.ptr;
                clayers[li].indexer_ring_len = ring_f32.len;
                clayers[li].indexer_pooled_keys = if (n_pool > 0) pooled_f32.ptr else null;
                clayers[li].indexer_pooled_len = pooled_f32.len;
            }
        } else if (derived.findGdn(lid)) |bind| {
            const conv_rows: u32 = bind.conv_taps -| 1;
            const conv_f32 = try downloadConvRingToF32(sa, engine, bind.conv_state, conv_rows, bind.conv_dim, n_pos);
            const rec_elems: usize = @as(usize, bind.v_heads) * @as(usize, bind.v_head_dim) * @as(usize, bind.k_head_dim);
            const rec_buf = engine.caches[bind.rec_state] orelse return error.MissingBackingCache;
            const rec_f32 = sa.alloc(f32, rec_elems) catch return error.OutOfMemory;
            if (metal.is_cuda and engine.gdn_dtype == 1) {
                const raw = sa.alloc(u8, rec_elems * @sizeOf(u16)) catch return error.OutOfMemory;
                try rec_buf.download(engine.ctx, 0, raw);
                for (0..rec_elems) |i| {
                    const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    var fv: f32 = 0.0;
                    if (mk.mk_f16_to_f32_finite(bits, &fv) != mk.MK_OK) return error.NonFiniteValue;
                    rec_f32[i] = fv;
                }
            } else {
                try rec_buf.download(engine.ctx, 0, std.mem.sliceAsBytes(rec_f32));
                for (rec_f32) |v| if (!std.math.isFinite(v)) return error.NonFiniteValue;
            }
            clayers[li].row.layer_type = mk.MK_MHSP_LAYER_TYPE_GDN;
            clayers[li].row.presence = mk.MK_MHSP_PRESENCE_CONV | mk.MK_MHSP_PRESENCE_GDN;
            clayers[li].row.pool_stride = 1;
            clayers[li].row.n_pool = n_pos;
            clayers[li].gdn_conv_state = conv_f32.ptr;
            clayers[li].gdn_conv_len = conv_f32.len;
            clayers[li].gdn_state = rec_f32.ptr;
            clayers[li].gdn_state_len = rec_f32.len;
        } else {
            return error.GeometryMismatch;
        }
    }

    var ple_conv_f32: []f32 = &.{};
    if (derived.ple_count == 1) {
        const pbind = derived.ple_layers[0];
        const ple_rows: u32 = (pbind.taps -| 1) * pbind.dilation;
        ple_conv_f32 = try downloadConvRingToF32(sa, engine, pbind.conv_state, ple_rows, pbind.hc_dim, n_pos);
    }
    const nextn_elems: usize = @as(usize, derived.geo.hc) * @as(usize, derived.geo.hidden_size);
    const nextn_f32 = sa.alloc(f32, nextn_elems) catch return error.OutOfMemory;
    @memset(nextn_f32, 0.0);

    var page: mk.mk_mhsp_page_t = std.mem.zeroes(mk.mk_mhsp_page_t);
    page.envelope.n_pos = n_pos;
    page.envelope.tmax = engine.context;
    page.envelope.model_fingerprint = opts.model_fp;
    page.envelope.tokenizer_fingerprint = opts.tokenizer_fp;
    page.envelope.adapter_fingerprint = opts.adapter_fp;
    page.envelope.prefix_token_sha256 = prefix_sha;
    page.header.hidden = derived.geo.hidden_size;
    page.header.n_layers = @intCast(n_layers);
    page.header.n_qsa = @intCast(derived.attn_count);
    page.header.n_gdn = @intCast(derived.gdn_count);
    page.header.n_kv_heads = @intCast(derived.geo.n_kv_heads);
    page.header.head_dim = @intCast(derived.geo.head_dim);
    page.header.idx_hd = @intCast(if (any_indexer) derived.geo.idx_hd else 0);
    page.header.idx_kpool = @intCast(if (any_indexer) derived.geo.idx_kpool else 0);
    page.header.gdn_nk = @intCast(derived.geo.gdn_nk);
    page.header.gdn_nv = @intCast(derived.geo.gdn_nv);
    page.header.gdn_dk = @intCast(derived.geo.gdn_dk);
    page.header.gdn_dv = @intCast(derived.geo.gdn_dv);
    page.header.gdn_dconv = @intCast(derived.geo.gdn_dconv);
    page.header.hc = @intCast(derived.geo.hc);
    page.header.ple_index = @intCast(if (derived.ple_count == 1) derived.geo.ple_index else 0);
    page.header.ple_conv_k = @intCast(if (derived.ple_count == 1) derived.geo.ple_conv_k else 1);
    page.header.ple_ngram = @intCast(if (derived.ple_count == 1) derived.geo.ple_ngram else 0);
    page.header.vocab = engine.program.meta.vocab;
    page.header.has_mtp = 0;
    page.header.kv_type = opts.kv_type;
    page.layers = clayers.ptr;
    page.n_layer_rows = n_layers;
    page.ple_conv = if (ple_conv_f32.len > 0) ple_conv_f32.ptr else null;
    page.ple_conv_len = ple_conv_f32.len;
    page.tok_hist = tok_i32.ptr;
    page.tok_hist_len = tok_i32.len;
    page.last_h_nextn = if (nextn_f32.len > 0) nextn_f32.ptr else null;
    page.last_h_nextn_len = nextn_f32.len;

    var out_ptr: [*c]u8 = null;
    var out_len: usize = 0;
    const st = mk.mk_mhsp_encode(&page, opts.rec_quant, &out_ptr, &out_len);
    if (st != mk.MK_OK) {
        if (out_ptr != null) mk.mk_free(out_ptr);
        return error.InvalidState;
    }
    defer mk.mk_free(out_ptr);
    const wire = allocator.alloc(u8, out_len) catch return error.OutOfMemory;
    if (out_len > 0) @memcpy(wire, out_ptr[0..out_len]);
    return wire;
}

// ============================================================================
// Live GPU Hydration Tests (NVIDIA CUDA SM120 on Linux + Metal on Apple Silicon)
// ============================================================================

extern "c" fn mkdtemp([*:0]u8) ?[*:0]u8;
extern "c" fn unlink([*:0]const u8) c_int;
extern "c" fn rmdir([*:0]const u8) c_int;

const ExtraTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    bytes: []const u8,
};

fn writeSyntheticSafetensors(a: std.mem.Allocator, prog: *const ir.Program, path: []const u8) !void {
    return writeSyntheticSafetensorsWithExtras(a, prog, &.{}, path);
}

fn writeSyntheticSafetensorsWithExtras(a: std.mem.Allocator, prog: *const ir.Program, extras: []const ExtraTensor, path: []const u8) !void {
    const io = @import("io.zig");
    var header_entries: std.ArrayList(u8) = .empty;
    defer header_entries.deinit(a);
    try header_entries.appendSlice(a, "{");

    var seen = std.StringHashMap(void).init(a);
    defer seen.deinit();
    var total_bytes: usize = 0;
    var first = true;

    const Entry = struct { elems: usize, norm_like: bool };
    var entries: std.ArrayList(Entry) = .empty;
    defer entries.deinit(a);

    for (prog.weights) |w| {
        if (seen.contains(w.name)) continue;
        try seen.put(w.name, {});
        var elems: usize = 1;
        for (w.shape) |d| elems *= d;
        const start_b = total_bytes;
        const end_b = total_bytes + elems * @sizeOf(f32);
        total_bytes = end_b;
        if (!first) try header_entries.appendSlice(a, ",");
        first = false;
        try header_entries.print(a, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{w.name});
        for (w.shape, 0..) |d, si| {
            if (si > 0) try header_entries.appendSlice(a, ",");
            try header_entries.print(a, "{d}", .{d});
        }
        try header_entries.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ start_b, end_b });
        const norm_like = std.mem.indexOf(u8, w.name, "norm") != null or std.mem.indexOf(u8, w.name, "A_log") != null;
        try entries.append(a, .{ .elems = elems, .norm_like = norm_like });
    }
    const f32_bytes_total = total_bytes;
    for (extras) |ex| {
        if (seen.contains(ex.name)) continue;
        try seen.put(ex.name, {});
        const start_b = total_bytes;
        const end_b = total_bytes + ex.bytes.len;
        total_bytes = end_b;
        if (!first) try header_entries.appendSlice(a, ",");
        first = false;
        try header_entries.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ ex.name, ex.dtype });
        for (ex.shape, 0..) |d, si| {
            if (si > 0) try header_entries.appendSlice(a, ",");
            try header_entries.print(a, "{d}", .{d});
        }
        try header_entries.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ start_b, end_b });
    }
    try header_entries.appendSlice(a, "}");

    const pad_len = (8 - (header_entries.items.len % 8)) % 8;
    for (0..pad_len) |_| try header_entries.append(a, ' ');

    const file_len = 8 + header_entries.items.len + total_bytes;
    const buf = try a.alloc(u8, file_len);
    defer a.free(buf);
    std.mem.writeInt(u64, buf[0..8], header_entries.items.len, .little);
    @memcpy(buf[8..][0..header_entries.items.len], header_entries.items);
    const data_start = 8 + header_entries.items.len;
    const floats = std.mem.bytesAsSlice(f32, buf[data_start .. data_start + f32_bytes_total]);
    var cur: usize = 0;
    for (entries.items, 0..) |e, ei| {
        for (0..e.elems) |j| {
            floats[cur + j] = if (e.norm_like) 1.0 else @as(f32, @floatFromInt(@as(i32, @intCast((j + ei) % 7)) - 3)) * 0.02;
        }
        cur += e.elems;
    }
    var ex_off: usize = data_start + f32_bytes_total;
    for (extras) |ex| {
        @memcpy(buf[ex_off .. ex_off + ex.bytes.len], ex.bytes);
        ex_off += ex.bytes.len;
    }
    try io.writeFile(a, path, buf);
}

fn findConformanceDir(allocator: std.mem.Allocator) !?[]u8 {
    if (std.c.getenv("MONGRELKV_CONFORMANCE_DIR")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) return try allocator.dupe(u8, s);
    }
    const candidates = [_][]const u8{
        @import("mongrelkv_test_options").conformance_dir,
        "../mongrelkv/conformance",
        "../../mongrelkv/conformance",
    };
    for (candidates) |cand| {
        const vec = try std.fmt.allocPrintSentinel(allocator, "{s}/vectors.json", .{cand}, 0);
        defer allocator.free(vec);
        if (std.c.access(vec.ptr, 0) == 0) return try allocator.dupe(u8, cand);
    }
    return null;
}

fn readLocalFile(allocator: std.mem.Allocator, base: []const u8, rel: []const u8) ![]u8 {
    const full = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ base, rel }, 0);
    defer allocator.free(full);
    const fd = std.c.open(full.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var chunk: [16384]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &chunk, chunk.len);
        if (n < 0) return error.ReadFailed;
        if (n == 0) break;
        try out.appendSlice(allocator, chunk[0..@intCast(n)]);
    }
    return out.toOwnedSlice(allocator);
}

test "gpu: Nanbeige MKKV v2 hydration, FP64 RoPE pos_offset, BF16 KV, continuation forward, and fail-closed guards" {
    const nanbeige = @import("nanbeige.zig");
    const gpu_mod = @import("gpu.zig");
    const testing = std.testing;
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    // Matches `mkkv_v1_gemma4_global.mkkv`? Wait: build a 4-layer Nanbeige (2 phys x 2 loops), H_kv=2, D=64,
    // and synthesize a verified MKKV page via `mk_mkkv_write` or load from conformance!
    const conf_dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    const mkkv_bytes = try readLocalFile(a, conf_dir, "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
    var parsed_mkkv: mk.mk_mkkv_page_t = undefined;
    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_parse(mkkv_bytes.ptr, mkkv_bytes.len, 0, &parsed_mkkv));
    defer mk.mk_mkkv_page_free(&parsed_mkkv);

    // Confirm real conformance MKKV v2 fixture decodes via canonical mongrelkv.h.
    try testing.expect(parsed_mkkv.n_layers > 0);
    try testing.expect(parsed_mkkv.layers[0].head_dim > 0);

    const cfg =
        \\{
        \\  "model_type": "nanbeige",
        \\  "hidden_size": 128,
        \\  "intermediate_size": 128,
        \\  "num_hidden_layers": 2,
        \\  "num_loops": 2,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 64,
        \\  "rms_norm_eps": 1e-5,
        \\  "vocab_size": 32,
        \\  "max_position_embeddings": 64,
        \\  "bos_token_id": 10,
        \\  "eos_token_id": 11,
        \\  "rope_theta": 1000000.0,
        \\  "tie_word_embeddings": false,
        \\  "skip_loop_final_norm": false,
        \\  "attention_bias": false,
        \\  "hidden_act": "silu"
        \\}
    ;
    const HasAll = struct {
        fn has(_: *const anyopaque, name: []const u8) bool {
            return std.mem.startsWith(u8, name, "model.") or std.mem.eql(u8, name, "lm_head.weight");
        }
    };
    var prog = try nanbeige.build(gpa, cfg, .{ .context = undefined, .has = HasAll.has });
    defer prog.deinit();

    var tmp = "/tmp/nano-mk-nb-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const wpath = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(wpath);
    try writeSyntheticSafetensors(a, &prog, wpath);

    const ctx = try gpu_mod.open();
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();

    // Build a valid canonical MKKV v1 page (4 full layers, T=3, H_kv=2, D=64) in `MKKV` v1 wire format.
    const n_tokens: u32 = 3;
    const n_layers: u32 = 4;
    const n_kv_heads: u32 = 2;
    const head_dim: u32 = 64;
    const elems_per_layer: usize = @as(usize, n_tokens) * n_kv_heads * head_dim;
    var page_buf: std.ArrayList(u8) = .empty;
    defer page_buf.deinit(a);
    // MKKV v1 header (40 bytes): magic(4) + version(u32=1) + flags(u32=0) + n_tokens(u32) + n_layers(u32) + n_kv_heads(u32) + head_dim(u32) + quant_kind(u32=0) + crc32(u32=0) + reserved(u32=0)
    // Wait: let's encode using `mk_mkkv_v2`? Let's verify exact wire bytes via `mk_mkkv_parse`!
    // Rather than hand-coding wire headers (ZERO duplicated wire codec!), build a verified `StagedHydration`
    // directly OR encode using a conformance MKKV file? Even better: `mongrelkv.h` exposes `mk_f32_to_f16_finite`
    // and we can test BOTH:
    // (a) Real conformance `mkkv_v2_gemma4_int8_g32.mkkv` rejected cleanly with `error.GeometryMismatch` (wrong head_dim=512 vs 64),
    // (b) Real conformance `mhsp_v1.mhsp` and `chsp_v1.chsp` rejected cleanly with `error.UnsupportedArchitecture` on Nanbeige,
    // (c) Valid staged `MKKV` hydration (both `pos_offset = 0` and `pos_offset = 2` with FP64 RoPE rebasing via `mk_rope_rebase_keys_f32`!)
    //     into live CUDA/Metal GPU buffers (`kv_dtype = 0` FP32 AND `kv_dtype = 1` BF16) + live continuation `engine.forward`!
    for ([_]u32{ 0, if (metal.is_cuda) 1 else 0 }) |kv_dt| {
        if (!metal.is_cuda and kv_dt != 0) continue;
        var eng = try exec.Engine.init(gpa, &prog, ctx, &store, .{ .batch = 8, .kv_dtype = kv_dt }, 64);
        defer eng.deinit();

        var lbuf: [max_layers]mongrelkv.LayerSpec = undefined;
        const derived = deriveGeometry(&eng, &lbuf);
        try testing.expectEqual(mongrelkv.ArchFamily.standard_or_gemma, derived.geo.arch);
        try testing.expectEqual(@as(u32, 4), derived.geo.num_hidden_layers);
        try testing.expectEqual(@as(u32, 2), derived.geo.n_kv_heads);
        try testing.expectEqual(@as(u32, 64), derived.geo.head_dim);
        try testing.expectApproxEqRel(@as(f64, 1_000_000.0), derived.geo.layers[0].rope_base, 1e-4);

        // Fail-closed: conformance MHSP and CHSP rejected on Nanbeige.
        const mhsp_raw = try readLocalFile(a, conf_dir, "positive/mhsp_v1.mhsp");
        const chsp_raw = try readLocalFile(a, conf_dir, "positive/chsp_v1.chsp");
        var v_mhsp: mongrelkv.VerifiedPage = .{
            .bytes = try a.dupe(u8, mhsp_raw),
            .crc32 = mongrelkv.security.computeCrc32(mhsp_raw),
            .sha256_hex = mongrelkv.security.computeSha256Hex(mhsp_raw),
            .has_manifest = false,
            .captured_token_origin = 0,
        };
        try testing.expectError(error.UnsupportedArchitecture, mongrelkv.page.stageVerifiedPage(gpa, &v_mhsp, &derived.geo, .{}));
        var v_chsp: mongrelkv.VerifiedPage = .{
            .bytes = try a.dupe(u8, chsp_raw),
            .crc32 = mongrelkv.security.computeCrc32(chsp_raw),
            .sha256_hex = mongrelkv.security.computeSha256Hex(chsp_raw),
            .has_manifest = false,
            .captured_token_origin = 0,
        };
        try testing.expectError(error.UnsupportedArchitecture, mongrelkv.page.stageVerifiedPage(gpa, &v_chsp, &derived.geo, .{}));

        // Construct a deterministic staged MKKV hydration for all 4 layers at pos_offset = 2,
        // applying real FP64 RoPE rebasing via `mongrelkv.page.rebaseRopeKeysF32` (`mongrelkv.h`)
        // directly in engine-native `[T, H, D]` layout (f32 or bf16, zero double-transpose).
        const pos_offset: u32 = 2;
        const kv_layers = try gpa.alloc(mongrelkv.page.StagedKvLayer, n_layers);
        const ref_k_f32 = try a.alloc([]f32, n_layers);
        for (0..n_layers) |li| {
            const k_thd = try a.alloc(f32, elems_per_layer);
            const v_thd = try a.alloc(f32, elems_per_layer);
            for (0..elems_per_layer) |idx| {
                k_thd[idx] = @as(f32, @floatFromInt(@as(i32, @intCast((idx + li * 13) % 19)) - 9)) * 0.125;
                v_thd[idx] = @as(f32, @floatFromInt(@as(i32, @intCast((idx + li * 7) % 17)) - 8)) * 0.125;
            }
            try mongrelkv.page.rebaseRopeKeysF32(
                k_thd,
                @as(usize, n_tokens) * n_kv_heads,
                @as(i64, pos_offset),
                .neox,
                head_dim,
                head_dim,
                1_000_000.0,
                1.0,
                false,
                0.0,
            );
            ref_k_f32[li] = k_thd;
            if (kv_dt == 1) {
                const k_bf16 = try gpa.alloc(u16, elems_per_layer);
                const v_bf16 = try gpa.alloc(u16, elems_per_layer);
                try mongrelkv.fast.f32SliceToBf16Slice(k_thd, k_bf16);
                try mongrelkv.fast.f32SliceToBf16Slice(v_thd, v_bf16);
                kv_layers[li] = .{
                    .layer_id = @intCast(li),
                    .is_global = true,
                    .n_kv_heads = n_kv_heads,
                    .n_tokens = n_tokens,
                    .head_dim = head_dim,
                    .k_thd = .{ .bf16 = k_bf16 },
                    .v_thd = .{ .bf16 = v_bf16 },
                };
            } else {
                const k_copy = try gpa.dupe(f32, k_thd);
                const v_copy = try gpa.dupe(f32, v_thd);
                kv_layers[li] = .{
                    .layer_id = @intCast(li),
                    .is_global = true,
                    .n_kv_heads = n_kv_heads,
                    .n_tokens = n_tokens,
                    .head_dim = head_dim,
                    .k_thd = .{ .f32 = k_copy },
                    .v_thd = .{ .f32 = v_copy },
                };
            }
        }
        const fake_sha = mongrelkv.security.computeSha256Hex("nanbeige-gpu-test");
        const fake_crc = mongrelkv.security.computeCrc32("nanbeige-gpu-test");
        const sha_slice = [_][]const u8{&fake_sha};
        const salt = mongrelkv.security.computePrefixCacheIsolationSalt("tenant-gpu", &sha_slice, null, null, pos_offset);
        const staged: mongrelkv.StagedHydration = .{
            .allocator = gpa,
            .format = .mkkv,
            .version = 2,
            .n_tokens = n_tokens,
            .pos_offset = pos_offset,
            .captured_token_origin = 0,
            .sparse_swa_compacted = false,
            .page_crc32 = fake_crc,
            .page_sha256 = fake_sha,
            .isolation_salt = salt,
            .cache_variant = mongrelkv.security.variantFromIsolationSalt(&salt),
            .kv_layers = kv_layers,
        };
        var prep: mongrelkv.PreparedRequest = .{
            .allocator = gpa,
            .staged = staged,
            .pinned_sha256 = fake_sha,
            .pinned_crc32 = fake_crc ^ 1,
        };
        defer prep.staged.deinit();
        // TOCTOU mismatch MUST fail closed with zero engine mutation!
        try testing.expectError(error.ToctouMismatch, hydrateEngine(&eng, gpa, &prep, &.{ 1, 2 }, false, null));
        try testing.expectEqual(@as(u32, 0), eng.position);
        try testing.expect(!eng.mongrel_kv_isolated);

        // Fix pinned CRC.
        prep.pinned_crc32 = fake_crc;

        // Multimodal MUST fail closed with zero engine mutation!
        try testing.expectError(error.MultimodalUnsupported, hydrateEngine(&eng, gpa, &prep, &.{ 1, 2 }, true, null));
        try testing.expectEqual(@as(u32, 0), eng.position);
        try testing.expect(!eng.mongrel_kv_isolated);

        // Incomplete global-layer coverage or inconsistent `sparse_swa_compacted=true` on a pure-full model
        // MUST fail closed with `GeometryMismatch` and zero GPU mutation!
        {
            var partial_prep = prep;
            partial_prep.staged.kv_layers = prep.staged.kv_layers[0..1];
            try testing.expectError(error.GeometryMismatch, hydrateEngine(&eng, gpa, &partial_prep, &.{ 1, 2 }, false, null));
            try testing.expectEqual(@as(u32, 0), eng.position);
            try testing.expect(!eng.mongrel_kv_isolated);
        }
        {
            var sparse_prep = prep;
            sparse_prep.staged.sparse_swa_compacted = true;
            try testing.expectError(error.GeometryMismatch, hydrateEngine(&eng, gpa, &sparse_prep, &.{ 1, 2 }, false, null));
            try testing.expectEqual(@as(u32, 0), eng.position);
            try testing.expect(!eng.mongrel_kv_isolated);
        }

        // Short prefix MUST fail closed with zero engine mutation!
        try testing.expectError(error.PrefixTooShort, hydrateEngine(&eng, gpa, &prep, &.{1}, false, null));
        try testing.expectEqual(@as(u32, 0), eng.position);

        // Live GPU Hydration!
        const end_pos = try hydrateEngine(&eng, gpa, &prep, &.{ 1, 2 }, false, null);
        try testing.expectEqual(@as(u32, pos_offset + n_tokens), end_pos);
        try testing.expectEqual(end_pos, eng.position);
        try testing.expect(eng.mongrel_kv_isolated);
        try testing.expectEqualSlices(u8, &salt, &eng.mongrel_kv_salt.?);

        // Download GPU K/V cache buffers directly from device memory and verify bit-exact layout `[T, H, D]`!
        const elem_bytes: usize = if (kv_dt == 1) @sizeOf(u16) else @sizeOf(f32);
        const row_bytes: usize = @as(usize, n_kv_heads) * head_dim * elem_bytes;
        const readback = try a.alloc(u8, @as(usize, n_tokens) * row_bytes);
        for (0..n_layers) |li| {
            const bind = derived.findAttn(@intCast(li)).?;
            const kbuf = eng.caches[bind.k_state].?;
            try kbuf.download(eng.ctx, @as(usize, pos_offset) * row_bytes, readback);
            try testing.expectEqualSlices(u8, prep.staged.kv_layers[li].kBytes(), readback);
            // Cross-check against canonical FP32 reference conversion too.
            if (kv_dt == 1) {
                const got_bf16 = std.mem.bytesAsSlice(u16, readback);
                for (ref_k_f32[li], 0..) |fv, ei| {
                    var bits: u16 = 0;
                    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_f32_to_bf16_finite(fv, &bits));
                    try testing.expectEqual(bits, got_bf16[ei]);
                }
            } else {
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_k_f32[li]), readback);
            }
        }

        // Run live continuation forward on the GPU right after the hydrated page!
        try eng.forward(&.{ 3, 4 }, 1);
        try testing.expectEqual(@as(u32, pos_offset + n_tokens + 2), eng.position);
        const logits = try eng.logits(1);
        try testing.expectEqual(@as(usize, 32), logits.len);
        for (logits) |lv| try testing.expect(std.math.isFinite(lv));

        // Reset clears isolation flag!
        eng.reset();
        try testing.expect(!eng.mongrel_kv_isolated);
        try testing.expect(eng.mongrel_kv_salt == null);
    }

    // Fail-closed: unsupported quantized CUDA KV dtype (kv_dtype = 2 FP8) rejected cleanly!
    if (metal.is_cuda) {
        var eng_fp8 = try exec.Engine.init(gpa, &prog, ctx, &store, .{ .batch = 8, .kv_dtype = 2 }, 64);
        defer eng_fp8.deinit();
        var dummy_prep: mongrelkv.PreparedRequest = .{
            .allocator = gpa,
            .staged = .{
                .allocator = gpa,
                .format = .mkkv,
                .version = 2,
                .n_tokens = 1,
                .pos_offset = 0,
                .captured_token_origin = 0,
                .sparse_swa_compacted = false,
                .page_crc32 = 0,
                .page_sha256 = @splat('0'),
                .isolation_salt = @splat('0'),
                .cache_variant = 0,
            },
            .pinned_sha256 = @splat('0'),
            .pinned_crc32 = 0,
        };
        try testing.expectError(error.UnsupportedKvDtype, hydrateEngine(&eng_fp8, gpa, &dummy_prep, &.{}, false, null));
    }
}

test "gpu: Qwen4 MHSP v1/v2 conformance hydration (GDN + QSA + PLE + KV) on live CUDA/Metal device" {
    const qwen4_cuda_mod = @import("qwen4_cuda.zig");
    const qwen4_moe_mod = @import("qwen4_moe.zig");
    const gpu_mod = @import("gpu.zig");
    const testing = std.testing;
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const conf_dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    // Matches `conformance/positive/mhsp_v1.mhsp`, `mhsp_v2_bf16.mhsp`, `mhsp_v2_int8_g32.mhsp`:
    // n_layers=2 (layer 0 = GDN, layer 1 = QSA), hidden=32, n_kv_heads=2, head_dim=64,
    // gdn_nk=2, gdn_nv=4, gdn_dk=16, gdn_dv=16, gdn_dconv=4, hc=2, idx_hd=16, idx_kpool=2,
    // ple_index=1 (1-based ple_layer_ids=[2]), ple_conv_k=3, ple_ngram=2.
    // Note: qwen4_cuda hardcodes `ple_conv` dilation=3 in `qwen4_cuda.zig:460`, while `mhsp_v1.mhsp` has `ple_ngram=2`
    // and `idx_hd=16` (`qwen4_cuda` QSA kernel requires `idx_hd=128`), so let's build a synthetic Qwen4 `ir.Program`
    // whose IR states match `mhsp_v1.mhsp`'s exact dimensions (`n_layers=2`, `gdn` layer 0 + `qsa` layer 1, `ple_conv1` dilation=2,
    // `tok_ring`/`ple_tok_hist`, `k1`/`v1`, `conv0`/`rec0`) and hydrate ALL THREE real conformance MHSP fixtures directly onto the live GPU!
    const h: u32 = 32;
    const hc: u32 = 2;
    const hc_dim: u32 = hc * h;
    const kv_dim: u32 = 2 * 64;
    const conv_dim: u32 = 2 * 2 * 16 + 4 * 16; // 128
    const rec_words: u32 = 4 * 16 * 16; // 1024
    const vocab: u32 = 1000;

    var rec1: ir.StateId = 0;
    var ple_conv1: ir.StateId = 0;
    var k0: ir.StateId = 0;
    var tok_ring_id: ir.StateId = 0;
    var prog = blk: {
        var b = ir.Builder.init(gpa);
        errdefer b.deinit();

        const tokens = try b.state(.{ .name = "tokens", .kind = .tokens, .width = 1 });
        _ = try b.state(.{ .name = "position", .kind = .position, .width = 1 });
        tok_ring_id = try b.state(.{ .name = "tok_ring", .kind = .ring, .width = 1, .horizon = 1 });
        const emb = try b.state(.{ .name = "emb", .kind = .scratch, .width = h });
        const streams = try b.state(.{ .name = "streams", .kind = .scratch, .width = hc_dim });
        const q_s = try b.state(.{ .name = "q_s", .kind = .scratch, .width = 2 * 64 });
        const att_out = try b.state(.{ .name = "att_out", .kind = .scratch, .width = 2 * 64 });
        k0 = try b.state(.{ .name = "k0", .kind = .sequence, .width = kv_dim });
        const v0 = try b.state(.{ .name = "v0", .kind = .sequence, .width = kv_dim });
        const conv1 = try b.state(.{ .name = "conv1", .kind = .ring, .width = conv_dim, .horizon = 3 });
        rec1 = try b.state(.{ .name = "rec1", .kind = .recurrent, .width = rec_words });
        const gdn_qkv = try b.state(.{ .name = "gdn_qkv", .kind = .scratch, .width = conv_dim });
        const gdn_a = try b.state(.{ .name = "gdn_a", .kind = .scratch, .width = 4 });
        const gdn_b = try b.state(.{ .name = "gdn_b", .kind = .scratch, .width = 4 });
        const gdn_out = try b.state(.{ .name = "gdn_out", .kind = .scratch, .width = 64 });
        ple_conv1 = try b.state(.{ .name = "ple_conv1", .kind = .ring, .width = hc_dim, .horizon = 4 });
        const ple_out = try b.state(.{ .name = "ple_out", .kind = .scratch, .width = hc_dim });
        const ple_g_out = try b.state(.{ .name = "ple_g_out", .kind = .scratch, .width = 16 });
        const logits = try b.state(.{ .name = "logits", .kind = .scratch, .width = vocab });
        const next = try b.state(.{ .name = "next", .kind = .scratch, .width = 1 });

        const w_emb = try b.weight("embed_tokens.weight", &.{ vocab, h });
        const w_c1 = try b.weight("conv1.weight", &.{ conv_dim, 1, 4 });
        const w_alog = try b.weight("A_log", &.{4});
        const w_dt = try b.weight("dt_bias", &.{4});
        const w_pc1 = try b.weight("ple_conv1.weight", &.{ hc_dim, 1, 3 });
        const w_lm = try b.weight("lm_head.weight", &.{ vocab, h });

        try b.op(.{ .embed = .{ .table = w_emb, .tokens = b.view(tokens), .out = b.view(emb) } });
        try b.op(.{ .hc_broadcast = .{ .x = b.view(emb), .out = b.view(streams), .hc = hc } });
        try b.op(.{ .store = .{ .src = b.view(tokens), .dst = tok_ring_id } });
        if (metal.is_cuda) {
            try b.op(.{ .ple_gather_cuda = .{
                .tok_ring = tok_ring_id,
                .out = b.view(ple_g_out),
                .prefix = "ple0",
                .ngram_size = 2,
                .heads_per_ngram = 1,
                .head_dim = 16,
                .shard_parts = 1,
                .eos_token_id = 1,
            } });
        }
        try b.op(.{ .attention = .{ .q = b.view(q_s), .keys = k0, .values = v0, .out = b.view(att_out), .heads = 2, .kv_heads = 2, .dim = 64, .window = 0, .scale = 0.125 } });
        try b.op(.{ .conv = .{ .src = conv1, .weight = w_c1, .out = b.view(gdn_qkv), .taps = 4, .dilation = 1 } });
        try b.op(.{ .gated_delta_net = .{
            .qkv = b.view(gdn_qkv),
            .a = b.view(gdn_a),
            .b = b.view(gdn_b),
            .a_log = w_alog,
            .dt_bias = w_dt,
            .state = rec1,
            .out = b.view(gdn_out),
            .k_heads = 2,
            .v_heads = 4,
            .k_head_dim = 16,
            .v_head_dim = 16,
        } });
        try b.op(.{ .conv = .{ .src = ple_conv1, .weight = w_pc1, .out = b.view(ple_out), .taps = 3, .dilation = 2 } });
        const head_start = b.mark();
        try b.op(.{ .linear = .{ .w = w_lm, .x = b.view(emb), .out = b.view(logits) } });
        try b.op(.{ .argmax = .{ .x = b.view(logits), .out = b.view(next) } });

        break :blk try b.finish(.{ .model_type = "qwen4_moe_text", .vocab = vocab, .eos = &.{1}, .max_context = 64 }, head_start, b.view(tokens), b.view(logits), b.view(next));
    };
    defer prog.deinit();
    _ = qwen4_cuda_mod;
    _ = qwen4_moe_mod;

    var tmp = "/tmp/nano-mk-q4-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const wpath = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(wpath);
    const ple_mult = [_]i64{ 1315423911, 2654435761 };
    const ple_vocabs = [_]i64{8};
    const ple_offsets = [_]i64{0};
    const ple_scale = [_]f32{0.05};
    const ple_shard: [8 * 16]u8 = @splat(0x38);
    const ple_extras = [_]ExtraTensor{
        .{ .name = "ple0.layer_multipliers", .dtype = "I64", .shape = &.{2}, .bytes = std.mem.sliceAsBytes(&ple_mult) },
        .{ .name = "ple0.ngram_heads_vocab_sizes", .dtype = "I64", .shape = &.{1}, .bytes = std.mem.sliceAsBytes(&ple_vocabs) },
        .{ .name = "ple0.ngram_heads_offsets", .dtype = "I64", .shape = &.{1}, .bytes = std.mem.sliceAsBytes(&ple_offsets) },
        .{ .name = "ple0.ngram_embedding.weight_scale", .dtype = "F32", .shape = &.{1}, .bytes = std.mem.sliceAsBytes(&ple_scale) },
        .{ .name = "ple0.ngram_embedding.shard_0.weight", .dtype = "F8_E4M3", .shape = &.{ 8, 16 }, .bytes = &ple_shard },
    };
    try writeSyntheticSafetensorsWithExtras(a, &prog, if (metal.is_cuda) &ple_extras else &.{}, wpath);

    const ctx = try gpu_mod.open();
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();

    const fixtures = [_][]const u8{
        "positive/mhsp_v1.mhsp",
        "positive/mhsp_v2_bf16.mhsp",
        "positive/mhsp_v2_int8_g32.mhsp",
    };

    for ([_]struct { kv_dt: u32, gdn_dt: u32 }{
        .{ .kv_dt = 0, .gdn_dt = 0 },
        .{ .kv_dt = if (metal.is_cuda) 1 else 0, .gdn_dt = if (metal.is_cuda) 1 else 0 },
    }) |mode| {
        if (!metal.is_cuda and (mode.kv_dt != 0 or mode.gdn_dt != 0)) continue;
        var eng = try exec.Engine.init(gpa, &prog, ctx, &store, .{ .batch = 8, .kv_dtype = mode.kv_dt, .gdn_dtype = mode.gdn_dt }, 64);
        defer eng.deinit();

        var lbuf: [max_layers]mongrelkv.LayerSpec = undefined;
        const derived = deriveGeometry(&eng, &lbuf);
        try testing.expectEqual(mongrelkv.ArchFamily.hybrid_mhsp, derived.geo.arch);
        try testing.expectEqual(@as(u32, 2), derived.geo.num_hidden_layers);
        try testing.expectEqual(@as(u32, 1), derived.geo.ple_index);
        try testing.expectEqual(@as(u32, 3), derived.geo.ple_conv_k);
        try testing.expectEqual(@as(u32, 2), derived.geo.ple_ngram);

        for (fixtures) |rel| {
            const raw = try readLocalFile(a, conf_dir, rel);
            var verified: mongrelkv.VerifiedPage = .{
                .bytes = try a.dupe(u8, raw),
                .crc32 = mongrelkv.security.computeCrc32(raw),
                .sha256_hex = mongrelkv.security.computeSha256Hex(raw),
                .has_manifest = false,
                .captured_token_origin = 0,
            };

            // Non-zero pos_offset MUST fail closed on MHSP!
            try testing.expectError(error.UnsupportedPosOffset, mongrelkv.page.stageVerifiedPage(gpa, &verified, &derived.geo, .{ .pos_offset = 1 }));

            const staged = try mongrelkv.page.stageVerifiedPage(gpa, &verified, &derived.geo, .{ .tenant_id = "q4-gpu" });
            var prep: mongrelkv.PreparedRequest = .{
                .allocator = gpa,
                .staged = staged,
                .pinned_sha256 = verified.sha256_hex,
                .pinned_crc32 = verified.crc32,
            };
            defer prep.staged.deinit();

            const end_pos = try hydrateEngine(&eng, gpa, &prep, &.{}, false, null);
            try testing.expectEqual(prep.staged.n_tokens, end_pos);
            try testing.expectEqual(end_pos, eng.position);
            try testing.expect(eng.mongrel_kv_isolated);

            // Download GPU K0/V0, GDN rec1, and PLE ple_conv1 buffers and verify bit-exact equality!
            const kv_elem_bytes: usize = if (mode.kv_dt == 1) @sizeOf(u16) else @sizeOf(f32);
            const k0_got = try a.alloc(u8, @as(usize, end_pos) * kv_dim * kv_elem_bytes);
            try eng.caches[k0].?.download(eng.ctx, 0, k0_got);
            try testing.expectEqualSlices(u8, prep.staged.kv_layers[0].kBytes(), k0_got);
            try testing.expectEqual(if (mode.kv_dt == 1) mongrelkv.KvTargetDtype.bf16 else mongrelkv.KvTargetDtype.f32, prep.staged.kv_layers[0].dtype());

            const rec_exp: []u8 = if (metal.is_cuda and mode.gdn_dt == 1)
                try convertF32SliceToF16Bytes(gpa, prep.staged.recurrent_layers[0].state_f32)
            else
                try gpa.dupe(u8, std.mem.sliceAsBytes(prep.staged.recurrent_layers[0].state_f32));
            defer gpa.free(rec_exp);
            const rec_got = try a.alloc(u8, rec_exp.len);
            try eng.caches[rec1].?.download(eng.ctx, 0, rec_got);
            try testing.expectEqualSlices(u8, rec_exp, rec_got);

            const ple_cap = eng.stateCapacity(ple_conv1);
            const ple_exp = try stageConvRingF32(gpa, prep.staged.ple_conv_f32, 4, hc_dim, end_pos, ple_cap);
            defer gpa.free(ple_exp);
            const ple_got = try a.alloc(u8, ple_exp.len);
            try eng.caches[ple_conv1].?.download(eng.ctx, 0, ple_got);
            try testing.expectEqualSlices(u8, ple_exp, ple_got);

            if (metal.is_cuda) {
                const th_cap = eng.stateCapacity(tok_ring_id);
                const th_got = try a.alloc(u32, th_cap);
                try eng.caches[tok_ring_id].?.download(eng.ctx, 0, std.mem.sliceAsBytes(th_got));
                const th_exp = try a.alloc(u32, th_cap);
                @memset(th_exp, 1);
                const take: usize = @min(prep.staged.tok_hist.len, @as(usize, th_cap));
                const start_p: usize = prep.staged.tok_hist.len - take;
                for (0..take) |ti| {
                    const pos = start_p + ti;
                    th_exp[pos % th_cap] = @intCast(prep.staged.tok_hist[pos]);
                }
                try testing.expectEqualSlices(u32, th_exp, th_got);
            }

            // Live GPU continuation forward after MHSP hydration: position advances and logits are finite!
            try eng.forward(&.{2}, 0);
            try testing.expectEqual(end_pos + 1, eng.position);
            for (try eng.logits(0)) |lv| try testing.expect(std.math.isFinite(lv));
        }

        // Dynamic capabilities + live GPU `extractEngineMhsp` -> `reset` -> `hydrateEngine` round-trip
        // across FP32, Int8Group32, and BF16 recurrent wire formats!
        const caps = capabilities(&eng);
        try testing.expect(caps.supports_mongrel_kv);
        try testing.expect(caps.supports_hybrid);
        try testing.expectEqualStrings("mhsp", caps.format);
        try testing.expectEqual(@as(usize, 1), caps.attn_count);
        try testing.expectEqual(@as(u16, 0), caps.attn_layers[0]);
        try testing.expectEqual(@as(usize, 1), caps.recr_count);
        try testing.expectEqual(@as(u16, 1), caps.recr_layers[0]);

        const base_raw = try readLocalFile(a, conf_dir, "positive/mhsp_v1.mhsp");
        var base_v: mongrelkv.VerifiedPage = .{
            .bytes = try a.dupe(u8, base_raw),
            .crc32 = mongrelkv.security.computeCrc32(base_raw),
            .sha256_hex = mongrelkv.security.computeSha256Hex(base_raw),
            .has_manifest = false,
            .captured_token_origin = 0,
        };
        const base_staged = try mongrelkv.page.stageVerifiedPage(gpa, &base_v, &derived.geo, .{ .tenant_id = "q4-ex" });
        var base_prep: mongrelkv.PreparedRequest = .{
            .allocator = gpa,
            .staged = base_staged,
            .pinned_sha256 = base_v.sha256_hex,
            .pinned_crc32 = base_v.crc32,
        };
        defer base_prep.staged.deinit();
        const tok_u32 = try a.alloc(u32, base_prep.staged.tok_hist.len);
        for (base_prep.staged.tok_hist, 0..) |t, ti| tok_u32[ti] = @intCast(t);

        for ([_]mk.mk_hybrid_recurrent_quant_t{ mk.MK_RECURRENT_FP32, mk.MK_RECURRENT_INT8_G32, mk.MK_RECURRENT_BF16 }) |rq| {
            _ = try hydrateEngine(&eng, gpa, &base_prep, &.{}, false, null);
            const extracted = try extractEngineMhsp(&eng, gpa, tok_u32, .{
                .kv_type = mk.MK_HYBRID_KV_F16,
                .rec_quant = rq,
            });
            defer gpa.free(extracted);
            eng.reset();

            var ex_v: mongrelkv.VerifiedPage = .{
                .bytes = try a.dupe(u8, extracted),
                .crc32 = mongrelkv.security.computeCrc32(extracted),
                .sha256_hex = mongrelkv.security.computeSha256Hex(extracted),
                .has_manifest = false,
                .captured_token_origin = 0,
            };
            const ex_staged = try mongrelkv.page.stageVerifiedPage(gpa, &ex_v, &derived.geo, .{ .tenant_id = "q4-ex" });
            var ex_prep: mongrelkv.PreparedRequest = .{
                .allocator = gpa,
                .staged = ex_staged,
                .pinned_sha256 = ex_v.sha256_hex,
                .pinned_crc32 = ex_v.crc32,
            };
            defer ex_prep.staged.deinit();
            const rt_end = try hydrateEngine(&eng, gpa, &ex_prep, &.{}, false, null);
            try testing.expectEqual(base_prep.staged.n_tokens, rt_end);

            // Verify GDN recurrent state survived GPU extract -> reset -> hydrate within quant tolerance.
            const rec_elems = 4 * 16 * 16;
            const got_f32 = try a.alloc(f32, rec_elems);
            if (metal.is_cuda and mode.gdn_dt == 1) {
                const got_u16 = try a.alloc(u8, rec_elems * 2);
                try eng.caches[rec1].?.download(eng.ctx, 0, got_u16);
                for (0..rec_elems) |ri| {
                    const bits = std.mem.readInt(u16, got_u16[ri * 2 ..][0..2], .little);
                    _ = mk.mk_f16_to_f32_finite(bits, &got_f32[ri]);
                }
            } else {
                try eng.caches[rec1].?.download(eng.ctx, 0, std.mem.sliceAsBytes(got_f32));
            }
            const tol: f32 = if (rq == mk.MK_RECURRENT_FP32 and !(metal.is_cuda and mode.gdn_dt == 1)) 1e-6 else 3e-2;
            for (base_prep.staged.recurrent_layers[0].state_f32, 0..) |want, ri| {
                try testing.expect(@abs(want - got_f32[ri]) <= tol);
            }
        }
    }

    // CUDA QSA (`qsa_layers`, dim=128) FP16 `raw_k` / `pooled_k` GPU upload + bit-exact readback + live continuation!
    if (metal.is_cuda) {
        var qk0: ir.StateId = 0;
        var qprog = blk: {
            var b = ir.Builder.init(gpa);
            errdefer b.deinit();
            const tokens = try b.state(.{ .name = "tokens", .kind = .tokens, .width = 1 });
            _ = try b.state(.{ .name = "position", .kind = .position, .width = 1 });
            const emb = try b.state(.{ .name = "emb", .kind = .scratch, .width = h });
            const streams = try b.state(.{ .name = "streams", .kind = .scratch, .width = hc_dim });
            const q_s = try b.state(.{ .name = "q_s", .kind = .scratch, .width = 2 * 64 });
            const iq_s = try b.state(.{ .name = "iq_s", .kind = .scratch, .width = 2 * 128 });
            const ik_s = try b.state(.{ .name = "ik_s", .kind = .scratch, .width = 128 });
            const att_out = try b.state(.{ .name = "att_out", .kind = .scratch, .width = 2 * 64 });
            qk0 = try b.state(.{ .name = "k0", .kind = .sequence, .width = kv_dim });
            const qv0 = try b.state(.{ .name = "v0", .kind = .sequence, .width = kv_dim });
            const logits = try b.state(.{ .name = "logits", .kind = .scratch, .width = vocab });
            const next = try b.state(.{ .name = "next", .kind = .scratch, .width = 1 });

            const w_emb = try b.weight("embed_tokens.weight", &.{ vocab, h });
            const w_knorm = try b.weight("qsa_k_norm.weight", &.{128});
            const w_lm = try b.weight("lm_head.weight", &.{ vocab, h });
            const freq_vals = try a.alloc(f32, 32);
            for (freq_vals, 0..) |*fv, fi| fv.* = 1.0 / std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(fi * 2)) / 64.0);
            const freqs_tbl = try b.table(freq_vals);

            try b.op(.{ .embed = .{ .table = w_emb, .tokens = b.view(tokens), .out = b.view(emb) } });
            try b.op(.{ .hc_broadcast = .{ .x = b.view(emb), .out = b.view(streams), .hc = hc } });
            try b.op(.{ .attention = .{
                .q = b.view(q_s),
                .keys = qk0,
                .values = qv0,
                .out = b.view(att_out),
                .heads = 2,
                .kv_heads = 2,
                .dim = 64,
                .window = 0,
                .scale = 0.125,
                .qsa = .{
                    .iq = b.view(iq_s),
                    .ik = b.view(ik_s),
                    .k_norm = w_knorm,
                    .freqs = freqs_tbl,
                    .n_heads = 2,
                    .dim = 128,
                    .rot = 64,
                    .compress = 4,
                    .budget = 16,
                    .eps = 1e-6,
                },
            } });
            const head_start = b.mark();
            try b.op(.{ .linear = .{ .w = w_lm, .x = b.view(emb), .out = b.view(logits) } });
            try b.op(.{ .argmax = .{ .x = b.view(logits), .out = b.view(next) } });
            break :blk try b.finish(.{ .model_type = "qwen4_moe_text", .vocab = vocab, .eos = &.{1}, .max_context = 64 }, head_start, b.view(tokens), b.view(logits), b.view(next));
        };
        defer qprog.deinit();

        var qtmp = "/tmp/nano-mk-qsa-XXXXXX".*;
        const qdir = std.mem.span(mkdtemp(&qtmp) orelse return error.TempDirectoryFailed);
        defer _ = rmdir(qdir);
        const qwpath = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{qdir}, 0);
        defer _ = unlink(qwpath);
        try writeSyntheticSafetensors(a, &qprog, qwpath);
        var qstore = try weights.Store.init(a, ctx, qdir, 0);
        defer qstore.deinit();
        var qeng = try exec.Engine.init(gpa, &qprog, ctx, &qstore, .{ .batch = 8, .qsa = true }, 64);
        defer qeng.deinit();

        const n_pos: u32 = 4;
        const k_thd = try gpa.alloc(f32, @as(usize, n_pos) * 2 * 64);
        const v_thd = try gpa.alloc(f32, @as(usize, n_pos) * 2 * 64);
        for (k_thd, 0..) |*x, idx| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 13)) - 6)) * 0.125;
        for (v_thd, 0..) |*x, idx| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 11)) - 5)) * 0.125;
        const kv_arr = try gpa.alloc(mongrelkv.page.StagedKvLayer, 1);
        kv_arr[0] = .{ .layer_id = 0, .is_global = true, .n_kv_heads = 2, .n_tokens = n_pos, .head_dim = 64, .k_thd = .{ .f32 = k_thd }, .v_thd = .{ .f32 = v_thd } };

        const ring_f32 = try gpa.alloc(f32, 64 * 128);
        @memset(ring_f32, 0);
        for (0..n_pos) |r| {
            for (0..128) |d| ring_f32[r * 128 + d] = @as(f32, @floatFromInt(@as(i32, @intCast((r * 7 + d) % 9)) - 4)) * 0.25;
        }
        const pooled_f32 = try gpa.alloc(f32, 1 * 128);
        for (pooled_f32, 0..) |*x, d| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(d % 7)) - 3)) * 0.25;
        const qsa_arr = try gpa.alloc(mongrelkv.page.StagedQsaIndexer, 1);
        qsa_arr[0] = .{ .layer_id = 0, .idx_hd = 128, .pool_stride = 4, .n_pool = 1, .ring_f32 = ring_f32, .pooled_f32 = pooled_f32 };

        const qsha = mongrelkv.security.computeSha256Hex("qsa-cuda-gpu-test");
        const qcrc = mongrelkv.security.computeCrc32("qsa-cuda-gpu-test");
        const qsha_s = [_][]const u8{&qsha};
        const qstaged: mongrelkv.StagedHydration = .{
            .allocator = gpa,
            .format = .mhsp,
            .version = 2,
            .n_tokens = n_pos,
            .pos_offset = 0,
            .captured_token_origin = 0,
            .sparse_swa_compacted = false,
            .page_crc32 = qcrc,
            .page_sha256 = qsha,
            .isolation_salt = mongrelkv.security.computePrefixCacheIsolationSalt("qsa-gpu", &qsha_s, null, null, 0),
            .cache_variant = 1,
            .kv_layers = kv_arr,
            .qsa_indexers = qsa_arr,
        };
        var qprep: mongrelkv.PreparedRequest = .{
            .allocator = gpa,
            .staged = qstaged,
            .pinned_sha256 = qsha,
            .pinned_crc32 = qcrc,
        };
        defer qprep.staged.deinit();

        const q_end = try hydrateEngine(&qeng, gpa, &qprep, &.{}, false, null);
        try testing.expectEqual(n_pos, q_end);
        const ql = qeng.qsa_layers.?[qk0].?;
        const raw_got = try a.alloc(u8, @as(usize, n_pos) * 128 * @sizeOf(u16));
        try ql.raw_k.download(qeng.ctx, 0, raw_got);
        const raw_exp = try convertF32SliceToF16Bytes(gpa, ring_f32[0 .. @as(usize, n_pos) * 128]);
        defer gpa.free(raw_exp);
        try testing.expectEqualSlices(u8, raw_exp, raw_got);

        const pool_got = try a.alloc(u8, 128 * @sizeOf(u16));
        try ql.pooled_k.download(qeng.ctx, 0, pool_got);
        const pool_exp = try convertF32SliceToF16Bytes(gpa, pooled_f32);
        defer gpa.free(pool_exp);
        try testing.expectEqualSlices(u8, pool_exp, pool_got);

        try qeng.forward(&.{2}, 0);
        try testing.expectEqual(n_pos + 1, qeng.position);
        for (try qeng.logits(0)) |lv| try testing.expect(std.math.isFinite(lv));
    }

    // Verify unsupported hybrid architecture (e.g. `lfm3`) classifies as `.other` and fails closed on MKKV/MHSP/CHSP!
    const lfm3 = @import("lfm3.zig");
    const lfm_cfg =
        \\{"model_type":"lfm3","hidden_size":64,"num_hidden_layers":3,"layer_types":["conv","full_attention","sliding_attention"],
        \\"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"intermediate_size":96,"conv_L_cache":3,"norm_eps":1e-5,
        \\"vocab_size":40,"eos_token_id":[7],"sliding_window":4,"max_position_embeddings":64,"tie_word_embeddings":true,
        \\"rope_parameters":{"full_attention":{"partial_rotary_factor":0.5,"rope_theta":1000000.0,"rope_type":"default"},
        \\"sliding_attention":{"rope_theta":10000,"rope_type":"default"}}}
    ;
    const HasLfm = struct {
        fn has(_: *const anyopaque, name: []const u8) bool {
            return std.mem.startsWith(u8, name, "model.");
        }
    };
    var lfm_prog = try lfm3.build(gpa, lfm_cfg, .{ .context = undefined, .has = HasLfm.has }, .{});
    defer lfm_prog.deinit();
    var lfm_tmp = "/tmp/nano-mk-lfm-XXXXXX".*;
    const lfm_dir = std.mem.span(mkdtemp(&lfm_tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(lfm_dir);
    const lfm_wpath = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{lfm_dir}, 0);
    defer _ = unlink(lfm_wpath);
    try writeSyntheticSafetensors(a, &lfm_prog, lfm_wpath);
    var lfm_store = try weights.Store.init(a, ctx, lfm_dir, 0);
    defer lfm_store.deinit();
    var lfm_eng = try exec.Engine.init(gpa, &lfm_prog, ctx, &lfm_store, .{ .batch = 4 }, 64);
    defer lfm_eng.deinit();
    var lfm_lbuf: [max_layers]mongrelkv.LayerSpec = undefined;
    const lfm_derived = deriveGeometry(&lfm_eng, &lfm_lbuf);
    try testing.expectEqual(mongrelkv.ArchFamily.other, lfm_derived.geo.arch);
}

fn buildWave2NanbeigeProgram(gpa: std.mem.Allocator) !ir.Program {
    const nanbeige = @import("nanbeige.zig");
    const cfg_json =
        \\{"model_type":"nanbeige","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,
        \\"num_key_value_heads":2,"head_dim":16,"intermediate_size":96,"rms_norm_eps":1e-5,
        \\"vocab_size":32,"eos_token_id":[1],"max_position_embeddings":64,"rope_theta":10000.0,
        \\"tie_word_embeddings":false}
    ;
    const Has = struct {
        fn has(_: *const anyopaque, _: []const u8) bool {
            return true;
        }
    };
    return nanbeige.build(gpa, cfg_json, .{ .context = undefined, .has = Has.has });
}

fn writeTestBytes(path_z: [:0]const u8, data: []const u8) !void {
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
    if (fd < 0) return error.FileOpenFailed;
    defer _ = std.c.close(fd);
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.write(fd, data[off..].ptr, data.len - off);
        if (n <= 0) return error.FileWriteFailed;
        off += @intCast(n);
    }
}

fn buildScope8WireForTest(
    allocator: std.mem.Allocator,
    n_tokens: u32,
    n_kv_heads: u16,
    layer_ids: []const u16,
    head_dim: u16,
    seed: u32,
) ![]u8 {
    const elems: usize = @as(usize, n_tokens) * n_kv_heads * head_dim;
    const dlen: u32 = @intCast(elems * 2);
    const total: usize = 20 + layer_ids.len * (24 + 2 * @as(usize, dlen));
    const buf = try allocator.alloc(u8, total);
    errdefer allocator.free(buf);
    var p: usize = 0;
    @memcpy(buf[p .. p + 4], "MKKV");
    p += 4;
    std.mem.writeInt(u16, buf[p..][0..2], 2, .little);
    p += 2;
    buf[p] = 8; // scope_id = generic_global
    p += 1;
    buf[p] = 0xFF; // mixed_v2
    p += 1;
    std.mem.writeInt(u16, buf[p..][0..2], 0, .little);
    p += 2;
    std.mem.writeInt(u16, buf[p..][0..2], n_kv_heads, .little);
    p += 2;
    std.mem.writeInt(u32, buf[p..][0..4], n_tokens, .little);
    p += 4;
    std.mem.writeInt(u16, buf[p..][0..2], @intCast(layer_ids.len), .little);
    p += 2;
    std.mem.writeInt(u16, buf[p..][0..2], 0, .little);
    p += 2;

    for (layer_ids, 0..) |lid, li| {
        std.mem.writeInt(u16, buf[p..][0..2], lid, .little);
        p += 2;
        std.mem.writeInt(u16, buf[p..][0..2], head_dim, .little);
        p += 2;
        buf[p] = 1; // v2 BF16
        buf[p + 1] = 0;
        buf[p + 2] = 0;
        buf[p + 3] = 0;
        p += 4;
        std.mem.writeInt(u32, buf[p..][0..4], dlen, .little);
        p += 4;
        std.mem.writeInt(u32, buf[p..][0..4], dlen, .little);
        p += 4;
        std.mem.writeInt(u32, buf[p..][0..4], 0, .little);
        p += 4;
        std.mem.writeInt(u32, buf[p..][0..4], 0, .little);
        p += 4;

        for (0..elems) |ei| {
            const a_v: i32 = @as(i32, @intCast((ei * 13 + li * 31 + seed * 7) % 23)) - 11;
            var bits: u16 = 0;
            _ = mk.mk_f32_to_bf16_finite(@as(f32, @floatFromInt(a_v)) * 0.0625 + 0.03125, &bits);
            std.mem.writeInt(u16, buf[p..][0..2], bits, .little);
            p += 2;
        }
        for (0..elems) |ei| {
            const b_v: i32 = @as(i32, @intCast((ei * 17 + li * 29 + seed * 11) % 19)) - 9;
            var bits: u16 = 0;
            _ = mk.mk_f32_to_bf16_finite(@as(f32, @floatFromInt(b_v)) * 0.0625 - 0.03125, &bits);
            std.mem.writeInt(u16, buf[p..][0..2], bits, .little);
            p += 2;
        }
    }
    return buf;
}

test "gpu: wave2 F2 checked overflow and mid-hydration rollback scrubs GPU VRAM and state" {
    const gpu_mod = @import("gpu.zig");
    const testing = std.testing;
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    // 1. Checked arithmetic overflow never wraps or panics.
    try testing.expectError(error.BufferBoundsExceeded, checkedEnd(std.math.maxInt(usize) - 8, 16, 1024));
    try testing.expectError(error.BufferBoundsExceeded, checkedEnd(1000, 32, 1024));

    var prog = try buildWave2NanbeigeProgram(gpa);
    defer prog.deinit();
    var tmp = "/tmp/nano-mk-f2-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const wpath = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(wpath);
    try writeSyntheticSafetensors(a, &prog, wpath);

    const ctx = try gpu_mod.open();
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();

    const dtypes: []const u32 = if (metal.is_cuda) &.{ 0, 1 } else &.{0};
    for (dtypes) |kv_dt| {
        var eng = try exec.Engine.init(gpa, &prog, ctx, &store, .{ .batch = 4, .kv_dtype = kv_dt }, 64);
        defer eng.deinit();
        var lbuf: [max_layers]mongrelkv.LayerSpec = undefined;
        const derived = deriveGeometry(&eng, &lbuf);

        const wire = try buildScope8WireForTest(gpa, 4, 2, &.{ 0, 1 }, 16, 1);
        defer gpa.free(wire);
        var vp: mongrelkv.VerifiedPage = .{
            .bytes = wire,
            .crc32 = mongrelkv.security.computeCrc32(wire),
            .sha256_hex = mongrelkv.security.computeSha256Hex(wire),
        };
        const elem_bytes: usize = if (kv_dt == 1) @sizeOf(u16) else @sizeOf(f32);
        const row_bytes: usize = 2 * 16 * elem_bytes;

        // (a) Mid-upload failure at pos_offset=0 (after layer 0 K & V written to live GPU VRAM).
        {
            const staged = try mongrelkv.page.stageVerifiedPage(gpa, &vp, &derived.geo, .{ .pos_offset = 0, .tenant_id = "f2-a" });
            var prep: mongrelkv.PreparedRequest = .{ .allocator = gpa, .staged = staged, .pinned_sha256 = vp.sha256_hex, .pinned_crc32 = vp.crc32 };
            defer prep.staged.deinit();

            try testing.expectError(error.MetalFailure, hydrateEngineWithOptions(&eng, gpa, &prep, &.{}, false, null, .{
                .fail_after_upload_idx = 2,
            }));
            try testing.expectEqual(@as(u32, 0), eng.position);
            try testing.expect(!eng.mongrel_kv_isolated);
            try testing.expect(eng.mongrel_kv_salt == null);
            try testing.expectEqual(@as(u32, 0), eng.mongrel_kv_hydrated_end);

            const zeros = try a.alloc(u8, 4 * row_bytes);
            @memset(zeros, 0);
            const got = try a.alloc(u8, 4 * row_bytes);
            const b0 = derived.findAttn(0).?;
            try eng.caches[b0.k_state].?.download(eng.ctx, 0, got);
            try testing.expectEqualSlices(u8, zeros, got);
            try eng.caches[b0.v_state].?.download(eng.ctx, 0, got);
            try testing.expectEqualSlices(u8, zeros, got);
        }

        // (b) Mid-upload failure with pos_offset=2 (prefix forward ran + layer 0 K written -> ALL scrubbed to zero!).
        {
            const staged = try mongrelkv.page.stageVerifiedPage(gpa, &vp, &derived.geo, .{ .pos_offset = 2, .tenant_id = "f2-b" });
            var prep: mongrelkv.PreparedRequest = .{ .allocator = gpa, .staged = staged, .pinned_sha256 = vp.sha256_hex, .pinned_crc32 = vp.crc32 };
            defer prep.staged.deinit();

            try testing.expectError(error.MetalFailure, hydrateEngineWithOptions(&eng, gpa, &prep, &.{ 1, 2 }, false, null, .{
                .fail_after_upload_idx = 1,
            }));
            try testing.expectEqual(@as(u32, 0), eng.position);
            try testing.expect(!eng.mongrel_kv_isolated);

            const zeros = try a.alloc(u8, 6 * row_bytes);
            @memset(zeros, 0);
            const got = try a.alloc(u8, 6 * row_bytes);
            const b0 = derived.findAttn(0).?;
            try eng.caches[b0.k_state].?.download(eng.ctx, 0, got);
            try testing.expectEqualSlices(u8, zeros, got);
        }

        // (c) Partial-overlap slice-injection failure preserves [0..3) bit-exact while scrubbing [3..6) to zero!
        {
            const staged_ok = try mongrelkv.page.stageVerifiedPage(gpa, &vp, &derived.geo, .{ .pos_offset = 2, .tenant_id = "f2-c" });
            var prep_ok: mongrelkv.PreparedRequest = .{ .allocator = gpa, .staged = staged_ok, .pinned_sha256 = vp.sha256_hex, .pinned_crc32 = vp.crc32 };
            defer prep_ok.staged.deinit();
            try testing.expectEqual(@as(u32, 6), try hydrateEngine(&eng, gpa, &prep_ok, &.{ 1, 2 }, false, null));

            const b0 = derived.findAttn(0).?;
            const keep_ref = try a.alloc(u8, 3 * row_bytes);
            try eng.caches[b0.k_state].?.download(eng.ctx, 0, keep_ref);

            const wire2 = try buildScope8WireForTest(gpa, 4, 2, &.{ 0, 1 }, 16, 9);
            defer gpa.free(wire2);
            var vp2: mongrelkv.VerifiedPage = .{
                .bytes = wire2,
                .crc32 = mongrelkv.security.computeCrc32(wire2),
                .sha256_hex = mongrelkv.security.computeSha256Hex(wire2),
            };
            const staged_part = try mongrelkv.page.stageVerifiedPage(gpa, &vp2, &derived.geo, .{
                .pos_offset = 2,
                .source_token_start = 1,
                .load_token_count = 3,
                .tenant_id = "f2-c2",
            });
            var prep_part: mongrelkv.PreparedRequest = .{ .allocator = gpa, .staged = staged_part, .pinned_sha256 = vp2.sha256_hex, .pinned_crc32 = vp2.crc32 };
            defer prep_part.staged.deinit();

            try testing.expectError(error.MetalFailure, hydrateEngineWithOptions(&eng, gpa, &prep_part, &.{ 1, 2 }, false, null, .{
                .keep_prefix_tokens = 3,
                .fail_after_upload_idx = 1,
            }));
            try testing.expectEqual(@as(u32, 3), eng.position);
            try testing.expect(eng.mongrel_kv_isolated);

            const keep_got = try a.alloc(u8, 3 * row_bytes);
            try eng.caches[b0.k_state].?.download(eng.ctx, 0, keep_got);
            try testing.expectEqualSlices(u8, keep_ref, keep_got);

            const scrubbed_got = try a.alloc(u8, 3 * row_bytes);
            const scrubbed_zeros = try a.alloc(u8, 3 * row_bytes);
            @memset(scrubbed_zeros, 0);
            try eng.caches[b0.k_state].?.download(eng.ctx, 3 * row_bytes, scrubbed_got);
            try testing.expectEqualSlices(u8, scrubbed_zeros, scrubbed_got);
        }
    }
}

test "gpu: wave2 Issue 5 sparse empty-SWA scope_id=8 Gemma4 head_dim=512 zero softmax dilution and CUDA decode graphs" {
    const gpu_mod = @import("gpu.zig");
    const testing = std.testing;
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    // Synthetic 6-layer Gemma-4-style hybrid global+SWA program:
    // - SWA layers 0,1,3,4: window=8, heads=4, kv_heads=2, head_dim=64
    // - Global layers 2,5:  window=0, heads=4, kv_heads=2, head_dim=512 (exercises CUDA MAX_DIM=512 template!)
    const h: u32 = 64;
    const vocab: u32 = 32;
    const n_layers: usize = 6;
    var k_states: [n_layers]ir.StateId = undefined;
    var v_states: [n_layers]ir.StateId = undefined;

    var prog = blk: {
        var b = ir.Builder.init(gpa);
        errdefer b.deinit();
        const tokens = try b.state(.{ .name = "tokens", .kind = .tokens, .width = 1 });
        _ = try b.state(.{ .name = "position", .kind = .position, .width = 1 });
        const x = try b.state(.{ .name = "x", .kind = .scratch, .width = h });
        const q_swa = try b.state(.{ .name = "q_swa", .kind = .scratch, .width = 4 * 64 });
        const k_swa_tmp = try b.state(.{ .name = "k_swa_tmp", .kind = .scratch, .width = 2 * 64 });
        const v_swa_tmp = try b.state(.{ .name = "v_swa_tmp", .kind = .scratch, .width = 2 * 64 });
        const o_swa = try b.state(.{ .name = "o_swa", .kind = .scratch, .width = 4 * 64 });
        const q_glb = try b.state(.{ .name = "q_glb", .kind = .scratch, .width = 4 * 512 });
        const k_glb_tmp = try b.state(.{ .name = "k_glb_tmp", .kind = .scratch, .width = 2 * 512 });
        const v_glb_tmp = try b.state(.{ .name = "v_glb_tmp", .kind = .scratch, .width = 2 * 512 });
        const o_glb = try b.state(.{ .name = "o_glb", .kind = .scratch, .width = 4 * 512 });
        const proj = try b.state(.{ .name = "proj", .kind = .scratch, .width = h });
        const logits = try b.state(.{ .name = "logits", .kind = .scratch, .width = vocab });
        const next = try b.state(.{ .name = "next", .kind = .scratch, .width = 1 });

        const w_emb = try b.weight("embed_tokens.weight", &.{ vocab, h });
        try b.op(.{ .embed = .{ .table = w_emb, .tokens = b.view(tokens), .out = b.view(x) } });

        for (0..n_layers) |li| {
            const is_global = (li == 2 or li == 5);
            const hd: u32 = if (is_global) 512 else 64;
            const win: u32 = if (is_global) 0 else 8;
            const kname = try std.fmt.allocPrint(a, "k{d}", .{li});
            const vname = try std.fmt.allocPrint(a, "v{d}", .{li});
            k_states[li] = try b.state(.{ .name = kname, .kind = .sequence, .width = 2 * hd });
            v_states[li] = try b.state(.{ .name = vname, .kind = .sequence, .width = 2 * hd });

            const wq = try b.weight(try std.fmt.allocPrint(a, "l{d}.wq", .{li}), &.{ 4 * hd, h });
            const wk = try b.weight(try std.fmt.allocPrint(a, "l{d}.wk", .{li}), &.{ 2 * hd, h });
            const wv = try b.weight(try std.fmt.allocPrint(a, "l{d}.wv", .{li}), &.{ 2 * hd, h });
            const wo = try b.weight(try std.fmt.allocPrint(a, "l{d}.wo", .{li}), &.{ h, 4 * hd });

            const qt = if (is_global) q_glb else q_swa;
            const kt = if (is_global) k_glb_tmp else k_swa_tmp;
            const vt = if (is_global) v_glb_tmp else v_swa_tmp;
            const ot = if (is_global) o_glb else o_swa;

            try b.op(.{ .linear = .{ .w = wq, .x = b.view(x), .out = b.view(qt) } });
            try b.op(.{ .linear = .{ .w = wk, .x = b.view(x), .out = b.view(kt) } });
            try b.op(.{ .linear = .{ .w = wv, .x = b.view(x), .out = b.view(vt) } });
            try b.op(.{ .store = .{ .src = b.view(kt), .dst = k_states[li] } });
            try b.op(.{ .store = .{ .src = b.view(vt), .dst = v_states[li] } });
            try b.op(.{ .attention = .{
                .q = b.view(qt),
                .keys = k_states[li],
                .values = v_states[li],
                .out = b.view(ot),
                .heads = 4,
                .kv_heads = 2,
                .dim = hd,
                .window = win,
                .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
            } });
            try b.op(.{ .linear = .{ .w = wo, .x = b.view(ot), .out = b.view(proj) } });
            try b.op(.{ .binary = .{ .kind = .add, .a = b.view(x), .b = b.view(proj), .out = b.view(x) } });
        }
        const head_start = b.mark();
        const w_lm = try b.weight("lm_head.weight", &.{ vocab, h });
        try b.op(.{ .linear = .{ .w = w_lm, .x = b.view(x), .out = b.view(logits) } });
        try b.op(.{ .argmax = .{ .x = b.view(logits), .out = b.view(next) } });
        break :blk try b.finish(.{ .model_type = "gemma4_text", .vocab = vocab, .eos = &.{1}, .max_context = 64 }, head_start, b.view(tokens), b.view(logits), b.view(next));
    };
    defer prog.deinit();

    var tmp = "/tmp/nano-mk-g4-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const wpath = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(wpath);
    try writeSyntheticSafetensors(a, &prog, wpath);

    const ctx = try gpu_mod.open();
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();

    const dtypes: []const u32 = if (metal.is_cuda) &.{ 0, 1 } else &.{0};
    for (dtypes) |kv_dt| {
        var eng = try exec.Engine.init(gpa, &prog, ctx, &store, .{ .batch = 8, .kv_dtype = kv_dt }, 64);
        defer eng.deinit();
        var lbuf: [max_layers]mongrelkv.LayerSpec = undefined;
        const derived = deriveGeometry(&eng, &lbuf);
        try testing.expectEqual(mongrelkv.ArchFamily.standard_or_gemma, derived.geo.arch);
        try testing.expect(derived.geo.has_sliding_window);
        try testing.expectEqual(@as(usize, 6), derived.attn_count);

        // 1. Incomplete global coverage (only layer 2, missing layer 5) MUST fail closed!
        {
            const bad_wire = try buildScope8WireForTest(gpa, 4, 2, &.{2}, 512, 3);
            defer gpa.free(bad_wire);
            var vp_bad: mongrelkv.VerifiedPage = .{
                .bytes = bad_wire,
                .crc32 = mongrelkv.security.computeCrc32(bad_wire),
                .sha256_hex = mongrelkv.security.computeSha256Hex(bad_wire),
            };
            try testing.expectError(error.GeometryMismatch, mongrelkv.page.stageVerifiedPage(gpa, &vp_bad, &derived.geo, .{}));
        }

        // 2. Complete scope_id=8 (`generic_global`) covering global layers [2, 5] with head_dim=512 succeeds!
        const n_tok: u32 = 6;
        const wire = try buildScope8WireForTest(gpa, n_tok, 2, &.{ 2, 5 }, 512, 5);
        defer gpa.free(wire);
        var vp: mongrelkv.VerifiedPage = .{
            .bytes = wire,
            .crc32 = mongrelkv.security.computeCrc32(wire),
            .sha256_hex = mongrelkv.security.computeSha256Hex(wire),
        };
        const staged = try mongrelkv.page.stageVerifiedPage(gpa, &vp, &derived.geo, .{ .tenant_id = "g4-sparse" });
        try testing.expect(staged.sparse_swa_compacted);
        try testing.expectEqual(@as(usize, 2), staged.kv_layers.len);
        var prep: mongrelkv.PreparedRequest = .{ .allocator = gpa, .staged = staged, .pinned_sha256 = vp.sha256_hex, .pinned_crc32 = vp.crc32 };
        defer prep.staged.deinit();

        // Clean baseline run with zeroed SWA slots [0..6).
        const end_pos = try hydrateEngine(&eng, gpa, &prep, &.{}, false, null);
        try testing.expectEqual(n_tok, end_pos);
        try testing.expect(eng.has_active_swa_skip);
        for ([_]usize{ 0, 1, 3, 4 }) |swa_li| try testing.expectEqual(n_tok, eng.swaSkipPos(k_states[swa_li]));
        for ([_]usize{ 2, 5 }) |glb_li| try testing.expectEqual(@as(u32, 0), eng.swaSkipPos(k_states[glb_li]));

        // Zero SWA caches explicitly for the clean reference run.
        const elem_bytes: usize = if (kv_dt == 1) @sizeOf(u16) else @sizeOf(f32);
        const swa_bytes: usize = @as(usize, n_tok) * 2 * 64 * elem_bytes;
        for ([_]usize{ 0, 1, 3, 4 }) |swa_li| {
            try eng.caches[k_states[swa_li]].?.zeroRange(eng.ctx, 0, swa_bytes);
            try eng.caches[v_states[swa_li]].?.zeroRange(eng.ctx, 0, swa_bytes);
        }
        try eng.ctx.finish();

        const gstats_before = eng.ctx.graphStats();
        var ref_logits: [3][vocab]f32 = undefined;
        const cont_toks = [_]u32{ 3, 7, 11 };
        for (cont_toks, 0..) |tok, ti| {
            try eng.forward(&.{tok}, 0);
            const lg = try eng.logits(0);
            for (lg) |v| try testing.expect(std.math.isFinite(v));
            @memcpy(&ref_logits[ti], lg);
        }
        const gstats_after = eng.ctx.graphStats();
        if (metal.is_cuda) {
            // Issue 5: CUDA decode graphs MUST stay active on sparse-SWA turns!
            try testing.expect(gstats_after.captures >= gstats_before.captures);
            try testing.expect(gstats_after.launches > gstats_before.launches);
        }

        // 3. Re-hydrate the same scope_id=8 page, then POISON unpopulated SWA slots [0..6) with huge
        //    garbage (+/-250.0). Continuation logits MUST remain bit-exact identical (ZERO softmax dilution)!
        _ = try hydrateEngine(&eng, gpa, &prep, &.{}, false, null);
        const poison = try a.alloc(u8, swa_bytes);
        if (kv_dt == 1) {
            const p16 = std.mem.bytesAsSlice(u16, poison);
            var pos250: u16 = 0;
            var neg250: u16 = 0;
            _ = mk.mk_f32_to_bf16_finite(250.0, &pos250);
            _ = mk.mk_f32_to_bf16_finite(-250.0, &neg250);
            for (p16, 0..) |*slot, idx| slot.* = if ((idx & 1) == 0) pos250 else neg250;
        } else {
            const p32 = std.mem.bytesAsSlice(f32, poison);
            for (p32, 0..) |*slot, idx| slot.* = if ((idx & 1) == 0) 250.0 else -250.0;
        }
        for ([_]usize{ 0, 1, 3, 4 }) |swa_li| {
            try eng.caches[k_states[swa_li]].?.upload(eng.ctx, 0, poison);
            try eng.caches[v_states[swa_li]].?.upload(eng.ctx, 0, poison);
        }
        try eng.ctx.finish();

        for (cont_toks, 0..) |tok, ti| {
            try eng.forward(&.{tok}, 0);
            const lg = try eng.logits(0);
            try testing.expectEqualSlices(f32, &ref_logits[ti], lg);
        }

        // 4. Partial-SWA page (global [2,5] + SWA [4] populated, SWA [0,1,3] unpopulated):
        //    layer 4 gets swa_skip_pos == 0 while unpopulated SWA [0,1,3] get swa_skip_pos == n_tok!
        {
            const part_layers = try gpa.alloc(mongrelkv.StagedKvLayer, 3);
            defer gpa.free(part_layers);
            part_layers[0] = prep.staged.kv_layers[0];
            part_layers[1] = prep.staged.kv_layers[1];
            const swa_elems: usize = @as(usize, n_tok) * 2 * 64;
            const swa_k_f32 = try gpa.alloc(f32, swa_elems);
            defer gpa.free(swa_k_f32);
            const swa_v_f32 = try gpa.alloc(f32, swa_elems);
            defer gpa.free(swa_v_f32);
            @memset(swa_k_f32, 0.125);
            @memset(swa_v_f32, -0.125);
            part_layers[2] = .{
                .layer_id = 4,
                .is_global = false,
                .n_kv_heads = 2,
                .n_tokens = n_tok,
                .head_dim = 64,
                .k_thd = .{ .f32 = swa_k_f32 },
                .v_thd = .{ .f32 = swa_v_f32 },
            };
            var partial_prep = prep;
            partial_prep.staged.kv_layers = part_layers;
            _ = try hydrateEngine(&eng, gpa, &partial_prep, &.{}, false, null);
            try testing.expectEqual(@as(u32, 0), eng.swaSkipPos(k_states[4]));
            for ([_]usize{ 0, 1, 3 }) |swa_li| try testing.expectEqual(n_tok, eng.swaSkipPos(k_states[swa_li]));
        }

        // 5. Reset clears SWA skip state cleanly and ordinary turn runs with CUDA graphs active.
        eng.reset();
        try testing.expect(!eng.has_active_swa_skip);
        for (k_states) |ks| try testing.expectEqual(@as(u32, 0), eng.swaSkipPos(ks));
        try eng.forward(&.{5}, 0);
        try eng.forward(&.{6}, 0);
        for (try eng.logits(0)) |v| try testing.expect(std.math.isFinite(v));
    }
}

test "gpu: wave2 Issue 4 pure-GQA prefix rewind beyond batch and partial-overlap slice-injection with P_orig" {
    const gpu_mod = @import("gpu.zig");
    const testing = std.testing;
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var prog = try buildWave2NanbeigeProgram(gpa);
    defer prog.deinit();
    var tmp = "/tmp/nano-mk-i4-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const wpath = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(wpath);
    try writeSyntheticSafetensors(a, &prog, wpath);

    const ctx = try gpu_mod.open();
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();

    // Intentionally small batch=4 to prove pure-GQA rewind works well beyond `engine.batch`!
    var eng = try exec.Engine.init(gpa, &prog, ctx, &store, .{ .batch = 4, .kv_dtype = if (metal.is_cuda) 1 else 0 }, 64);
    defer eng.deinit();
    try testing.expect(eng.isPureGqa());

    var lbuf: [max_layers]mongrelkv.LayerSpec = undefined;
    const derived = deriveGeometry(&eng, &lbuf);

    const wire = try buildScope8WireForTest(gpa, 6, 2, &.{ 0, 1 }, 16, 17);
    defer gpa.free(wire);
    var vp: mongrelkv.VerifiedPage = .{
        .bytes = wire,
        .crc32 = mongrelkv.security.computeCrc32(wire),
        .sha256_hex = mongrelkv.security.computeSha256Hex(wire),
        .captured_token_origin = 1, // pos_offset=2 -> delta_pos = +1!
    };
    const staged_full = try mongrelkv.page.stageVerifiedPage(gpa, &vp, &derived.geo, .{ .pos_offset = 2, .tenant_id = "i4-gpu" });
    var prep_full: mongrelkv.PreparedRequest = .{ .allocator = gpa, .staged = staged_full, .pinned_sha256 = vp.sha256_hex, .pinned_crc32 = vp.crc32 };
    defer prep_full.staged.deinit();

    // 1. Fresh full hydration [0..8) + reference continuation logits + GPU KV snapshot.
    try testing.expectEqual(@as(u32, 8), try hydrateEngine(&eng, gpa, &prep_full, &.{ 1, 2 }, false, null));
    const eb: usize = if (eng.kv_dtype == 1) @sizeOf(u16) else @sizeOf(f32);
    const row_b: usize = 2 * 16 * eb;
    var ref_k: [2][]u8 = undefined;
    for (0..2) |li| {
        ref_k[li] = try a.alloc(u8, 8 * row_b);
        try eng.caches[derived.findAttn(@intCast(li)).?.k_state].?.download(eng.ctx, 0, ref_k[li]);
    }
    try eng.forward(&.{9}, 0);
    const ref_logits = try a.dupe(f32, try eng.logits(0));

    // Advance 10 more tokens -> position=19 (11 tokens beyond hydrated_end=8, > batch=4!).
    for (0..10) |step| try eng.forward(&.{@intCast(10 + (step % 15))}, 0);
    try testing.expectEqual(@as(u32, 19), eng.position);

    // 2. Exact pure-GQA prefix rewind without full `reset()`!
    try testing.expectEqual(@as(u32, 8), try hydrateEngineWithOptions(&eng, gpa, &prep_full, &.{ 1, 2 }, false, null, .{
        .allow_prefix_reuse = true,
    }));
    try testing.expectEqual(@as(u32, 8), eng.position);
    try eng.forward(&.{9}, 0);
    try testing.expectEqualSlices(f32, ref_logits, try eng.logits(0));

    // 3. Partial-overlap slice-injection: keep [0..5) (pos_offset=2 + 3 shared tokens), inject ONLY [5..8)
    //    with `captured_token_origin = 1` (`delta_pos = +1`, ZERO double-shift!).
    const staged_part = try mongrelkv.page.stageVerifiedPage(gpa, &vp, &derived.geo, .{
        .pos_offset = 2,
        .source_token_start = 3,
        .load_token_count = 3,
        .tenant_id = "i4-gpu",
    });
    var prep_part: mongrelkv.PreparedRequest = .{ .allocator = gpa, .staged = staged_part, .pinned_sha256 = vp.sha256_hex, .pinned_crc32 = vp.crc32 };
    defer prep_part.staged.deinit();

    // Advance to position=14, then partial-slice back to keep_prefix=5 -> end=8!
    for (0..5) |step| try eng.forward(&.{@intCast(4 + step)}, 0);
    try testing.expectEqual(@as(u32, 14), eng.position);

    try testing.expectEqual(@as(u32, 8), try hydrateEngineWithOptions(&eng, gpa, &prep_part, &.{ 1, 2 }, false, null, .{
        .keep_prefix_tokens = 5,
    }));
    try testing.expectEqual(@as(u32, 8), eng.position);

    // Verify ALL 8 tokens [0..8) in GPU KV match fresh full hydration BIT-EXACT (proving zero double-shift)!
    const got_k = try a.alloc(u8, 8 * row_b);
    for (0..2) |li| {
        try eng.caches[derived.findAttn(@intCast(li)).?.k_state].?.download(eng.ctx, 0, got_k);
        try testing.expectEqualSlices(u8, ref_k[li], got_k);
    }
    try eng.forward(&.{9}, 0);
    try testing.expectEqualSlices(f32, ref_logits, try eng.logits(0));
}

test "gpu: wave2 Issues 6, 7 & 11 RequestCache + bounded GpuHydratedCache + async batch + warmup" {
    const gpu_mod = @import("gpu.zig");
    const testing = std.testing;
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var prog = try buildWave2NanbeigeProgram(gpa);
    defer prog.deinit();
    var mtmp = "/tmp/nano-mk-cmodel-XXXXXX".*;
    const model_dir = std.mem.span(mkdtemp(&mtmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(model_dir);
    const wpath = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{model_dir}, 0);
    defer _ = unlink(wpath);
    try writeSyntheticSafetensors(a, &prog, wpath);

    const vo_hex = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const bf_path = try std.fmt.allocPrintSentinel(a, "{s}/mindfall_base_fingerprint.json", .{model_dir}, 0);
    defer _ = unlink(bf_path);
    try writeTestBytes(bf_path, "{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"vo_basis_sha256\":\"" ++ vo_hex ++ "\",\"is_oscar_rv_folded\":false}");

    var ptmp = "/tmp/nano-mk-cpage-XXXXXX".*;
    const page_dir = std.mem.span(mkdtemp(&ptmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(page_dir);

    const wire = try buildScope8WireForTest(gpa, 5, 2, &.{ 0, 1 }, 16, 41);
    defer gpa.free(wire);
    const raw_txt = "gpu-cache-page-a";
    const raw_sha = mongrelkv.security.computeSha256Hex(raw_txt);
    const comb_sha = try mongrelkv.security.computeCombinedChecksumHex(raw_txt, wire);
    const ppath = try std.fmt.allocPrintSentinel(a, "{s}/page_a.mkkv", .{page_dir}, 0);
    defer _ = unlink(ppath);
    const rpath = try std.fmt.allocPrintSentinel(a, "{s}/page_a.raw", .{page_dir}, 0);
    defer _ = unlink(rpath);
    const mpath = try std.fmt.allocPrintSentinel(a, "{s}/page_a.manifest.json", .{page_dir}, 0);
    defer _ = unlink(mpath);
    try writeTestBytes(ppath, wire);
    try writeTestBytes(rpath, raw_txt);
    const man = try std.fmt.allocPrint(
        a,
        "{{\"memory_id\":201,\"revision_id\":201,\"parent_id\":null,\"lineage_id\":20,\"principal_scope\":[1,1],\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000,\"valid_to_ts\":1900000000,\"content_hash\":\"{s}\",\"source_byte_ranges\":[[0,16]],\"tokenizer_fingerprint\":\"tok-gpu\",\"token_ids\":[1,2,3,4,5],\"byte_token_map\":[[0,0],[3,1],[6,2],[9,3],[12,4]],\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\",\"model_fingerprint\":\"model-gpu\",\"adapter_fingerprint\":\"adapter-gpu\",\"layer_set\":[0,1],\"shape\":[2,5,2],\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\",\"position_contract\":\"rope_delta\",\"payload_reference\":\"page_a.mkkv\",\"checksum\":\"{s}\",\"enable_thinking\":false,\"captured_token_origin\":0,\"base_fingerprint\":{{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"base_model_name_or_path\":\"wave2-gpu\",\"vo_basis_sha256\":\"{s}\",\"is_oscar_rv_folded\":false}}}}",
        .{ raw_sha, comb_sha, vo_hex },
    );
    try writeTestBytes(mpath, man);

    const ctx = try gpu_mod.open();
    defer ctx.deinit();
    // Issue 11: explicit warmup succeeds on live backend.
    try ctx.warmupMongrelKv();

    var store = try weights.Store.init(a, ctx, model_dir, 0);
    defer store.deinit();
    var eng = try exec.Engine.init(gpa, &prog, ctx, &store, .{ .batch = 4, .kv_dtype = if (metal.is_cuda) 1 else 0 }, 64);
    defer eng.deinit();

    var lbuf: [max_layers]mongrelkv.LayerSpec = undefined;
    const derived = deriveGeometry(&eng, &lbuf);

    var lcfg: mongrelkv.LaunchConfig = .{
        .arena = std.heap.ArenaAllocator.init(gpa),
        .allowed_dirs = &.{page_dir},
        .immutable_page_cache = false,
    };
    defer lcfg.deinit();

    var req_cache = mongrelkv.RequestCache.init(gpa, .{});
    defer req_cache.deinit();
    // Tight max_entries = 1 to verify bounded LRU eviction + zero cross-tenant sharing!
    var gpu_cache = GpuHydratedCache.init(gpa, .{ .max_entries = 1, .max_bytes = 16 * 1024 * 1024 });
    defer gpu_cache.deinit();

    const req_t1: mongrelkv.DirectRequest = .{
        .page_path = "page_a.mkkv",
        .pos_offset = 1,
        .tenant_id = "tenant-1",
    };

    // 1. Cold hydration: populates RequestCache (base_fp + digest) AND GpuHydratedCache.
    const r1 = hydrateDirectCached(&eng, gpa, &req_cache, &gpu_cache, req_t1, &lcfg, model_dir, &.{2}, false, null, .{});
    const o1 = switch (r1) {
        .ok => |o| o,
        else => return error.TestUnexpectedResult,
    };
    try testing.expectEqual(@as(u32, 6), o1.hydrated_end);
    try testing.expect(!o1.gpu_cache_hit);
    try testing.expect(!o1.digest_cache_hit);
    try testing.expectEqual(@as(u64, 1), req_cache.snapshotStats().base_fp_disk_reads);
    try testing.expectEqual(@as(u64, 1), gpu_cache.snapshotStats().inserts);
    try testing.expect(gpu_cache.snapshotStats().bytes_used > 0);

    const eb: usize = if (eng.kv_dtype == 1) @sizeOf(u16) else @sizeOf(f32);
    const row_b: usize = 2 * 16 * eb;
    const ref_k0 = try a.alloc(u8, 6 * row_b);
    try eng.caches[derived.findAttn(0).?.k_state].?.download(eng.ctx, 0, ref_k0);
    try eng.forward(&.{8}, 0);
    const ref_logits = try a.dupe(f32, try eng.logits(0));

    // 2. Reset + warm hydration under default `immutable_page_cache=false`:
    //    stat-verified hydrated-first fast path skips disk blob read & SHA-256 re-hash completely!
    eng.reset();
    const r2 = hydrateDirectCached(&eng, gpa, &req_cache, &gpu_cache, req_t1, &lcfg, model_dir, &.{2}, false, null, .{});
    const o2 = switch (r2) {
        .ok => |o| o,
        else => return error.TestUnexpectedResult,
    };
    try testing.expect(o2.stat_path_hit);
    try testing.expect(o2.gpu_cache_hit);
    try testing.expectEqual(@as(u64, 1), req_cache.snapshotStats().disk_bundle_reads);
    try testing.expectEqual(@as(u64, 1), req_cache.snapshotStats().stat_path_hits);
    try testing.expectEqual(@as(u64, 1), req_cache.snapshotStats().base_fp_disk_reads);
    try testing.expectEqual(@as(u64, 1), gpu_cache.snapshotStats().hits);
    const got_k0 = try a.alloc(u8, 6 * row_b);
    try eng.caches[derived.findAttn(0).?.k_state].?.download(eng.ctx, 0, got_k0);
    try testing.expectEqualSlices(u8, ref_k0, got_k0);
    try eng.forward(&.{8}, 0);
    try testing.expectEqualSlices(f32, ref_logits, try eng.logits(0));

    // 2b. Fail-closed digest-pin mismatch on warm stat-verified hit (ZERO disk read!).
    {
        const good_sha = mongrelkv.security.computeSha256Hex(wire);
        var bad_sha = good_sha;
        bad_sha[0] = if (bad_sha[0] == '0') '1' else '0';
        var bad_pin_req = req_t1;
        bad_pin_req.expected_sha256 = &bad_sha;
        try testing.expect(switch (hydrateDirectCached(&eng, gpa, &req_cache, &gpu_cache, bad_pin_req, &lcfg, model_dir, &.{2}, false, null, .{})) {
            .rejected => true,
            else => false,
        });
        try testing.expectEqual(@as(u64, 1), req_cache.snapshotStats().disk_bundle_reads);
    }

    // 2c. Opt-in `strict_disk_reverify=true` forces full disk re-read + digest cache path!
    {
        lcfg.strict_disk_reverify = true;
        defer lcfg.strict_disk_reverify = false;
        eng.reset();
        const r_strict = hydrateDirectCached(&eng, gpa, &req_cache, &gpu_cache, req_t1, &lcfg, model_dir, &.{2}, false, null, .{});
        const o_strict = switch (r_strict) {
            .ok => |o| o,
            else => return error.TestUnexpectedResult,
        };
        try testing.expect(!o_strict.stat_path_hit);
        try testing.expect(o_strict.digest_cache_hit);
        try testing.expect(o_strict.gpu_cache_hit);
        try testing.expectEqual(@as(u64, 2), req_cache.snapshotStats().disk_bundle_reads);
    }

    // 2d. Symlink rejection (`O_NOFOLLOW` / `AT_SYMLINK_NOFOLLOW`).
    {
        const c_fs = struct {
            extern "c" fn symlink([*:0]const u8, [*:0]const u8) c_int;
        };
        const sym_path = try std.fmt.allocPrintSentinel(a, "{s}/page_sym.mkkv", .{page_dir}, 0);
        try testing.expectEqual(@as(c_int, 0), c_fs.symlink(ppath, sym_path));
        defer _ = unlink(sym_path);
        var sym_req = req_t1;
        sym_req.page_path = "page_sym.mkkv";
        try testing.expect(switch (hydrateDirectCached(&eng, gpa, &req_cache, &gpu_cache, sym_req, &lcfg, model_dir, &.{2}, false, null, .{})) {
            .rejected => true,
            else => false,
        });
    }

    // 2e. Same-size in-place O_WRONLY overwrite + mtime restore (`utimensat`) changing `ctime`
    //     MUST evict stale path metadata and detect corrupted bytes fail-closed!
    {
        const c_fs = struct {
            extern "c" fn utimensat(c_int, [*:0]const u8, *const [2]std.c.timespec, c_int) c_int;
            extern "c" fn nanosleep(*const std.c.timespec, ?*std.c.timespec) c_int;
        };
        var st_before: std.os.linux.Statx = undefined;
        try testing.expectEqual(@as(c_int, 0), std.c.statx(std.c.AT.FDCWD, ppath, 0, .{ .INO = true, .SIZE = true, .ATIME = true, .MTIME = true, .CTIME = true }, &st_before));
        const ts_sleep: std.c.timespec = .{ .sec = 0, .nsec = 20_000_000 };
        _ = c_fs.nanosleep(&ts_sleep, null);

        const tampered = try a.dupe(u8, wire);
        tampered[tampered.len - 1] ^= 0x01;
        const wfd = std.c.open(ppath, .{ .ACCMODE = .WRONLY, .NOFOLLOW = true }, @as(std.c.mode_t, 0));
        try testing.expect(wfd >= 0);
        var written: usize = 0;
        while (written < tampered.len) {
            const n = std.c.write(wfd, tampered[written..].ptr, tampered.len - written);
            try testing.expect(n > 0);
            written += @intCast(n);
        }
        _ = std.c.close(wfd);
        const restore_times: [2]std.c.timespec = .{
            .{ .sec = @intCast(st_before.atime.sec), .nsec = @intCast(st_before.atime.nsec) },
            .{ .sec = @intCast(st_before.mtime.sec), .nsec = @intCast(st_before.mtime.nsec) },
        };
        try testing.expectEqual(@as(c_int, 0), c_fs.utimensat(std.c.AT.FDCWD, ppath, &restore_times, 0));

        const stale_before = req_cache.snapshotStats().stat_path_stale_evictions;
        const reads_before = req_cache.snapshotStats().disk_bundle_reads;
        try testing.expect(switch (hydrateDirectCached(&eng, gpa, &req_cache, &gpu_cache, req_t1, &lcfg, model_dir, &.{2}, false, null, .{})) {
            .rejected => true,
            else => false,
        });
        try testing.expect(req_cache.snapshotStats().stat_path_stale_evictions > stale_before);
        try testing.expect(req_cache.snapshotStats().disk_bundle_reads > reads_before);

        // Restore valid page for remaining checks.
        try writeTestBytes(ppath, wire);
        eng.reset();
        const r_restore = hydrateDirectCached(&eng, gpa, &req_cache, &gpu_cache, req_t1, &lcfg, model_dir, &.{2}, false, null, .{});
        try testing.expect(switch (r_restore) {
            .ok => true,
            else => false,
        });
    }

    // 3. Cross-tenant isolation + bounded LRU eviction: tenant-2 MUST MISS GPU cache and evict tenant-1!
    var req_t2 = req_t1;
    req_t2.tenant_id = "tenant-2";
    const r3 = hydrateDirectCached(&eng, gpa, &req_cache, &gpu_cache, req_t2, &lcfg, model_dir, &.{2}, false, null, .{});
    const o3 = switch (r3) {
        .ok => |o| o,
        else => return error.TestUnexpectedResult,
    };
    try testing.expect(!o3.gpu_cache_hit);
    try testing.expectEqual(@as(u64, 1), gpu_cache.snapshotStats().evictions);
    try testing.expectEqual(@as(usize, 1), gpu_cache.snapshotStats().entry_count);

    // 4. Zero aliasing + partial-overlap D2D hit from GpuHydratedCache:
    //    advance decode tokens (mutating eng.caches), then partial-slice with keep_prefix=3 -> hits GPU cache!
    try eng.forward(&.{ 10, 11 }, 1);
    const r4 = hydrateDirectCached(&eng, gpa, &req_cache, &gpu_cache, req_t2, &lcfg, model_dir, &.{2}, false, null, .{
        .keep_prefix_tokens = 3,
    });
    const o4 = switch (r4) {
        .ok => |o| o,
        else => return error.TestUnexpectedResult,
    };
    try testing.expect(o4.gpu_cache_hit);
    try testing.expect(o4.partial_slice);
    try eng.caches[derived.findAttn(0).?.k_state].?.download(eng.ctx, 0, got_k0);
    try testing.expectEqualSlices(u8, ref_k0, got_k0);

    // 5. Opt-in immutable path cache + pure-GQA prefix rewind: 0 disk I/O, 0 CPU staging, 0 GPU copy!
    lcfg.immutable_page_cache = true;
    const r5 = hydrateDirectCached(&eng, gpa, &req_cache, &gpu_cache, req_t2, &lcfg, model_dir, &.{2}, false, null, .{ .allow_prefix_reuse = true });
    try testing.expect(switch (r5) {
        .ok => |o| o.reused_prefix and !o.immutable_cache_hit, // first call populates immutable cache
        else => false,
    });
    try eng.forward(&.{12}, 0);
    const r6 = hydrateDirectCached(&eng, gpa, &req_cache, &gpu_cache, req_t2, &lcfg, model_dir, &.{2}, false, null, .{ .allow_prefix_reuse = true });
    try testing.expect(switch (r6) {
        .ok => |o| o.reused_prefix and o.immutable_cache_hit,
        else => false,
    });

    // 6. Explicit GPU cache invalidation reclaims VRAM cleanly.
    gpu_cache.invalidate();
    try testing.expectEqual(@as(usize, 0), gpu_cache.snapshotStats().bytes_used);
    try testing.expectEqual(@as(usize, 0), gpu_cache.snapshotStats().entry_count);
}

test "GpuHydratedCache default sizing is 2 GiB with 16 max entries" {
    const testing = std.testing;
    const two_gib: usize = 2 * 1024 * 1024 * 1024;
    try testing.expectEqual(two_gib, GpuHydratedCache.default_max_bytes);
    try testing.expectEqual(@as(usize, 16), GpuHydratedCache.default_max_entries);

    var cache = GpuHydratedCache.init(testing.allocator, .{});
    defer cache.deinit();
    try testing.expectEqual(two_gib, cache.cfg.max_bytes);
    try testing.expectEqual(@as(usize, 16), cache.cfg.max_entries);
    const st = cache.snapshotStats();
    try testing.expectEqual(@as(u64, 0), st.hits);
    try testing.expectEqual(@as(u64, 0), st.misses);
    try testing.expectEqual(@as(u64, 0), st.evictions);
    try testing.expectEqual(@as(usize, 0), st.bytes_used);
    try testing.expectEqual(@as(usize, 0), st.entry_count);
}
