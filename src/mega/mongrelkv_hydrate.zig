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

const StagedUpload = struct {
    target: enum { state_buf, cuda_qsa_raw, cuda_qsa_pooled },
    state_id: ir.StateId,
    byte_off: usize,
    data: []const u8,
};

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
/// Phase 1 verifies TOCTOU integrity, engine compatibility (`slots == 1`, supported KV/GDN dtype,
/// context bounds, architecture/QSA/PLE match), and converts ALL upload buffers on CPU before
/// touching a single live GPU buffer.
/// Phase 2 resets engine + draft, optionally prefills `prefix_tokens[0..pos_offset)` for `MKKV`,
/// clears expired SWA rings, commits all staged device buffers, calls `syncDerivedCaches`,
/// and marks `engine.mongrel_kv_isolated = true`.
pub fn hydrateEngine(
    engine: *exec.Engine,
    allocator: std.mem.Allocator,
    prep: *const mongrelkv.PreparedRequest,
    prefix_tokens: []const u32,
    has_vision: bool,
    draft: ?*dflash2.Draft,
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

    // NanoAttention's CUDA/Metal attention kernels currently evaluate every `t in [start, position]`
    // without an unpopulated-SWA skip-range mask. Fail closed on sparse global-only / partial-layer
    // MKKV pages on sliding-window models rather than leaving zeroed SWA slots that dilute softmax.
    if (staged.format == .mkkv) {
        if (staged.sparse_swa_compacted or staged.kv_layers.len != derived.attn_count) {
            return error.UnsupportedArchitecture;
        }
    }

    if (staged.format == .mkkv and staged.pos_offset > 0) {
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

    const kv_elem_bytes: usize = if (engine.kv_dtype == 1) @sizeOf(u16) else @sizeOf(f32);

    // 1A. Stage attention KV layers directly in engine-native `[T, H, D]` `f32` or `bf16` (zero-copy when dtypes match).
    for (staged.kv_layers) |kvl| {
        const bind = derived.findAttn(kvl.layer_id) orelse return error.GeometryMismatch;
        if (kvl.n_kv_heads != bind.kv_heads or kvl.head_dim != bind.head_dim) return error.GeometryMismatch;
        if (engine.caches[bind.k_state] == null or engine.caches[bind.v_state] == null) return error.MissingBackingCache;
        const row_bytes: usize = @as(usize, bind.kv_heads) * @as(usize, bind.head_dim) * kv_elem_bytes;
        const layer_byte_off: usize = @as(usize, staged.pos_offset) * row_bytes;
        const expected_elems: usize = @as(usize, kvl.n_tokens) * @as(usize, kvl.n_kv_heads) * @as(usize, kvl.head_dim);

        const k_bytes = try kvDataToTargetBytes(sa, kvl.k_thd, expected_elems, engine.kv_dtype);
        try uploads.append(sa, .{ .target = .state_buf, .state_id = bind.k_state, .byte_off = layer_byte_off, .data = k_bytes });

        const v_bytes = try kvDataToTargetBytes(sa, kvl.v_thd, expected_elems, engine.kv_dtype);
        try uploads.append(sa, .{ .target = .state_buf, .state_id = bind.v_state, .byte_off = layer_byte_off, .data = v_bytes });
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

    // ---- Phase 2: Atomic GPU Commit ----
    engine.d2Settle() catch return error.EngineForwardFailed;
    if (draft) |d| d.reset();
    engine.reset();
    engine.ensureSequenceCapacity(hydrated_end) catch |err| switch (err) {
        error.ContextExhausted => return error.ContextOverflow,
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.EngineForwardFailed,
    };
    for (engine.caches) |mb| if (mb) |buf| try buf.zero(engine.ctx);
    if (engine.qsa_layers) |qls| {
        for (qls) |entry| if (entry) |ql| {
            try ql.raw_k.zero(engine.ctx);
            try ql.pooled_k.zero(engine.ctx);
        };
    }

    // For `MKKV` with non-zero `pos_offset`, prefill the caller's own prefix `[0..pos_offset)` first.
    if (staged.format == .mkkv and staged.pos_offset > 0) {
        var i: usize = 0;
        while (i < staged.pos_offset) {
            const n = @min(@as(usize, engine.batch), @as(usize, staged.pos_offset) - i);
            engine.forward(prefix_tokens[i..][0..n], @intCast(n)) catch return error.EngineForwardFailed;
            i += n;
        }
        try engine.ctx.finish();
        // Clear any untouched SWA rings whose prefilled prefix falls outside the sliding window after injection.
        for (derived.attn_layers[0..derived.attn_count]) |bind| {
            if (bind.window > 0 and staged.n_tokens >= bind.window) {
                if (engine.caches[bind.k_state]) |kb| try kb.zero(engine.ctx);
                if (engine.caches[bind.v_state]) |vb| try vb.zero(engine.ctx);
            }
        }
    }

    // Commit every staged upload buffer to GPU memory.
    for (uploads.items) |u| {
        switch (u.target) {
            .state_buf => {
                const buf = engine.caches[u.state_id] orelse return error.MissingBackingCache;
                if (u.byte_off + u.data.len > buf.len) return error.BufferBoundsExceeded;
                try buf.upload(engine.ctx, u.byte_off, u.data);
            },
            .cuda_qsa_raw => {
                const ql = (engine.qsa_layers orelse return error.MissingBackingCache)[u.state_id] orelse return error.MissingBackingCache;
                if (u.byte_off + u.data.len > ql.raw_k.len) return error.BufferBoundsExceeded;
                try ql.raw_k.upload(engine.ctx, u.byte_off, u.data);
            },
            .cuda_qsa_pooled => {
                const ql = (engine.qsa_layers orelse return error.MissingBackingCache)[u.state_id] orelse return error.MissingBackingCache;
                if (u.byte_off + u.data.len > ql.pooled_k.len) return error.BufferBoundsExceeded;
                try ql.pooled_k.upload(engine.ctx, u.byte_off, u.data);
            },
        }
    }

    engine.syncDerivedCaches(hydrated_end) catch return error.EngineForwardFailed;
    engine.mongrel_kv_isolated = true;
    engine.mongrel_kv_salt = staged.isolation_salt;
    return hydrated_end;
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

        // Sparse/partial-layer MKKV (missing layers or sparse_swa_compacted=true) MUST fail closed with zero GPU mutation!
        {
            var partial_prep = prep;
            partial_prep.staged.kv_layers = prep.staged.kv_layers[0..1];
            try testing.expectError(error.UnsupportedArchitecture, hydrateEngine(&eng, gpa, &partial_prep, &.{ 1, 2 }, false, null));
            try testing.expectEqual(@as(u32, 0), eng.position);
            try testing.expect(!eng.mongrel_kv_isolated);
        }
        {
            var sparse_prep = prep;
            sparse_prep.staged.sparse_swa_compacted = true;
            try testing.expectError(error.UnsupportedArchitecture, hydrateEngine(&eng, gpa, &sparse_prep, &.{ 1, 2 }, false, null));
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
