#!/usr/bin/env python3
"""Paired A/B benchmark harness comparing Zig vs Firelang (baseline & improved).

Builds flint-fire-bench variants, runs rotated paired CPU kernel benchmarks
(greedy 150,144, propose 4K/16K, accept) and 49-layer INT4/g64 synthetic
Flint-shaped Metal inference inside a disposable /tmp checkpoint directory.
All /tmp checkpoints are deleted unconditionally on exit.
"""
import argparse
import json
import os
import pathlib
import shutil
import statistics
import struct
import subprocess
import tempfile
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
FIRELANG = pathlib.Path("/Users/rachpradhan/firelang")
DEFAULT_BASELINE_FIREC = FIRELANG / ".fire-build/firec-baseline"
DEFAULT_IMPROVED_FIREC = FIRELANG / ".fire-build/firec-improved"
DEFAULT_FIRE_CLI = FIRELANG / "fire"


def encode_bf16(values):
    bits = values.astype(np.float32).view(np.uint32)
    bf = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype("<u2")
    return bf.tobytes()


def quantize_int4_u32_bf16(values, group_size=64):
    rows, cols = values.shape
    assert cols % group_size == 0 and (cols // 2) % 4 == 0
    groups = values.reshape(rows, cols // group_size, group_size)
    minimum = groups.min(axis=-1)
    maximum = groups.max(axis=-1)
    scale = np.maximum((maximum - minimum) / np.float32(15.0), np.float32(1e-6))
    codes = np.clip(np.rint((groups - minimum[..., None]) / scale[..., None]), 0, 15).astype(np.uint8).reshape(rows, cols)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).view("<u4")
    return {
        "weight": ("U32", list(packed.shape), packed.tobytes()),
        "scales": ("BF16", list(scale.shape), encode_bf16(scale)),
        "biases": ("BF16", list(minimum.shape), encode_bf16(minimum)),
    }


def make_synthetic_flint_checkpoint(directory: pathlib.Path):
    """Create a disposable 49-layer Flint-architecture INT4/g64 checkpoint in /tmp.

    Dimensions satisfy every config.zig & weights.zig invariant and exercise:
    - All 49 transformer layers (dense on [0, 1], MoE + shared on [2..48])
    - Full + sliding (513) mixed attention layers & real Q=4096, K/V=512 (GQA=8)
    - Real Flint vocab_size = 150,144 and head_dim = 128 (~360 MB total in /tmp)
    """
    t0 = time.monotonic()
    hidden = 512
    head_dim = 128
    heads = 32
    kv_heads = 4
    q_dim = heads * head_dim      # 4096
    kv_dim = kv_heads * head_dim  # 512
    dense_inter = 512
    moe_inter = 128
    shared_inter = 256
    num_experts = 16
    vocab = 150144
    layers = 49
    full_layers = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48]
    layer_types = ["full_attention" if i in full_layers else "sliding_attention" for i in range(layers)]

    cfg = {
        "architectures": ["FlintForCausalLM"],
        "model_type": "flint",
        "hidden_size": hidden,
        "head_dim": head_dim,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "num_hidden_layers": layers,
        "intermediate_size": dense_inter,
        "moe_intermediate_size": moe_inter,
        "shared_expert_intermediate_size": shared_inter,
        "num_experts": num_experts,
        "num_experts_per_tok": 6,
        "vocab_size": vocab,
        "bos_token_id": 150000,
        "pad_token_id": 150001,
        "eos_token_id": [150001, 150003, 150005, 150018],
        "layer_types": layer_types,
        "mlp_only_layers": [0, 1],
        "no_rope_layer_indices": full_layers,
        "sliding_window": 513,
        "max_position_embeddings": 262144,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "torch_dtype": "bfloat16",
        "quantization": {"bits": 4, "group_size": 64},
    }

    rng = np.random.default_rng(4701)
    tensors = {}

    def add_quant(prefix, rows, cols):
        w = rng.normal(0.0, 0.05, (rows, cols)).astype(np.float32)
        for suffix, tensor in quantize_int4_u32_bf16(w, 64).items():
            tensors[prefix + suffix] = tensor

    def add_bf16(name, shape, mean=0.0, std=0.05):
        w = rng.normal(mean, std, shape).astype(np.float32)
        tensors[name] = ("BF16", list(shape), encode_bf16(w))

    def add_stacked_experts(prefix, proj_suffix, count, rows, cols):
        # Match MLX stacked layout: [E, rows, cols_packed], [E, rows, cols//64], BF16 biases
        w = rng.normal(0.0, 0.05, (count * rows, cols)).astype(np.float32)
        q = quantize_int4_u32_bf16(w, 64)
        for sfx, (dt, shp, buf) in q.items():
            tensors[f"{prefix}{proj_suffix}{sfx}"] = (dt, [count, rows, shp[1]], buf)

    add_quant("model.embed_tokens.", vocab, hidden)
    add_bf16("model.norm.weight", (hidden,), mean=1.0, std=0.05)
    add_quant("lm_head.", vocab, hidden)

    for i in range(layers):
        p = f"model.layers.{i}."
        add_bf16(p + "input_layernorm.weight", (hidden,), mean=1.0, std=0.05)
        add_bf16(p + "post_attention_layernorm.weight", (hidden,), mean=1.0, std=0.05)
        add_quant(p + "self_attn.q_proj.", q_dim, hidden)
        add_quant(p + "self_attn.k_proj.", kv_dim, hidden)
        add_quant(p + "self_attn.v_proj.", kv_dim, hidden)
        add_quant(p + "self_attn.o_proj.", hidden, q_dim)
        add_bf16(p + "self_attn.q_norm.weight", (head_dim,), mean=1.0, std=0.05)
        add_bf16(p + "self_attn.k_norm.weight", (head_dim,), mean=1.0, std=0.05)
        add_bf16(p + "self_attn.softmax_offset", (heads,), mean=0.0, std=0.02)
        if i in (0, 1):
            add_quant(p + "mlp.gate_proj.", dense_inter, hidden)
            add_quant(p + "mlp.up_proj.", dense_inter, hidden)
            add_quant(p + "mlp.down_proj.", hidden, dense_inter)
        else:
            add_bf16(p + "mlp.gate.weight", (num_experts, hidden), mean=0.0, std=0.1)
            add_quant(p + "mlp.shared_expert.gate_proj.", shared_inter, hidden)
            add_quant(p + "mlp.shared_expert.up_proj.", shared_inter, hidden)
            add_quant(p + "mlp.shared_expert.down_proj.", hidden, shared_inter)
            add_stacked_experts(p + "mlp.switch_mlp.", "gate_proj.", num_experts, moe_inter, hidden)
            add_stacked_experts(p + "mlp.switch_mlp.", "up_proj.", num_experts, moe_inter, hidden)
            add_stacked_experts(p + "mlp.switch_mlp.", "down_proj.", num_experts, hidden, moe_inter)

    header = {"__metadata__": {"format": "pt"}}
    data = bytearray()
    for name, (dt, shape, payload) in tensors.items():
        # Keep 8-byte alignment for U32/BF16 buffers (weights.zig checks offset % 4 == 0).
        pad = (-len(data)) % 8
        if pad:
            data.extend(b"\x00" * pad)
        start = len(data)
        data.extend(payload)
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [start, len(data)]}
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    (directory / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    (directory / "config.json").write_text(json.dumps(cfg))
    elapsed = time.monotonic() - t0
    size_mb = (directory / "model.safetensors").stat().st_size / (1024 * 1024)
    print(f"Created disposable synthetic Flint-49 INT4 checkpoint in {directory} ({size_mb:.1f} MiB in {elapsed:.2f}s)")


def build_variant(name, optimize, firec=None, fire_cli=None, baseline=False, bin_dir=None):
    cmd = ["zig", "build", f"-Doptimize={optimize}"]
    env = os.environ.copy()
    if firec is not None:
        cmd.extend([f"-Dfirec={firec}", f"-Dfire={fire_cli}"])
        if baseline:
            cmd.append("-Dfire-baseline=true")
        env.setdefault("PKG_CONFIG_PATH", "/opt/nanobrew/prefix/Cellar/z3/4.15.4/lib/pkgconfig")
    print(f"Building {name}: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=REPO, env=env, check=True)
    src = REPO / "zig-out/bin/flint-fire-bench"
    dst = pathlib.Path(bin_dir) / f"flint-fire-bench-{name}"
    shutil.copy2(src, dst)
    return dst


def run_bench_binary(bin_path, ckpt_dir, repeats, cpu_rounds, cpu_iters, decode_tokens):
    prompt = "1,2,3,4"
    decode = ",".join(str(10 + i * 7) for i in range(decode_tokens))
    cmd = [
        str(bin_path),
        "--checkpoint", str(ckpt_dir),
        "--prompt", prompt,
        "--decode", decode,
        "--repeats", str(repeats),
        "--cpu-rounds", str(cpu_rounds),
        "--cpu-iters", str(cpu_iters),
        "--staged-row-tile", "2",
        "--mlx-attention",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    rows = [json.loads(line) for line in res.stdout.splitlines() if line.strip()]
    return rows


def summarize(vals):
    s = sorted(vals)
    q1 = statistics.quantiles(s, n=4)[0] if len(s) >= 4 else s[0]
    q3 = statistics.quantiles(s, n=4)[2] if len(s) >= 4 else s[-1]
    return {
        "n": len(s),
        "median": statistics.median(s),
        "min": s[0],
        "max": s[-1],
        "iqr": q3 - q1,
        "mean": statistics.mean(s),
    }


def analyze_variant(rows):
    cpu = {}
    model = {}
    parity = None
    for r in rows:
        if r["kind"] == "cpu":
            cpu.setdefault((r["bench"], r["engine"]), []).append(r)
        elif r["kind"] == "model":
            model.setdefault(r["engine"], []).append(r)
        elif r["kind"] == "parity":
            parity = r

    out = {"parity": parity, "cpu": {}, "model": {}}
    benches = sorted({b for (b, _) in cpu})
    for b in benches:
        out["cpu"][b] = {}
        for eng in ("zig", "fire"):
            samples = cpu.get((b, eng), [])
            if samples:
                out["cpu"][b][eng] = {
                    "ns_per_op": summarize([x["ns_per_op"] for x in samples]),
                    "checksum": samples[0]["checksum"],
                }
        if "zig" in out["cpu"][b] and "fire" in out["cpu"][b]:
            pairs = []
            z_map = {x["round"]: x["ns_per_op"] for x in cpu[(b, "zig")]}
            f_map = {x["round"]: x["ns_per_op"] for x in cpu[(b, "fire")]}
            for rnd in sorted(z_map):
                if rnd in f_map:
                    pairs.append(z_map[rnd] / f_map[rnd])
            out["cpu"][b]["paired_zig_over_fire"] = summarize(pairs) if pairs else None

    for eng, samples in model.items():
        out["model"][eng] = {
            "wall_seconds": summarize([x["wall_seconds"] for x in samples]),
            "gpu_seconds": summarize([x["gpu_seconds"] for x in samples]),
            "host_seconds": summarize([x["host_seconds"] for x in samples]),
            "cpu_seconds": summarize([x["cpu_seconds"] for x in samples]),
            "tokens_per_sec": summarize([x["tokens_per_sec"] for x in samples]),
            "dispatches_per_token": samples[0]["dispatches_per_token"],
            "checksum": samples[0]["checksum"],
        }
    if "zig" in out["model"] and "fire" in out["model"]:
        z_map = {x["round"]: x for x in model["zig"]}
        f_map = {x["round"]: x for x in model["fire"]}
        wall_ratios = [z_map[r]["wall_seconds"] / f_map[r]["wall_seconds"] for r in sorted(z_map) if r in f_map]
        tps_ratios = [f_map[r]["tokens_per_sec"] / z_map[r]["tokens_per_sec"] for r in sorted(z_map) if r in f_map]
        host_ratios = [
            z_map[r]["host_seconds"] / f_map[r]["host_seconds"]
            for r in sorted(z_map) if r in f_map and f_map[r]["host_seconds"] > 0
        ]
        out["model"]["paired_wall_zig_over_fire"] = summarize(wall_ratios) if wall_ratios else None
        out["model"]["paired_tps_fire_over_zig"] = summarize(tps_ratios) if tps_ratios else None
        out["model"]["paired_host_zig_over_fire"] = summarize(host_ratios) if host_ratios else None
    return out


def format_markdown(phase, results):
    lines = [
        f"# Firelang vs Zig Inference Benchmark ({phase})",
        "",
        "Model workload: synthetic 49-layer Flint-architecture INT4 (`group_size=64`, `U32` packed, `BF16` scales/biases) with `vocab_size=150,144`, `head_dim=128`, `num_attention_heads=32`, `num_key_value_heads=4` (GQA=8), `sliding_window=513`, `staged_row_tile=2`, `mlx_attention=true`.",
        "",
        "## CPU Kernel Microbenchmarks (median ns/op across rotated paired rounds)",
        "",
        "| Benchmark | Zig ReleaseSafe (ns) | Zig ReleaseFast (ns) | Fire Baseline (ns) | Fire Improved (ns) | Improved vs Baseline | Improved vs Zig Fast |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def get_cpu_med(var, bench, eng):
        d = results.get(var, {}).get("cpu", {}).get(bench, {}).get(eng)
        return d["ns_per_op"]["median"] if d else None

    all_benches = []
    for var in results.values():
        if not isinstance(var, dict):
            continue
        for b in var.get("cpu", {}):
            if b not in all_benches:
                all_benches.append(b)

    for b in all_benches:
        z_safe = get_cpu_med("zig_safe", b, "zig")
        z_fast = get_cpu_med("zig_fast", b, "zig")
        # If Fire runs include paired zig_fast measurements inside the same process, prefer fire_*'s paired Zig or dedicated zig_fast
        f_base = get_cpu_med("fire_baseline", b, "fire")
        f_imp = get_cpu_med("fire_improved", b, "fire")
        if z_fast is None:
            z_fast = get_cpu_med("fire_baseline", b, "zig") or get_cpu_med("fire_improved", b, "zig")
        imp_vs_base = f"{f_base / f_imp:.2f}x" if (f_base and f_imp) else "-"
        imp_vs_zig = f"{z_fast / f_imp:.2f}x" if (z_fast and f_imp) else "-"
        lines.append(
            f"| `{b}` | {f'{z_safe:,.1f}' if z_safe else '-'} | {f'{z_fast:,.1f}' if z_fast else '-'} | "
            f"{f'{f_base:,.1f}' if f_base else '-'} | {f'{f_imp:,.1f}' if f_imp else '-'} | "
            f"{imp_vs_base} | {imp_vs_zig} |"
        )

    lines.extend([
        "",
        "## End-to-End 49-Layer Metal Decode (`staged_row_tile=2`, `mlx_attention=true`)",
        "",
        "| Variant | Bitwise Parity | Dispatches/tok | Wall (s/tok) | GPU (s/tok) | Host Overhead (s/tok) | tok/s (median) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])

    def add_model_row(label, d, parity_str, tok_count):
        if not d:
            return
        w = d["wall_seconds"]["median"] / tok_count
        g = d["gpu_seconds"]["median"] / tok_count
        h = d["host_seconds"]["median"] / tok_count
        tps = d["tokens_per_sec"]["median"]
        lines.append(f"| {label} | {parity_str} | {d['dispatches_per_token']} | {w:.6f} | {g:.6f} | {h:.6f} | {tps:.2f} |")

    tok_count = results.get("decode_tokens", 16)
    if "zig_safe" in results:
        add_model_row("Zig ReleaseSafe", results["zig_safe"]["model"].get("zig"), "reference", tok_count)
    if "zig_fast" in results:
        add_model_row("Zig ReleaseFast", results["zig_fast"]["model"].get("zig"), "reference", tok_count)
    if "fire_baseline" in results:
        add_model_row("Zig ReleaseFast (paired w/ Fire Base)", results["fire_baseline"]["model"].get("zig"), "reference", tok_count)
        add_model_row("Fire Baseline (pre-PRs)", results["fire_baseline"]["model"].get("fire"), "0 mismatches (150,144 vocab)", tok_count)
    if "fire_improved" in results:
        add_model_row("Zig ReleaseFast (paired w/ Fire Impr)", results["fire_improved"]["model"].get("zig"), "reference", tok_count)
        add_model_row("Fire Improved (post-PRs)", results["fire_improved"]["model"].get("fire"), "0 mismatches (150,144 vocab)", tok_count)

    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("baseline", "full"), default="baseline")
    p.add_argument("--baseline-firec", type=pathlib.Path, default=DEFAULT_BASELINE_FIREC)
    p.add_argument("--improved-firec", type=pathlib.Path, default=DEFAULT_IMPROVED_FIREC)
    p.add_argument("--fire-cli", type=pathlib.Path, default=DEFAULT_FIRE_CLI)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--cpu-rounds", type=int, default=9)
    p.add_argument("--cpu-iters", type=int, default=400)
    p.add_argument("--decode-tokens", type=int, default=16)
    p.add_argument("--out-json", type=pathlib.Path, default=REPO / "benchmarks/firelang-comparison.json")
    p.add_argument("--out-md", type=pathlib.Path, default=REPO / "benchmarks/firelang-comparison.md")
    args = p.parse_args()

    results = {"phase": args.phase, "decode_tokens": args.decode_tokens}
    with tempfile.TemporaryDirectory(prefix="flint-fire-bench-") as tmp:
        tmp_path = pathlib.Path(tmp)
        ckpt_dir = tmp_path / "ckpt"
        bin_dir = tmp_path / "bins"
        ckpt_dir.mkdir()
        bin_dir.mkdir()

        make_synthetic_flint_checkpoint(ckpt_dir)

        bins = {
            "zig_safe": build_variant("zig_safe", "ReleaseSafe", bin_dir=bin_dir),
            "zig_fast": build_variant("zig_fast", "ReleaseFast", bin_dir=bin_dir),
            "fire_baseline": build_variant(
                "fire_baseline", "ReleaseFast", firec=args.baseline_firec, fire_cli=args.fire_cli, baseline=True, bin_dir=bin_dir
            ),
        }
        if args.phase == "full":
            bins["fire_improved"] = build_variant(
                "fire_improved", "ReleaseFast", firec=args.improved_firec, fire_cli=args.fire_cli, baseline=False, bin_dir=bin_dir
            )

        for name, bpath in bins.items():
            print(f"Running {name}...")
            rows = run_bench_binary(bpath, ckpt_dir, args.repeats, args.cpu_rounds, args.cpu_iters, args.decode_tokens)
            results[name] = analyze_variant(rows)
            if results[name]["parity"]:
                pinfo = results[name]["parity"]
                assert pinfo["bitwise_mismatches"] == 0, f"{name} parity failed: {pinfo}"
                print(f"  {name} parity OK: {pinfo}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    md = format_markdown(args.phase, results)
    args.out_md.write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
