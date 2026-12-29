"""Profile a local scratch checkpoint on Metal. No network or token decoding.

    python -m training.profile_inference runs/checkpoint --out runs/inference.json

Each precision starts from the same weights. Synthetic integer prompts remove
tokenization, EOS stops and input-length changes from the timed path. Each call
uses an empty cache. TTFT includes greedy selection and a host synchronization.
"""

import argparse
import gc
import hashlib
import json
import math
import platform
import plistlib
import statistics
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from .sample import fire_argmax
from mlx.utils import tree_flatten
from mlx_lm.models.cache import make_prompt_cache


def thermals():
    try:
        return (
            subprocess.check_output(
                ["pmset", "-g", "therm"], text=True, timeout=5, stderr=subprocess.DEVNULL
            )
            .strip()
            .splitlines()
        )
    except (OSError, subprocess.SubprocessError):
        return None


def gpu_snapshot():
    """A system-wide sample after a trial, including other workloads."""
    try:
        data = subprocess.check_output(
            ["/usr/sbin/ioreg", "-r", "-c", "AGXAccelerator", "-a", "-d", "1"],
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
        stats = plistlib.loads(data)[0]["PerformanceStatistics"]
        return {
            k: stats.get(k)
            for k in ("Device Utilization %", "In use system memory", "Alloc system memory")
        }
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        IndexError,
        KeyError,
        plistlib.InvalidFileException,
    ):
        return None


def fingerprint(checkpoint):
    files = {}
    for name in ("config.json", "model.safetensors"):
        with (checkpoint / name).open("rb") as fh:
            files[name] = hashlib.file_digest(fh, "sha256").hexdigest()
    return files


def prompts(batch, length, vocab):
    # Deterministic across runs and precisions. Distinct rows, no padding.
    x = mx.arange(batch * length, dtype=mx.uint32)
    ids = ((x * 1664525 + 1013904223) % (vocab - 4) + 4).reshape(batch, length)
    mx.eval(ids)
    return ids


def measure(model, ids, decode):
    """Return timings for one fresh prompt and exactly decode cached steps."""
    batch, length = ids.shape
    mx.synchronize()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    cache = make_prompt_cache(model)
    first = model(ids, cache=cache)[:, -1, :]
    token = mx.array(fire_argmax(first))[:, None]
    mx.eval(token)
    t1 = time.perf_counter()
    peak_prompt = mx.get_peak_memory()
    intervals = []
    last = t1
    for _ in range(decode):
        token = mx.array(fire_argmax(model(token, cache=cache)[:, -1, :]))[:, None]
        mx.eval(token)
        now = time.perf_counter()
        intervals.append((now - last) * 1000)
        last = now
    peak = mx.get_peak_memory()
    # A missing cache would make all the decode measurements meaningless.
    if any(c.offset != length + decode for c in cache) or not cache:
        raise RuntimeError("Checkpoint failed to advance all KV cache offsets")
    if not mx.all(mx.isfinite(first)).item():
        raise RuntimeError("Non-finite logits")
    return {
        "ttft_ms": (t1 - t0) * 1000,
        "prompt_tok_s": batch * length / (t1 - t0),
        "decode_tok_s": batch * decode / (last - t1),
        "decode_per_stream_tok_s": decode / (last - t1),
        "wall_s": last - t0,
        "prompt_peak_bytes": peak_prompt,
        "peak_bytes": peak,
        "kv_allocated_bytes": sum(c.nbytes for c in cache),
        "step_ms": intervals,
    }


def summarize(rows):
    # p95 over individual synchronized decode steps, not over a few run means.
    steps = sorted(ms for row in rows for ms in row["step_ms"])
    medians = {
        k: statistics.median(row[k] for row in rows)
        for k, value in rows[0].items()
        if isinstance(value, (int, float))
    }
    return {
        "median": medians,
        "decode_step_p50_ms": statistics.median(steps),
        "decode_step_p95_ms": steps[math.ceil(0.95 * len(steps)) - 1],
        "max_peak_bytes": max(row["peak_bytes"] for row in rows),
        "trials": rows,
    }


def load_variant(checkpoint, bits):
    from .network import load_model

    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    start = time.perf_counter()
    model = load_model(checkpoint)
    model.set_dtype(mx.bfloat16)
    model.eval()
    mx.eval(model.parameters())
    loaded = time.perf_counter()
    nparams = sum(a.size for _, a in tree_flatten(model.parameters()))
    if bits != 16:
        nn.quantize(
            model,
            group_size=64,
            bits=bits,
            mode="affine",
            class_predicate=lambda _, m: (
                isinstance(m, (nn.Embedding, nn.Linear)) and m.weight.shape[-1] % 64 == 0
            ),
        )
        model.eval()
        mx.eval(model.parameters())
    ready = time.perf_counter()
    packed = sum(
        isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding)) for _, m in model.named_modules()
    )
    if bits != 16 and not packed:
        raise RuntimeError("No weights were quantized")
    init_peak = mx.get_peak_memory()
    mx.clear_cache()
    info = {
        "bits": bits,
        "parameters_before_quantization": nparams,
        "packed_modules": packed,
        "weight_bytes": sum(a.nbytes for _, a in tree_flatten(model.parameters())),
        "load_bf16_s": loaded - start,
        "quantization_s": ready - loaded if bits != 16 else 0,
        "startup_peak_bytes": init_peak,
        "active_before_warmup_bytes": mx.get_active_memory(),
        "benchmarks": [],
    }
    return model, info


def save(out, report):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/inference.json"))
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 1024, 3072])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--bits", nargs="+", type=int, choices=(16, 8, 4), default=[16, 8, 4])
    parser.add_argument("--decode", type=int, default=32, help="Tokens AFTER the first")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(*args.lengths, *args.batches, args.decode, args.repeats) < 1:
        parser.error("Lengths, batches, decode and repeats must be positive")
    if not mx.metal.is_available():
        parser.error("This benchmark targets Apple Metal")
    config = json.loads((args.checkpoint / "config.json").read_text())
    vocab = config.get("vocab_size", 8192)
    context = config.get("max_seq_len", config.get("max_position_embeddings", 4096))
    if max(args.lengths) + args.decode > context:
        parser.error("Prompt and decode length exceed the checkpoint context")
    report = {
        "start_utc": datetime.now(timezone.utc).isoformat(),
        "device": mx.device_info(),
        "os": platform.platform(),
        "mlx": mx.__version__,
        "mlx_lm": version("mlx-lm"),
        "thermal_before": thermals(),
        "checkpoint": str(args.checkpoint),
        "sha256": fingerprint(args.checkpoint),
        "config": config,
        "method": (
            "Synthetic distinct fixed-length prompts. Empty unquantized KV cache per request. "
            "Synchronous Fire greedy decode. TTFT includes cache setup and selection of the first token. "
            "Decode ignores EOS and excludes first token. Rates aggregate across batch. "
            "Memory is MLX active allocation, including weights and rounded KV capacity, "
            "excluding the allocator's free pool. Affine group 64 weight quantization, "
            "BF16 activations. Timings exclude one warmup per shape. "
            "Post-trial GPU snapshots from ioreg are system-wide, not per-process averages."
        ),
        "cached_decode_steps": args.decode,
        "repeats": args.repeats,
        "variants": [],
    }
    for bits in args.bits:
        model, info = load_variant(args.checkpoint, bits)
        report["variants"].append(info)
        for batch in args.batches:
            for length in args.lengths:
                ids = prompts(batch, length, vocab)
                measure(model, ids, min(4, args.decode))
                rows = [
                    {**measure(model, ids, args.decode), "gpu_after": gpu_snapshot()}
                    for _ in range(args.repeats)
                ]
                case = {"batch": batch, "prompt_tokens": length, **summarize(rows)}
                info["benchmarks"].append(case)
                save(args.out, report)
                m = case["median"]
                print(
                    f"{bits}b B={batch} P={length}: {m['ttft_ms']:.1f} ms TTFT, "
                    f"{m['prompt_tok_s']:.1f} prompt tok/s, "
                    f"{m['decode_tok_s']:.1f} decode tok/s, "
                    f"{case['max_peak_bytes'] / 2**30:.2f} GiB peak",
                    flush=True,
                )
        del model
    report["thermal_after"] = thermals()
    report["end_utc"] = datetime.now(timezone.utc).isoformat()
    save(args.out, report)


if __name__ == "__main__":
    main()
