"""Bounded full-parameter MLX pretraining from random initialization with Fire."""

import argparse
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import mlx.core as mx
import mlx.optimizers as opt
from mlx.utils import tree_flatten
from .network import CONFIG, fresh, bf16, save_model
from .backend import run
from .adam import AdamW
from . import schedule


def write(path, item):
    path.write_text(json.dumps(item, indent=2, allow_nan=False) + "\n")


def stream(split):
    return np.memmap(f"runs/corpus/{split}.bin", dtype="<u2", mode="r")


def batch(data, offsets, length):
    return mx.array(data[offsets[:, None] + np.arange(length + 1)], mx.int32)


def xent(logits, targets):
    return run(1, [logits, targets, mx.ones(targets.shape), 0.0, 0.0])


def pretrain(steps=64, width=256, batch_size=4, lr=0.00008, seed=43, name="pretrain"):
    if not 1 <= width <= CONFIG["max_position_embeddings"] or min(steps, batch_size) < 1:
        raise ValueError("invalid run dimensions")
    folder = Path("runs") / name
    folder.mkdir(parents=True, exist_ok=False)
    mx.set_cache_limit(8 << 30)
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    data, val = stream("train"), stream("val")
    if len(val) <= 4 * width or min(len(data), len(val)) <= width:
        raise ValueError("Corpus too small")
    if max(data.max(), val.max()) >= CONFIG["vocab_size"]:
        raise ValueError("Out of vocabulary token")
    fixed = batch(val, np.arange(4) * width, width)
    start = perf_counter()
    net = fresh()
    params = net.parameters()
    count = sum(p.size for _, p in tree_flatten(params))
    mx.eval(params)
    report = dict(
        parameters=count,
        seed=seed,
        steps=steps,
        width=width,
        batch=batch_size,
        peak_lr=lr,
        config=CONFIG,
        hardware=mx.device_info(),
        init_s=perf_counter() - start,
        initialization="random",
        optimizer="AdamW",
        master="float32",
        compute="bfloat16",
    )
    optimizer = AdamW(params)

    def loss(weights, tokens):
        net.update(bf16(weights))
        return xent(net(tokens[:, :-1]), tokens[:, 1:])

    value_grad = mx.value_and_grad(loss)
    initial = loss(params, fixed).item()
    report["val_before"] = initial
    print("Initialized", count, "parameters. Initial validation CE", initial, flush=True)
    write(folder / "profile.json", report)
    times = []
    with (folder / "steps.jsonl").open("w") as log:
        i = 0
        while schedule.kind(i, steps, 0, False) == 1:
            rate = schedule.rate(i, steps, lr)
            offsets = [
                schedule.offset(int(rng.bit_generator.random_raw()), len(data), width)
                for _ in range(batch_size)
            ]
            tokens = batch(data, np.array(offsets), width)
            t = perf_counter()
            ce, grads = value_grad(params, tokens)
            grads, norm = opt.clip_grad_norm(grads, 1.0)
            params = optimizer.step(params, grads, rate)
            del grads
            mx.eval(ce, norm, params, optimizer.state)
            elapsed = perf_counter() - t
            times.append(elapsed)
            row = dict(
                step=i + 1,
                ce=ce.item(),
                grad_norm=norm.item(),
                lr=rate,
                seconds=elapsed,
                tokens_s=width * batch_size / elapsed,
                peak_gib=mx.get_peak_memory() / 2**30,
                active_gib=mx.get_active_memory() / 2**30,
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if i < 4 or (i + 1) % 8 == 0:
                print(row, flush=True)
            i += 1
    report.update(
        val_after=loss(params, fixed).item(),
        tokens=steps * width * batch_size,
        peak_gib=mx.get_peak_memory() / 2**30,
        train_seconds=sum(times),
        steady_tokens_s=width * batch_size / np.mean(times[2:] or times),
        p50_step_s=float(np.median(times)),
        p95_step_s=float(np.percentile(times, 95)),
    )
    del optimizer
    save_model(folder, params)
    report["wall_s"] = perf_counter() - start
    write(folder / "profile.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key, default in dict(
        steps=64, width=256, batch_size=4, lr=0.00008, seed=43, name="pretrain"
    ).items():
        ap.add_argument("--" + key.replace("_", "-"), default=default, type=type(default))
    pretrain(**vars(ap.parse_args()))
