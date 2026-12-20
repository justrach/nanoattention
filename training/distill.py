"""One matched pass of answer distillation, optionally with paired flow matching."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
from mlx.utils import tree_map
import numpy as np
from tokenizers import Tokenizer
from . import schedule
from .backend import run
from .network import bf16, load_model, save_model
from .pretrain import write
from .adam import AdamW


def encode(path, tokenizer, limit):
    rows, seen = [], set()
    for line in path.read_text().splitlines():
        item = json.loads(line)
        if item["id"] in seen or item["passed"] is not True or item["split"] != "train":
            raise ValueError("Expected unique verified training items")
        seen.add(item["id"])
        if any(
            tag in item[key]
            for key in ("prompt", "source")
            for tag in ("<pad>", "<bos>", "<answer>", "<eos>")
        ):
            raise ValueError("Unexpected special token")
        p, c = [tokenizer.encode(item[k]).ids for k in ("prompt", "source")]
        if not p or not c or len(p) + len(c) + 2 > limit:
            raise ValueError("Empty or oversized example")
        rows.append(([1, *p, 3], [*c, 2]))
    if not rows:
        raise ValueError("Empty curriculum")
    return rows


def prepare(examples):
    sequences = [p + c for p, c in examples]
    width = max(map(len, sequences))
    ids = mx.array([s + [0] * (width - len(s)) for s in sequences])
    weights = mx.array(
        [[schedule.mask(j, len(p), len(p) + len(c)) for j in range(1, width)] for p, c in examples],
        mx.float32,
    )
    prefix = mx.array([len(p) - 1 for p, c in examples])
    return ids, weights, prefix


def code_target(model, examples):
    # Use the frozen parent without the prompt. Right-padding never influences
    # earlier positions in this causal network. Exclude BOS, EOS and PAD.
    width = max(len(c) for _, c in examples)
    code = mx.array([[1] + c[:-1] + [0] * (width - len(c)) for _, c in examples])
    hidden = model.hidden(code).astype(mx.float32)[:, 1:]
    valid = mx.arange(width - 1)[None, :] < mx.array([len(c) - 1 for _, c in examples])[:, None]
    pooled = (hidden * valid[..., None]).sum(axis=1) / valid.sum(axis=1, keepdims=True)
    return mx.stop_gradient(mx.fast.rms_norm(pooled, None, 1e-5))


def distill(parent, curriculum, tokenizer, name, flow=False, lr=2e-5, batch_size=4, seed=73):
    start = perf_counter()
    mx.set_cache_limit(8 << 30)
    mx.random.seed(seed)
    config = json.loads((parent / "config.json").read_text())
    tok = Tokenizer.from_file(str(tokenizer))
    if [tok.token_to_id(s) for s in ("<pad>", "<bos>", "<eos>", "<answer>")] != [0, 1, 2, 3]:
        raise ValueError("Unexpected special token IDs")
    if tok.get_vocab_size() != config["vocab_size"] or batch_size < 1:
        raise ValueError("Invalid tokenizer or batch size")
    examples = encode(curriculum, tok, config["max_position_embeddings"])
    groups = [examples[i : i + batch_size] for i in range(0, len(examples), batch_size)]
    folder = Path("runs") / name
    folder.mkdir(parents=True, exist_ok=False)
    net = load_model(parent)
    params = {"decoder": tree_map(lambda w: w.astype(mx.float32), net.parameters())}
    targets = []
    if flow:
        d = config["hidden_size"]
        head = nn.Sequential(nn.Linear(2 * d + 1, 512), nn.Linear(512, d))
        params["head"] = head.parameters()
        for group in groups:
            targets.append(code_target(net, group))
            mx.eval(targets[-1])
    net.train()
    optimizer = AdamW(params)
    mx.eval(params)
    records = []
    elapsed_setup = perf_counter() - start
    with (folder / "steps.jsonl").open("w") as log:
        i = 0
        while phase := schedule.kind(i, 0, len(groups), flow):
            group = groups[i]
            data, mask, last = prepare(group)
            count = sum(len(c) for _, c in group)
            n_input = sum(len(p) + len(c) - 1 for p, c in group)
            rate = schedule.rate(i, len(groups), lr)
            if phase == 3:
                z = targets[i]
                noise = mx.random.normal(z.shape)
                t = mx.random.uniform(shape=(len(group), 1))

            def objective(weights):
                net.update(bf16(weights["decoder"]))
                h = net.hidden(data[:, :-1])
                logits = net.model.embed_tokens.as_linear(h)
                aux = mx.array(0.0)
                if phase == 3:
                    head.update(weights["head"])
                    prompt = h[mx.arange(len(group)), last].astype(mx.float32)
                    aux = run(2, [z, prompt, noise, t, 1.0, *head.layers])
                loss = run(1, [logits, data[:, 1:], mask, aux, 0.1])
                return loss, aux

            tick = perf_counter()
            (loss, aux), grads = mx.value_and_grad(objective)(params)
            grads, norm = opt.clip_grad_norm(grads, 1.0)
            params = optimizer.step(params, grads, rate)
            del grads
            mx.eval(loss, aux, norm, params, optimizer.state)
            elapsed = perf_counter() - tick
            row = dict(
                step=i + 1,
                loss=loss.item(),
                flow=aux.item(),
                ce=loss.item() - 0.1 * aux.item(),
                grad_norm=norm.item(),
                lr=rate,
                seconds=elapsed,
                input_tokens=n_input,
                answer_tokens=count,
                tokens_s=n_input / elapsed,
                padded_tokens=mask.size,
                peak_gib=mx.get_peak_memory() / 2**30,
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            records.append(row)
            if not i or (i + 1) % 8 == 0:
                print(row, flush=True)
            i += 1
    del optimizer
    save_model(folder, params["decoder"], config)

    def total(key):
        return sum(r[key] for r in records)

    result = dict(
        parent=str(parent),
        steps=i,
        batch=batch_size,
        seed=seed,
        peak_lr=lr,
        examples=len(examples),
        answer_tokens=total("answer_tokens"),
        input_tokens=total("input_tokens"),
        padded_tokens=total("padded_tokens"),
        flow_weight=0.1 if flow else 0.0,
        train_seconds=total("seconds"),
        tokens_s=total("input_tokens") / total("seconds"),
        peak_gib=mx.get_peak_memory() / 2**30,
        p50_step_s=float(np.median([r["seconds"] for r in records])),
        p95_step_s=float(np.percentile([r["seconds"] for r in records], 95)),
        setup_s=elapsed_setup,
        wall_s=perf_counter() - start,
        curriculum_sha256=hashlib.sha256(curriculum.read_bytes()).hexdigest(),
    )
    if flow:
        result["target_variance"] = mx.var(mx.concatenate(targets), axis=0).mean().item()
    write(folder / "profile.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, default=Path("runs/pretrain"))
    parser.add_argument("--tokenizer", type=Path, default=Path("models/scratch/tokenizer.json"))
    parser.add_argument("--curriculum", type=Path, default=Path("runs/curriculum.jsonl"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--flow", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    distill(**vars(parser.parse_args()))
