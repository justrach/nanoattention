"""Greedy coding inference. Generated text is never executed here.

python -m training.sample --checkpoint runs/checkpoint --split dev --name dev1
python -m training.sample --checkpoint runs/checkpoint --prompt 'Implement double(x).'
python -m training.sample --checkpoint runs/checkpoint --interactive
"""

import argparse
import ctypes
from functools import cache
import hashlib
import json
from pathlib import Path
import re
import sys

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache, make_prompt_cache
import numpy as np
from tokenizers import Tokenizer

from .adam import FireResult

PAD, BOS, EOS, ANSWER = range(4)
LIBRARY = Path(__file__).resolve().parent / "build/greedy.dylib"


class Words(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_void_p), ("length", ctypes.c_size_t)]


@cache
def load_greedy():
    """Checked Firelang Words ABI from fire/greedy.fire."""
    source = LIBRARY.parents[2] / "fire/greedy.fire"
    digest = LIBRARY.with_suffix(".sha256")
    if (
        not LIBRARY.is_file()
        or not digest.is_file()
        or hashlib.sha256(source.read_bytes()).hexdigest() != digest.read_text().split()[0]
    ):
        raise RuntimeError("Set FIRE to the compiler path and run sh training/build.sh greedy")
    greedy = ctypes.CDLL(str(LIBRARY)).fire_greedy
    greedy.argtypes = [ctypes.POINTER(Words)]
    greedy.restype = FireResult
    return greedy


def fire_argmax(logits):
    """Select the first maximal index in each row and reject nonfinite logits."""
    greedy = load_greedy()
    rows = np.ascontiguousarray(logits.astype(mx.float32))
    if rows.ndim != 2 or not rows.shape[1]:
        raise ValueError("Expected a nonempty vocabulary")
    tokens = []
    for row in rows:
        words = Words(row.ctypes.data, row.size)
        result = greedy(ctypes.byref(words))
        if result.ok != 1:
            raise RuntimeError("Firelang rejected the input buffer")
        if result.value >= row.size:
            raise ValueError("Non-finite logits during generation")
        tokens.append(result.value)
    return tokens


def generate(model, tokenizer, prompts, max_tokens, context):
    """Left-pad to one batch, stopping each row independently at its first EOS."""
    prefixes = [[BOS, *tokenizer.encode(text).ids, ANSWER] for text in prompts]
    width = max(map(len, prefixes))
    if width + max_tokens > context:
        raise ValueError(f"Prompt ({width}) and generation ({max_tokens}) exceed {context}")
    padding = [width - len(p) for p in prefixes]
    ids = mx.array([[PAD] * n + p for n, p in zip(padding, prefixes)])
    cache = make_prompt_cache(model)
    if any(padding):
        # BatchKVCache supplies both per-row RoPE offsets and a padding-aware mask.
        cache = [BatchKVCache(padding) for _ in cache]

    output = [[] for _ in prefixes]
    finished = [False] * len(prefixes)
    for _ in range(max_tokens):
        logits = model(ids, cache=cache)[:, -1, :]
        tokens = fire_argmax(logits)
        ids = mx.array(tokens)[:, None]
        for i, token in enumerate(tokens):
            if token == EOS:
                finished[i] = True
            elif not finished[i]:
                output[i].append(token)
        if all(finished):
            break
    return [
        dict(
            source=tokenizer.decode(tokens, skip_special_tokens=True),
            prompt_tokens=len(prefix),
            generated_tokens=len(tokens),
            finish_reason="eos" if done else "length",
        )
        for tokens, done, prefix in zip(output, finished, prefixes, strict=True)
    ]


def sample_split(args, decode):
    path = args.data_dir / f"{args.split}.jsonl"
    tasks = [json.loads(line) for line in path.read_text().splitlines()]
    if args.limit is not None:
        if not 1 <= args.limit <= len(tasks):
            raise ValueError("--limit outside split size")
        tasks = tasks[: args.limit]
    results = []
    for start in range(0, len(tasks), args.batch_size):
        batch = tasks[start : start + args.batch_size]
        rows = decode([task["prompt"] for task in batch])
        for task, row in zip(batch, rows, strict=True):
            results.append(
                dict(
                    id=task["id"],
                    checkpoint=str(args.checkpoint),
                    split=args.split,
                    sampler="fire_greedy",
                    **row,
                )
            )
    out = args.output_dir / f"{args.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in results)
    if out.exists() and out.read_text() != payload:
        raise FileExistsError(f"{out} already contains different candidates. Use a new --name")
    tmp = out.with_suffix(".jsonl.tmp")
    tmp.write_text(payload)
    tmp.replace(out)
    print(f"Wrote {len(results)} candidates to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", default="models/scratch/tokenizer.json")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=24)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split", choices=("train", "dev", "test"))
    mode.add_argument("--prompt", help="single request, or - for stdin")
    mode.add_argument("--interactive", action="store_true", help="one prompt per line")
    parser.add_argument("--name", help="write candidates to NAME.jsonl in the output directory")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--limit", type=int, help="use the first N split tasks")
    args = parser.parse_args()
    if args.split and not re.fullmatch(r"[A-Za-z0-9_-]+", args.name or ""):
        parser.error("--split requires a run --name with letters, digits, - or _")
    if not args.split and (args.name is not None or args.limit is not None):
        parser.error("--name and --limit require --split")
    if min(args.max_tokens, args.batch_size) <= 0:
        parser.error("--max-tokens and --batch-size must be positive")

    from .network import load_model

    config = json.loads((args.checkpoint / "config.json").read_text())
    context = config.get("max_seq_len", config.get("max_position_embeddings", 4096))
    tokenizer = Tokenizer.from_file(args.tokenizer)
    specials = ["<pad>", "<bos>", "<eos>", "<answer>"]
    if [tokenizer.token_to_id(s) for s in specials] != [PAD, BOS, EOS, ANSWER]:
        parser.error("Tokenizer special IDs are incompatible")
    if tokenizer.get_vocab_size() != config.get("vocab_size", 8192):
        parser.error("Tokenizer and checkpoint vocabulary sizes differ")
    model = load_model(args.checkpoint)
    model.eval()

    def decode(prompts):
        return generate(model, tokenizer, prompts, args.max_tokens, context)

    if args.split:
        sample_split(args, decode)
    elif args.interactive:
        while True:
            try:
                prompt = input("Prompt (Ctrl-D to exit)> ")
            except EOFError:
                break
            if prompt.strip():
                print(decode([prompt])[0]["source"])
    else:
        prompt = sys.stdin.read() if args.prompt == "-" else args.prompt
        print(decode([prompt])[0]["source"])


if __name__ == "__main__":
    main()
