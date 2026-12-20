"""Evaluate one or more native checkpoints on packed answer targets."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from compare import build


def evaluate(corpus, checkpoints, out):
    binary, shader = build(out, "evaluate")
    for checkpoint in checkpoints:
        row = subprocess.check_output([binary, shader, checkpoint, corpus], text=True)
        batches, tokens, total = map(int, row.split())
        if (
            batches * 4096 != corpus.stat().st_size
            or not batches <= tokens <= batches * 1024
        ):
            raise ValueError("Incomplete evaluation")
        print(
            json.dumps(
                {
                    "checkpoint": str(checkpoint),
                    "corpus": str(corpus),
                    "batches": batches,
                    "answer_tokens": tokens,
                    "ce": total / tokens / 1_000_000,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        evaluate(args.corpus, args.checkpoints, Path(tmp))
