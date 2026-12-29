"""Compare up to four two-token continuations against the trainer's forward pass."""

import argparse
import os
from pathlib import Path
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def build_dir(program, *, study=False):
    model = os.environ.get("FIRE_MODEL") or "3b"
    if model == "20m-study" and study:
        return ROOT / "build/train-20m-study"
    if model not in ("3b", "20m"):
        raise ValueError("FIRE_MODEL must be 20m or 3b (20m-study for evaluation only)")
    return ROOT / "build" / (program if model == "3b" else f"{program}-{model}")


def build(out, program="compare"):
    fire = Path(os.environ["FIRELANG_ROOT"])
    train = build_dir("train", study=program == "evaluate")
    # The generated source contains the same forwardPass and parameter directory
    # as training. Drop just the four FP32 allocations for each parameter.
    src = (train / "common.fire").read_text()
    alloc = "mAlloc(ctx, count * 4)"
    if src.count(alloc) != 4:
        raise ValueError("Unexpected optimizer layout")
    src = (
        src.replace(alloc, "0")
        + (HERE / "eval_setup.fire").read_text()
        + (HERE / f"{program}.fire").read_text()
    )
    obj = out / f"{program}.o"
    with obj.open("wb") as f:
        subprocess.run(
            [fire / ".fire-build/firec"], input=src.encode(), stdout=f, check=True
        )
    binary = out / program
    subprocess.run(
        ["sh", fire / "bootstrap/link.sh", "program", obj, binary], check=True
    )
    return binary, train / "train.metal"


def greedy(logits, row):
    words = struct.unpack_from("<8192H", logits, row * 16384)
    if any((w & 0x7F80) == 0x7F80 for w in words):
        raise ValueError("Nonfinite logit")
    # Magnitudes of finite BF16 bit patterns are monotonically ordered.
    values = [-(w & 0x7FFF) if w & 0x8000 else w for w in words]
    return values.index(max(values))


def compare(args, out):
    binary, shader = build(out)
    decoder = build_dir("decode")
    if args.replay:
        rows = args.replay.read_text()
    else:
        rows = subprocess.check_output(
            [
                decoder / "fire-decode",
                decoder / "decode.metal",
                args.weights,
                args.prompts,
                "2",
            ],
            text=True,
        )
    prompts = struct.unpack("<16416I", args.prompts.read_bytes())
    samples = []
    ids = [0] * 1025
    seen = set()
    for line in rows.splitlines():
        fields = line.split()
        if not fields or fields[0] != "completion":
            continue
        lane, first, *rest = map(int, fields[1:])
        if lane in seen or not 0 <= lane < 32 or prompts[lane] == 0:
            raise ValueError("Invalid completion lane")
        seen.add(lane)
        if (first == 2) != (len(rest) == 0):
            raise ValueError("Need two predictions unless the first is EOS")
        length = prompts[lane]
        if not 1 <= length <= 255:
            continue
        offset = 32 + 512 * lane
        base = 256 * len(samples)
        ids[base : base + length] = prompts[offset : offset + length]
        ids[base + length] = first
        samples.append((lane, base + length - 1, [first, *rest[:1]]))
        if len(samples) == 4:
            break
    if not samples:
        raise ValueError("No prompts of length 1..255")
    corpus = out / "corpus.bin"
    corpus.write_bytes(struct.pack("<1025H", *ids))
    logits = subprocess.check_output([binary, shader, args.weights, corpus])
    if len(logits) != 16777216:
        raise ValueError("Expected 1024 x 8192 BF16 logits")
    matched = total = 0
    for lane, row, predicted in samples:
        expected = [greedy(logits, row + i) for i in range(len(predicted))]
        print(f"lane {lane} decoder {predicted} trainer {expected}")
        matched += sum(a == b for a, b in zip(predicted, expected))
        total += len(predicted)
    print(f"Greedy agreement {matched}/{total}")
    if matched != total:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument(
        "--replay", type=Path, help="Existing TSV from the same decoder inputs"
    )
    with tempfile.TemporaryDirectory() as tmp:
        compare(parser.parse_args(), Path(tmp))
