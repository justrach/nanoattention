"""Scratch training and sampling smoke test for a built fire-discrete."""

import argparse
from pathlib import Path
import random
import struct
import subprocess
import tempfile


DEFAULT = Path(__file__).resolve().parents[3] / "build/discrete"
VOCAB = 83


def check(build, work):
    def run(*args):
        cmd = [build / "fire-discrete", build / "discrete.metal", *map(str, args)]
        proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=60)
        if proc.returncode:
            raise AssertionError(proc.stderr)
        return [line.split() for line in proc.stdout.splitlines()]

    # BF16 +/-1. Flip h only in even rows and z only in odd rows.
    rng = random.Random(71)
    signs = [rng.choice((0x3F80, 0xBF80)) for _ in range(16 * 1024)]
    flipped = signs.copy()
    for row in range(16):
        start = row * 1024 + (row % 2) * 512
        for i in range(start, start + 512):
            flipped[i] ^= 0x8000
    (work / "base").write_bytes(struct.pack("<16384H", *signs))
    (work / "changed").write_bytes(struct.pack("<16384H", *flipped))
    gold = []
    for i in range(16):
        gold.extend(rng.randrange(3, VOCAB) for _ in range(40 + i))
        gold.extend([2] + [1] * (23 - i))  # EOS followed by PAD
    (work / "ids").write_bytes(struct.pack("<1024H", *gold))

    logs = run("train", "base", "ids", VOCAB, 4, 300000, 100, "mid", "final")
    steps = [list(map(int, row[1:])) for row in logs if row[0] == "step"]
    if [s[0] for s in steps] != [1, 2, 3, 4]:
        raise AssertionError(f"Unexpected training steps: {steps}")
    for _, lr, loss, norm, _, hits, count in steps:
        if min(lr, loss, norm, count) <= 0 or not 0 <= hits <= count <= 1024:
            raise AssertionError(f"Invalid masked training metrics: {steps}")
    with (work / "mid").open("rb") as a, (work / "final").open("rb") as b:
        for i, width in enumerate([2176] + [1408] * 6 + [1024]):
            size = 2 * 768 * width
            x, y = a.read(size), b.read(size)
            if len(x) != size or len(y) != size or x == y:
                raise AssertionError(f"Missing or unchanged matrix {i}")
        if a.read(1) or b.read(1):
            raise AssertionError("Unexpected snapshot trailer")

    # Sampling runs in fresh processes without access to the gold file.
    (work / "ids").unlink()

    def sample(data, mode, seed=31):
        run("sample", data, "final", VOCAB, seed, 800, mode, "out")
        raw = (work / "out").read_bytes()
        (work / "out").unlink()
        ids = struct.unpack("<1024H", raw)
        if not all(0 < token < VOCAB for token in ids):
            raise AssertionError("Sampler left a mask or emitted an illegal token")
        return [ids[i : i + 64] for i in range(0, 1024, 64)]

    # Each intervention must change the rows that still see the changed half.
    for mode, expected in enumerate(
        ((True, True), (False, False), (True, False), (False, True))
    ):
        before, after = sample("base", mode), sample("changed", mode)
        effect = tuple(before[i::2] != after[i::2] for i in (0, 1))
        if effect != expected:
            raise AssertionError(
                f"Mode {mode} changed h/z rows {effect}, expected {expected}"
            )
        if mode == 0:
            other = sample("base", 0, 32)
            if before != sample("base", 0) or before == other:
                raise AssertionError("Expected repeatable, seed-dependent samples")
            # Block two must start fully masked again, with seed + 1.
            (work / "pair").write_bytes(
                (work / "changed").read_bytes() + (work / "base").read_bytes()
            )
            run("sample", "pair", "final", VOCAB, 31, 800, 0, "one", "two")
            for path, expected_rows in (("one", after), ("two", other)):
                if (
                    list(struct.iter_unpack("<64H", (work / path).read_bytes()))
                    != expected_rows
                ):
                    raise AssertionError(f"Unexpected state carried into block {path}")
    print(
        "PASS: four scratch updates, label-free sampling, seed replay and all four h/z modes"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", nargs="?", type=Path, default=DEFAULT)
    with tempfile.TemporaryDirectory() as tmp:
        check(parser.parse_args().build.resolve(), Path(tmp))
