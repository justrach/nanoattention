"""Exercise a built fire-jepa on synthetic BF16 blocks with real Metal kernels."""

import argparse
import filecmp
from pathlib import Path
import struct
import subprocess
import tempfile


DEFAULT = Path(__file__).resolve().parents[3] / "build/jepa"
LATENT = 128 * 512 * 2
WEIGHTS = (8192 * 2048, 2048 * 512, 1536 * 1024, 1024 * 512, 8192 * 2048, 2048 * 512)


def features(offset, rows=128):
    """Sparse signed features, padded to one 128-row input matrix."""
    data = bytearray(128 * 8192 * 2)
    for row in range(rows):
        for k in range(32):
            col = (67 * row + 251 * k + offset) % 8192
            value = 0xC080 if k % 2 else 0x4080  # BF16 +/-4
            struct.pack_into("<H", data, 2 * (8192 * row + col), value)
    return data


def check(build, work):
    def run(*args, error=None):
        cmd = [build / "fire-jepa", build / "jepa.metal", *map(str, args)]
        proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=60)
        if error:
            if proc.returncode == 0 or error not in proc.stderr:
                raise AssertionError(f"Expected {error!r}, got {proc.stderr!r}")
        elif proc.returncode:
            raise AssertionError(proc.stderr)
        return [line.split() for line in proc.stdout.splitlines()]

    x, y = features(3), features(37)
    (work / "xy").write_bytes(x + y)
    (work / "other-x").write_bytes(features(19) + y)
    (work / "other-y").write_bytes(x + features(71))
    (work / "train").write_bytes(x + y + features(17, 3) + features(41, 3))
    args = ("train", "train", 131, 2, 500000, 100)
    logs = run(*args, "first", "last")
    steps = [list(map(int, row[1:])) for row in logs if row[0] == "step"]
    if [(s[0], s[-1]) for s in steps] != [(1, 128), (2, 3)]:
        raise AssertionError(f"Unexpected step or live row count: {steps}")
    if any(s[2] <= 0 or s[3] <= 0 for s in steps):
        raise AssertionError(
            f"Expected positive velocity loss and gradient norm: {steps}"
        )
    with (work / "first").open("rb") as first, (work / "last").open("rb") as last:
        for i, count in enumerate(WEIGHTS):
            a, b = first.read(2 * count), last.read(2 * count)
            if len(a) != 2 * count or len(b) != 2 * count or a == b:
                raise AssertionError(f"Missing or unchanged tensor {i}")
        if first.read(1) or last.read(1):
            raise AssertionError("Unexpected checkpoint trailer")

    # The last 125 rows of the second block must have no effect on training.
    (work / "train").write_bytes(x + y + features(17) + features(41))
    run(*args, "replay")
    if not filecmp.cmp(work / "last", work / "replay", shallow=False):
        raise AssertionError("Changing padded rows changed the trained weights")

    def sample(name, data="xy", seed=13, zero=0):
        run("sample", data, "last", seed, zero, name)
        raw = (work / name).read_bytes()
        if len(raw) != 2 * LATENT or any(
            word & 0x7F80 == 0x7F80 for (word,) in struct.iter_unpack("<H", raw)
        ):
            raise AssertionError(f"Invalid BF16 dump for {name}")
        return raw[:LATENT], raw[LATENT:]

    pred, target = sample("base")
    if sample("repeat") != (pred, target):
        raise AssertionError("Seeded inference was not reproducible")
    p, t = sample("change-y", "other-y")
    if p != pred or t == target:
        raise AssertionError("Changing Y should change only the EMA target")
    p, t = sample("change-x", "other-x")
    if p == pred or t != target:
        raise AssertionError("Changing X should change only the prediction")
    p, t = sample("change-seed", seed=14)
    if p == pred or t != target:
        raise AssertionError("Changing the seed should change only the prediction")
    p, t = sample("zero", zero=1)
    if p == pred or t != target or sample("zero-x", "other-x", zero=1) != (p, t):
        raise AssertionError("Zero conditioning should remove prompt dependence")

    run("sample", "xy", "last", 14, 0, "base", error="JEPA output exists")
    if (work / "base").read_bytes() != pred + target:
        raise AssertionError("Existing output overwritten")
    run("train-anchor", *args[1:], "anchor")
    run("sample", "xy", "anchor", 13, 0, "anchored")
    run("sample", "other-y", "anchor", 13, 0, "other-anchored")
    a = (work / "anchored").read_bytes()
    b = (work / "other-anchored").read_bytes()
    if a[:LATENT] != b[:LATENT] or a[LATENT:] == b[LATENT:]:
        raise AssertionError("Anchor branch is not isolated")
    # Compare the same weights with the fixed input projection disabled.
    full = (work / "anchor").read_bytes()
    (work / "no-skip").write_bytes(full[8:])
    run("sample", "xy", "no-skip", 13, 0, "unanchored")
    off = (work / "unanchored").read_bytes()
    if a == off:
        raise AssertionError("Anchor has no effect")
    (work / "invalid").write_bytes(bytes(8) + full[8:])
    run("sample", "xy", "invalid", 13, 0, "bad", error="bad JEPA anchor tag")
    with (work / "last").open("r+b") as f:
        f.truncate(2 * sum(WEIGHTS) - 1)
    run("sample", "xy", "last", 13, 0, "bad", error="wrong JEPA checkpoint length")
    (work / "short").write_bytes((x + y)[:-1])
    run("sample", "short", "first", 13, 0, "bad", error="whole 4 MiB JEPA blocks")
    if (work / "bad").exists():
        raise AssertionError("Invalid input produced a sample")
    print(
        "PASS: scratch updates, padding, seeded sampling, X/Y isolation, zero conditioning, I/O guards"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", nargs="?", type=Path, default=DEFAULT)
    with tempfile.TemporaryDirectory() as tmp:
        check(parser.parse_args().build.resolve(), Path(tmp))
