"""Test the compact JEPA conditioner that feeds fire-discrete."""

import argparse
from pathlib import Path
import struct
import subprocess
import tempfile


DEFAULT = Path(__file__).resolve().parents[3] / "build/jepa-condition"


def features(offset, change=False):
    data = bytearray(128 * 8192 * 2)
    for row in range(128):
        # Change alternate prompts to check row boundaries in all eight batches.
        col = (61 * row + offset + (17 if change and row % 2 else 0)) % 8192
        struct.pack_into("<H", data, 2 * (8192 * row + col), 0x4000)  # BF16 2.0
    return data


def check(build, work):
    def run(*args):
        cmd = [build / "fire-jepa", build / "jepa.metal", *map(str, args)]
        proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=60)
        if proc.returncode:
            raise AssertionError(proc.stderr)

    x, y = features(3), features(37)
    (work / "xy").write_bytes(x + y)
    (work / "other-y").write_bytes(x + features(73))
    (work / "other-x").write_bytes(features(3, change=True) + y)
    run("train-anchor", "xy", 128, 2, 500000, 100, "weights")
    weights = work / "weights"
    with weights.open("rb") as f:
        if weights.stat().st_size != 8 + 2 * 11010048 or f.read(8) != struct.pack(
            "<Q", 1380275012
        ):
            raise AssertionError(
                "Expected compact BF16 weights with the JEPA anchor tag"
            )

    def sample(data="xy", seed=43, zero=0):
        run("sample", data, "weights", seed, zero, "out")
        raw = (work / "out").read_bytes()
        (work / "out").unlink()
        if len(raw) != 8 * 32768 or any(
            word & 0x7F80 == 0x7F80 for (word,) in struct.iter_unpack("<H", raw)
        ):
            raise AssertionError("Expected eight 16-row blocks of finite BF16 values")
        return list(struct.iter_unpack("<1024s1024s", raw))

    base = sample()
    if sample("other-y") != base:
        raise AssertionError("Changing gold targets changed the decoder inputs")
    prompt = sample("other-x")
    noise = sample(seed=44)
    zero = sample(zero=1)
    zero_changed = sample("other-x", zero=1)
    for i, (h, z) in enumerate(base):
        ph, pz = prompt[i]
        if (ph != h, pz != z) != (bool(i % 2), bool(i % 2)):
            raise AssertionError(f"Incorrect prompt dependence in row {i}")
        if noise[i][0] != h or noise[i][1] == z:
            raise AssertionError(
                f"Changing seed should only change sampled z in row {i}"
            )
        if zero[i][0] != h or zero[i][1] == z or zero_changed[i] != (ph, zero[i][1]):
            raise AssertionError(
                f"Zero conditioning should isolate z from h in row {i}"
            )
    print(
        "PASS: compact anchor, 128 interleaved h/z rows, no target leakage, prompt and seed controls"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", nargs="?", type=Path, default=DEFAULT)
    with tempfile.TemporaryDirectory() as tmp:
        check(parser.parse_args().build.resolve(), Path(tmp))
