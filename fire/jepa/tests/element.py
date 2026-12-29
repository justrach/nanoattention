"""Validate Fire-dispatched JEPA kernels against independent CPU formulas."""

from pathlib import Path
import subprocess
import sys

import numpy as np


SHAPE = (128, 512)


def pack(x):
    bits = x.astype(np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def unpack(x):
    return (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def read(stream, dtype):
    return np.fromfile(stream, dtype, np.prod(SHAPE)).reshape(SHAPE)


def check(stream, name, expected):
    actual = unpack(read(stream, np.uint16))
    np.testing.assert_allclose(actual, expected, rtol=0.0045, atol=1e-5)
    rel = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    if not rel < 0.0022:
        raise AssertionError(f"{name} relative L2 error {rel}")
    print(f"{name}: relative L2 {rel:.6g}")


def main(work):
    rng = np.random.default_rng(313)
    x = rng.standard_normal(SHAPE)
    x[0] = 0
    x[1] = 3
    x[2] *= 1e-6
    x[3] = 32
    x[3, 5] += 0.25
    x[4] *= 6
    dy = rng.standard_normal(SHAPE)
    dy[5] = 1
    first = rng.standard_normal(SHAPE, dtype=np.float32)
    second = rng.standard_normal(SHAPE, dtype=np.float32)
    with (work / "fixture.bin").open("wb") as stream:
        pack(x).tofile(stream)
        pack(dy).tofile(stream)
        np.full(SHAPE, np.nan, np.float32).tofile(stream)
        first.tofile(stream)
        second.tofile(stream)
    with (work / "results.bin").open("wb") as stream:
        subprocess.run(["./runner"], cwd=work, stdout=stream, check=True)
    x, dy = unpack(pack(x)), unpack(pack(dy))
    sig = 1 / (1 + np.exp(-x))
    centered = x - x.mean(axis=1, keepdims=True)
    inv = 1 / np.sqrt((centered**2).mean(axis=1, keepdims=True) + 1e-5)
    norm = centered * inv
    dx = inv * (
        dy - dy.mean(1, keepdims=True) - norm * (norm * dy).mean(1, keepdims=True)
    )
    with (work / "results.bin").open("rb") as stream:
        check(stream, "SiLU", x * sig)
        check(stream, "SiLU backward", dy * sig * (1 + x * (1 - sig)))
        check(stream, "LayerNorm", norm)
        check(stream, "LayerNorm backward", dx)
        expected = first.astype(np.float64)
        for step in range(3):
            master = read(stream, np.float32)
            if step == 0:
                np.testing.assert_array_equal(master, first)
            else:
                expected = 0.995 * expected + 0.005 * second.astype(np.float64)
                np.testing.assert_allclose(master, expected, rtol=3e-7, atol=1e-8)
            np.testing.assert_array_equal(read(stream, np.uint16), pack(master))
            print(f"EMA step {step} passed, BF16 shadow exact")
        if stream.read(1):
            raise AssertionError("Unexpected output")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
