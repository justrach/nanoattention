"""Compare the Metal kernels with CPU LayerNorm, slicing and finite differences."""

from pathlib import Path
import subprocess
import sys

import numpy as np


SHAPE = (16, 64, 768)


def pack(x):
    bits = x.astype(np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def unpack(x):
    return (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def read(stream):
    return unpack(np.fromfile(stream, np.uint16, np.prod(SHAPE)).reshape(SHAPE))


def check(name, actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0.0045, atol=1e-5)
    rel = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    if not rel < 0.0022:
        raise AssertionError(f"{name} relative L2 {rel}")
    print(f"{name} relative L2 {rel:.6g}")


def norm(x):
    c = x - x.mean(-1, keepdims=True)
    scale = 1 / np.sqrt((c * c).mean(-1, keepdims=True) + 1e-5)
    return c * scale, scale


def shift(v, d):
    if not d:
        return v
    y = np.zeros_like(v)
    y[:, :, :384] = v[:, :, :384]
    y[:, d:, 384:576] = v[:, :-d, 384:576]
    y[:, :-d, 576:] = v[:, d:, 576:]
    return y


def backward(x, dy, d):
    if d:
        g = np.zeros_like(dy)
        g[:, :, :384] = dy[:, :, :384]
        g[:, :-d, 384:576] = dy[:, d:, 384:576]
        g[:, d:, 576:] = dy[:, :-d, 576:]
    else:
        g = dy
    n, inv = norm(x)
    return inv * (g - g.mean(-1, keepdims=True) - n * (n * g).mean(-1, keepdims=True))


def main(work):
    rng = np.random.default_rng(412)
    x = rng.standard_normal(SHAPE)
    dy = rng.standard_normal(SHAPE)
    x[0, 0] = 0
    x[0, 1] = 3
    x[1, -1] *= 1e-5
    x[2, 4] = 32
    x[2, 4, 600] += 0.25
    dy[7, 18] = 1
    with (work / "fixture.bin").open("wb") as f:
        pack(x).tofile(f)
        pack(dy).tofile(f)
    with (work / "result.bin").open("wb") as f:
        subprocess.run(["./runner"], cwd=work, stdout=f, check=True)
    x, dy = unpack(pack(x)), unpack(pack(dy))
    # The last sequence includes both boundaries. Check the reference VJP
    # against centered differences of the forward map before comparing GPU.
    direction = rng.standard_normal((1, 64, 768))
    eps = 1e-5
    v0 = norm(x[-1:] - eps * direction)[0]
    v1 = norm(x[-1:] + eps * direction)[0]
    with (work / "result.bin").open("rb") as f:
        for d in (0, 1, 2, 4):
            y = read(f)
            dx = read(f)
            check(f"d={d} forward", y, shift(norm(x)[0], d))
            if d:
                np.testing.assert_array_equal(y[:, :d, 384:576], 0)
                np.testing.assert_array_equal(y[:, -d:, 576:], 0)
            expected = backward(x, dy, d)
            vjp = np.sum(expected[-1:] * direction)
            numerical = np.sum(dy[-1:] * (shift(v1, d) - shift(v0, d))) / (2 * eps)
            np.testing.assert_allclose(vjp, numerical, atol=1e-6, rtol=1e-7)
            check(f"d={d} backward", dx, expected)
        np.testing.assert_array_equal(read(f), unpack(pack(x + dy)))
        if f.read(1):
            raise ValueError("Unexpected output")
    print("Boundary checks and VJPs passed, residual add exact.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
