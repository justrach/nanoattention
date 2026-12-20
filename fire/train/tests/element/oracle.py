"""Independent CPU formulas for every value of the fixed-size Metal outputs."""

import subprocess
import sys
import numpy as np


def pack(x):
    bits = x.astype(np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def unpack(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def check(stream, name, expected, *, fp32=False, exact=False):
    data = np.fromfile(stream, np.float32 if fp32 else np.uint16, expected.size)
    actual = (data if fp32 else unpack(data)).reshape(expected.shape)
    if exact:
        np.testing.assert_array_equal(actual, unpack(pack(expected)))
    else:
        limits = (1e-4, 1e-4) if fp32 else (0.0045, 1e-5)
        np.testing.assert_allclose(actual, expected, rtol=limits[0], atol=limits[1])
    rel = np.linalg.norm((actual - expected).ravel()) / np.linalg.norm(expected.ravel())
    if not rel < (1e-6 if fp32 else 0.0022):
        raise AssertionError(f"{name} relative L2 {rel}")
    print(f"{name}: relative L2 {rel:.4g}")
    return actual


def main():
    width, hidden = {"20m": (512, 1280), "3b": (3072, 7680)}[sys.argv[1]]
    size = 1024 * hidden
    residual = 1024 * width
    source = np.random.default_rng(2001).standard_normal(3 * size + width, dtype=np.float32)
    source[:width] = 0
    source[width : 2 * width] *= 1e-5
    source[2 * width : 3 * width] *= 8
    inputs = pack(source)
    inputs.tofile("data.bin")
    with open("output.bin", "wb") as output:
        result = subprocess.run(["./runner"], stdout=output, stderr=subprocess.PIPE)
    if result.returncode:
        sys.stderr.buffer.write(result.stderr)
        result.check_returncode()

    # One warmup, then five batches. Each batch synchronizes after 64 calls.
    times = np.array(result.stderr.split(), dtype=float).reshape(6, 5)[1:]
    print("Median warmed microseconds (same buffers, synchronized batches of 64)")
    for name, elapsed in zip(("rmsF", "rmsB", "swigluF", "swigluB", "addAct"), np.median(times, axis=0)):
        print(f"{name}: {elapsed / 1000:.2f}")

    x, up, dy, w = np.split(unpack(inputs), [size, 2 * size, 3 * size])
    xr = x[:residual].reshape(1024, width).astype(np.float64)
    dr = dy[:residual].reshape(1024, width).astype(np.float64)
    inv = 1 / np.sqrt(np.square(xr).mean(1, keepdims=True) + 1e-5)
    with open("output.bin", "rb") as output:
        check(output, "rms", xr * inv * w)
        dx = (dr * w - xr * (xr * dr * w).mean(1, keepdims=True) * inv**2) * inv
        check(output, "dx", dx)
        check(output, "dw", (dr * xr * inv).sum(0), fp32=True)
        sig = 1 / (1 + np.exp(-x.astype(np.float64)))
        check(output, "swiglu", x * sig * up)
        check(output, "dgate", dy * up * sig * (1 + x * (1 - sig)))
        check(output, "dup", dy * x * sig)
        dest = check(output, "add", x[:residual] + up[:residual], exact=True)
        dest = check(output, "right alias", dest + x[:residual], exact=True)
        check(output, "left alias", dest + up[:residual], exact=True)
        if output.read(1):
            raise ValueError("Unexpected extra result")


if __name__ == "__main__":
    main()
