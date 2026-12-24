"""Independent CPU oracle for check.fire. Invoke via check.sh."""

import os
import subprocess
import sys

import numpy as np


def as_bf16(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def as_fp32(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def pairs(ids, offsets):
    windows = np.stack([ids[i:i + 257] for i in offsets])
    return np.stack((windows[:, :-1], windows[:, 1:]), axis=2).reshape(1024, 2)


def reject(ids, message, sft=False):
    ids.tofile("train.bin")
    command = ["./check", "sft"] if sft else ["./check"]
    fail = subprocess.run(command, capture_output=True, text=True)
    if fail.returncode == 0 or message not in fail.stderr:
        raise AssertionError(f"expected failure {message!r}, got {fail.stderr!r}")


def main(width):
    reject(np.zeros(256, np.uint16), "Invalid uint16 corpus length")
    reject(np.full(257, 8192, np.uint16), "Token exceeds vocabulary")

    rng = np.random.default_rng(123)
    train = rng.integers(0, 8192, size=65537, dtype=np.uint16)
    train[::7] = 8191  # repeated input across all four windows
    val = np.arange(1025, dtype=np.uint16)
    train.tofile("train.bin")
    val.tofile("val.bin")
    w = as_bf16(rng.standard_normal((8192, width), dtype=np.float32))
    dx = as_bf16(rng.standard_normal((1024, width), dtype=np.float32))
    dw = rng.standard_normal((8192, width), dtype=np.float32)
    logits = rng.standard_normal((1024, 8192), dtype=np.float32)
    logits[0, 0] = 1000  # overflows a naive exp in float32
    logits[1] = -1000
    z = as_bf16(logits)
    for name, array in (("w", w), ("dx", dx), ("dw", dw), ("z", z)):
        array.tofile(f"{name}.bin")

    output = subprocess.check_output(["./check"], text=True)
    *words, loss_micro, count = map(int, output.splitlines())
    np.testing.assert_equal(count, 1024)
    raw = np.random.PCG64(43).random_raw(256)
    np.testing.assert_array_equal(raw, np.asarray(words, dtype=np.uint64))
    offsets = (raw[41 * 4:42 * 4] % (len(train) - 256)).astype(np.int64)
    xy = pairs(train, offsets)
    np.testing.assert_array_equal(np.fromfile("xy.bin", "<u2"), xy.ravel())
    np.testing.assert_array_equal(np.fromfile("vxy.bin", "<u2"), pairs(val, range(0, 1024, 256)).ravel())
    np.testing.assert_array_equal(np.fromfile("x.bin", "<u2"), w[xy[:, 0]].ravel())
    # Scatter into the existing, nonzero tied projection gradient in row order.
    for row, token in enumerate(xy[:, 0]):
        dw[token] += as_fp32(dx[row])
    np.testing.assert_array_equal(np.fromfile("dwo.bin", "<f4"), dw.ravel())

    print("Corpus checks, PCG64, seek, windows, lookup and tied gradient passed")
    check_loss(xy, z, loss_micro, "dz.bin")

    # The first update is fully supervised. Only a sparse, non-power-of-two
    # set of labels in the second contributes to its mean and gradients.
    updates = np.stack([xy, np.roll(xy, 1, axis=0)])
    updates[1, :, 1] = 65535
    updates[1, 1::7, 1] = xy[1::7, 1]
    updates[1, -1, 1] = 8191
    updates.tofile("train.bin")
    output = subprocess.check_output(["./check", "sft"], text=True)
    total, count, loss_micro, val_count, val_loss = map(int, output.splitlines())
    np.testing.assert_equal(total, 2)
    np.testing.assert_equal(count, np.count_nonzero(updates[1, :, 1] != 65535))
    np.testing.assert_equal(val_count, 1024)
    np.testing.assert_array_equal(np.fromfile("sxy.bin", "<u2"), updates[1].ravel())
    expected_val = pairs(val, range(0, 1024, 256))
    np.testing.assert_array_equal(np.fromfile("svxy.bin", "<u2"), expected_val.ravel())
    check_loss(updates[1], z, loss_micro, "sdz.bin")
    check_loss(expected_val, z, val_loss, None)

    reject(updates.ravel()[:-1], "Invalid SFT update length", sft=True)
    reject(updates[0], "Invalid SFT update index", sft=True)
    for column, bad in [(0, 65535), (1, 8192)]:
        malformed = updates.copy()
        malformed[1, 1023, column] = bad
        reject(malformed, "Invalid SFT token", sft=True)
    updates[1, :, 1] = 65535
    reject(updates, "empty target mask", sft=True)
    print(f"SFT rejected invalid updates and passed masked loss for {count} labels plus validation reset")


def check_loss(xy, z, loss_micro, gradient_file):
    active = xy[:, 1] != 65535
    count = np.count_nonzero(active)
    values = as_fp32(z[active]).astype(np.float64)
    values -= values.max(axis=1, keepdims=True)
    target = (np.arange(count), xy[active, 1])
    probabilities = np.exp(values)
    denominator = probabilities.sum(axis=1)
    loss = np.mean(np.log(denominator) - values[target])
    np.testing.assert_allclose(loss_micro * 1e-6, loss, rtol=0, atol=3e-6)
    if gradient_file is None:
        return
    probabilities /= denominator[:, None]
    probabilities[target] -= 1
    expected = as_fp32(as_bf16(probabilities / count))
    gradient = np.fromfile(gradient_file, "<u2").reshape(z.shape)
    np.testing.assert_equal(np.count_nonzero(gradient[~active]), 0)
    actual = as_fp32(gradient[active])
    # FP32 reduction order may change the final rounded bfloat16 by one bin.
    np.testing.assert_allclose(actual, expected, rtol=0.008, atol=1e-11)
    print(f"Loss {loss_micro * 1e-6:.6f}, reference {loss:.9f}, max gradient error {np.max(np.abs(actual - expected)):.3g}")


if __name__ == "__main__":
    os.chdir(sys.argv[1])
    main(int(sys.argv[2]))
