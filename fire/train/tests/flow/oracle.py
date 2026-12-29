"""Independent scalar reference for the native paired velocity loss."""

import math
import os
import struct
import subprocess
import sys
from array import array

CHANNELS = 3072
MASK = 0xFFFFFFFF
SEED = 123
STEP = 7
WEIGHT = 0.1


def mix(x):
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & MASK
    x = ((x ^ (x >> 15)) * 0x846CA68B) & MASK
    return x ^ (x >> 16)


def uniform(x):
    return ((mix(x) >> 9) + 0.5) / (1 << 23)


def sample(sequence, channel):
    key = (mix(SEED) + mix(STEP ^ 0x3C6EF372) + mix(sequence ^ 0xD1B54A35)) & MASK
    ctr = (key + mix(channel + 1)) & MASK
    radius = math.sqrt(-2.0 * math.log(uniform(ctr)))
    return uniform(key), radius * math.cos(math.tau * uniform(ctr ^ 0xC0FFEE83))


def terms(h, z, t, noise, coefficients, active):
    # The solution view z is held constant. Only the velocity predictor
    # and its pre-answer conditioning state h should receive gradients.
    basis = h, noise + t * (z - noise), t, 1.0
    velocity = math.fsum(w * x for w, x in zip(coefficients, basis))
    residual = velocity - (z - noise)
    scale = WEIGHT / (active * CHANNELS)
    dv = 2.0 * residual * scale
    return residual**2 * scale, dv * coefficients[0], tuple(dv * x for x in basis)


def bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def value(word):
    return struct.unpack("<f", struct.pack("<I", word << 16))[0]


def fixture():
    # A nonconstant pattern across rows and channels. Nonzero CE gradients
    # are comparable in magnitude to the expected auxiliary update.
    def pattern(n, scale, seed):
        period = array("H", (bf16(((mix(seed + i) % 255) - 127.5) * scale) for i in range(2053)))
        return (period * (n // len(period) + 1))[:n]

    h = pattern(1024 * CHANNELS, 2**-7, 21)
    dh = pattern(len(h), 2**-22, 11000)
    z = array("f", ((mix(i + 25000) % 251 - 125) * 2**-7 for i in range(4 * CHANNELS)))
    w = pattern(len(z), 2**-7, 38000)
    return h, dh, z, w


def reference(inputs, rows):
    h, dh, z, w = inputs
    active = [(s, r) for s, r in enumerate(rows) if r != MASK]
    grad = array("f", [0.0]) * len(w)
    err = array("f", [0.0]) * CHANNELS
    changed = {}
    for i in range(CHANNELS):
        coeff = [value(w[k * CHANNELS + i]) for k in range(4)]
        for s, r in active:
            j = r * CHANNELS + i
            loss, dx, dw = terms(
                value(h[j]), z[s * CHANNELS + i], *sample(s, i), coeff, len(active)
            )
            err[i] += loss * CHANNELS / WEIGHT
            changed[j] = value(dh[j]) + dx
            for k, d in enumerate(dw):
                grad[k * CHANNELS + i] += d
    return changed, grad, err, round(math.fsum(err) / CHANNELS * 1e6), len(active)


def check(raw, inputs, rows):
    _, dh, z, _ = inputs
    if len(raw) != 2 * len(dh) + 4 * (len(z) + CHANNELS + 2):
        raise AssertionError(f"Invalid runner output length {len(raw)}")
    xbytes = 2 * len(dh)
    out = array("H", raw[:xbytes])
    floats = array("f", raw[xbytes:-8])
    micro, active = struct.unpack("<II", raw[-8:])
    changed, dw, errors, expected_micro, count = reference(inputs, rows)
    if active != count or abs(micro - expected_micro) > (1 if count else 0):
        raise AssertionError(
            f"active/MSE micro {(active, micro)}, expected {(count, expected_micro)}"
        )
    for j, expected in changed.items():
        # Cancellation can leave several BF16 bins inside this absolute
        # error interval. Compare signed values after rounding both endpoints.
        lo = value(bf16(expected - 1e-9))
        hi = value(bf16(expected + 1e-9))
        if not lo <= value(out[j]) <= hi:
            raise AssertionError(f"dh[{j}] got {value(out[j])}, expected {expected}")
        out[j] = dh[j]
    if out != dh:
        raise AssertionError("An unselected token received a gradient")
    for name, actual, expected, tol in (
        ("dw", floats[: len(dw)], dw, 1e-9),
        ("channel MSE", floats[len(dw) :], errors, 2e-5),
    ):
        for i, (a, b) in enumerate(zip(actual, expected)):
            if not math.isfinite(a) or abs(a - b) > (tol if count else 0):
                raise AssertionError(f"{name}[{i}] got {a}, expected {b}")
    print(f"PASS flow, {active} active, MSE micro {micro}")


def main():
    if sys.byteorder != "little":
        raise RuntimeError("The Fire test ABI requires a little-endian machine")
    inputs = fixture()
    h, dh, z, w = inputs
    for rows in ([255, MASK, 513, 768], [MASK] * 4):
        with open("data.bin", "wb") as f:
            for buf in (h, dh, z, array("I", rows), w):
                buf.tofile(f)
        check(subprocess.check_output(["./runner"]), inputs, rows)


if __name__ == "__main__":
    os.chdir(sys.argv[1])
    CHANNELS = int(sys.argv[2])
    main()
