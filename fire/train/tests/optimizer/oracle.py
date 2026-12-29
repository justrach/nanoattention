"""Numerical oracle for the native Fire AdamW test, no model framework required."""

import math
import struct
import sys
from pathlib import Path

LR = 1e-3
WD = 0.1
B1, B2 = 0.9, 0.95
EPS = 1e-8
TOL = 1e-6


def fp32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def bf16(bits):
    # Round a finite FP32 master to BF16, ties to even.
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def expect(ok, detail):
    if not ok:
        raise AssertionError(detail)


def load(path):
    rows = {s: {} for s in range(4)}
    norms = {}
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = list(map(int, line.split()))
        if len(fields) == 2:
            step, bits = fields
            expect(step in rows and step not in norms, f"Line {n} unexpected norm")
            norms[step] = fp32(bits)
            continue
        expect(len(fields) == 8, f"Line {n} expected 8 or 2 columns")
        step, tensor, elem, w, g, p, m, v = fields
        index = tensor, elem
        expect(step in rows and index not in rows[step], f"Line {n} unexpected row")
        expect(
            0 <= w < 65536 and w == bf16(p),
            f"Line {n} BF16 weight {w:#x} disagrees with rounded master {bf16(p):#x}",
        )
        rows[step][index] = w, g, p, m, v
    indices = {(t, i) for t, count in enumerate((8, 2052, 16, 8)) for i in range(count)}
    expect(
        all(set(r) == indices for r in rows.values()),
        "Missing rows or inconsistent indices across updates",
    )
    expect(set(norms) == {0, 1, 2, 3} and norms[0] == 0.0, "Missing norm output")
    return rows, norms


def check(path):
    rows, norms = load(path)
    cpu = {}
    maxima = dict(master=0.0, first=0.0, second=0.0, norm=0.0)

    def close(name, observed, expected, where):
        err = abs(observed - expected)
        expect(
            math.isfinite(err) and err <= TOL, f"{where} {name} got {observed}, expected {expected}"
        )
        maxima[name] = max(maxima[name], err)

    for index, (_, _, p, m, v) in rows[0].items():
        expect(m == v == 0 and math.isfinite(fp32(p)), f"Bad initial state {index}")
        cpu[index] = fp32(p), 0.0, 0.0
    for step, fixture in ((1, [3.0, 4.0]), (2, [-0.3, 0.4])):
        grads = {i: fp32(row[1]) for i, row in rows[step].items()}
        expect(
            all(
                abs(grads[index] - value) < TOL
                for index, value in zip(((0, 2), (1, 2051)), fixture)
            ),
            "Wrong gradient locations",
        )
        nz = sorted(x for x in grads.values() if x != 0.0)
        expect(
            len(nz) == len(fixture) and all(abs(g - f) < TOL for g, f in zip(nz, fixture)),
            f"Step {step} wrong gradients {nz[:6]}",
        )
        norm = math.sqrt(math.fsum(x * x for x in grads.values()))
        close("norm", norms[step], norm, step)
        scale = 1.0 / max(norm, 1.0)
        for index, (weight, _, master, first, second) in rows[step].items():
            p, m, v = cpu[index]
            g = grads[index] * scale
            m += (1.0 - B1) * (g - m)
            v += (1.0 - B2) * (g * g - v)
            numerator = m / (1.0 - B1**step)
            denominator = math.sqrt(v / (1.0 - B2**step)) + EPS
            p -= LR * (WD * p + numerator / denominator)
            cpu[index] = p, m, v
            for name, bits, target in [
                ("master", master, p),
                ("first", first, m),
                ("second", second, v),
            ]:
                close(name, fp32(bits), target, (step, index))
    expect(any(math.isnan(fp32(r[1])) for r in rows[3].values()), "Missing NaN fixture")
    expect(math.isnan(norms[3]), f"Expected NaN norm, got {norms[3]}")
    for index, row in rows[3].items():
        before = rows[2][index]
        expect(
            row[0] == before[0] and row[2:] == before[2:],
            f"Nonfinite guard allowed a partial update for {index}",
        )
    print(
        f"PASS {len(cpu)} elements in {len(set(i[0] for i in cpu))} tensors, "
        f"global norms {norms[1]:.7g}/{norms[2]:.7g}, BF16 exact, NaN skip bit-exact"
    )
    print("Maximum absolute differences:", maxima)


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("check.out"))
