"""Integration test for FIRE_MODEL=20m-study. Run after scripts/build_fire_train.sh."""

import argparse
import filecmp
import math
from pathlib import Path
import struct
import subprocess
import tempfile


DEFAULT = Path(__file__).resolve().parents[4] / "build/train-20m-study"
IGNORE = 65535


def block(labels):
    # Supervise only the last position of each eight-token segment.
    xy = bytearray(struct.pack("<HH", 8191, IGNORE) * 1024)
    for i, label in enumerate(labels):
        struct.pack_into("<H", xy, 4 * (8 * i + 7) + 2, label)
    return xy


def run(build, work, stop, output, resume=None, error=None):
    cmd = [
        build / "fire-fit",
        build / "train.metal",
        "train.bin",
        "probe.bin",
        "dev.bin",
        str(stop),
        "9",
        "0",
        "500000",
        "1000",
        "4",
        output,
    ]
    if resume:
        cmd.append(resume)
    result = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=90)
    if error:
        if (
            result.returncode == 0
            or error not in result.stderr
            or (work / output).exists()
        ):
            raise AssertionError(
                f"Expected rejection with {error!r}, got {result.stderr}"
            )
        return
    if result.returncode:
        raise AssertionError(result.stderr)
    return [s.split() for s in result.stdout.splitlines()]


def metrics_fixture(path):
    # Sparse full checkpoint. The residual path is identity and only the
    # first channel is populated. Two tied maximum logits select class 37.
    d, f, k = 512, 1280, 128
    block_sizes = [d, d * d, d * k, d * k, d * d, d, d * f, d * f, d * f]
    sizes = [8192 * d] + 6 * block_sizes + [d]
    n = sum(sizes)
    size = 2 * (48 + 8 * len(sizes)) + 14 * n
    hdr = struct.pack("<8s61Q", b"NAFIRE01", len(sizes), 0, 9, 1, size, *sizes)
    with path.open("xb") as stream:
        stream.write(hdr)
        for i in [37 * d, 8191 * d, n - d]:
            stream.seek(len(hdr) + 2 * i)
            stream.write(struct.pack("<H", 0x3F80))  # 1.0 BF16
            stream.seek(len(hdr) + 2 * n + 4 * i)
            stream.write(struct.pack("<f", 1.0))
        stream.seek(size - len(hdr))
        stream.write(hdr)


def check(build, work):
    train = [block([j] * j) for j in (3, 11, 29)]
    probe = [[8191, 37, 12], [37] * 127]
    dev = [[0, 37, 8191, 37]]
    for filename, data in (("probe.bin", probe), ("dev.bin", dev)):
        (work / filename).write_bytes(b"".join(block(row) for row in data))
    (work / "train.bin").write_bytes(b"".join(train))

    whole = run(build, work, 9, "whole.naf")
    start = run(build, work, 4, "part.naf")
    rest = run(build, work, 9, "rest.naf", "part.naf")

    def steps(rows):
        return [r[1:5] + r[14:] for r in rows if r[0] == "step"]

    updates = steps(whole)
    if [int(s[4]) for s in updates] != [3, 11, 29] * 3:
        raise AssertionError("Unexpected batch order or label count")
    if updates != steps(start) + steps(rest):
        raise AssertionError("Training trajectory changed after resume")
    if not filecmp.cmp(work / "whole.naf", work / "rest.naf", shallow=False):
        raise AssertionError("Resumed weights or optimizer state changed")
    with (work / "part.naf").open("r+b") as stream:
        stream.truncate((work / "part.naf").stat().st_size - 1)
    run(build, work, 9, "bad.naf", "part.naf", error="wrong checkpoint length")

    metrics_fixture(work / "tied.naf")
    rows = run(build, work, 1, "after.naf", "tied.naf")
    # RMSNorm outputs are in [16,32), where BF16 has spacing 1/8.
    peak = round(8 / math.sqrt(1 / 512 + 1e-5)) / 8
    log_z = math.log(8190 + 2 * math.exp(peak))
    for tag, batches in (("probe", probe), ("heldout", dev)):
        labels = [y for batch in batches for y in batch]
        expected = log_z - peak * sum(y in (37, 8191) for y in labels) / len(labels)
        (entry,) = [r for r in rows if r[:2] == [tag, "0"]]
        count, hits, total = map(int, entry[2:])
        if (count, hits) != (len(labels), labels.count(37)):
            raise AssertionError(f"Incorrect masked top-1 for {tag}: {entry}")
        actual = total / count / 1e6
        if abs(actual - expected) > 5e-6:
            raise AssertionError(f"Wrong {tag} CE: {actual} vs {expected}")
    print("PASS: 9-step wraparound, exact 4+5 resume, truncation, masked top-1 and CE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", nargs="?", type=Path, default=DEFAULT)
    with tempfile.TemporaryDirectory() as tmp:
        check(parser.parse_args().build.resolve(), Path(tmp))
