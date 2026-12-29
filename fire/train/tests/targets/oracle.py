"""Synthetic frozen-target fixture for check.sh. Requires Python and NumPy."""

import os
import subprocess
import sys

import numpy as np


IGNORE = 65535


def sample(prompt, code, *, continuation=False, eos=True):
    xy = np.zeros((256, 2), dtype="<u2")
    xy[:, 1] = IGNORE
    if prompt:
        xy[0, 0] = 1
        xy[1:prompt, 0] = 100 + prompt
    xy[prompt, 0] = 80 if continuation else 3
    xy[prompt + 1:prompt + 1 + len(code), 0] = code[:255 - prompt]
    xy[prompt:prompt + len(code), 1] = code
    if eos:
        xy[prompt + len(code), 1] = 2
    return xy


def run(batch, embeddings, scales):
    batch.tofile("sft.bin")
    tag, n, diagnostic = subprocess.check_output(["./check"], text=True).strip().split("\t")
    if tag != "targets":
        raise AssertionError(tag)
    rows = []
    expected = []
    codes = np.zeros_like(batch)
    codes[:, 0, 0] = 1
    codes[:, :, 1] = IGNORE
    for i, example in enumerate(batch):
        supervised = np.flatnonzero(example[:, 1] != IGNORE)
        valid = supervised.size and example[supervised[0], 0] == 3
        code = example[supervised, 1]
        code = code[code != 2]
        if not valid or not code.size:
            rows.append(0xffffffff)
            expected.append(np.zeros(scales.size))
            continue
        rows.append(256 * (i % 4) + supervised[0])
        codes[i, 1:1 + len(code), 0] = code
        # All embedding values have magnitude one. Weighted RMSNorm rounded
        # to BF16 is exactly the signed weight for the chosen binary scales.
        mean = (embeddings[code] * scales).mean(axis=0, dtype=np.float64)
        expected.append(mean / np.sqrt(np.mean(mean ** 2) + 1e-5))
    expected = np.asarray(expected)
    active = np.asarray(rows) != 0xffffffff
    actual = np.fromfile("targets.bin", "<f4").reshape(expected.shape)
    np.testing.assert_array_equal(np.fromfile("rows.bin", "<u4"), rows)
    np.testing.assert_array_equal(np.fromfile("xy.bin", "<u2"), codes[-4:].ravel())
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=3e-7)
    np.testing.assert_equal(int(n), np.count_nonzero(active))
    variance = expected[active].var(axis=0).mean() if active.any() else 0
    np.testing.assert_allclose(int(diagnostic) * 1e-9, variance, rtol=0, atol=5e-7)
    print(f"{n} active targets, variance {int(diagnostic) * 1e-9:.9f} vs {variance:.9f}")


def main(width):
    rng = np.random.default_rng(43)
    embeddings = rng.choice([-1, 1], (512, width)).astype("<f4")
    scales = rng.choice([0.5, 1, 2], width).astype("<f4")
    for path, array in (("embed.bin", embeddings), ("norm.bin", scales)):
        (array.view("<u4") >> 16).astype("<u2").tofile(path)
    with open("embed.bin", "ab") as f:
        f.truncate(8192 * width * 2)
    first = sample(6, [4, 5, 6])
    same = sample(101, [4, 5, 6])
    continuation = sample(128, [10, 11], continuation=True)
    empty = sample(12, [])
    padding = np.zeros_like(empty)
    padding[:, 1] = IGNORE
    long = sample(1, np.arange(4, 259), eos=False)
    run(np.stack([first, same, empty, padding, sample(55, [9]), continuation, long, empty]),
        embeddings, scales)
    # Different prompts and inactive windows must never inflate the variance.
    run(np.stack([first, same, continuation, padding]), embeddings, scales)
    run(np.stack([empty, continuation, padding, padding]), embeddings, scales)


if __name__ == "__main__":
    os.chdir(sys.argv[1])
    main(int(sys.argv[2]))
