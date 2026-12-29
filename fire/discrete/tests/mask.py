"""Compare complete Fire/Metal state traces with a float64 NumPy oracle."""

from io import BytesIO
import os
import subprocess
import sys

import numpy as np

B, L, V = 16, 64, 1024
POSITION = np.arange(B * L, dtype=np.uint32).reshape(B, L)


def bf16(x):
    u = np.asarray(x, dtype="<f4").view("<u4")
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def unpack(words):
    return (words.astype("<u4") << 16).view("<f4").astype(np.float64)


def mix(values):
    x = np.asarray(values, dtype=np.uint32).reshape(-1)
    x = (x ^ (x >> 16)) * 0x7FEB352D
    x = (x ^ (x >> 15)) * 0x846CA68B
    return (x ^ (x >> 16)).reshape(np.shape(values))


def fixture():
    rng = np.random.default_rng(503)
    gold = rng.integers(3, 37, size=(B, L), dtype="<u2")
    gold[:, -9] = 2
    gold[:, -8:] = 1
    condition = bf16(rng.standard_normal((B, 1024)))
    logits = rng.normal(size=(B, L, V))
    # The forbidden MASK and unused classes dominate the legal logits.
    logits[:, :, 0] = 140
    logits[:, :, 37] = 80
    logits[:, :, 1023] = 120
    # Exercise tie-breaking for both positions and token IDs.
    logits[0, :, 1:37] = 0
    logits[1, :, 1:37] = -4
    logits[1, :, [2, 36]] = 3
    # Raw maxima decrease as normalized confidence increases.
    col = np.arange(L)
    logits[2, :, 1:37] = (64 - col - (col + 1) * 0.125)[:, None]
    logits[2, :, 3] = 64 - col
    logits = bf16(logits)
    with open("fixture.bin", "wb") as f:
        for x in gold, condition, logits:
            x.tofile(f)
    return gold, condition, unpack(logits)


def read(stream, *shape):
    return np.frombuffer(stream.read(2 * int(np.prod(shape))), dtype="<u2").reshape(
        shape
    )


def corrupt(stream, gold):
    times = set()
    for step in range(32, 0, -1):
        key = mix(step ^ 0xB7E15162)
        t = 1 + (mix(key + mix(POSITION[:, :1] // L)) >> 28)
        draws = mix((key ^ np.uint32(0x9E3779B9)) + mix(POSITION)) >> 28
        state = read(stream, B, L)
        np.testing.assert_array_equal(state, np.where(draws < t, 0, gold))
        times.update(t.ravel())
    assert times == set(range(1, 17))
    return state


def train_condition(condition, step):
    """One row mask per example and one feature mask shared by its 64 slots."""
    rows, channels = np.indices(condition.shape, dtype=np.uint32, sparse=True)
    key = mix(0x6A09E667 ^ ((step + 4) * B + rows))
    keep_row = key % 8 != 0
    keep_channel = mix((key ^ 0x85EBCA6B) + channels) % 2 != 0
    # Both examples of whole-row dropout and mixed feature masks must occur.
    assert (~keep_row).any() and keep_row.any()
    retained = keep_channel[keep_row[:, 0]].reshape(-1, 2, 512)
    assert retained.any(axis=-1).all() and (~retained).any(axis=-1).all()
    return bf16(np.where(keep_row & keep_channel, unpack(condition) / 0.5, 0))


def features(stream, state, condition, mode):
    out = read(stream, B, L, 2176)
    tokens = np.eye(V, dtype=np.float32)[state] * 20
    np.testing.assert_array_equal(out[:, :, :V], bf16(tokens))
    cond = condition.copy()
    if mode in (1, 3):
        cond[:, :512] = 0
    if mode in (1, 2):
        cond[:, 512:] = 0
    if mode >= 4:
        cond = train_condition(condition, mode - 4)
    np.testing.assert_array_equal(
        out[:, :, V:2048], np.broadcast_to(cond[:, None], (B, L, V))
    )
    pos = bf16(np.eye(L) * 12)
    np.testing.assert_array_equal(out[:, :, 2048:2112], np.broadcast_to(pos, (B, L, L)))
    time = (state == 0).sum(axis=-1, keepdims=True) / 4
    phase = time * 10000.0 ** (-np.arange(32) / 32)
    expected = np.concatenate([np.cos(phase), np.sin(phase)], axis=-1)[:, None, :]
    # Allow a rounding boundary crossing in the Metal sin/cos evaluation.
    error = np.abs(unpack(out[:, :, 2112:]) - expected)
    nearest = np.abs(unpack(bf16(expected)) - expected)
    assert (error <= nearest + 3e-6).all(), np.max(error - nearest)
    return out[:, 0, V:2048].copy()


def reveal(stream, logits, seed, temp, vocab, state=None):
    if state is None:
        state = read(stream, B, L)
    assert not state.any()
    legal = logits[:, :, 1:vocab]
    shifted = legal - legal.max(axis=-1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    index = POSITION[:, :, None] * V + np.arange(1, vocab, dtype=np.uint32)
    trace = []
    rows = np.arange(B)[:, None]
    for t in range(16, 0, -1):
        scores = legal
        if temp:
            key = np.add(mix(seed ^ 0x243F6A88), mix(t ^ 0xA54FF53A), dtype=np.uint32)
            u = ((mix(key + mix(index)) >> 9) + 0.5) / 2**23
            scores = legal - temp / 1000 * np.log(-np.log(u))
        ids = scores.argmax(axis=-1)
        confidence = np.take_along_axis(logp, ids[:, :, None], axis=-1)[:, :, 0]
        confidence[state != 0] = -np.inf
        cols = np.argsort(-confidence, axis=-1, kind="stable")[:, :4]
        expected = state.copy()
        expected[rows, cols] = ids[rows, cols] + 1
        state = read(stream, B, L)
        np.testing.assert_array_equal(
            state, expected, err_msg=f"t={t}, seed={seed}, vocab={vocab}"
        )
        assert ((state == 0).sum(axis=1) == 4 * (t - 1)).all()
        trace.append(state)
    return np.stack(trace)


def main():
    gold, condition, logits = fixture()
    stream = BytesIO(subprocess.check_output(["./check"]))
    state = corrupt(stream, gold)
    for mode in range(4):
        features(stream, state, condition, mode)
    drop_first = features(stream, state, condition, 4)
    drop_next = features(stream, state, condition, 5)
    drop_repeat = features(stream, state, condition, 4)
    np.testing.assert_array_equal(drop_first, drop_repeat)
    assert (drop_first != drop_next).any()
    start = read(stream, B, L)
    assert not start.any()
    features(stream, start, condition, 0)
    greedy = reveal(stream, logits, 1, 0, 37, start)
    features(stream, greedy[-1], condition, 0)
    first = reveal(stream, logits, 29, 800, 37)
    second = reveal(stream, logits, 29, 800, 37)
    other = reveal(stream, logits, 31, 800, 37)
    np.testing.assert_array_equal(first, second)
    assert (first[-1] != other[-1]).any()
    wide = reveal(stream, logits, 1, 0, 1024)
    assert (wide[-1] == 1023).all()
    assert not stream.read()
    print(
        "PASS: 32 corruptions, 9 feature tensors including dropout, 5 x 16 reveal steps"
    )


if __name__ == "__main__":
    os.chdir(sys.argv[1])
    main()
