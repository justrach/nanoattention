"""Validate the discrete loss against an independent float64 CPU reference."""

from pathlib import Path
import struct
import subprocess
import sys

import numpy as np


def bf16(x):
    u = np.asarray(x, "<f4").view("<u4")
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def unpack(x):
    return (x.astype("<u4") << 16).view("<f4")


def gpu(work, vocab, logits, labels, state):
    payload = (
        struct.pack("<I", vocab) + logits.tobytes() + labels.tobytes() + state.tobytes()
    )
    (work / "fixture.bin").write_bytes(payload)
    result = subprocess.check_output([work / "runner"], cwd=work)
    metrics = struct.unpack_from("<4I", result)
    (norm,) = struct.unpack_from("<f", result, 16)
    grad = unpack(np.frombuffer(result, "<u2", 1024 * 1024, 20)).reshape(1024, 1024)
    rows = np.frombuffer(result, "<f4", offset=2097172).reshape(1024, 4)
    return metrics, norm, grad, rows


def check(work, name, vocab, logits, labels, state):
    metrics, norm, grad, rows = gpu(work, vocab, logits, labels, state)
    y = labels.astype(int)
    active = state == 0
    scored = active & (y != 1)
    weights = np.where(y == 1, 0.04, 1.0) * active
    np.testing.assert_allclose(norm, weights.sum(), rtol=2e-7)
    weights /= weights.sum()
    z = unpack(logits)[:, 1:vocab].astype(np.float64)
    pred = z.argmax(axis=1) + 1
    z -= z.max(axis=1, keepdims=True)
    probs = np.exp(z)
    total = probs.sum(axis=1)
    loss = weights * (np.log(total) - z[np.arange(1024), y - 1])
    hits = scored & (pred == y)
    np.testing.assert_allclose(rows[:, 0], loss, rtol=1e-5, atol=1e-9)
    np.testing.assert_array_equal(rows[:, 1], hits)
    np.testing.assert_array_equal(rows[:, 2], scored)
    np.testing.assert_array_equal(rows[:, 3], 0)
    np.testing.assert_allclose(metrics[0] / 1e6, loss.sum(), atol=1e-6, rtol=2e-7)
    np.testing.assert_array_equal(metrics[1:], [hits.sum(), scored.sum(), 0])
    probs /= total[:, None]
    probs[np.arange(1024), y - 1] -= 1
    expected = probs * weights[:, None]
    # Half a BF16 rounding unit is at most 1/256 relative error.
    np.testing.assert_allclose(grad[:, 1:vocab], expected, rtol=0.004, atol=1e-10)
    np.testing.assert_array_equal(grad[~active], 0)
    np.testing.assert_array_equal(grad[:, 0], 0)
    np.testing.assert_array_equal(grad[:, vocab:], 0)
    print(
        f"{name} CE {metrics[0] / 1e6:.6f} vs {loss.sum():.8f}, hits {metrics[1]}/{metrics[2]}"
    )


def main(work):
    rng = np.random.default_rng(151)
    logits = bf16(rng.standard_normal((1024, 1024)))
    logits[:, 0] = bf16([4096])[0]  # Mask ID must never win.
    labels = rng.integers(1, 1024, size=1024, dtype="<u2")
    labels[-1] = 1023
    state = np.zeros_like(labels)
    check(work, "full vocabulary", 1024, logits, labels, state)

    vocab = 513
    logits[:, vocab:] = bf16([8192])[0]  # The last active vector is partial.
    labels %= vocab - 1
    labels += 1
    labels[::3] = 1
    labels[:5] = [2, 512, 2, 3, 1]
    state[5::2] = labels[5::2]
    logits[0, [2, 310]] = bf16([13, 13])  # Lowest eligible ID wins the tie.
    logits[1, 512] = bf16([1000])[0]
    logits[2, 2:4] = bf16([-1000, 1000])
    logits[3, 1:vocab] = 0  # PAD is a possible prediction.
    check(work, "mixed", vocab, logits, labels, state)

    pad = np.ones_like(labels)
    check(work, "all PAD", 3, logits, pad, pad * 0)
    single = labels.copy()
    single[0] = 0
    check(work, "one EOS", vocab, logits, labels, single)

    bad = {}
    for value in (0, 2, 1025):
        bad[f"vocab {value}"] = (value, logits, labels, state)
    for value in (0, vocab, 65535):
        targets = labels.copy()
        targets[5] = value  # Visible rows also require a valid gold ID.
        bad[f"gold {value}"] = (vocab, logits, targets, state)
    visible = state.copy()
    visible[3] = vocab
    bad["invalid state"] = (vocab, logits, labels, visible)
    bad["no masks"] = (vocab, logits, labels, labels)
    high_loss = logits.copy()
    high_loss[0, 2] = bf16([-8192])[0]
    bad["loss overflow"] = (vocab, high_loss, labels, single)
    for i, j, bits in ((0, 1, 0x7FC0), (5, 0, 0x7F80), (5, 1023, 0xFF80)):
        corrupt = logits.copy()
        corrupt[i, j] = bits
        bad[f"nonfinite ({i},{j})"] = (vocab, corrupt, labels, state)
    for name, args in bad.items():
        metrics, _, grad, _ = gpu(work, *args)
        np.testing.assert_array_equal(metrics, [0xFFFFFFFF, 0, 0, 1], err_msg=name)
        np.testing.assert_equal(np.isfinite(grad).all(), True, err_msg=name)
    print(f"Rejected {len(bad)} invalid batches. All gradients checked.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
