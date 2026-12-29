"""NumPy oracle for the eight-step cosine VP schedule and v prediction."""

from io import BytesIO
import os
import subprocess
import sys

import numpy as np

B, D = 128, 512
COORDS = np.arange(B * D, dtype=np.uint32).reshape(B, D)


def bits(values):
    x = np.asarray(values, dtype="<f4").view("<u4")
    return ((x + 0x7FFF + ((x >> 16) & 1)) >> 16).astype("<u2")


def unpack(words):
    return (words.astype("<u4") << 16).view("<f4").astype(np.float64)


def bf16(values):
    return unpack(bits(values))


def rounded(actual, expected, tol=2e-6):
    # Compare with the CPU BF16 rounding interval at the error tolerance,
    # allowing adjacent bins for inputs near rounding boundaries.
    low, high = bf16(expected - tol), bf16(expected + tol)
    np.testing.assert_array_less(low - 1e-15, actual)
    np.testing.assert_array_less(actual, high + 1e-15)


def mix(values):
    x = np.asarray(values, dtype=np.uint32).reshape(-1)
    x = (x ^ (x >> 16)) * 0x7FEB352D
    x = (x ^ (x >> 15)) * 0x846CA68B
    return (x ^ (x >> 16)).reshape(np.shape(values))


def gaussian(seed):
    key = mix(seed) + mix(COORDS)
    u = ((mix(key ^ 0x3C6EF372) >> 9).astype(np.float64) + 0.5) / (1 << 23)
    v = ((mix(key ^ 0xA54FF53A) >> 9).astype(np.float64) + 0.5) / (1 << 23)
    return np.sqrt(-2 * np.log(u)) * np.cos(2 * np.pi * v)


def schedule(t):
    angle = np.asarray(t) * np.pi / 16
    return np.where(t == 8, 0, np.cos(angle)), np.sin(angle)


def embedding(t):
    phase = np.broadcast_to(t, (B, 1)) * 10000.0 ** (-np.arange(D // 2) / (D // 2))
    return np.column_stack((np.cos(phase), np.sin(phase)))


def main():
    rng = np.random.default_rng(553)
    h, z, pred = bf16(rng.standard_normal((3, B, D)))
    dc = bf16(rng.standard_normal((B, 3 * D)))
    eps = gaussian(31 ^ 0x13198A2E)
    velocities = []
    for t in range(1, 9):
        a, b = schedule(t)
        velocities.append(bf16(a * eps - b * z))
    with open("data.bin", "wb") as fp:
        for arr in (h, z, pred, dc, *velocities):
            bits(arr).tofile(fp)
    data = BytesIO(subprocess.check_output(["./check"]))

    def read(n=1):
        return unpack(np.frombuffer(data.read(2 * B * D * n), "<u2")).reshape(B, D * n)

    for step in (7, 8):
        key = mix(step ^ 0x243F6A88) + mix(np.arange(B, dtype=np.uint32))
        t = 1 + (mix(key) % 8).reshape(B, 1)
        np.testing.assert_array_equal(np.unique(t), np.arange(1, 9))
        a, b = schedule(t)
        e = gaussian(step ^ 0x85A308D3)
        hc, x, enc = np.split(read(3), 3, axis=1)
        v = read()
        np.testing.assert_array_equal(hc, h)
        rounded(enc, embedding(t))
        rounded(x, a * z + b * e, tol=5e-6)
        rounded(v, a * e - b * z, tol=5e-6)
        pure = t[:, 0] == 8
        np.testing.assert_array_equal(v[pure], -z[pure])
        # Recover both clean latents and noise from the orthogonal identity.
        for ref, est in ((z, a * x - b * v), (e, b * x + a * v)):
            assert np.linalg.norm(ref - est) / np.linalg.norm(ref) < 0.003

    for count in (128, 97, 1):
        dpred = read()
        loss = np.frombuffer(data.read(4 * B * D), "<f4").reshape(B, D)
        err = (pred - v).astype(np.float32)
        err[count:] = 0
        np.testing.assert_array_equal(loss, err**2)

        # Central differences of each coordinate's contribution to mean loss.
        def cost(x):
            result = (x - v) ** 2 / (count * D)
            result[count:] = 0
            return result

        delta = 2.0**-12
        grad = (cost(pred + delta) - cost(pred - delta)) / (2 * delta)
        rounded(dpred, grad, tol=1e-11)
        np.testing.assert_array_equal(dpred[count:], 0)
    np.testing.assert_array_equal(read(), dc[:, :D])
    print(
        "All forward steps, masked losses, finite differences and prompt gradients passed"
    )

    blank, noise, time = np.split(read(3), 3, axis=1)
    np.testing.assert_array_equal(blank, 0)
    rounded(noise, eps, tol=5e-6)
    rounded(time, embedding(8))
    assert abs(noise.mean()) < 0.02 and abs(noise.std() - 1) < 0.02
    _, other, _ = np.split(read(3), 3, axis=1)
    rounded(other, gaussian(32 ^ 0x13198A2E), tol=5e-6)
    assert abs(np.corrcoef(noise.ravel(), other.ravel())[0, 1]) < 0.02

    state = noise
    for t in range(8, 0, -1):
        prompt, xt, time = np.split(read(3), 3, axis=1)
        np.testing.assert_array_equal(prompt, h)
        np.testing.assert_array_equal(xt, state)
        rounded(time, embedding(t))
        # Evaluate DDIM via recovered clean and noise predictions, independent
        # of the shader's constant-angle rotation implementation.
        a, b = schedule(t)
        ap, bp = schedule(t - 1)
        clean_hat = a * xt - b * velocities[t - 1]
        noise_hat = b * xt + a * velocities[t - 1]
        state = read()
        rounded(state, ap * clean_hat + bp * noise_hat, tol=1e-6)
    assert data.read() == b""
    relative = np.linalg.norm(state - z) / np.linalg.norm(z)
    assert relative < 0.01, relative
    print(
        f"Eight DDIM steps with oracle velocities reconstructed z, relative L2 {relative:.6f}"
    )


if __name__ == "__main__":
    os.chdir(sys.argv[1])
    main()
