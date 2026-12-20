"""Independent CPU oracle for fixed-shape BF16 causal GQA and RoPE.

python oracle.py generate     # create raw [B,T,H,D] tensors in script directory
python oracle.py check        # after Fire bench writes out,dq,dk,dv
python oracle.py verify       # finite differences on a smaller independent input

Set VECLIB_MAXIMUM_THREADS low to avoid contention with other tests.
"""

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
import numpy as np

BASE = Path(__file__).resolve().parent
MODEL = os.getenv("FIRE_MODEL", "3b")
H, KV = (4, 1) if MODEL in ("20m", "20m-study") else (24, 4)
# The oracle treats each eight-token segment as a fully independent sequence.
B, T = (128, 8) if MODEL == "20m-study" else (4, 256)
D = 128
INPUTS = ("q", "k", "v", "dout")
OUTPUTS = ("out", "dq", "dk", "dv")


def bits(x):
    w = np.asarray(x, dtype="<f4").view("<u4")
    return ((w + 0x7FFF + ((w >> 16) & 1)) >> 16).astype("<u2")


def tofp32(u):
    return (u.astype("<u4") << 16).view("<f4")


def bf(x):
    return tofp32(bits(x))


def shape(name):
    return (B, T, KV if name in ("k", "v", "dk", "dv") else H, D)


def load(name):
    w = np.fromfile(BASE / (name + ".bin"), dtype="<u2")
    a = tofp32(w.reshape(shape(name)))
    if not np.isfinite(a).all():
        raise ValueError(name + ": NaNs or infinities")
    return a


def generate(seed):
    rng = np.random.default_rng(seed)
    for name in INPUTS:
        bits(rng.standard_normal(shape(name), dtype=np.float32)).tofile(BASE / (name + ".bin"))


def rope(a, sign=1):
    d = a.shape[-1] // 2
    angle = sign * np.arange(a.shape[1])[:, None] * np.power(10000.0, -np.arange(d)[None, :] / d)
    c = np.cos(angle).astype(a.dtype)[None, :, None, :]
    s = np.sin(angle).astype(a.dtype)[None, :, None, :]
    x, y = a[..., :d], a[..., d:]
    return np.concatenate([c * x - s * y, s * x + c * y], axis=-1)


def ref(q, k, v, dout, mode="fp32"):
    """Float64 when given Float64 inputs in continuous mode, FP32 otherwise.

    'fp32' emulates rounded rotated operands only, 'bf16' also rounds
    P, scaled score gradients and the dQ,dK inputs to inverse rotation.
    """
    rounding = bf if mode == "bf16" else lambda a: a
    rounded_rope = bf if mode != "continuous" else lambda a: a
    b, t, h, d = q.shape
    hk = k.shape[2]
    r = h // hk
    scale = 1 / math.sqrt(d)

    # Use row-major [batch,KV,query-per-KV,time,dim] and broadcast shared heads.
    def heads(x):
        return x.transpose(0, 2, 1, 3).reshape(b, hk, -1, t, d)

    def rows(x):
        return x.reshape(b, -1, t, d).transpose(0, 2, 1, 3)

    def tr(x):
        return x.swapaxes(-1, -2)

    Q = heads(rounded_rope(rope(q)))
    K = heads(rounded_rope(rope(k)))
    V = heads(v)
    dO = heads(dout)
    assert Q.shape == (b, hk, r, t, d)
    dot = (Q @ tr(K)) * scale
    dot[..., np.triu_indices(t, 1)[0], np.triu_indices(t, 1)[1]] = -np.inf
    w = np.exp(dot - dot.max(axis=-1, keepdims=True))
    p = w / w.sum(axis=-1, keepdims=True)
    coeff = rounding(p)
    out = rows(coeff @ V)
    dV = rows((tr(coeff) @ dO).sum(axis=2))
    dP = dO @ tr(V)
    dS = rounding(scale * coeff * (dP - (coeff * dP).sum(axis=-1, keepdims=True)))
    dQ = rope(rounding(rows(dS @ K)), -1)
    dK = rope(rounding(rows((tr(dS) @ Q).sum(axis=2))), -1)
    return out, dQ, dK, dV


def verify():
    rng = np.random.default_rng(8802)
    args = [rng.standard_normal((2, 6, h, 8)) for h in (6, 2, 2, 6)]
    out, *grads = ref(*args, mode="continuous")
    eps = 1.0e-5
    for i, g in enumerate(grads):
        direction = rng.standard_normal(g.shape)

        def evaluate(delta):
            x = args.copy()
            x[i] = x[i] + delta * direction
            return (x[-1] * ref(*x, mode="continuous")[0]).sum()

        estimate = (evaluate(eps) - evaluate(-eps)) / (2 * eps)
        analytical = (g * direction).sum()
        np.testing.assert_allclose(estimate, analytical, rtol=2.0e-7, atol=1.0e-8)
        print(f"d{INPUTS[i]} directional estimate {estimate:.9f}, oracle {analytical:.9f}")
    np.testing.assert_array_equal(out[:, 0], np.repeat(args[2][:, 0], 3, axis=1))
    print("Oracle finite differences and first-position checks passed")


def metrics(got, expected):
    diff = got - expected
    num = np.square(diff).sum(axis=(1, 3), dtype=np.float64)
    den = np.square(expected).sum(axis=(1, 3), dtype=np.float64)
    peak = np.unravel_index(np.abs(diff).argmax(), diff.shape)
    return dict(
        rel_l2=float(np.sqrt(num.sum() / den.sum())),
        max_bh_rel_l2=float(np.sqrt(num / np.maximum(den, 1.0e-30)).max()),
        max_abs=float(abs(diff[peak])),
        peak_at=list(map(int, peak)),
        peak_got=float(got[peak]),
        peak_ref=float(expected[peak]),
        exact_fraction=float((got == expected).mean()),
    )


def check(tolerance):
    inputs = [load(n) for n in INPUTS]
    outputs = [load(n) for n in OUTPUTS]
    # At the start of every sequence the causal distribution is exactly [1].
    np.testing.assert_array_equal(outputs[0][:, 0], np.repeat(inputs[2][:, 0], H // KV, axis=1))
    np.testing.assert_array_equal(outputs[1][:, 0], 0.0)
    report = {}
    for mode in ("fp32", "bf16"):
        references = ref(*inputs, mode=mode)
        report[mode] = {}
        for name, output, expected in zip(OUTPUTS, outputs, references, strict=True):
            e = metrics(output, expected if mode == "fp32" else bf(expected))
            print(
                f"{name:4s} vs {mode} rel_l2={e['rel_l2']:.7g} worst_bh={e['max_bh_rel_l2']:.7g} max_abs={e['max_abs']:.7g} exact={e['exact_fraction']:.5f}"
            )
            report[mode][name] = e
    (BASE / "correctness.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, e in report["fp32"].items():
        if e["max_bh_rel_l2"] > tolerance:
            raise SystemExit(
                f"{name} exceeds relative L2 tolerance {tolerance} in one or more batch/head pairs"
            )
    print("All tested tensors passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("generate", "check", "verify"))
    ap.add_argument("--seed", type=int, default=739201)
    ap.add_argument("--tolerance", type=float, default=0.01)
    a = ap.parse_args()
    if a.op == "generate":
        generate(a.seed)
    elif a.op == "verify":
        verify()
    else:
        check(a.tolerance)
