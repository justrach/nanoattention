"""Lower the checked AdamW graph to MLX elementwise tensor primitives.

The native Fire function supplies the complete arithmetic, constants and result
registers. The ABI decoder, MLX kernels and FP32 accuracy remain trusted.
"""

import ctypes
import hashlib
import math
import operator
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_map

_OPS = {
    2: operator.add,
    3: operator.sub,
    4: operator.mul,
    5: operator.truediv,
    6: lambda x, _: mx.sqrt(x),
    7: operator.pow,
    8: lambda x, _: mx.rsqrt(x),
}


class FireResult(ctypes.Structure):
    _fields_ = [("value", ctypes.c_uint64), ("ok", ctypes.c_uint64)]


def _program():
    build = Path(__file__).with_name("build")
    source = Path(__file__).with_suffix(".fire").read_bytes()
    if hashlib.sha256(source).hexdigest() != (build / "adam.sha256").read_text().split()[0]:
        raise RuntimeError("Changed optimizer source, run sh training/build.sh adam")
    native = ctypes.CDLL(str(build / "adam.dylib")).fire_adam
    native.argtypes = [ctypes.c_uint64]
    native.restype = FireResult

    def word(pc):
        result = native(pc)
        if result.ok != 1:
            raise ValueError(f"Fire optimizer rejected instruction {pc}")
        return result.value

    ops = []
    # Six initial registers and a byte per operand. Reject incompatible
    # artifacts even if the caller forgot to rebuild after changing the source.
    for pc in range(256 - 6):
        op, payload = divmod(word(pc), 1 << 32)
        if op == 1:
            ops.append((None, payload / 100_000_000, None))
        elif op in _OPS:
            a, b = divmod(payload, 256)
            if max(a, b) >= pc + 6:
                raise ValueError("Fire optimizer reads an unwritten register")
            ops.append((_OPS[op], a, b))
        elif op == 9:
            outputs = (payload >> 16, payload >> 8 & 255, payload & 255)
            if max(outputs) >= pc + 6 or word(pc + 1) != 0:
                raise ValueError("Invalid Fire optimizer return")
            return ops, outputs
        else:
            raise ValueError(f"Unknown Fire optimizer instruction {op}")
    raise ValueError("Fire optimizer did not terminate")


def _kernel():
    instructions, outputs = _program()

    def apply(*inputs):
        registers = list(inputs)
        for fn, a, b in instructions:
            registers.append(a if fn is None else fn(registers[a], registers[b]))
        return tuple(registers[i] for i in outputs)

    return mx.compile(apply, shapeless=True)


class AdamW:
    """Bias correction enabled. Betas (0.9, 0.95), wd 0.1, epsilon 1e-8."""

    def __init__(self, params):
        self._apply = _kernel()
        self.state = {
            "m": tree_map(mx.zeros_like, params),
            "v": tree_map(mx.zeros_like, params),
            "step": mx.array(0, mx.uint64),
        }

    def step(self, params, grads, lr):
        if not math.isfinite(lr) or lr < 0:
            raise ValueError("Expected a finite nonnegative learning rate")
        rate = mx.array(lr, mx.float32)
        t = self.state["step"] + 1

        def update(p, g, m, v):
            if p.dtype != mx.float32 or g.dtype != mx.float32 or p.shape != g.shape:
                raise ValueError("Expected matching FP32 parameters and gradients")
            return self._apply(p, g, m, v, rate, t)

        result = tree_map(update, params, grads, self.state["m"], self.state["v"])
        p, m, v = (tree_map(lambda _, triple: triple[i], params, result) for i in range(3))
        self.state = {"m": m, "v": v, "step": t}
        return p
