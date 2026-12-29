"""Checked Fire scheduling and masking. All step and token indices are zero-based."""

import ctypes
import hashlib
from functools import lru_cache
from pathlib import Path

_NANO = 1_000_000_000
_U64 = 2**64 - 1


class _Result(ctypes.Structure):
    _fields_ = [("value", ctypes.c_uint64), ("ok", ctypes.c_uint64)]


@lru_cache(maxsize=1)
def _load():
    build = Path(__file__).with_name("build")
    source = Path(__file__).with_suffix(".fire").read_bytes()
    if hashlib.sha256(source).hexdigest() != (build / "schedule.sha256").read_text().split()[0]:
        raise RuntimeError("Changed schedule source, run sh training/build.sh schedule")
    native = ctypes.CDLL(str(build / "schedule.dylib")).fire_schedule
    native.argtypes = [ctypes.c_uint64] * 5
    native.restype = _Result
    return native


def _call(op, a, b, c, d=0):
    # ctypes silently wraps negative and oversized integers. Fire checks the
    # operation-specific preconditions after this ABI range check.
    if any(type(v) is not int or not 0 <= v <= _U64 for v in (a, b, c, d)):
        raise ValueError("Expected unsigned 64-bit integers")
    result = _load()(op, a, b, c, d)
    if result.ok != 1:
        raise ValueError("Fire schedule rejected arguments")
    return result.value


def kind(i: int, pre: int, post: int, flow: bool) -> int:
    """Global step. 0 halt, 1 causal pretraining, 2 answer SFT, 3 SFT plus flow."""
    if type(flow) is not bool:
        raise ValueError("flow must be boolean")
    return _call(0, i, pre, post, int(flow))


def rate(i: int, steps: int, peak_lr: float) -> float:
    """Phase-local update. Round peak to nanounits before linear warmup and decay."""
    if type(peak_lr) not in (int, float) or not 1e-9 <= peak_lr <= 1:
        raise ValueError("peak_lr must be between 1e-9 and 1")
    return _call(1, i, steps, round(peak_lr * _NANO)) / _NANO


def offset(rand: int, token_count: int, seq_len: int) -> int:
    """Start of a contiguous seq_len + 1 token sample."""
    return _call(2, rand, token_count, seq_len)


def mask(i: int, prompt_len: int, total_len: int) -> int:
    """Loss weight at an unshifted target index. total_len excludes padding."""
    return _call(3, i, prompt_len, total_len)
