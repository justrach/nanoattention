"""Lower native Fire dataflow to differentiable MLX primitives on Metal."""

import ctypes
import hashlib
from .adam import FireResult
from functools import lru_cache
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.llama import Model


@lru_cache(None)
def program(section):
    build = Path(__file__).with_name("build")
    source = Path(__file__).with_name("graph.fire")
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != (build / "graph.sha256").read_text().split()[0]
    ):
        raise RuntimeError("Rebuild changed graph with sh training/build.sh")
    lib = ctypes.CDLL(str(build / "graph.dylib"))
    native = lib.fire_graph
    native.argtypes = [ctypes.c_uint64] * 2
    native.restype = FireResult

    def word(section, dst):
        result = native(section, dst)
        if result.ok != 1:
            raise ValueError("Invalid Fire graph index")
        return result.value

    start, end = [(10, 27), (5, 12), (7, 17)][section]
    ops = []
    for dst in range(start, end):
        op, a, b, c = word(section, dst).to_bytes(4, "little")
        if max(a, b, c) >= dst or not 1 <= op <= 14:
            raise ValueError(f"Invalid tensor instruction at {dst}")
        ops.append((op, a, b, c))
    if word(section, end):
        raise ValueError("Unexpected graph length")
    return ops


def run(section, inputs, attention=None, cache=None, mask=None):
    r = list(inputs)
    for op, a, b, c in program(section):
        x, y = r[a], r[b]
        if op == 1:
            out = x(y)
        elif op in (2, 3):
            bs, n, _ = x.shape
            out = x.reshape(bs, n, -1, attention.head_dim).transpose(0, 2, 1, 3)
            if op == 2:
                out = attention.rope(out, offset=cache.offset if cache is not None else 0)
        elif op == 4:
            v = r[c]
            if cache is not None:
                y, v = cache.update_and_fetch(y, v)
            out = scaled_dot_product_attention(
                x, y, v, cache=cache, scale=attention.scale, mask=mask
            )
            out = out.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1)
        elif op == 5:
            out = x + y
        elif op == 6:
            out = nn.silu(x)
        elif op == 7:
            out = x * y
        elif op == 8:
            out = x - y
        elif op == 9:
            out = mx.mean(mx.square(x - y))
        elif op == 10:
            out = mx.concatenate([x, y, r[c]], axis=-1)
        elif op == 11:
            out = nn.losses.cross_entropy(x.astype(mx.float32), y)
        elif op == 13:
            out = mx.sum(x)
        elif op == 14:
            out = x / y
        else:
            raise ValueError(f"Unknown opcode {op}")
        r.append(out)
    return r[-1]


class FireModel(Model):
    """Use MLX-LM only for parameter layout, rotary ops, mask and cache infrastructure."""

    def hidden(self, ids, cache=None):
        h = self.model.embed_tokens(ids)
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(h, cache[0])
        for layer, kv in zip(self.layers, cache, strict=True):
            a, m = layer.self_attn, layer.mlp
            h = run(
                0,
                [
                    h,
                    layer.input_layernorm,
                    a.q_proj,
                    a.k_proj,
                    a.v_proj,
                    a.o_proj,
                    layer.post_attention_layernorm,
                    m.gate_proj,
                    m.up_proj,
                    m.down_proj,
                ],
                a,
                kv,
                mask,
            )
        return self.model.norm(h)

    def __call__(self, ids, cache=None):
        return self.model.embed_tokens.as_linear(self.hidden(ids, cache))
