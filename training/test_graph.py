"""Differential tests for the checked graph and the trusted MLX interpreter."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.llama import Model, ModelArgs

from .backend import FireModel, run


class GraphTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(71)

    def tiny(self):
        args = ModelArgs(
            model_type="llama",
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            intermediate_size=96,
            rms_norm_eps=1e-5,
            vocab_size=64,
        )
        fire = FireModel(args)
        reference = Model(args)
        reference.update(fire.parameters())
        ids = mx.array([[1, 5, 19, 7, 3, 6, 22], [1, 7, 9, 3, 19, 4, 8]])
        return fire, reference, ids

    def close(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(mx.allclose(actual, expected, rtol=1e-5, atol=2e-6).item())

    def test_forward_and_cached_decode(self):
        fire, ref, ids = self.tiny()
        expected = ref(ids)
        self.close(fire(ids), expected)
        cache, ref_cache = fire.make_cache(), ref.make_cache()
        for start, stop in [(0, 4), (4, 6), (6, 7)]:
            chunk = ids[:, start:stop]
            actual = fire(chunk, cache=cache)
            self.close(actual, ref(chunk, cache=ref_cache))
            self.close(actual, expected[:, start:stop])
            self.assertTrue(all(kv.offset == stop for kv in cache))

    def test_parameter_gradients(self):
        fire, ref, ids = self.tiny()

        def loss(model):
            return nn.losses.cross_entropy(model(ids[:, :-1]), ids[:, 1:], reduction="mean")

        actual, grads = nn.value_and_grad(fire, loss)(fire)
        expected, ref_grads = nn.value_and_grad(ref, loss)(ref)
        self.close(actual, expected)
        grads, ref_grads = dict(tree_flatten(grads)), dict(tree_flatten(ref_grads))
        self.assertEqual(grads.keys(), ref_grads.keys())
        self.assertTrue(grads)
        for key, grad in grads.items():
            with self.subTest(parameter=key):
                self.close(grad, ref_grads[key])

    def test_masked_objective(self):
        logits = mx.random.normal((2, 4, 7))
        tokens = mx.array([[2, 1, 0, 5], [4, 1, 6, 1]])
        mask = mx.array([[0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 0.0]])
        aux, weight = mx.array(0.45), mx.array(0.3)

        def loss(x):
            return run(1, [x, tokens, mask, aux, weight])

        actual, grad = mx.value_and_grad(loss)(logits)
        logp = nn.log_softmax(logits, axis=-1)
        expected = -(logp[0, 2, 0] + logp[0, 3, 5] + logp[1, 1, 1]) / 3 + aux * weight
        self.close(actual, expected)
        self.assertEqual(mx.max(mx.abs(grad * (1 - mask[..., None]))).item(), 0.0)
        self.assertGreater(mx.max(mx.abs(grad)).item(), 0.0)

    def test_flow_and_prompt_gradients(self):
        z, h, noise = (mx.random.normal((3, 8)) for _ in range(3))
        t = mx.array([[0.0], [0.4], [1.0]])
        a, b = nn.Linear(17, 12), nn.Linear(12, 8)

        def graph(prompt):
            return run(2, [z, prompt, noise, t, mx.array(1.0), a, b])

        def reference(prompt):
            xt = (1 - t) * noise + t * z
            velocity = b(nn.silu(a(mx.concatenate([prompt, xt, t], axis=-1))))
            return mx.mean((velocity - (z - noise)) ** 2)

        loss, grad = mx.value_and_grad(graph)(h)
        ref_loss, ref_grad = mx.value_and_grad(reference)(h)
        self.close(loss, ref_loss)
        self.close(grad, ref_grad)
        self.assertGreater(mx.max(mx.abs(grad)).item(), 0.0)

    @unittest.skipUnless(os.environ.get("FIRE"), "set FIRE to exercise compiler rejection")
    def test_reject_self_reference(self):
        src = Path(__file__).with_name("graph.fire").read_text()
        old = "node(17, 4, 14, 15, 16)"
        self.assertEqual(src.count(old), 1)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.fire"
            path.write_text(src.replace(old, "node(17, 4, 14, 15, 17)"))
            result = subprocess.run(
                [os.environ["FIRE"], "check", str(path)], text=True, capture_output=True
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("call requirement", result.stderr + result.stdout)


if __name__ == "__main__":
    unittest.main()
