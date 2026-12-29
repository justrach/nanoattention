"""Native Fire optimizer tests. Run from the repository root after building."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import mlx.core as mx
import mlx.optimizers as opt
from mlx.utils import tree_map

from .adam import AdamW


class TestAdamW(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("FIRE"), "set FIRE to exercise compiler rejection")
    def test_fire_rejects_broken_schedule(self):
        source = Path(__file__).with_name("adam.fire").read_text()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.fire"
            for old, new, error in (
                ("operation(pc, 4, 7, 2)", "operation(pc, 4, 12, 2)", "call requirement"),
                ("finish(33, 14, 18)", "finish(32, 14, 18)", "postcondition"),
            ):
                self.assertEqual(source.count(old), 1)
                path.write_text(source.replace(old, new))
                result = subprocess.run(
                    [os.environ["FIRE"], "check", str(path)], text=True, capture_output=True
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr + result.stdout)

    def test_mlx_equivalence(self):
        params = {"layer": [mx.array([-0.4, 1.0, 2.0]), mx.ones((4, 5))]}
        fire = AdamW(params)
        ref = opt.AdamW(0.0, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, bias_correction=True)
        expected = params
        for i, lr in enumerate([0.001, 0.03, 0.0, 0.005, 0.0001], 1):
            g = {
                "layer": [
                    mx.array([0.0, 1e-10, (-1.0) ** i]),
                    mx.arange(20, dtype=mx.float32).reshape((4, 5)) - i,
                ]
            }
            ref.learning_rate = lr
            expected = ref.apply_gradients(g, expected)
            params = fire.step(params, g, lr)
            mx.eval(params, fire.state, expected, ref.state)
            self.assertEqual(fire.state["step"].item(), i)
            for j, param in enumerate(params["layer"]):
                self.assertTrue(mx.allclose(param, expected["layer"][j], 1e-6, 1e-7).item())
                for field in ("m", "v"):
                    self.assertTrue(
                        mx.allclose(
                            fire.state[field]["layer"][j], ref.state["layer"][j][field], 1e-6, 1e-7
                        ).item()
                    )

    def test_invalid_input(self):
        params = {"x": mx.ones((2, 3))}
        opt = AdamW(params)
        with self.assertRaises(ValueError):
            opt.step(params, params, float("nan"))
        with self.assertRaises(ValueError):
            opt.step(params, tree_map(lambda p: p.astype(mx.bfloat16), params), 0.01)
        with self.assertRaises(ValueError):
            opt.step(params, {"x": mx.ones((2, 1))}, 0.01)
        self.assertEqual(opt.state["step"].item(), 0)


if __name__ == "__main__":
    unittest.main()
