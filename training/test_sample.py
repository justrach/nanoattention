"""Small CPU checks for batch masking, early EOS and answer-only decoding."""

from types import SimpleNamespace
import unittest

import mlx.core as mx
import numpy as np

from .sample import ANSWER, BOS, EOS, PAD, fire_argmax, generate
from .network import CONFIG, fresh


class FakeTokenizer:
    def encode(self, text):
        return SimpleNamespace(ids=[int(i) for i in text])

    def decode(self, ids, skip_special_tokens):
        return "".join(map(str, ids))


class FakeModel:
    layers = [None]

    def __init__(self):
        self.step = 0

    def __call__(self, ids, cache):
        if self.step == 0:
            assert ids.tolist() == [[PAD, BOS, 4, ANSWER], [BOS, 5, 6, ANSWER]]
            assert cache[0].left_padding.tolist() == [1, 0]
        else:
            assert ids.shape == (2, 1)
        predictions = [[7, 8], [EOS, 9], [8, 4]][self.step]
        self.step += 1
        return mx.eye(10)[mx.array(predictions)][:, None, :]


class TestFireSampling(unittest.TestCase):
    def test_checked_fire_greedy(self):
        for width in (1, 31, 32, 33, 8192):
            with self.subTest(width=width), mx.stream(mx.cpu):
                scores = np.random.default_rng(42).normal(size=(24, width)).astype("float32")
                scores[0, :] = -5
                scores[1, [0, -1]] = 1000
                self.assertEqual(fire_argmax(mx.array(scores)), scores.argmax(axis=1).tolist())

    def test_reject_nonfinite(self):
        for value in (float("inf"), float("-inf"), float("nan")):
            with self.subTest(value=value), mx.stream(mx.cpu):
                with self.assertRaisesRegex(ValueError, "Non-finite"):
                    fire_argmax(mx.array([[value] + [0] * 32]))

    def test_padded_batch_ignores_tokens_after_eos(self):
        with mx.stream(mx.cpu):
            rows = generate(FakeModel(), FakeTokenizer(), ["4", "56"], 3, 16)
        self.assertEqual(
            rows,
            [
                dict(source="7", prompt_tokens=3, generated_tokens=1, finish_reason="eos"),
                dict(source="894", prompt_tokens=4, generated_tokens=3, finish_reason="length"),
            ],
        )

    def test_context_budget_counts_special_tokens(self):
        with self.assertRaisesRegex(ValueError, "exceed"):
            generate(FakeModel(), FakeTokenizer(), ["4", "56"], 3, 6)

    def test_fire_decoder_batch_matches_independent_prompts(self):
        config = dict(
            CONFIG,
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
            intermediate_size=128,
            vocab_size=64,
        )
        with mx.stream(mx.cpu):
            mx.random.seed(66)
            model = fresh(config)
            model.eval()
            prompts = ["45", "678967", "565"]
            batch = generate(model, FakeTokenizer(), prompts, 4, 16)
            for row, prompt in zip(batch, prompts, strict=True):
                self.assertEqual(row, generate(model, FakeTokenizer(), [prompt], 4, 16)[0])


if __name__ == "__main__":
    unittest.main()
