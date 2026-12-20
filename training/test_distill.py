"""Exercise both branches and reload the exported decoder, entirely on CPU."""

import json
from pathlib import Path
import tempfile
import unittest

import mlx.core as mx
from tokenizers import Tokenizer, models
from tokenizers.pre_tokenizers import Whitespace
from mlx.utils import tree_flatten

from .distill import code_target, distill, encode, prepare
from .network import CONFIG, fresh, load_model, save_model


class DistillTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.data = self.root / "data.jsonl"
        self.path = self.root / "tokenizer.json"
        vocab = ["<pad>", "<bos>", "<eos>", "<answer>", "write", "find", "a", "b", "c"]
        vocab.extend(f"extra{i}" for i in range(len(vocab), 64))
        self.tok = Tokenizer(models.WordLevel({x: i for i, x in enumerate(vocab)}))
        self.tok.pre_tokenizer = Whitespace()
        self.tok.save(str(self.path))
        self.rows = [
            dict(id="a", prompt="write a", source="a b", passed=True, split="train"),
            dict(id="b", prompt="find", source="c", passed=True, split="train"),
        ]
        self.data.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        self.config = dict(
            CONFIG,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_key_value_heads=2,
            num_attention_heads=4,
            vocab_size=64,
        )

    def test_target_separation(self):
        decoder = fresh(self.config)
        rows = encode(self.data, self.tok, 100)
        ids, mask, last = prepare(rows)
        self.assertEqual(last.tolist(), [3, 2])
        self.assertEqual(mask.tolist(), [[0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 0, 0]])
        replacement = [(p, [6, 8, 2]) for p, c in rows]
        idx = mx.arange(2)
        self.assertTrue(
            mx.array_equal(
                decoder.hidden(ids)[idx, last], decoder.hidden(prepare(replacement)[0])[idx, last]
            ).item()
        )
        targets = code_target(decoder, rows)
        self.assertTrue(
            mx.array_equal(targets, code_target(decoder, [([1, 3], c) for p, c in rows])).item()
        )

    def test_train_only(self):
        for change in [
            dict(split="dev"),
            dict(passed=False),
            dict(source=""),
            dict(prompt="<answer>"),
        ]:
            self.data.write_text(json.dumps(dict(self.rows[0], **change)))
            with self.assertRaises(ValueError):
                encode(self.data, self.tok, 100)

    def test_one_step(self):
        parent = self.root / "parent"
        save_model(parent, fresh(self.config).parameters(), self.config)
        initial = dict(tree_flatten(load_model(parent).parameters()))
        for flow in (False, True):
            folder = self.root / str(flow)
            distill(parent, self.data, self.path, str(folder), flow=flow, lr=0.001)
            updated = dict(tree_flatten(load_model(folder).parameters()))
            self.assertEqual(initial.keys(), updated.keys())
            self.assertFalse(
                mx.array_equal(
                    initial["model.embed_tokens.weight"], updated["model.embed_tokens.weight"]
                ).item()
            )
            step = json.loads((folder / "steps.jsonl").read_text())
            self.assertEqual(step["answer_tokens"], 5)
            self.assertEqual(step["flow"] > 0, flow)
