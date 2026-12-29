"""Compare compiled Fire schedules with independent oracles, then mutate contracts."""

import itertools
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from fractions import Fraction

from .schedule import kind, mask, offset, rate

U64 = 2**64 - 1


class TestSchedule(unittest.TestCase):
    def test_branch_clocks(self):
        for pre, post, flow in itertools.product(range(4), range(4), [False, True]):
            want = [1] * pre + [3 if flow else 2] * post + [0, 0]
            self.assertEqual([kind(i, pre, post, flow) for i in range(len(want))], want)
        self.assertEqual(kind(U64, 10**9, 10**9, True), 0)

    def test_learning_rates(self):
        for steps, peak in itertools.product((0, 1, 2, 10, 11, 53, 100, 10**9), (1, 252735, 10**9)):
            top = max(0, (steps - 1) // 10)
            for i in (*range(min(steps, 100)), top, top + 1, max(0, steps - 1), steps, U64):
                if i >= steps:
                    expected = 0
                elif i <= top:
                    expected = Fraction(i + 1, top + 1) * peak
                else:
                    expected = Fraction(steps - i, steps - top) * peak
                self.assertEqual(rate(i, steps, peak / 1e9), math.ceil(expected) / 1e9)

    def test_sample_bounds(self):
        for length, width in ((2, 1), (10, 9), (513, 32), (U64, 1), (U64, U64 - 1)):
            for rand in (0, 1, length - width - 1, length - width, U64):
                start = offset(rand, length, width)
                self.assertEqual(start, rand % (length - width))
                self.assertLess(start + width, length)

    def test_target_mask(self):
        for prompt, answer in itertools.product(range(6), repeat=2):
            total = prompt + answer
            self.assertEqual(
                [mask(i, prompt, total) for i in range(total + 3)],
                [0] * prompt + [1] * answer + [0] * 3,
            )
        self.assertEqual(mask(U64, 1, U64), 0)
        self.assertEqual(mask(U64 - 1, 1, U64), 1)

    def test_bad_inputs(self):
        for fn, args in (
            (kind, (-1, 0, 1, True)),
            (kind, (0, 1, 1, 2)),
            (kind, (0, 10**9 + 1, 0, False)),
            (kind, (0, 0, 10**9 + 1, True)),
            (offset, (U64 + 1, 4, 2)),
            (offset, (0, 3, 3)),
            (offset, (0, 3, 0)),
            (mask, (1, 2, 1)),
            (mask, (1, 0.5, 2)),
            (mask, (True, 0, 2)),
            (rate, (0, 10**9 + 1, 0.1)),
            (rate, (0, 10, float("nan"))),
            (rate, (0, 1, 0)),
            (rate, (0, 1, 1.01)),
            (rate, (0, 1, True)),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                fn(*args)

    @unittest.skipUnless(os.environ.get("FIRE"), "set FIRE to exercise compiler rejection")
    def test_compiler_rejects_mutations(self):
        source = Path(__file__).with_name("schedule.fire").read_text()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.fire"
            for ok, broken in (
                ("else 2 + flow", "else 2"),
                ("if i >= steps then 0", "if i >= steps then 1"),
                ("if i < prompt || i >= total then", "if i < prompt then"),
                (":= rand % (count - width)", ":= rand % count"),
            ):
                with self.subTest(mutation=broken):
                    self.assertEqual(source.count(ok), 1)
                    path.write_text(source.replace(ok, broken))
                    result = subprocess.run(
                        [os.environ["FIRE"], "check", str(path)],
                        text=True,
                        capture_output=True,
                        timeout=30,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertRegex(
                        result.stderr + result.stdout,
                        r"cannot prove (postcondition|addition fits u64)",
                    )


if __name__ == "__main__":
    unittest.main()
