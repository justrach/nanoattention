#!/usr/bin/env python3
"""Smoke-test Glimmer CLI validation without a model or GPU inference."""

import argparse
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=Path("build/glimmer/nano-glimmer"))
    args = parser.parse_args()

    # Omitting --model should reach the usage message only for valid flags.
    usage = "Usage: nano-glimmer"
    cases = [
        (["--temperature", "0", "--batch", "2"], usage),
        (["--temperature", ".7", "--top-p", "0.9", "--seed", "42"], usage),
        (["--temperature", "1e-6", "--skip-layers", "28,33"], usage),
        (["--batch", "4", "--selector-int8", "--selector-rank", "64"], usage),
        (["--temperature", "-1"], "--temperature must"),
        (["--temperature", "1e-9"], "--temperature must"),
        (["--temperature", "abc"], "Invalid number for --temperature"),
        (["--temperature", "."], "Invalid number for --temperature"),
        (["--temperature", "0.7e+"], "Invalid number for --temperature"),
        (["--top-p", "0"], "--top-p must"),
        (["--top-p", "1.1"], "--top-p must"),
        (["--top-p", "0.2x"], "Invalid number for --top-p"),
        (["--seed", "-1"], "Invalid --seed"),
        (["--seed", "abc"], "Invalid --seed"),
        (["--batch", "2", "--temperature", "0.1"], "require --batch 1"),
        (["--batch", "2", "--image-feats", "unused"], "require --batch 1"),
        (["--batch", "3"], "Unsupported --batch"),
        (["--draft-block", "17"], "Invalid --draft-block"),
        (["--cls-serve"], usage),
        (["--session"], usage),
        (["--model", "unused", "--session", "--batch", "2"], "--session requires"),
        (["--model", "unused", "--session", "--temperature", ".7"], "--session requires"),
        (["--model", "unused", "--session", "--cls-serve"], "--session requires"),
        (["--model", "unused", "--session", "--max-ctx", "1"], "Invalid session context"),
        (["--cls-telemetry"], "--cls-telemetry requires"),
        (["--model", "unused", "--cls-serve", "--batch", "2"], "CLS requires"),
        (["--model", "unused", "--cls-serve", "--temperature", ".7"], "CLS requires"),
        (["--model", "unused", "--cls-serve", "--image-feats", "unused"], "CLS requires"),
        (["--model", "unused", "--cls-serve", "--skip-layers", "28,33"], "CLS requires"),
    ]
    for flag in ("--image-feats", "--temperature", "--top-p", "--seed"):
        cases.append(([flag], f"Missing value for {flag}"))
    for flags, expected in cases:
        proc = subprocess.run([str(args.bin.resolve()), *flags], capture_output=True,
                              text=True, timeout=10)
        if proc.returncode != 1 or expected not in proc.stderr + proc.stdout:
            raise SystemExit(f"Unexpected result for {flags!r}, expected {expected!r}, got {proc!r}")
    print(f"Passed {len(cases)} Glimmer CLI checks.")


if __name__ == "__main__":
    main()
