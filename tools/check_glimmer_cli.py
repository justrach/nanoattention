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
        (["--m5-nax-m8"], usage),
        (["--no-m5-nax"], usage),
        (["--w8a8"], usage),
        (["--ane-verify", "--ane-f", "2048", "--ane-s", "1024"], usage),
        (["--batch", "4", "--ane-verify", "--ane-f", "2048"], usage),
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
        (["--batch", "2", "--temperature", "0.1"], usage),
        (["--batch", "2", "--image-feats", "unused"], "requires --batch 1"),
        (["--batch", "3"], usage),
        (["--batch", "64"], usage),
        (["--batch", "0"], "Unsupported --batch"),
        (["--batch", "65"], "Unsupported --batch"),
        (["--serve-batch"], usage),
        (["--serve-batch", "--batch", "1"], usage),
        (["--serve-batch", "--batch", "64", "--temperature", "0.7", "--top-p", "0.9"], usage),
        (["--serve-batch", "--batch", "0"], "Unsupported --batch"),
        (["--serve-batch", "--batch", "65"], "Unsupported --batch"),
        (["--serve-batch", "--cls-serve"], "--serve-batch cannot"),
        (["--serve-batch", "--image-feats", "unused"], "--serve-batch does not support"),
        (["--serve-batch", "--dump-logits", "unused"], "--serve-batch does not support"),
        (["--serve-batch", "--raw-output", "unused"], "--serve-batch does not support"),
        (["--shared-prefix", "Hello", "--batch", "4"], usage),
        (["--shared-prefix-file", "pfx.txt", "--batch", "1"], usage),
        (["--shared-prefix-tokens-file", "pfx.bin", "--batch", "8"], usage),
        (["--shared-prefix", "Hello", "--draft", "d", "--no-draft"], usage),
        (["--serve-batch", "--max-prefix", "4096", "--max-ctx", "8192"], usage),
        (["--shared-prefix"], "Missing value for --shared-prefix"),
        (["--shared-prefix-file"], "Missing value for --shared-prefix-file"),
        (["--shared-prefix-tokens-file"], "Missing value for --shared-prefix-tokens-file"),
        (["--max-prefix"], "Missing value for --max-prefix"),
        (["--max-prefix", "0"], "Invalid --max-prefix"),
        (["--max-prefix", "abc"], "Invalid --max-prefix"),
        (["--max-prefix", "1024"], "--max-prefix requires"),
        (["--serve-batch", "--max-prefix", "8192", "--max-ctx", "8192"], "--max-prefix must be less"),
        (["--shared-prefix", "a", "--shared-prefix-file", "b"], "Specify only one of --shared-prefix"),
        (["--shared-prefix", "a", "--serve-batch"], "--shared-prefix cannot be combined with --serve-batch"),
        (["--shared-prefix", "a", "--cls-serve"], "--shared-prefix cannot be combined with CLS"),
        (["--shared-prefix", "a", "--image-feats", "unused"], "--shared-prefix does not support --image-feats"),
        (["--shared-prefix", "a", "--dump-logits", "unused"], "--shared-prefix does not support --dump-logits"),
        (["--shared-prefix", "a", "--prefix-cache", "unused"], "--shared-prefix cannot be combined with --prefix-cache"),
        (["--shared-prefix", "a", "--draft", "unused"], "--shared-prefix does not support --draft"),
        (["--draft-block", "17"], "Invalid --draft-block"),
        (["--cls-serve"], usage),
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
