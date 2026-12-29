#!/usr/bin/env python3
"""Replay 19 Muse Glimmer 1.5 INT4 sequences using local checkpoints.

Build with scripts/build_glimmer_fire.sh, then run
  python3 tools/check_muse.py --model INT4_DIR --draft DFLASH2_INT4_DIR

Each mode must reproduce its own M3 Ultra baseline from commit 34a0a5c.
Chunk sizes 1 and 512 already diverge at token index 48, and JSON AR and
DFlash2 at index 104. Both outputs in each pair are checked in full. For
cross-mode parity and reference logits, use tools/verify_glimmer_fire.py.
Hardware or numerical changes can affect exact tokens. Review any mismatch
before updating the fixture. No downloads or third-party Python packages.
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "glimmer_int4_baseline.json"
MODEL = Path.home() / ".cache" / "muse-glimmer-1.5-30b-int4"


def cases(data, prompt_file):
    """Yield label, expected lanes, CLI arguments and whether DFlash2 must run."""
    expected = data["expected"]
    for task in ("chunk", "coding", "json", "math", "prose"):
        prompt = ["--prompt-tokens", ",".join(map(str, data["prompt_ids"][task]))]
        if task == "chunk":
            for size in ("1", "512"):
                label = f"chunk-{size}"
                yield label, [expected[label]], prompt + ["--chunk", size], False
        else:
            for mode in ("ar", "draft"):
                label = f"{task}-{mode}"
                key = label if task == "json" else task
                yield label, [expected[key]], prompt, mode == "draft"

    names = ("france", "reverse")
    prompts = [data["prompts"][name] for name in names]
    prompt_file.write_text(json.dumps(prompts), encoding="utf-8")
    for mode in ("ar", "draft"):
        for name, text in zip(names, prompts):
            flags = ["--disable-ane", "--prompt", text]
            yield f"{mode} {name}", [expected[name]], flags, mode == "draft"
        flags = ["--disable-ane", "--batch", "2", "--batch-prompts", str(prompt_file)]
        yield f"{mode} batch", [expected[k] for k in names], flags, mode == "draft"
    flags = ["--disable-ane", "--prompt", prompts[0], "--skip-layers", "28,33"]
    yield "skip layers 28,33", [expected["france"]], flags, False


def parse_output(output, lane_count, draft):
    lanes, stats = {}, []
    for line in output.splitlines():
        if line.startswith("STATS "):
            stats.append(dict(field.split("=", 1) for field in line.split()[1:]))
            continue
        if line.startswith("GEN_TOKENS_LANE "):
            _, index, csv = line.split(maxsplit=2)
            lane = int(index)
        elif line.startswith("GEN_TOKENS "):
            lane, csv = 0, line.partition(" ")[2]
        else:
            continue
        if lane in lanes:
            raise ValueError(f"duplicate lane {lane}")
        lanes[lane] = [int(token) for token in csv.split(",")]

    if set(lanes) != set(range(lane_count)):
        raise ValueError(f"expected {lane_count} lanes, got {sorted(lanes)}")
    if len(stats) != 1 or "draft_steps" not in stats[0]:
        raise ValueError("expected one STATS line with draft_steps")
    steps = int(stats[0]["draft_steps"])
    # The first token in each lane comes from prefill.
    decode_tokens = sum(len(row) - 1 for row in lanes.values())
    if steps < 0 or steps > decode_tokens or (steps > 0) != draft:
        raise ValueError(f"draft_steps={steps} with {'--draft' if draft else '--no-draft'}")
    return lanes


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def self_test(data, suite):
    rows = [row for _, lanes, _, _ in suite for row in lanes]
    if (len(rows), sum(map(len, rows))) != (19, 1476):
        raise ValueError("expected 19 sequences and 1476 tokens")
    e = data["expected"]
    for a, b, index in (("chunk-1", "chunk-512", 48), ("json-ar", "json-draft", 104)):
        if first_diff(e[a], e[b]) != index:
            raise ValueError(f"unexpected baseline divergence for {a} vs {b}")
    for _, lanes, _, draft in suite:
        lines = [f"STATS draft_steps={int(draft)}"]
        for i, tokens in enumerate(lanes):
            tag = f"GEN_TOKENS_LANE {i}" if len(lanes) > 1 else "GEN_TOKENS"
            lines.append(tag + " " + ",".join(map(str, tokens)))
        if parse_output("\n".join(lines), len(lanes), draft) != dict(enumerate(lanes)):
            raise ValueError("output parser failed round trip")
    for bad in ("", "STATS draft_steps=0", "STATS draft_steps=-1",
                "STATS draft_steps=2\nGEN_TOKENS 2"):
        try:
            parse_output("GEN_TOKENS 1,2,3\n" + bad, 1, True)
        except ValueError:
            continue
        raise ValueError("accepted invalid DFlash2 output")
    print("PASS fixture and parser self-test (19 sequences, 1476 tokens). No inference run.")


def replay(args, suite):
    binary = args.bin.expanduser().resolve()
    shaders = (args.shaders or binary.parent).expanduser()
    model, draft_dir = args.model.expanduser(), args.draft.expanduser()
    if not binary.is_file():
        raise SystemExit(f"Missing binary {binary}. Build with scripts/build_glimmer_fire.sh")
    for path in (shaders, model, draft_dir):
        if not path.is_dir():
            raise SystemExit(f"Missing local directory {path}")
    root = [binary, "--model", model, "--shaders", shaders, "--max-ctx", "4096", "--bench"]
    passed = total = tokens = 0
    for label, wanted, flags, draft in suite:
        cmd = root + ["--max-tokens", str(len(wanted[0]))] + flags
        cmd += ["--draft", draft_dir] if draft else ["--no-draft"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if proc.returncode:
                raise SystemExit(f"{label} exited {proc.returncode}\n{proc.stderr[-1500:]}")
            lanes = parse_output(proc.stdout + "\n" + proc.stderr, len(wanted), draft)
        except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
            raise SystemExit(f"{label} failed: {exc}") from exc
        for i, expected in enumerate(wanted):
            name = f"{label} lane {i}" if len(wanted) > 1 else label
            actual = lanes[i]
            total += 1
            if actual == expected:
                passed += 1
                tokens += len(actual)
                print(f"PASS {name} ({len(actual)} tokens)", flush=True)
            else:
                j = first_diff(actual, expected)
                print(f"FAIL {name} at index {j}, expected {expected[j:j+3]}, "
                      f"got {actual[j:j+3]}", flush=True)
    print(f"{passed}/{total} sequences matched, {tokens} tokens in matching sequences")
    return int(passed != total)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--self-test", action="store_true", help="check fixture and parser without models")
    parser.add_argument("--bin", type=Path, default=HERE.parent / "build/glimmer/nano-glimmer",
                        help="nano-glimmer binary (default build/glimmer/nano-glimmer)")
    parser.add_argument("--shaders", type=Path, help="Metal libraries (default binary directory)")
    parser.add_argument("--model", type=Path, default=MODEL, help="local INT4 target directory")
    parser.add_argument("--draft", type=Path, default=MODEL.with_name(MODEL.name + "-assistant"),
                        help="local INT4 DFlash2 assistant directory")
    args = parser.parse_args()
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as folder:
        suite = list(cases(data, Path(folder) / "prompts.json"))
        if args.self_test:
            self_test(data, suite)
            return 0
        return replay(args, suite)


if __name__ == "__main__":
    raise SystemExit(main())
