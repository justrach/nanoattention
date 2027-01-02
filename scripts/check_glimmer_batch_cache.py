#!/usr/bin/env python3
"""Check per-prompt disk caching in fresh Glimmer CLI batches, without downloads.

python3 scripts/check_glimmer_batch_cache.py --bin build/glimmer/nano-glimmer \
    --shaders build/glimmer --model DIR
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile


CHUNK = 64
GENERATE = 8
HEADER = struct.Struct("<16Q")  # pcWriteHeader in fire/glimmer/prefix_cache.fire
MAGIC = 3555110212438411086


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def invoke(args, root, prompts, cache, stats=None):
    cmd = [args.bin.resolve(), "--model", args.model, "--batch", str(len(prompts)),
           "--chunk", str(CHUNK), "--max-ctx", "512",
           "--bench", "--disable-ane", "--no-draft", "--ignore-eos", "--max-tokens", str(GENERATE)]
    lines = [",".join(map(str, row)) for row in prompts]
    if len(lines) == 1:
        cmd += ["--prompt-tokens", lines[0]]
    else:
        prompt_file = root / "prompts.txt"
        prompt_file.write_text("\n".join(lines) + "\n")
        cmd += ["--batch-prompt-tokens", prompt_file]
    if args.shaders:
        cmd += ["--shaders", args.shaders]
    if args.force_m3:
        cmd.append("--force-m3")
    if cache:
        cmd += ["--prefix-cache", cache]
    if stats:
        cmd += ["--dump-layer-stats", stats]
    result = subprocess.run(cmd, text=True, capture_output=True, timeout=args.timeout)
    require(result.returncode == 0, f"Glimmer exited {result.returncode}: {result.stderr[-1500:]}")
    return result


def run(args, root, prompts, cache=None, stats=None):
    result = invoke(args, root, prompts, cache, stats)
    rows = {}
    for line in result.stdout.splitlines():
        if line.startswith("GEN_TOKENS_LANE"):
            match = re.fullmatch(r"GEN_TOKENS_LANE (\d+) (\d+(?:,\d+)*)", line)
            require(match, f"Malformed lane output: {line}")
            lane = int(match[1])
            require(lane not in rows, f"Duplicate lane {lane}")
            rows[lane] = tuple(map(int, match[2].split(",")))
            require(len(rows[lane]) == GENERATE, f"Expected {GENERATE} tokens from lane {lane}")
    require(set(rows) == set(range(len(prompts))), f"Wrong output lanes: {list(rows)}")
    hits = Counter()
    for line in result.stderr.splitlines():
        if line.startswith("PREFIX_CACHE hit"):
            match = re.match(r"PREFIX_CACHE hit mode=(full|partial) P=(\d+) rem=(\d+)\b", line)
            require(match, f"Malformed cache hit: {line}")
            hits[(match[1], int(match[2]), int(match[3]))] += 1
    return rows, hits


def entries(cache, first_tokens):
    """Read only the v1 metadata and token IDs, never the KV payload."""
    files = {}
    for path in cache.glob("kv_*.mgkv"):
        with path.open("rb") as f:
            header = f.read(HEADER.size)
            require(len(header) == HEADER.size, f"Truncated header in {path.name}")
            magic, version, key, _, n, layers, glob, slide, ring, draft, dlen, first, size, *_ = HEADER.unpack(header)
            require((magic, version) == (MAGIC, 1) and path.name == f"kv_{key:016x}.mgkv",
                    f"Wrong cache identity: {path.name}")
            require(0 < n <= 512 and layers > 0 and glob == layers // 4 and slide == layers - glob,
                    f"Invalid dimensions in {path.name}")
            require((ring, draft, dlen) == (n, 0, 0), f"Unexpected ring or draft in {path.name}")
            expected = HEADER.size + n * 4 + layers * n * 1024
            require(size == expected == path.stat().st_size, f"Wrong file size in {path.name}")
            ids = struct.unpack(f"<{n}I", f.read(n * 4))
            require(ids not in files and first_tokens.get(ids) == first,
                    f"Wrong prompt IDs, duplicate prompt or wrong first token in {path.name}")
            files[ids] = path
    require(files.keys() == first_tokens.keys(),
            f"Expected {len(first_tokens)} per-prompt cache files, found {len(files)}")
    return files


def full(prompts):
    return [("full", len(row), 0) for row in prompts]


def prompt_rows(batch):
    return tuple(tuple(100 + (31 * i + 13 * j) % 701 for i in range(n))
                 for j, n in enumerate((64, 64, 96, 128)[:batch]))


def check(args, root, batch):
    cache = root / "cache"
    cache.mkdir()
    first_tokens = {}
    controls = {}

    def trial(label, rows, expected):
        # Use the same batch width, lane order and lengths for the independent
        # control. A single-lane or different chunk schedule can round differently.
        if rows not in controls:
            reference, hits = run(args, root, rows)
            require(not hits, "Unexpected cache hit with no cache requested")
            controls[rows] = reference
        actual, hits = run(args, root, rows, cache)
        for lane, row in enumerate(rows):
            want = controls[rows][lane]
            require(actual[lane] == want, f"{label} lane {lane}: expected {want}, got {actual[lane]}")
            first_tokens[row] = want[0]
        require(hits == Counter(expected), f"{label}: expected {Counter(expected)}, got {hits}")
        files = entries(cache, first_tokens)
        print(f"PASS B={batch} {label}: {len(files)} files, {sum(hits.values())} hits", flush=True)
        return files

    prompts = prompt_rows(batch)
    trial("cold", prompts, [])
    trial("reversed", prompts[::-1], full(prompts))

    # Change just the first ID, keeping the final token and all lengths intact.
    changed = ((prompts[0][0] + 1,) + prompts[0][1:], *prompts[1:])
    trial("one changed", changed, full(prompts[1:]))

    # The saved first token for a 64-token prompt must not be used as the
    # first token of its extension. Only the 32-token tail needs new prefill.
    extended = (prompts[0] + tuple(range(400, 432)), *prompts[1:])
    trial("mixed partial", extended, [("partial", CHUNK, 32), *full(prompts[1:])])
    files = trial("extension repeated", extended, full(extended))

    # Preserve names and lengths to force validation rather than a missing-file miss.
    with files[prompts[0]].open("r+b") as f:
        f.write(bytes(8))
    with files[prompts[1]].open("r+b") as f:
        f.seek(HEADER.size + 4 * (len(prompts[1]) - 1))
        f.write(struct.pack("<I", prompts[1][-1] + 1))
    trial("invalid header and mismatched ID", prompts, full(prompts[2:]))
    trial("repaired", prompts, full(prompts))


def check_draft_flag(args, root, batch):
    prompts = prompt_rows(batch)
    cache = root / "cache"
    cache.mkdir()
    cold, _ = run(args, root, prompts, cache)
    first = {row: cold[i][0] for i, row in enumerate(prompts)}
    files = entries(cache, first)
    with files[prompts[1]].open("r+b") as f:
        f.seek(72)  # Low byte of hasDraft in the v1 header.
        f.write(b"\x02")
    actual, hits = run(args, root, prompts, cache)
    require(hits == Counter(full(prompts[:1] + prompts[2:])), f"Invalid hasDraft accepted: {hits}")
    require(actual == cold, "Repairing hasDraft changed output")
    entries(cache, first)


def check_duplicate_writes(args, root, batch):
    row = prompt_rows(batch)[0]
    prompts = (row,) * batch
    cache = root / "cache"
    cache.mkdir()
    cold = invoke(args, root, prompts, cache)
    writes = re.findall(r"^PREFIX_CACHE miss .*saved_bytes=([1-9]\d*)\b", cold.stderr, re.MULTILINE)
    require(len(writes) == 1, f"Expected one successful write, got {len(writes)}")
    actual, hits = run(args, root, prompts, cache)
    require(hits == Counter(full(prompts)), f"Expected one hit per duplicate: {hits}")
    require(len(set(actual.values())) == 1, "Duplicate lanes generated different tokens")
    entries(cache, {row: actual[0][0]})


def check_layer_stats(args, root, batch):
    prompts = prompt_rows(batch)
    cache = root / "cache"
    cache.mkdir()
    run(args, root, prompts, cache)
    stats = root / "layers.json"
    _, hits = run(args, root, prompts, cache, stats)
    layers = json.loads(stats.read_text())["target"]
    counts = {layer["prefill"]["count_rows"] for layer in layers}
    expected = sum(map(len, prompts))
    require(counts == {expected}, f"Expected {expected} prefill rows per layer, got {counts}")
    require(not hits, "Layer stats must recompute every prompt")


def check_native_identity(args, root, batch):
    # Compare the cache identity only. The small synthetic model can round
    # differently for scalar and batched M4 kernels.
    native = argparse.Namespace(**{**vars(args), "force_m3": False})
    prompts = prompt_rows(batch)
    cache = root / "cache"
    cache.mkdir()
    invoke(native, root, (prompts[1],), cache)
    files = list(cache.glob("kv_*.mgkv"))
    require(len(files) == 1, "Scalar invocation did not write one entry")
    before = files[0].stat().st_mtime_ns
    _, hits = run(native, root, prompts, cache)
    require(hits == Counter(full((prompts[1],))), f"Expected a native scalar-to-batch hit, got {hits}")
    require(len(list(cache.glob("kv_*.mgkv"))) == batch, "Batch wrote a second key for the same prompt")
    require(files[0].stat().st_mtime_ns == before, "Batch rewrote the scalar hit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--shaders", type=Path)
    parser.add_argument("--force-m3", action="store_true")
    parser.add_argument("--check-native-identity", action="store_true",
                        help="Also verify scalar-to-batch key reuse without --force-m3")
    parser.add_argument("--batch", type=int, choices=(2, 4), help="Run just one batch width")
    parser.add_argument("--timeout", type=int, default=180, help="Seconds per CLI invocation")
    args = parser.parse_args()
    failures = []
    checks = [check, check_draft_flag, check_duplicate_writes, check_layer_stats]
    if args.check_native_identity:
        checks.append(check_native_identity)
    for batch in [args.batch] if args.batch else [2, 4]:
        for case in checks:
            with tempfile.TemporaryDirectory(prefix="glimmer-batch-") as tmp:
                try:
                    case(args, Path(tmp), batch)
                    if case is not check:
                        print(f"PASS B={batch} {case.__name__}", flush=True)
                except AssertionError as exc:
                    failures.append(f"B={batch} {case.__name__}: {exc}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
