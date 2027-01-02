#!/usr/bin/env python3
"""Compare native Glimmer's per-lane disk cache against uncached batched generation.

The runner issues eight model launches by default. The first two launches per B
use --repeats: only the LAST iteration emits lane IDs. The changed-lane pair
always runs once to avoid checking a full hit in place of a partial hit.
"""
import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import selectors
from statistics import median
import struct
import subprocess
import tempfile
import time

BASE = Path(__file__).resolve().parents[1]
FILES = ["json", "tokenizer", "safetensors", "base", "config"]
CHUNK = 512
TAIL = 64


def check(condition, message):
    if not condition:
        raise ValueError(message)


def csv(ids):
    return ",".join(map(str, ids))


def read_ids(text):
    check(re.fullmatch(r"[0-9]+(?:,[0-9]+)*", text), "Malformed token IDs")
    values = list(map(int, text.split(",")))
    check(max(values) < 2**32, "Invalid u32 token")
    return values


def fixtures(model, baseline, length):
    rows = []
    for name in FILES:
        src = (BASE / "fire" / "glimmer" / (name + ".fire")).read_text()
        text = ("Continue the Firelang implementation below in the same style. "
                "Return only code.\n\n-- fire/glimmer/" + name + ".fire\n" + src[:9600])
        # --tokenize returns before engineLoad. These calls load no model weights.
        result = subprocess.run([baseline, "--model", model, "--tokenize", text],
                                stdout=subprocess.PIPE, text=True, check=True, timeout=60)
        line, = result.stdout.strip().splitlines()
        check(line.startswith("TOKENS "), "Unexpected tokenizer reply")
        ids = read_ids(line[7:])
        check(len(ids) >= length + TAIL, f"Source too short: {name} ({len(ids)})")
        rows.append(ids[:length + TAIL])
    check(len({tuple(r[:length]) for r in rows}) == len(rows), "Duplicate code prefixes")
    return rows


def cases(rows, batch, length, all_partial):
    short = [row[:length] for row in rows[:batch]]
    # The new final prompt differs *before* the cache floor. Its other lanes
    # extend the exact previous IDs, including BOS, with real source tokens.
    mixed = rows[:batch - 1] + [rows[-1]]
    yield "base", short, [("full", length, 0)] * batch
    yield "mixed", mixed, [("partial", length, TAIL)] * (batch - 1) + [("miss", length + TAIL, 0)]
    if all_partial:
        # Distinct extension lengths prevent full hits from the mixed trial.
        yield "partial", [r[:-8] for r in rows[:batch]], [("partial", length, TAIL - 8)] * batch


def kv(line):
    pairs = [s.split("=", 1) for s in line.split() if "=" in s]
    result = dict(pairs)
    check(len(result) == len(pairs), "Duplicate field: " + line)
    return result


def validate_cache(events, expected):
    actual = []
    for line in events:
        d = kv(line)
        if line.startswith("PREFIX_CACHE hit "):
            check(d["mode"] in ("full", "partial") and int(d["bytes"]) > 0, line)
            actual.append((d["mode"], int(d["P"]), int(d["rem"])))
        else:
            check(line.startswith("PREFIX_CACHE miss ") and int(d["saved_bytes"]) > 0, line)
            actual.append(("miss", int(d["P"]), 0))
    # Some builds emit only hits. Every miss must still save a valid file,
    # checked independently against cold first-token IDs at process exit.
    if not any(t[0] == "miss" for t in actual):
        expected = [t for t in expected if t[0] != "miss"]
    check(Counter(actual) == Counter(expected), f"Cache expected {expected}, got {actual}")


def validate_files(cache, outputs):
    seen = set()
    for path in cache.glob("kv_*.mgkv"):
        with path.open("rb") as src:
            fields = struct.unpack("<16Q", src.read(128))
            magic, version, key, _, n, layers, glob, slide, ring, draft, dlen, first, size, *_ = fields
            check((magic, version) == (3555110212438411086, 1)
                  and path.name == f"kv_{key:016x}.mgkv", "Invalid cache key or header")
            check(0 < n <= 1024 + TAIL and (layers, glob, slide, ring, draft, dlen) ==
                  (52, 13, 39, n, 0, 0), "Unexpected cache dimensions")
            check(size == path.stat().st_size == 128 + n * (4 + layers * 1024),
                  "Bad KV cache payload length")
            row = struct.unpack(f"<{n}I", src.read(n * 4))
            check(row not in seen and outputs.get(row) == first, "Incorrect saved IDs or first token")
            seen.add(row)
    check(seen == outputs.keys(), "Missing or stale cache files")


def stats(line, batch, prompt_tok, generated):
    d = kv(line)
    for key, value in (("batch", batch), ("prompt_tok", prompt_tok),
                       ("gen_tok", generated * batch), ("draft_steps", 0)):
        check(int(d[key]) == value, f"Wrong {key} in {line}")
    row = {k: float(d[k]) for k in ("load_ms", "prefill_ms", "decode_ms", "decode_tok_s",
                                    "per_lane_decode_tok_s", "vram_mib", "m4_dispatches")}
    check(all(math.isfinite(v) and v >= 0 for v in row.values()), "Invalid timing fields")
    check(min(row["decode_ms"], row["decode_tok_s"], row["prefill_ms"]) > 0, line)
    # The first generated ID for each lane is produced during prefill.
    expected = 1000 * batch * (generated - 1) / row["decode_ms"]
    check(math.isclose(expected, row["decode_tok_s"], rel_tol=0.002, abs_tol=0.02), line)
    row["interval_ms"] = row["prefill_ms"] + row["decode_ms"]
    row["phase_rps"] = 1000 * batch / row["interval_ms"]
    return row


def read_process(cmd, timeout, logfile):
    # Merge stdout and stderr into one pipe so per-lane hits preceding each
    # STATS_RUN can be matched to the correct pass. Keep partial logs on error.
    deadline = time.monotonic() + timeout
    with logfile.open("xb") as log, selectors.DefaultSelector() as sel, subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=BASE) as proc:
        buf = b""
        try:
            sel.register(proc.stdout, selectors.EVENT_READ)
            while True:
                if not sel.select(max(0, deadline - time.monotonic())):
                    raise TimeoutError(f"Timeout in {logfile}")
                packet = os.read(proc.stdout.fileno(), 65536)
                if not packet:
                    break
                log.write(packet)
                log.flush()
                buf += packet
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    yield line.decode().strip()
            check(not buf, f"Truncated output in {logfile}")
            code = proc.wait(timeout=max(1, deadline - time.monotonic()))
            check(code == 0, f"Exit {code}, see {logfile}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def execute(args, out, record, program, prompt, expected, reps, cache, label):
    b = len(expected)
    cold = cache is None
    cmd = [program, "--model", args.model, "--shaders", program.parent,
           "--no-draft", "--disable-ane", "--ignore-eos", "--bench",
           "--batch", str(b), "--batch-prompt-tokens", prompt,
           "--max-ctx", str(args.length + 512), "--chunk", str(CHUNK),
           "--max-tokens", str(args.generate), "--repeats", str(reps)]
    if not cold:
        cmd.extend(["--prefix-cache", cache])
    print(f"{label}  starting {reps} pass(es)", flush=True)
    record("launch", label=label, cmd=list(map(str, cmd)))
    prompts = sum(len(read_ids(r)) for r in prompt.read_text().splitlines())
    passes, generated, events = [], {}, []
    final = False
    started = time.monotonic()
    with closing(read_process(cmd, args.timeout, out / f"{label}.log")) as lines:
        for line in lines:
            if line.startswith("GEN_TOKENS"):
                tag, index, data = line.split()
                lane = int(index)
                ids = read_ids(data)
                check(tag == "GEN_TOKENS_LANE" and lane in range(b) and lane not in generated,
                      "Missing, duplicate or invalid lane index")
                check(len(ids) == args.generate, f"Wrong output length in lane {lane}")
                generated[lane] = ids
            elif line.startswith("PREFIX_CACHE"):
                events.append(line)
            elif line.startswith(("STATS ", "STATS_RUN ")):
                check(not final, "Unexpected statistics after final STATS")
                final = line.startswith("STATS ")
                row = stats(line, b, prompts, args.generate)
                if reps > 1 and final:
                    # STATS is an upper-median aggregate, not another iteration.
                    continue
                i = len(passes) + 1
                check((reps == 1 and final) or
                      (reps > 1 and not final and int(kv(line)["i"]) == i),
                      "Unexpected STATS_RUN index")
                want = [] if cold else expected
                if not cold and reps > 1 and i == 1:
                    want = [("miss", args.length, 0)] * b
                validate_cache(events, want)
                passes.append(row)
                record("pass", label=label, i=i, cache=events, **row)
                modes = "+".join(m for m, _, _ in want) or "uncached"
                print(f"  {i}/{reps} {modes}  prefill {row['prefill_ms']:.2f} ms"
                      f"  decode {row['decode_tok_s']:.2f} tok/s"
                      f"  phases {row['phase_rps']:.3f} req/s", flush=True)
                events = []
    elapsed = time.monotonic() - started
    check(final and len(passes) == reps and len(generated) == b and not events,
          f"Incomplete output in {label}")
    ids = [generated[i] for i in range(b)]
    record("result", label=label, wall_s=elapsed, final_ids=ids)
    return passes, ids, elapsed


def metrics(rows, batch, generation):
    sec = sum(r["interval_ms"] for r in rows) / 1000
    dec_sec = sum(r["decode_ms"] for r in rows) / 1000
    return dict(n=len(rows), median_prefill_ms=median(r["prefill_ms"] for r in rows),
                phase_rps=batch * len(rows) / sec,
                decode_tok_s=batch * (generation - 1) * len(rows) / dec_sec)


def compare(a, z, label):
    for i, (left, right) in enumerate(zip(a, z)):
        if left != right:
            first = next(k for k in range(len(left)) if left[k] != right[k])
            raise ValueError(f"{label} lane {i} differs from cold at token {first}: "
                             f"{left[first]} vs {right[first]}")
    check(len(a) == len(z), "Missing lanes")


def bench(args, out, record, rows):
    summary = []
    for b in args.batch:
        with tempfile.TemporaryDirectory(prefix=f"kv-b{b}-", dir=out) as tmp:
            cache = Path(tmp)
            saved = {}
            for name, batch_rows, expected in cases(rows, b, args.length, args.all_partial):
                label = f"b{b}-{name}"
                prompt = out / (label + ".csv")
                prompt.write_text("".join(csv(row) + "\n" for row in batch_rows))
                reps = args.warm + 1 if name == "base" else 1
                results = {}
                # Alternate which arm goes first across batch sizes.
                for arm in (("before", "after") if b == 2 else ("after", "before")):
                    old = arm == "before"
                    results[arm] = execute(args, out, record,
                        args.baseline if old else args.candidate, prompt, expected, reps,
                        None if old else cache, f"{label}-{arm}")
                before, a, base_sec = results["before"]
                after, z, cand_sec = results["after"]
                compare(a, z, label)
                saved.update((tuple(row), ids[0]) for row, ids in zip(batch_rows, a))
                validate_files(cache, saved)
                start = int(name == "base")
                x = metrics(before[start:], b, args.generate)
                y = metrics(after[start:], b, args.generate)
                info = dict(case=label, tokens_each=args.generate, matching_lanes=b,
                            before=x, after=y, before_process_s=base_sec, after_process_s=cand_sec,
                            prefill_speedup=x["median_prefill_ms"] / y["median_prefill_ms"],
                            phase_rps_speedup=y["phase_rps"] / x["phase_rps"])
                summary.append(info)
                record("verified", **info)
                print(f"{label} verified {b}×{args.generate} final IDs"
                      f"  median prefill {info['prefill_speedup']:.2f}x"
                      f"  phase req/s {info['phase_rps_speedup']:.2f}x", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=BASE / "build/glimmer/nano-glimmer")
    parser.add_argument("--output", type=Path, default=Path.cwd(), help="Directory for results")
    parser.add_argument("--batch", type=int, nargs="+", default=[2, 4], choices=(2, 4))
    parser.add_argument("--length", type=int, default=512, choices=(512, 1024))
    parser.add_argument("--generate", type=int, default=24)
    parser.add_argument("--warm", type=int, default=3, help="number of full-hit repeats")
    parser.add_argument("--timeout", type=int, default=600, help="seconds per process")
    parser.add_argument("--all-partial", action="store_true", help="add a pair per B with no misses")
    parser.add_argument("--prepare-only", action="store_true", help="CPU-only tokenizer check")
    args = parser.parse_args()
    check(len(args.batch) == len(set(args.batch)), "Duplicate batch size")
    check(17 <= args.generate <= 256 and args.warm > 0 and args.timeout > 0, "Invalid sizes")
    for field in ("model", "baseline", "candidate"):
        setattr(args, field, getattr(args, field).resolve())
    check(args.model.is_dir() and args.baseline.is_file(), "Model or baseline unavailable")
    rows = fixtures(args.model, args.baseline, args.length)
    if args.prepare_only:
        print(f"Verified {len(rows)} distinct {args.length}+{TAIL} source rows. CPU tokenizer only.")
        return
    check(args.candidate.is_file() and args.candidate != args.baseline, "Need separate candidate binary")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ-"),
                               dir=args.output))
    print(out, flush=True)
    with (out / "events.jsonl").open("x") as stream:
        def record(kind, **payload):
            print(json.dumps(dict(event=kind, utc=datetime.now(timezone.utc).isoformat(), **payload),
                             default=str, allow_nan=False), file=stream, flush=True)
        try:
            record("setup", options=vars(args), source_files=FILES, chunk=CHUNK, tail=TAIL,
                   binaries={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in (args.baseline, args.candidate)})
            summary = bench(args, out, record, rows)
            (out / "verified.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            record("complete", verified=len(summary))
        except BaseException as exc:
            record("failed", error=str(exc))
            raise


if __name__ == "__main__":
    main()
