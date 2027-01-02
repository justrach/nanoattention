#!/usr/bin/env python3
"""Check a local Glimmer checkpoint with one resident session and one cold run.

python3 scripts/check_glimmer_session.py --bin build/glimmer/nano-glimmer --model DIR
Add --draft DIR --draft-tree to check speculative decoding. No downloads.
"""

import argparse
from pathlib import Path
import signal
import subprocess
import tempfile


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def frame(proc):
    for line in proc.stdout:
        parts = line.split()
        if parts and parts[0] in ("READY", "PREFILL", "DECODE", "GEN_TOKENS", "ERROR"):
            return parts
    raise SystemExit(f"Glimmer closed stdout before the next frame (exit {proc.wait()})")


def tokens(parts, count):
    require(len(parts) == 2 and parts[0] == "GEN_TOKENS", f"Expected token IDs, got {parts}")
    ids = parts[1].split(",")
    require(len(ids) == count and all(t.isdecimal() for t in ids),
            f"Expected {count} token IDs, got {parts}")
    return list(map(int, ids))


def generate(proc, prompt, count, *, cold=False):
    print(f"GENERATE {count} {prompt}", file=proc.stdin, flush=True)
    size = prompt.count(",") + 1
    prefill = decoded = 0
    partial = streaming = False
    while True:
        parts = frame(proc)
        if parts[0] == "PREFILL":
            done, total = map(int, parts[1:])
            require(not decoded and prefill <= done <= total == size, f"Bad prefill: {parts}")
            prefill = done
            partial |= 0 < done < size
        elif parts[0] == "DECODE":
            done, = map(int, parts[1:])
            require(prefill == size and decoded <= done <= count, f"Bad decode: {parts}")
            decoded = done
            streaming |= 0 < done < count
        else:
            ids = tokens(parts, count)
            require(not cold or partial, "Missing intermediate prefill on a multi-chunk prompt")
            require(streaming, "Missing decode progress before the final result")
            print(f"PASS {size} prompt tokens, {count} generated, progress in order", flush=True)
            return ids


def timeout(signum, stack):
    raise SystemExit("Timed out waiting for Glimmer to reply")


def check(cmd, cache, seconds):
    # Cross two chunk boundaries without needing a long prompt or user data.
    prompt = ",".join(str(100 + i % 97) for i in range(145))
    count = 24
    with subprocess.Popen([cmd[0], "--session", *cmd[1:], "--prefix-cache", cache],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(seconds)
        try:
            ready = frame(proc)
            require(ready == ["READY"], f"Expected READY, got {ready}")
            first = generate(proc, prompt, count, cold=True)
            for bad in ("GENERATE bad 110,115", "GENERATE 2 110,broken,115"):
                print(bad, file=proc.stdin, flush=True)
                error = frame(proc)
                require(error[0] == "ERROR" and len(error) > 1, f"Expected ERROR, got {error}")
            generate(proc, prompt + ",200,201,202", 12)
            repeat = generate(proc, prompt, count)
            require(first == repeat, "Repeating the first prompt changed the generated tokens")
            # Leave stdin open so an implementation that relies on EOF fails.
            print("QUIT", file=proc.stdin, flush=True)
            require(proc.wait(timeout=15) == 0, "QUIT did not exit cleanly")
        finally:
            signal.alarm(0)
            if proc.poll() is None:
                proc.kill()

    # Start the uncached reference only after releasing the resident weights.
    reference = subprocess.run([*cmd, "--bench", "--prompt-tokens", prompt, "--max-tokens", str(count)],
                               stdout=subprocess.PIPE, text=True, check=True, timeout=seconds)
    rows = [line.split() for line in reference.stdout.splitlines() if line.startswith("GEN_TOKENS ")]
    require(len(rows) == 1, f"Expected one cold token stream, got {len(rows)}")
    require(tokens(rows[0], count) == first, "Session tokens differ from cold generation")
    print("PASS one READY, three requests, malformed input recovery, QUIT and cold token parity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--shaders", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--draft-tree", action="store_true")
    parser.add_argument("--disable-ane", action="store_true")
    parser.add_argument("--max-ctx", type=int, default=4096)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    cmd = [args.bin.resolve(), "--model", args.model, "--raw", "--max-ctx", str(args.max_ctx),
           "--chunk", "64", "--ignore-eos"]
    if args.shaders:
        cmd += ["--shaders", args.shaders]
    if args.draft:
        cmd += ["--draft", args.draft]
    if args.draft_tree:
        cmd.append("--draft-tree")
    if args.disable_ane:
        cmd.append("--disable-ane")
    with tempfile.TemporaryDirectory(prefix="glimmer-session-") as cache:
        check(cmd, cache, args.timeout)


if __name__ == "__main__":
    main()
