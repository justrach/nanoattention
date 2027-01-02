#!/usr/bin/env python3
"""Check a local Glimmer checkpoint against uncached generation.

python3 scripts/check_glimmer_session.py --bin build/glimmer/nano-glimmer --model DIR
Add --draft DIR --draft-tree to check speculative decoding. No downloads.
Use --check-partial-cache on engines with prefix caching and --check-second-cold
to compare the extended prompt against another independent generation.
Use --check-session-prefix --max-ctx 8192 to exercise a 7048-token prefix
extended to 7533 tokens, followed by a single-token tail and a changed prefix.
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
        if parts:
            return parts
    raise SystemExit(f"Glimmer closed stdout before the next frame (exit {proc.wait()})")


def tokens(parts, count):
    require(len(parts) == 2 and parts[0] == "GEN_TOKENS", f"Expected token IDs, got {parts}")
    ids = parts[1].split(",")
    require(len(ids) == count and all(t.isdecimal() for t in ids),
            f"Expected {count} token IDs, got {parts}")
    return list(map(int, ids))


def generate(proc, prompt, count, *, start=None):
    print(f"GENERATE {count} {prompt}", file=proc.stdin, flush=True)
    size = prompt.count(",") + 1
    prefill = -1
    initial = None
    decoded = 0
    partial = streaming = False
    while True:
        parts = frame(proc)
        if parts[0] == "PREFILL":
            done, total = map(int, parts[1:])
            require(not decoded and prefill < done <= total == size, f"Bad prefill: {parts}")
            if initial is None:
                initial = done
                if start is not None:
                    require(done == start, f"Expected prefill to start at {start}, got {parts}")
            prefill = done
            partial |= 0 < done < size
        elif parts[0] == "DECODE":
            done, = map(int, parts[1:])
            require(prefill == size and decoded < done <= count, f"Bad decode: {parts}")
            decoded = done
            streaming |= 0 < done < count
        else:
            require(parts[0] == "STATS", f"Expected STATS after decode, got {parts}")
            for key, expected in (("prompt_tok", size), ("gen_tok", count)):
                fields = [field for field in parts[1:] if field.startswith(key + "=")]
                require(fields == [f"{key}={expected}"], f"Wrong or missing {key} in {parts}")
            break
    require(start != 0 or partial, "Missing intermediate prefill on a multi-chunk prompt")
    require(streaming, "Missing decode progress before the final result")
    ids = tokens(frame(proc), count)
    require(decoded == len(ids), f"Last DECODE was {decoded} for {len(ids)} generated tokens")
    print(f"PASS prefill started at {initial}/{size}, {count} generated, progress and stats in order", flush=True)
    return ids


def timeout(signum, stack):
    raise SystemExit("Timed out waiting for Glimmer to reply")


def check_malformed(proc, max_ctx):
    for request, reason in (
        ("GENERATE bad 110,115", "InvalidBudget"),
        ("GENERATE 0 110", "InvalidBudget"),
        (f"GENERATE {max_ctx} 110", "InvalidBudget"),
        (f"GENERATE {max_ctx - 1} 110,115", "InvalidPromptOrContext"),
        ("GENERATE 2 110,broken,115", "InvalidPromptOrContext"),
        ("GENERATE 2 110,,115", "InvalidPromptOrContext"),
        ("GENERATE 2 110,", "InvalidPromptOrContext"),
        ("GENERATE 2 -1", "InvalidPromptOrContext"),
        ("GENERATE 2 4294967295", "InvalidPromptOrContext"),
        ("GENERATE 2 18446744073709551616", "InvalidPromptOrContext"),
        ("GENERATE 2 110 115", "ExpectedGenerateOrQuit"),
    ):
        print(request, file=proc.stdin, flush=True)
        reply = frame(proc)
        require(reply == ["ERROR", reason], f"Expected ERROR {reason} for {request}, got {reply}")


def check_cold(cmd, seconds, prompt, expected):
    count = len(expected)
    reference = subprocess.run([*cmd, "--bench", "--prompt-tokens", prompt, "--max-tokens", str(count)],
                               stdout=subprocess.PIPE, text=True, check=True, timeout=seconds)
    rows = [line.split() for line in reference.stdout.splitlines() if line.startswith("GEN_TOKENS ")]
    require(len(rows) == 1, f"Expected one cold token stream, got {len(rows)}")
    require(tokens(rows[0], count) == expected, f"Cold generation differs for {count} output tokens")


def check(cmd, cache, args):
    # The small case starts on a chunk boundary. The long case deliberately
    # saves only 7048, so looking for 7533 and its floor (6144) cannot hit.
    size, extra = (7048, 485) if args.check_session_prefix else (128, 3)
    prompt = ",".join(str(100 + i % 97) for i in range(size))
    extended = prompt + "".join(f",{200 + i % 31}" for i in range(extra))
    cached = size if args.check_partial_cache or args.check_session_prefix else None
    with subprocess.Popen([cmd[0], "--session", *cmd[1:], "--prefix-cache", cache],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(args.timeout)
        try:
            ready = frame(proc)
            require(ready == ["READY"], f"Expected READY, got {ready}")
            first = generate(proc, prompt, 24, start=0)
            check_malformed(proc, args.max_ctx)
            second = generate(proc, extended, 12, start=cached)
            if cached:
                # Both the floor and the previous length can hit in the small
                # case. Only the longer hit leaves exactly one new token.
                tail = extended + ",231"
                third = generate(proc, tail, 12, start=size + extra)
                exact = generate(proc, tail, 12, start=size + extra + 1)
                require(exact == third, "Full hit changed the generated tokens")
                # A longer request with different initial IDs must be cold.
                changed = "232," + tail.split(",", 1)[1] + ",233"
                generate(proc, changed, 12, start=0)
            repeat = generate(proc, prompt, 24, start=cached)
            require(first == repeat, "Repeating the first prompt changed the generated tokens")
            # Leave stdin open so an implementation that relies on EOF fails.
            print("QUIT", file=proc.stdin, flush=True)
            require(proc.wait(timeout=15) == 0, "QUIT did not exit cleanly")
            require(not proc.stdout.read().strip(), "Unexpected frames after final token IDs")
        finally:
            signal.alarm(0)
            if proc.poll() is None:
                proc.kill()

    # Start the uncached reference only after releasing the resident weights.
    check_cold(cmd, args.timeout, prompt, first)
    if cached:
        # A partial hit must compute fresh logits for the last token.
        check_cold(cmd, args.timeout, tail, third)
    if args.check_second_cold:
        check_cold(cmd, args.timeout, extended, second)
    print("PASS one READY, malformed input recovery, QUIT and cold token parity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--shaders", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--draft-tree", action="store_true")
    parser.add_argument("--disable-ane", action="store_true")
    parser.add_argument("--check-partial-cache", action="store_true",
                        help="Check a short prefix chain, full hit and cold miss")
    parser.add_argument("--check-session-prefix", action="store_true",
                        help="Check a 7048 to 7533 token extension with 2048-token chunks")
    parser.add_argument("--check-second-cold", action="store_true",
                        help="Also compare the extended prompt to cold generation")
    parser.add_argument("--max-ctx", type=int, default=4096)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if args.max_ctx < 152:
        parser.error("--max-ctx must fit 128 prompt tokens plus 24 generated tokens")
    if args.check_session_prefix and args.max_ctx < 7547:
        parser.error("--check-session-prefix needs --max-ctx 7547 or higher")
    cmd = [args.bin.resolve(), "--model", args.model, "--raw", "--max-ctx", str(args.max_ctx),
           "--chunk", "2048" if args.check_session_prefix else "64", "--ignore-eos"]
    if args.shaders:
        cmd += ["--shaders", args.shaders]
    if args.draft:
        cmd += ["--draft", args.draft]
    if args.draft_tree:
        cmd.append("--draft-tree")
    if args.disable_ane:
        cmd.append("--disable-ane")
    with tempfile.TemporaryDirectory(prefix="glimmer-session-") as cache:
        check(cmd, cache, args)


if __name__ == "__main__":
    main()
