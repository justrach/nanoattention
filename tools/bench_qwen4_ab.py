#!/usr/bin/env python3
"""Self-contained Qwen4-35B-A3B + DFlash2 benchmark & A/B verification suite for Apple Silicon.

Runs a reproducible end-to-end evaluation with zero external prompt fixtures:
1. Hardware & environment capture (chip, GPU cores, RAM, macOS, power, swap, git rev).
2. Raw `nano bench` prefill & M=1 decode scaling (`64+128`, `2048+128`, `4096+64`, `8192+0`).
3. 5 realistic workloads including Pi-style agentic coding turns (`pi_game`, `pi_edit`,
   `pi_agent_repo`, `coding_2k`, `prose`) across raw M=1 and DFlash2 verify caps (`v4`, `v6`, `v8`),
   checking exact greedy token parity and repeat determinism.
4. M=2/4/6/8 vs M=1 FP32 logit parity audit.
5. Wave 21 lossless KV + GDN + DFlash2 cartridge flush/reload latency and bit-exact parity.

Optional `--compare-ref <git-ref>` (e.g. `upstream/main` or `17d0673`) or `--stock-bin` runs
an apples-to-apples A/B comparison against stock nanoattention in a clean temporary worktree.

Examples:
    # Benchmark current checkout (builds zig-out/bin/nano if needed):
    python3 tools/bench_qwen4_ab.py \\
      --model ~/models/qwen4-35b-a3b-4bit \\
      --draft ~/models/qwen4-35b-a3b-dflash2

    # Full apples-to-apples A/B vs upstream/main:
    python3 tools/bench_qwen4_ab.py \\
      --model ~/models/qwen4-35b-a3b-4bit \\
      --draft ~/models/qwen4-35b-a3b-dflash2 \\
      --compare-ref upstream/main

    # Fast ~2-minute sanity check:
    python3 tools/bench_qwen4_ab.py \\
      --model ~/models/qwen4-35b-a3b-4bit \\
      --draft ~/models/qwen4-35b-a3b-dflash2 \\
      --quick
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from coding_multiturn import NativeSession, load_tokenizer  # noqa: E402


# ---------------------------------------------------------------------------
# Self-contained, sanitized Pi-style agentic coding & prose prompt fixtures
# ---------------------------------------------------------------------------

PI_SYSTEM_PROMPT = """You are an expert coding assistant operating inside pi, a coding agent harness. You help users by reading files, executing commands, editing code, and writing new files.

<tools>
- read: Read file contents with optional line offset and limit
- bash: Execute shell commands (rg, git, tests, build commands)
- edit: Make precise file edits with exact text replacement, supporting multiple disjoint edits in one call
- write: Create or overwrite files
- grep: Search repository files with regex patterns
- find: Find files matching glob patterns
- git_diff: Inspect staged or unstaged git diffs
- run_tests: Execute project test suites with structured failure reporting
</tools>

<rules>
- Use read to examine files before editing them.
- Use edit for surgical changes (oldText must match file contents verbatim).
- Batch multiple disjoint edits to the same file into a single edit call.
- Run targeted unit tests after edits and report exact measured results.
- Never fabricate command outputs, file paths, or benchmark numbers.
- Keep diffs minimal, clean, deterministic, and well-documented.
- Avoid unnecessary refactoring outside the requested task scope.
</rules>

<docs>
Coding agent harness documentation (consult only when asked about harness internals):
- Core overview: /opt/pi/agent/README.md
- Tool protocol & streaming spec: /opt/pi/agent/docs/tools.md
- Session & prompt caching architecture: /opt/pi/agent/docs/sessions.md
- Extension & skill authoring guide: /opt/pi/agent/docs/extensions.md
- Keyboard shortcuts & TUI layout: /opt/pi/agent/docs/tui.md
</docs>

<skills>
Available workspace skills (load with read when relevant):
- perf-profiling: Systematic GPU/CPU profiling, roofline analysis, and regression verification.
- git-hygiene: Clean commits, rebasing, and branch verification.
- test-debugging: Isolating flaky or nondeterministic test failures with minimal reproductions.
</skills>

<workspace_notes>
Project guidelines for /workspace/project:
1. All numerical kernels must preserve FP32 accumulation precision and exact repeat determinism.
2. Public APIs must validate inputs, avoid panics on malformed requests, and return clear error codes.
3. Prefer zero-allocation hot paths, explicit lifetimes, and bounded memory usage.
4. Benchmarks must record hardware configuration, warmup runs, and exact parity against reference outputs.
5. Keep serialization formats versioned with magic headers and atomic temp-file renames.
</workspace_notes>

<cwd>
/workspace/project
</cwd>
"""

PI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read the contents of a file, optionally bounded by offset and limit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read"},
                    "offset": {"type": "integer", "description": "1-indexed start line"},
                    "limit": {"type": "integer", "description": "Maximum lines to return"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the workspace and return stdout/stderr and exit code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace exact text spans in an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "oldText": {"type": "string"},
                                "newText": {"type": "string"},
                            },
                            "required": ["oldText", "newText"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or overwrite a file with the specified content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search workspace files for a regular expression pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "glob": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find",
            "description": "List files matching a glob pattern under a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Return the unified git diff for the workspace or a specific path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "staged": {"type": "boolean"},
                    "path": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run unit or integration tests and return pass/fail counts and failure tracebacks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Test file, module, or filter expression"},
                    "verbose": {"type": "boolean"},
                },
            },
        },
    },
]

PI_ASSISTANT_GAME = """Here's a compact terminal number-guessing game in Python:

```python
import random


def main():
    print("=== GUESS THE NUMBER ===")
    print("I'm thinking of a number between 1 and 100...")

    secret = random.randint(1, 100)
    attempts = 0
    max_attempts = 7

    while attempts < max_attempts:
        try:
            guess = int(input(f"Attempt {attempts + 1}/{max_attempts} - your guess: "))
        except ValueError:
            print("Please enter a valid integer.")
            continue

        attempts += 1
        if guess == secret:
            print(f"Correct! You got it in {attempts} attempt(s).")
            return
        elif guess < secret:
            print("Too low!")
        else:
            print("Too high!")

    print(f"Out of attempts! The number was {secret}.")


if __name__ == "__main__":
    main()
```
"""

# Realistic multi-file context snippet for ~3.8K-token agentic debugging & ~2K structured coding
RING_CACHE_CODE = """# src/cache/lru_cartridge.py
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple


class CartridgeEntry:
    def __init__(self, key: str, tokens: List[int], path: Path, size_bytes: int, last_used: float):
        self.key = key
        self.tokens = tokens
        self.path = path
        self.size_bytes = size_bytes
        self.last_used = last_used


class CartridgeStore:
    \"\"\"Persistent LRU prefix cache for serialized KV + recurrent state snapshots.\"\"\"

    def __init__(self, cache_dir: Path, max_bytes: int, min_tokens: int = 256):
        self.cache_dir = Path(cache_dir)
        self.max_bytes = max(0, int(max_bytes))
        self.min_tokens = max(1, int(min_tokens))
        self.entries: Dict[str, CartridgeEntry] = {}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._load_index()

    def _index_path(self) -> Path:
        return self.cache_dir / "index.json"

    def _key_for(self, tokens: List[int]) -> str:
        h = hashlib.blake2b(digest_size=12)
        for t in tokens:
            h.update(int(t).to_bytes(4, "little", signed=False))
        return h.hexdigest()

    def _load_index(self) -> None:
        idx = self._index_path()
        if not idx.exists():
            return
        try:
            raw = json.loads(idx.read_text(encoding="utf-8"))
        except Exception:
            return
        for item in raw.get("entries", []):
            p = Path(item["path"])
            if not p.exists():
                continue
            key = item["key"]
            self.entries[key] = CartridgeEntry(
                key=key,
                tokens=list(item["tokens"]),
                path=p,
                size_bytes=int(item["size_bytes"]),
                last_used=float(item.get("last_used", 0.0)),
            )

    def _save_index(self) -> None:
        payload = {
            "version": 1,
            "entries": [
                {
                    "key": e.key,
                    "tokens": e.tokens,
                    "path": str(e.path),
                    "size_bytes": e.size_bytes,
                    "last_used": e.last_used,
                }
                for e in self.entries.values()
            ],
        }
        tmp = self._index_path().with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, self._index_path())

    def find_longest_prefix(self, tokens: List[int]) -> Optional[CartridgeEntry]:
        best: Optional[CartridgeEntry] = None
        best_len = 0
        for e in self.entries.values():
            n = len(e.tokens)
            # BUG 1: allows n == len(tokens) which leaves 0 suffix tokens for prefill!
            if n <= len(tokens) and n > best_len and tokens[:n] == e.tokens:
                if e.path.exists():
                    best = e
                    best_len = n
        if best is not None:
            best.last_used = time.time()
        return best

    def register(self, tokens: List[int], path: Path, pinned_key: Optional[str] = None) -> CartridgeEntry:
        key = self._key_for(tokens)
        sidecar = path.with_suffix(path.suffix + ".df2")
        size = path.stat().st_size + (sidecar.stat().st_size if sidecar.exists() else 0)
        entry = CartridgeEntry(key=key, tokens=list(tokens), path=path, size_bytes=size, last_used=time.time())
        self.entries[key] = entry
        self._evict(keep={key, pinned_key} - {None})
        self._save_index()
        return entry

    def _evict(self, keep: set) -> None:
        total = sum(e.size_bytes for e in self.entries.values())
        if total <= self.max_bytes:
            return
        victims = sorted(
            (e for k, e in self.entries.items() if k not in keep),
            key=lambda e: e.last_used,
        )
        for v in victims:
            if total <= self.max_bytes:
                break
            self.entries.pop(v.key, None)
            # BUG 2: forgets to unlink the .df2 sidecar file when evicting!
            try:
                v.path.unlink(missing_ok=True)
            except OSError:
                pass
            total -= v.size_bytes
"""

REPO_CONTEXT_FILLER = "\n".join(
    f"# Spec rule {i:02d}: Cartridge files store versioned little-endian FP32 tensors with atomic temp-file rename "
    f"and sidecar verification; prefix lookup must require strict prefix length (< len(prompt)) when decoding >= 1 token "
    f"so the engine always executes a final forward pass for logits and maintains exact cache_after invariants."
    for i in range(28)
)


def build_workloads(tok, quick: bool = False) -> dict[str, tuple[list[int], int]]:
    """Construct 5 self-contained workloads covering Pi agentic coding, structured code, and prose."""
    # Pad system prompt naturally with realistic coding-agent reference notes so Pi turns match ~3.5K-3.8K tokens
    pi_sys_full = PI_SYSTEM_PROMPT + "\n<reference_invariants>\n" + REPO_CONTEXT_FILLER + "\n</reference_invariants>\n"

    msgs_game = [
        {"role": "system", "content": pi_sys_full},
        {"role": "user", "content": "Can you write me a Python script that is a fun terminal game? Just put it in your response, not as a file."},
    ]
    t_game = tok.encode(
        tok.apply_chat_template(msgs_game, tools=PI_TOOLS, tokenize=False, add_generation_prompt=True, reasoning_effort="high"),
        add_special_tokens=False,
    )

    msgs_edit = msgs_game + [
        {"role": "assistant", "content": PI_ASSISTANT_GAME},
        {
            "role": "user",
            "content": (
                "Refactor that game to add difficulty levels (easy/medium/hard), a persistent high-score JSON file "
                "using atomic writes, and clean argparse CLI flags. Output the full updated Python script."
            ),
        },
    ]
    t_edit = tok.encode(
        tok.apply_chat_template(msgs_edit, tools=PI_TOOLS, tokenize=False, add_generation_prompt=True, reasoning_effort="low"),
        add_special_tokens=False,
    )

    msgs_agent = [
        {"role": "system", "content": pi_sys_full},
        {"role": "user", "content": "Please inspect src/cache/lru_cartridge.py and check why tests are failing on exact-prefix reuse and disk leak during eviction."},
        {
            "role": "assistant",
            "content": "I'll read `src/cache/lru_cartridge.py` and run the cache unit tests.",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "src/cache/lru_cartridge.py"}}},
                {"id": "call_2", "type": "function", "function": {"name": "run_tests", "arguments": {"target": "tests/test_lru_cartridge.py"}}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "read", "content": RING_CACHE_CODE},
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "name": "run_tests",
            "content": (
                "FAILED tests/test_lru_cartridge.py::test_strict_prefix_leaves_suffix - AssertionError: expected len(reused) < len(prompt)\n"
                "FAILED tests/test_lru_cartridge.py::test_eviction_removes_df2_sidecar - AssertionError: orphaned .df2 file remained on disk\n"
                "2 failed, 6 passed in 0.14s"
            ),
        },
        {
            "role": "user",
            "content": "Explain both root causes concisely and provide the complete fixed `CartridgeStore` class in Python.",
        },
    ]
    t_agent = tok.encode(
        tok.apply_chat_template(msgs_agent, tools=PI_TOOLS, tokenize=False, add_generation_prompt=True, reasoning_effort="low"),
        add_special_tokens=False,
    )

    # Structured ~2K-token coding prompt (reasoning off -> high-acceptance code generation)
    code_modules = "\n\n".join(
        f"class RingSlot{i:02d}:\n"
        f"    \"\"\"Fixed-size ring slot {i} storing sequence offset, token count, and CRC32 metadata.\"\"\"\n"
        f"    def __init__(self, slot_id: int = {i}, capacity: int = 2048):\n"
        f"        self.slot_id = slot_id\n"
        f"        self.capacity = capacity\n"
        f"        self.head = 0\n"
        f"        self.count = 0\n"
        f"    def advance(self, n: int) -> int:\n"
        f"        self.head = (self.head + n) % self.capacity\n"
        f"        self.count = min(self.capacity, self.count + n)\n"
        f"        return self.head"
        for i in range(8)
    )
    msgs_coding = [
        {"role": "system", "content": "You are a concise, precise Python systems engineer. Output clean, runnable Python code."},
        {
            "role": "user",
            "content": (
                "Given the reference cartridge store and ring slot helpers below, write a clean, self-contained Python "
                "module implementing `FixedRingBuffer` and `LRUCacheIndex` with atomic JSON persistence, strict prefix "
                "matching, sidecar cleanup on eviction, and 4 unit tests using `assert`.\n\n"
                + RING_CACHE_CODE
                + "\n\n"
                + code_modules
            ),
        },
    ]
    t_coding = tok.encode(
        tok.apply_chat_template(msgs_coding, tokenize=False, add_generation_prompt=True, reasoning_effort="off"),
        add_special_tokens=False,
    )

    msgs_prose = [
        {
            "role": "user",
            "content": (
                "Explain in detail how to diagnose high disk I/O wait on a Linux production server, including which "
                "tools to run first, how to interpret iostat/iotop/pidstat, and common root causes."
            ),
        }
    ]
    t_prose = tok.encode(
        tok.apply_chat_template(msgs_prose, tokenize=False, add_generation_prompt=True, reasoning_effort="low"),
        add_special_tokens=False,
    )

    # Matches the live "LRU cache in Python" coding showcase benchmark (~750 tokens, high AL)
    msgs_lru = [
        {
            "role": "user",
            "content": (
                "Write a clean, well-documented LRU cache in Python from scratch using a doubly linked list and "
                "hash map (no OrderedDict), supporting get, put, O(1) eviction, and a short usage example."
            ),
        }
    ]
    t_lru = tok.encode(
        tok.apply_chat_template(msgs_lru, tokenize=False, add_generation_prompt=True, reasoning_effort="off"),
        add_special_tokens=False,
    )

    if quick:
        return {
            "lru_python": (t_lru, 128),
            "pi_game": (t_game, 128),
            "pi_edit": (t_edit, 128),
            "pi_agent_repo": (t_agent, 128),
            "coding_2k": (t_coding, 128),
            "prose": (t_prose, 128),
        }
    return {
        "lru_python": (t_lru, 768),
        "pi_game": (t_game, 384),
        "pi_edit": (t_edit, 512),
        "pi_agent_repo": (t_agent, 384),
        "coding_2k": (t_coding, 256),
        "prose": (t_prose, 256),
    }


def build_context_sweep_prompts(tok, lengths: list[int], gen_tokens: int) -> dict[str, tuple[list[int], int]]:
    """Build exact-length 1K -> 32K coding context prompts for like-for-like long-context DFlash2 scaling."""
    base_unit = RING_CACHE_CODE + "\n\n"
    unit_ids = tok.encode(base_unit, add_special_tokens=False)
    head_ids = tok.encode(
        "<|im_start|>system\nYou are an expert Python engineer.<|im_end|>\n<|im_start|>user\n"
        "Review the repository snapshot below and implement a clean, thread-safe LRU cache with TTL expiration "
        "and unit tests.\n\n",
        add_special_tokens=False,
    )
    tail_ids = tok.encode(
        "\n\nNow write the complete, runnable Python implementation.<|im_end|>\n<|im_start|>assistant\n<think></think>",
        add_special_tokens=False,
    )
    out: dict[str, tuple[list[int], int]] = {}
    for target_len in lengths:
        body_need = max(0, target_len - len(head_ids) - len(tail_ids))
        reps = (body_need + len(unit_ids) - 1) // len(unit_ids)
        body = (unit_ids * max(1, reps))[:body_need]
        ids = head_ids + body + tail_ids
        label = f"{target_len // 1024}K" if target_len % 1024 == 0 else str(target_len)
        out[label] = (ids, gen_tokens)
    return out


# ---------------------------------------------------------------------------
# Hardware & environment helpers
# ---------------------------------------------------------------------------

def _cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def collect_hardware_info() -> dict[str, str]:
    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "chip": _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "cpu_cores": _cmd_out(["sysctl", "-n", "hw.ncpu"]),
        "ram_gib": "unknown",
        "gpu_cores": "unknown",
        "macos_version": _cmd_out(["sw_vers", "-productVersion"]),
        "macos_build": _cmd_out(["sw_vers", "-buildVersion"]),
        "power": _cmd_out(["pmset", "-g", "batt"]).replace("\n", " | "),
        "swap": _cmd_out(["sysctl", "-n", "vm.swapusage"]),
        "git_head": _cmd_out(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"]),
        "git_branch": _cmd_out(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"]),
    }
    mem_bytes = _cmd_out(["sysctl", "-n", "hw.memsize"])
    if mem_bytes.isdigit():
        info["ram_gib"] = f"{int(mem_bytes) / (1024 ** 3):.0f} GiB"
    disp = _cmd_out(["system_profiler", "SPDisplaysDataType"])
    for line in disp.splitlines():
        if "Total Number of Cores:" in line:
            info["gpu_cores"] = line.split(":", 1)[1].strip()
            break
    return info


def find_zig(zig_arg: str | None) -> str:
    if zig_arg:
        return zig_arg
    found = shutil.which("zig")
    if found:
        return found
    for candidate in sorted(ROOT.parent.glob("tools-local/zig-*/zig")):
        if candidate.is_file():
            return str(candidate)
    raise SystemExit("zig not found on PATH; pass --zig /path/to/zig (Zig >= 0.17.0 required)")


def build_nano(repo_dir: Path, zig_bin: str, out_bin: Path, allow_patch_skip_proofs: bool = False) -> Path:
    cmd = [zig_bin, "build", "nano", "-Doptimize=ReleaseFast"]
    bzig = (repo_dir / "build.zig").read_text(encoding="utf-8")
    if "skip-proofs" in bzig:
        cmd.append("-Dskip-proofs=true")
    elif allow_patch_skip_proofs and not shutil.which("lake"):
        # Stock upstream refs without -Dskip-proofs require Lean `lake` unless patched in the temp worktree
        patched = bzig.replace("nano.step.dependOn(&proofs.step);", "// skipped proofs in temp benchmark worktree")
        (repo_dir / "build.zig").write_text(patched, encoding="utf-8")
    print(f"[build] {' '.join(cmd)} (cwd={repo_dir})", flush=True)
    subprocess.run(cmd, cwd=repo_dir, check=True)
    built = repo_dir / "zig-out/bin/nano"
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    if built.resolve() != out_bin.resolve():
        shutil.copy2(built, out_bin)
    return out_bin


def build_ref_binary(ref: str, zig_bin: str, out_bin: Path) -> Path:
    wt = Path(tempfile.mkdtemp(prefix="nano-ab-wt-"))
    try:
        subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", str(wt), ref], check=True)
        return build_nano(wt, zig_bin, out_bin, allow_patch_skip_proofs=True)
    finally:
        subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(wt)], check=False)
        shutil.rmtree(wt, ignore_errors=True)


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------

def base_env(is_fork: bool, verify_max: int | None = None, dcut: bool | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    env.pop("DYLD_INSERT_LIBRARIES", None)
    if is_fork:
        env["NANO_ALIGN_MOE"] = "0"
    else:
        env.pop("NANO_ALIGN_MOE", None)
    if verify_max is not None:
        env["NANO_DFLASH_VERIFY_MAX"] = str(verify_max)
    else:
        env.pop("NANO_DFLASH_VERIFY_MAX", None)
    if dcut is not None:
        env["NANO_DFLASH_DCUT"] = "1" if dcut else "0"
    else:
        env.pop("NANO_DFLASH_DCUT", None)
    return env


def run_raw_bench(
    binary: Path,
    model_dir: Path,
    knobs: Path | None,
    is_fork: bool,
    prompt_n: int,
    decode_n: int,
    context: int,
    repeats: int,
) -> dict:
    cmd = [
        str(binary),
        "bench",
        str(model_dir),
        "--context",
        str(context),
        "--prompt-tokens",
        str(prompt_n),
        "--decode-tokens",
        str(decode_n),
        "--repeats",
        str(repeats),
        "--decode-mode",
        "greedy",
    ]
    if knobs is not None:
        cmd.extend(["--knobs", str(knobs)])
    proc = subprocess.run(cmd, env=base_env(is_fork), capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    return {
        "prompt": prompt_n,
        "decode": decode_n,
        "pf_tps": round(float(data.get("prefill_tokens_per_second", 0.0)), 2),
        "dec_tps": round(float(data.get("decode_tokens_per_second", 0.0)), 2),
        "dispatches_per_tok": round(float(data.get("dispatches_per_decode_token", 0.0)), 1),
    }


def run_workload_suite(
    label: str,
    binary: Path,
    model_dir: Path,
    draft_dir: Path | None,
    knobs: Path | None,
    is_fork: bool,
    workloads: dict[str, tuple[list[int], int]],
    verify_max: int | None,
    dcut: bool | None,
    context: int,
    repeats: int,
    raw_ref: dict[str, list[int]] | None,
) -> tuple[dict, dict[str, list[int]]]:
    old_env = dict(os.environ)
    try:
        os.environ.clear()
        os.environ.update(base_env(is_fork, verify_max=verify_max, dcut=dcut))
        cmd = [str(binary), "session", str(model_dir), "--context", str(context)]
        if knobs is not None:
            cmd.extend(["--knobs", str(knobs)])
        if draft_dir is not None:
            cmd.extend(["--draft", str(draft_dir)])

        out_tokens: dict[str, list[int]] = {}
        summary = {"label": label, "verify_max": verify_max, "dcut": dcut, "tasks": {}}
        with NativeSession(cmd, timeout=300) as sess:
            # Warmup Metal compilation & caches
            warm_ids = next(iter(workloads.values()))[0][:32]
            sess.request(dict(id=0, tokens=warm_ids, max_tokens=8, reset=True))
            rid = 1
            dec_vals = []
            for name, (pids, max_tok) in workloads.items():
                pf_list, dec_list, step_list, ms_step_list = [], [], [], []
                runs_tokens = []
                for _ in range(repeats):
                    r = sess.request(dict(id=rid, tokens=pids, max_tokens=max_tok, reset=True))
                    rid += 1
                    gen = list(r["tokens"])
                    runs_tokens.append(gen)
                    ps = float(r.get("prefill_seconds", 0.0))
                    ds = float(r.get("decode_seconds", 0.0))
                    batches = int(r.get("speculative_batches", 0)) or len(gen)
                    if ps > 0:
                        pf_list.append(len(pids) / ps)
                    if ds > 0:
                        dec_list.append(len(gen) / ds)
                    if batches > 0:
                        step_list.append(len(gen) / batches)
                        if ds > 0:
                            ms_step_list.append((ds * 1000.0) / batches)

                gen0 = runs_tokens[0]
                out_tokens[name] = gen0
                repeat_exact = all(t == gen0 for t in runs_tokens[1:])
                if raw_ref is None:
                    exact_cnt = len(gen0)
                    total_cnt = len(gen0)
                    prefix_cnt = len(gen0)
                else:
                    ref = raw_ref[name]
                    total_cnt = len(ref)
                    exact_cnt = sum(1 for a, b in zip(ref, gen0) if a == b)
                    prefix_cnt = 0
                    for a, b in zip(ref, gen0):
                        if a == b:
                            prefix_cnt += 1
                        else:
                            break
                med_dec = round(statistics.median(dec_list), 2) if dec_list else 0.0
                dec_vals.append(med_dec)
                summary["tasks"][name] = {
                    "prompt_tokens": len(pids),
                    "gen_tokens": len(gen0),
                    "pf_tps": round(statistics.median(pf_list), 1) if pf_list else 0.0,
                    "dec_tps": med_dec,
                    "tok_step": round(statistics.median(step_list), 2) if step_list else 1.0,
                    "ms_step": round(statistics.median(ms_step_list), 2) if ms_step_list else 0.0,
                    "parity": f"{exact_cnt}/{total_cnt}",
                    "exact_prefix": prefix_cnt,
                    "repeat_exact": repeat_exact,
                }
            summary["geomean_dec"] = round(math.exp(sum(math.log(max(v, 1e-6)) for v in dec_vals) / len(dec_vals)), 2)
            pi_keys = [k for k in ("pi_game", "pi_edit", "pi_agent_repo") if k in summary["tasks"]]
            if pi_keys:
                summary["pi3_geomean"] = round(
                    math.exp(sum(math.log(max(summary["tasks"][k]["dec_tps"], 1e-6)) for k in pi_keys) / len(pi_keys)), 2
                )
        return summary, out_tokens
    finally:
        os.environ.clear()
        os.environ.update(old_env)


def run_verify_logit_check(
    binary: Path,
    model_dir: Path,
    knobs: Path,
    prompt_ids: list[int],
    is_fork: bool,
) -> dict[str, dict]:
    """Compare M=2, 4, 6, 8 batched verify logits against sequential M=1 logits."""
    old_env = dict(os.environ)
    try:
        os.environ.clear()
        os.environ.update(base_env(is_fork))
        test_p = prompt_ids[:512]
        extra = prompt_ids[512:520]
        out: dict[str, dict] = {}
        with NativeSession([str(binary), "session", str(model_dir), "--context", "2048", "--knobs", str(knobs)], timeout=240) as s:
            rid = 0
            s.request(dict(id=rid, tokens=test_p, max_tokens=0, reset=True, return_logits=False))
            rid += 1
            for i, t in enumerate(extra):
                r = s.request(dict(id=rid, tokens=[t], max_tokens=0, reset=False, return_logits=(i == 7)))
                rid += 1
            m1_last = np.asarray(r["final_logits"], np.float32)

            for m_len in (2, 4, 6, 8):
                s.request(dict(id=rid, tokens=test_p, max_tokens=0, reset=True, return_logits=False))
                rid += 1
                for t in extra[: 8 - m_len]:
                    s.request(dict(id=rid, tokens=[t], max_tokens=0, reset=False, return_logits=False))
                    rid += 1
                rb = s.request(dict(id=rid, tokens=extra[8 - m_len :], max_tokens=0, reset=False, return_logits=True))
                rid += 1
                mb_last = np.asarray(rb["final_logits"], np.float32)
                diff = np.abs(m1_last - mb_last)
                cos = float(np.dot(m1_last, mb_last) / (np.linalg.norm(m1_last) * np.linalg.norm(mb_last)))
                out[f"M={m_len}"] = {
                    "max_abs": round(float(diff.max()), 6),
                    "mean_abs": round(float(diff.mean()), 6),
                    "cos": round(cos, 9),
                    "argmax_eq": int(m1_last.argmax()) == int(mb_last.argmax()),
                }
        return out
    finally:
        os.environ.clear()
        os.environ.update(old_env)


def run_cartridge_check(
    binary: Path,
    model_dir: Path,
    draft_dir: Path | None,
    knobs: Path,
    prompt_ids: list[int],
    clobber_ids: list[int],
) -> dict:
    """Verify Wave 21 save-only flush, GPU clobber, reload timing, and 0.0 bit-exact parity."""
    old_env = dict(os.environ)
    tmp_dir = Path(tempfile.mkdtemp(prefix="nano-cart-"))
    try:
        os.environ.clear()
        os.environ.update(base_env(is_fork=True, verify_max=8, dcut=True))
        cart_path = tmp_dir / "state.nkv"
        # Save everything up to the last 8 tokens (right before assistant generation) so continuation generates a full 48 tokens
        ctx_prompt = prompt_ids[:-8]
        follow_ids = prompt_ids[-8:]
        cmd = [str(binary), "session", str(model_dir), "--context", str(max(4096, len(prompt_ids) + 256)), "--knobs", str(knobs)]
        if draft_dir is not None:
            cmd.extend(["--draft", str(draft_dir)])
        with NativeSession(cmd, timeout=240) as s:
            # 1. Prefill 1800 tokens and save-only flush
            s.request(dict(id=0, tokens=ctx_prompt, max_tokens=0, reset=True, return_logits=False))
            t0 = time.perf_counter()
            r_flush = s.request(dict(id=1, tokens=[], max_tokens=0, reset=False, kv_out=str(cart_path), kv_dtype="f32"))
            flush_ms = (time.perf_counter() - t0) * 1000.0
            assert r_flush.get("cache_after") == len(ctx_prompt)

            # 2. Baseline continuation without reload
            r_base = s.request(dict(id=2, tokens=follow_ids, max_tokens=48, reset=False, return_logits=True))
            base_logits = np.asarray(r_base["final_logits"], np.float32)

            # 3. Clobber GPU with unrelated prompt + decode
            s.request(dict(id=3, tokens=clobber_ids[:512], max_tokens=24, reset=True, return_logits=False))

            # 4. Reload cartridge and run identical continuation
            t1 = time.perf_counter()
            r_rel = s.request(
                dict(id=4, tokens=follow_ids, max_tokens=48, reset=False, kv_in=str(cart_path), return_logits=True)
            )
            reload_wall_ms = (time.perf_counter() - t1) * 1000.0
            rel_logits = np.asarray(r_rel["final_logits"], np.float32)

            df2_path = Path(str(cart_path) + ".df2")
            target_mb = cart_path.stat().st_size / (1024 ** 2)
            df2_mb = (df2_path.stat().st_size / (1024 ** 2)) if df2_path.exists() else 0.0
            max_abs = float(np.max(np.abs(base_logits - rel_logits)))
            return {
                "saved_tokens": len(ctx_prompt),
                "target_mib": round(target_mb, 2),
                "dflash2_mib": round(df2_mb, 2),
                "total_mib": round(target_mb + df2_mb, 2),
                "flush_ms": round(flush_ms, 2),
                "reload_prefill_ms": round(float(r_rel.get("prefill_seconds", 0.0)) * 1000.0, 2),
                "reload_wall_ms": round(reload_wall_ms, 2),
                "logit_max_abs": max_abs,
                "tokens_exact": f"{sum(1 for a, b in zip(r_base['tokens'], r_rel['tokens']) if a == b)}/{len(r_base['tokens'])}",
                "trajectory_equal": (
                    r_base.get("speculative_batches") == r_rel.get("speculative_batches")
                    and r_base.get("speculative_accepted") == r_rel.get("speculative_accepted")
                    and r_base.get("speculative_proposed") == r_rel.get("speculative_proposed")
                ),
            }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        os.environ.clear()
        os.environ.update(old_env)


# ---------------------------------------------------------------------------
# Markdown report formatter
# ---------------------------------------------------------------------------

def render_markdown(report: dict) -> str:
    hw = report["hardware"]
    lines = [
        "# nanoattention Qwen4-35B-A3B + DFlash2 Benchmark Report",
        "",
        "## Hardware & Build",
        "| Item | Value |",
        "|---|---|",
        f"| Chip | {hw['chip']} |",
        f"| GPU / CPU Cores | {hw['gpu_cores']} / {hw['cpu_cores']} |",
        f"| RAM | {hw['ram_gib']} |",
        f"| macOS | {hw['macos_version']} ({hw['macos_build']}) |",
        f"| Branch / Commit | `{hw['git_branch']}` @ `{hw['git_head']}` |",
        f"| Power | {hw['power']} |",
        f"| Swap | {hw['swap']} |",
        f"| Fork Knobs | {hw.get('fork_knobs_mode', 'default')} |",
        "",
    ]

    if report.get("raw_bench"):
        has_stock = "stock" in report["raw_bench"]
        lines.append("## 1. Raw `nano bench` Prefill & M=1 Decode")
        if has_stock:
            lines.append("| Case | Stock Prefill | Fork Prefill | Stock Decode | Fork Decode | Decode Gain |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for f_row, s_row in zip(report["raw_bench"]["fork"], report["raw_bench"]["stock"]):
                case = f"{f_row['prompt']}+{f_row['decode']}"
                if f_row["decode"] > 0 and s_row["dec_tps"] > 0:
                    gain = f"**{f_row['dec_tps'] / s_row['dec_tps']:.2f}x**"
                    sd, fd = f"{s_row['dec_tps']:.2f}", f"**{f_row['dec_tps']:.2f}**"
                else:
                    gain, sd, fd = "—", "—", "—"
                lines.append(f"| `{case}` | {s_row['pf_tps']:.2f} | **{f_row['pf_tps']:.2f}** | {sd} | {fd} | {gain} |")
        else:
            lines.append("| Case | Fork Prefill (tok/s) | Fork Decode (tok/s) | Dispatches/tok |")
            lines.append("|---|---:|---:|---:|")
            for f_row in report["raw_bench"]["fork"]:
                case = f"{f_row['prompt']}+{f_row['decode']}"
                fd = f"**{f_row['dec_tps']:.2f}**" if f_row["decode"] > 0 else "—"
                lines.append(f"| `{case}` | **{f_row['pf_tps']:.2f}** | {fd} | {f_row['dispatches_per_tok']} |")
        lines.append("")

    if report.get("context_sweep"):
        lines.append("## 2. Long-Context Scaling (`1K -> 32K`): Prefill, DFlash2 Decode, `ms/step` & Parity")
        ctx_keys = list(report["context_sweep"][0]["tasks"].keys())
        lines.append("| Config | Context | Prefill (tok/s) | Decode (tok/s) | `ms/step` | AL (`tok/step`) | Greedy Parity |")
        lines.append("|---|---|---:|---:|---:|---:|---|")
        for row in report["context_sweep"]:
            for ck in ctx_keys:
                t = row["tasks"][ck]
                rep_flag = "" if t["repeat_exact"] else " !NONDET"
                lines.append(
                    f"| `{row['label']}` | `{ck}` | **{t['pf_tps']:.1f}** | **{t['dec_tps']:.2f}** | "
                    f"{t['ms_step']:.2f} | {t['tok_step']:.2f} | `{t['parity']}`{rep_flag} |"
                )
        lines.append("")

    if report.get("workloads"):
        lines.append("## 3. Agentic Pi Coding, Live LRU Python, Structured Code & Prose")
        task_names = list(report["workloads"][0]["tasks"].keys())
        header = "| Config | Geomean | Pi-3 Geomean | Peak Decode | " + " | ".join(task_names) + " |"
        sep = "|---|---:|---:|---:|" + "|".join(["---"] * len(task_names)) + "|"
        lines.extend([header, sep])
        for row in report["workloads"]:
            cells = []
            peak_dec = 0.0
            for tn in task_names:
                t = row["tasks"][tn]
                peak_dec = max(peak_dec, t["dec_tps"])
                rep_flag = "" if t["repeat_exact"] else " !NONDET"
                cells.append(f"{t['dec_tps']:.2f} ({t['ms_step']:.1f}ms, AL {t['tok_step']:.2f}, {t['parity']}{rep_flag})")
            lines.append(
                f"| `{row['label']}` | **{row['geomean_dec']:.2f}** | **{row.get('pi3_geomean', 0.0):.2f}** | **{peak_dec:.2f}** | "
                + " | ".join(cells)
                + " |"
            )
        lines.append("")

    if report.get("verify_logits"):
        lines.append("## 4. Batched Verify (`M=2..8`) vs Sequential `M=1` FP32 Logit Audit")
        lines.append("| Batch | `max_abs` | `mean_abs` | Cosine | Argmax Match |")
        lines.append("|---|---:|---:|---:|---|")
        for k, v in report["verify_logits"].items():
            lines.append(f"| `{k}` | `{v['max_abs']:.6f}` | `{v['mean_abs']:.6f}` | `{v['cos']:.9f}` | `{v['argmax_eq']}` |")
        lines.append("")

    if report.get("cartridge"):
        c = report["cartridge"]
        lines.extend([
            "## 5. Wave 21 KV + GDN + DFlash2 Cartridge Swap",
            "| Metric | Result |",
            "|---|---|",
            f"| Saved Tokens | {c['saved_tokens']} |",
            f"| Cartridge Size | {c['target_mib']} MiB target + {c['dflash2_mib']} MiB DFlash2 = **{c['total_mib']} MiB** |",
            f"| Save-Only Flush | **{c['flush_ms']:.2f} ms** |",
            f"| Reload + Continuation Prefill | **{c['reload_prefill_ms']:.2f} ms** (total wall {c['reload_wall_ms']:.2f} ms) |",
            f"| Logit `max_abs` After Clobber | **`{c['logit_max_abs']:.2e}`** |",
            f"| Exact Token Parity | **`{c['tokens_exact']}`** |",
            f"| DFlash2 Trajectory Equal | **`{c['trajectory_equal']}`** |",
            "",
        ])

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="Path to Qwen4-35B-A3B-4bit checkpoint directory")
    parser.add_argument("--draft", type=Path, default=None, help="Path to Qwen4-35B-A3B-Dflash2 directory (optional)")
    parser.add_argument("--knobs", type=Path, default=None, help="Fork knobs JSON (default: auto-select m1_max_dflash_knobs.json on <=40 GPU cores, built-in qwen4 on >40 cores)")
    parser.add_argument("--no-knobs", action="store_true", help="Opt out of m1_max_dflash_knobs.json and use built-in qwen4 preset + uncapped DFlash2")
    parser.add_argument("--zig", type=str, default=None, help="Path to zig binary (default: zig on PATH)")
    parser.add_argument("--fork-bin", type=Path, default=None, help="Prebuilt fork `nano` binary (skips build)")
    parser.add_argument("--stock-bin", type=Path, default=None, help="Prebuilt stock `nano` binary for A/B comparison")
    parser.add_argument("--compare-ref", type=str, default=None, help="Git ref (e.g. upstream/main) to build & compare A/B")
    parser.add_argument("--caps", type=str, default=None, help="Comma-separated DFlash2 verify caps to sweep (default: 4,6,8 with M1 knobs; uncapped without knobs)")
    parser.add_argument("--context-lengths", type=str, default="1024,4096,8192,16384,32768", help="Comma-separated lengths for 1K->32K scaling sweep")
    parser.add_argument("--repeats", type=int, default=2, help="Measured repeats per workload (after 1 warmup)")
    parser.add_argument("--context", type=int, default=9216, help="Session/bench context length for workload suite")
    parser.add_argument("--quick", action="store_true", help="Fast sanity mode (1 repeat, cap 8, shorter gen, skip 16K/32K)")
    parser.add_argument("--skip-raw-bench", action="store_true", help="Skip raw `nano bench` length sweep")
    parser.add_argument("--skip-context-sweep", action="store_true", help="Skip 1K->32K long-context DFlash2 sweep")
    parser.add_argument("--skip-cartridge", action="store_true", help="Skip Wave 21 cartridge swap test")
    parser.add_argument("--no-caffeinate", action="store_true", help="Do not spawn macOS caffeinate during run")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to write REPORT.md and results.json")
    args = parser.parse_args()

    if args.knobs is not None and args.no_knobs:
        parser.error("--knobs and --no-knobs are mutually exclusive")

    # Fail fast before spending ~15 min on builds/raw-bench if Python runtime deps are missing.
    missing_deps = []
    for mod in ("transformers", "jinja2", "numpy"):
        try:
            __import__(mod)
        except ImportError:
            missing_deps.append(mod)
    if missing_deps:
        parser.error(
            f"missing required Python package(s): {', '.join(missing_deps)}. "
            "Install with: pip install -U huggingface_hub transformers numpy jinja2"
        )

    if args.quick:
        args.repeats = 1
        args.context_lengths = "1024,4096"

    ctx_lengths = [int(x.strip()) for x in args.context_lengths.split(",") if x.strip()]
    out_dir = args.out_dir or (Path.cwd() / f"bench-qwen4-{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    caff = None
    if not args.no_caffeinate and platform.system() == "Darwin" and shutil.which("caffeinate"):
        caff = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])

    try:
        hw = collect_hardware_info()
        gpu_cores_num = int(hw["gpu_cores"]) if str(hw.get("gpu_cores", "")).isdigit() else None
        use_m1_knobs = False
        if args.no_knobs:
            fork_raw_knobs = None
            fork_session_knobs = Path("qwen4")
            hw["fork_knobs_mode"] = "built-in `qwen4` (`--no-knobs`)"
        elif args.knobs is not None:
            fork_raw_knobs = args.knobs
            fork_session_knobs = args.knobs
            use_m1_knobs = True
            hw["fork_knobs_mode"] = f"`{args.knobs.name}` (explicit `--knobs`)"
        elif gpu_cores_num is not None and gpu_cores_num > 40:
            fork_raw_knobs = None
            fork_session_knobs = Path("qwen4")
            hw["fork_knobs_mode"] = f"built-in `qwen4` (auto: {gpu_cores_num} GPU cores > 40)"
        else:
            default_knobs = ROOT / "tools/m1_max_dflash_knobs.json"
            fork_raw_knobs = default_knobs
            fork_session_knobs = default_knobs
            use_m1_knobs = True
            cores_desc = f"{gpu_cores_num} GPU cores <= 40" if gpu_cores_num is not None else "GPU cores unknown"
            hw["fork_knobs_mode"] = f"`m1_max_dflash_knobs.json` (auto: {cores_desc})"

        if args.caps is not None:
            caps: list[int | None] = [int(x.strip()) for x in args.caps.split(",") if x.strip()]
        elif use_m1_knobs:
            caps = [8] if args.quick else [4, 6, 8]
        else:
            # Built-in qwen4 preset on >40-core Ultra or --no-knobs: test uncapped default DFlash2
            caps = [None]

        print(f"[hw] {hw['chip']} | GPU={hw['gpu_cores']} | RAM={hw['ram_gib']} | macOS {hw['macos_version']} | git {hw['git_head']}", flush=True)
        print(f"[knobs] {hw['fork_knobs_mode']} | caps={caps}", flush=True)

        zig_bin = None
        fork_bin = args.fork_bin
        if fork_bin is None:
            default_bin = ROOT / "zig-out/bin/nano"
            if default_bin.exists():
                fork_bin = default_bin
            else:
                zig_bin = find_zig(args.zig)
                fork_bin = build_nano(ROOT, zig_bin, default_bin)

        stock_bin = args.stock_bin
        if stock_bin is None and args.compare_ref:
            zig_bin = zig_bin or find_zig(args.zig)
            stock_bin = build_ref_binary(args.compare_ref, zig_bin, out_dir / "nano-stock")

        report: dict = {"hardware": hw, "raw_bench": {}, "context_sweep": [], "workloads": [], "verify_logits": None, "cartridge": None}

        # 1. Raw `nano bench` length sweep
        if not args.skip_raw_bench:
            cases = [(64, 128), (2048, 128), (4096, 64)]
            if not args.quick:
                cases.append((8192, 0))
            fork_rows = []
            for pr, dec in cases:
                ctx = max(args.context, pr + dec + 512)
                print(f"[raw-bench fork] {pr}+{dec} ...", flush=True)
                row = run_raw_bench(fork_bin, args.model, fork_raw_knobs, True, pr, dec, ctx, args.repeats)
                print(f"  -> pf={row['pf_tps']} tok/s, dec={row['dec_tps']} tok/s, disp={row['dispatches_per_tok']}", flush=True)
                fork_rows.append(row)
            report["raw_bench"]["fork"] = fork_rows

            if stock_bin is not None:
                stock_rows = []
                for pr, dec in cases:
                    ctx = max(args.context, pr + dec + 512)
                    print(f"[raw-bench stock] {pr}+{dec} ...", flush=True)
                    row = run_raw_bench(stock_bin, args.model, None, False, pr, dec, ctx, args.repeats)
                    print(f"  -> pf={row['pf_tps']} tok/s, dec={row['dec_tps']} tok/s, disp={row['dispatches_per_tok']}", flush=True)
                    stock_rows.append(row)
                report["raw_bench"]["stock"] = stock_rows

        # 2. Long-context scaling sweep (1K -> 32K): prefill, base raw M=1, DFlash2 decode, ms/step, AL, parity
        tok = load_tokenizer(args.model)
        if not args.skip_context_sweep and ctx_lengths:
            sweep_gen = 128 if args.quick else 256
            sweep_ctx = max(ctx_lengths) + sweep_gen + 256
            sweep_prompts = build_context_sweep_prompts(tok, ctx_lengths, sweep_gen)
            print("[context-sweep]", {k: (len(v[0]), v[1]) for k, v in sweep_prompts.items()}, f"ctx={sweep_ctx}", flush=True)

            print("[context-sweep] fork_raw ...", flush=True)
            f_ctx_raw, f_ctx_toks = run_workload_suite(
                "fork_raw", fork_bin, args.model, None, fork_session_knobs, True, sweep_prompts, None, None, sweep_ctx, args.repeats, None
            )
            report["context_sweep"].append(f_ctx_raw)
            if args.draft is not None:
                top_cap = None if any(c is None for c in caps) else max(c for c in caps if c is not None)
                ctx_lbl = "fork_dflash" if top_cap is None else f"fork_dflash_v{top_cap}"
                ctx_dcut = True if top_cap is not None else None
                print(f"[context-sweep] {ctx_lbl} ...", flush=True)
                f_ctx_df, _ = run_workload_suite(
                    ctx_lbl, fork_bin, args.model, args.draft, fork_session_knobs, True, sweep_prompts, top_cap, ctx_dcut, sweep_ctx, args.repeats, f_ctx_toks
                )
                report["context_sweep"].append(f_ctx_df)
            if stock_bin is not None:
                stock_knobs = Path("qwen4")
                print("[context-sweep] stock_raw ...", flush=True)
                s_ctx_raw, s_ctx_toks = run_workload_suite(
                    "stock_raw", stock_bin, args.model, None, stock_knobs, False, sweep_prompts, None, None, sweep_ctx, args.repeats, None
                )
                report["context_sweep"].append(s_ctx_raw)
                if args.draft is not None:
                    print("[context-sweep] stock_dflash ...", flush=True)
                    s_ctx_df, _ = run_workload_suite(
                        "stock_dflash", stock_bin, args.model, args.draft, stock_knobs, False, sweep_prompts, None, None, sweep_ctx, args.repeats, s_ctx_toks
                    )
                    report["context_sweep"].append(s_ctx_df)

        # 3. Realistic Pi agentic coding, live LRU Python, structured coding & prose workloads
        workloads = build_workloads(tok, quick=args.quick)
        print("[workloads]", {k: (len(v[0]), v[1]) for k, v in workloads.items()}, flush=True)

        print("[suite] fork_raw ...", flush=True)
        fork_raw_sum, fork_raw_toks = run_workload_suite(
            "fork_raw", fork_bin, args.model, None, fork_session_knobs, True, workloads, None, None, args.context, args.repeats, None
        )
        print(f"  -> gm={fork_raw_sum['geomean_dec']} pi3={fork_raw_sum.get('pi3_geomean')}", flush=True)
        report["workloads"].append(fork_raw_sum)

        if args.draft is not None:
            for cap in caps:
                lbl = "fork_dflash" if cap is None else f"fork_dflash_v{cap}"
                dcut_val = True if cap is not None else None
                print(f"[suite] {lbl} ...", flush=True)
                df_sum, _ = run_workload_suite(
                    lbl, fork_bin, args.model, args.draft, fork_session_knobs, True, workloads, cap, dcut_val, args.context, args.repeats, fork_raw_toks
                )
                print(
                    f"  -> gm={df_sum['geomean_dec']} pi3={df_sum.get('pi3_geomean')} "
                    + " ".join(f"{k}={v['parity']}" for k, v in df_sum["tasks"].items()),
                    flush=True,
                )
                report["workloads"].append(df_sum)

        if stock_bin is not None:
            print("[suite] stock_raw ...", flush=True)
            # In session mode, pass --knobs qwen4 so stock uses its tuned preset (not reference)
            stock_knobs = Path("qwen4")
            stock_raw_sum, stock_raw_toks = run_workload_suite(
                "stock_raw", stock_bin, args.model, None, stock_knobs, False, workloads, None, None, args.context, args.repeats, None
            )
            print(f"  -> gm={stock_raw_sum['geomean_dec']} pi3={stock_raw_sum.get('pi3_geomean')}", flush=True)
            report["workloads"].append(stock_raw_sum)
            if args.draft is not None:
                print("[suite] stock_dflash ...", flush=True)
                stock_df_sum, _ = run_workload_suite(
                    "stock_dflash", stock_bin, args.model, args.draft, stock_knobs, False, workloads, None, None, args.context, args.repeats, stock_raw_toks
                )
                print(f"  -> gm={stock_df_sum['geomean_dec']} pi3={stock_df_sum.get('pi3_geomean')}", flush=True)
                report["workloads"].append(stock_df_sum)

        # 3. M=2/4/6/8 vs M=1 FP32 verify logit audit
        print("[logits] M=2/4/6/8 vs M=1 ...", flush=True)
        report["verify_logits"] = run_verify_logit_check(fork_bin, args.model, fork_session_knobs, workloads["coding_2k"][0], True)
        print("  ->", {k: v["max_abs"] for k, v in report["verify_logits"].items()}, flush=True)

        # 4. Wave 21 KV + GDN + DFlash2 cartridge swap test
        if not args.skip_cartridge:
            print("[cartridge] save-only flush + clobber + reload ...", flush=True)
            report["cartridge"] = run_cartridge_check(
                fork_bin, args.model, args.draft, fork_session_knobs, workloads["coding_2k"][0], workloads["pi_game"][0]
            )
            print("  ->", report["cartridge"], flush=True)

        md = render_markdown(report)
        (out_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "REPORT.md").write_text(md, encoding="utf-8")
        print("\n" + md, flush=True)
        print(f"Saved report to {out_dir / 'REPORT.md'} and {out_dir / 'results.json'}", flush=True)
    finally:
        if caff is not None:
            caff.terminate()


if __name__ == "__main__":
    main()
