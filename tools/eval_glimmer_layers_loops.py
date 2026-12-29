#!/usr/bin/env python3
"""Climb 14 evaluation harness for Muse-Glimmer-1.5-30B-INT4 (`nano-glimmer`).

Measures real task quality (the 6 deterministic `core` tasks from
`tools/nano_eval.py`), coherence, Metal VRAM, decode/prefill throughput,
per-layer runtime activation telemetry (`--dump-layer-stats`), draft/target
layer removal Pareto sweeps (`--skip-draft-layers`, `--skip-layers`),
Inkling-style looping viability (`--layer-schedule`, `--loop-scale`), and
training-free depth contrastive decoding (LoopCD).

No hardcoded machine paths: pass `--model`, `--draft`, `--binary`, or set
`NANO_GLIMMER_MODEL` / `NANO_GLIMMER_DRAFT` / `NANO_GLIMMER_BIN`.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import nano_eval  # noqa: E402

LOCK_DIR = Path("/tmp/nano_glimmer_gpu.lockdir")
DEFAULT_BIN = REPO_ROOT / "build" / "glimmer" / "nano-glimmer"
DEFAULT_SHADERS = REPO_ROOT / "build" / "glimmer"
DEFAULT_MODEL = Path(
    os.environ.get(
        "NANO_GLIMMER_MODEL",
        os.path.expanduser("~/.cache/muse-glimmer-1.5-30b-int4"),
    )
)
DEFAULT_DRAFT = Path(
    os.environ.get(
        "NANO_GLIMMER_DRAFT",
        os.path.expanduser("~/.cache/muse-glimmer-1.5-30b-int4-assistant"),
    )
)
DEFAULT_DRAFT_BF16 = Path(
    os.environ.get(
        "NANO_GLIMMER_DRAFT_BF16",
        os.path.expanduser("~/.cache/muse-glimmer-1.5-30b-assistant"),
    )
)

STATS_RE = re.compile(r"(\w+)=([^\s]+)")
DFLASH_TAPS = (1, 13, 25, 37, 49)

# ---- Climb 15 Held-Out Extended Suite (6 deterministic auto-graded tasks) ----

PROMPT_EXT_LRU_CACHE = """Write a Python class `LRUCache(capacity: int)` implementing an O(1) Least Recently Used (LRU) cache.

Requirements:
- `__init__(self, capacity: int)`: initialize the cache with positive integer `capacity`.
- `get(self, key: int) -> int`: return the value associated with `key` if present (and mark `key` as most recently used), otherwise return `-1`.
- `put(self, key: int, value: int) -> None`: insert or update `key` with `value` (marking `key` as most recently used). If inserting a new key causes the cache size to exceed `capacity`, evict the least recently used key.
- Both `get` and `put` must run in O(1) average time.
- Put your complete Python implementation in a fenced ```python block."""

PROMPT_EXT_TOPOSORT_CYCLE = """Write a Python function `topo_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]` for a directed graph with vertices `0, 1, ..., num_nodes - 1`.

Requirements:
- Each element `(u, v)` in `edges` is a directed edge from `u` to `v`.
- Return a valid topological ordering as a list containing each node `0..num_nodes-1` exactly once such that `u` appears before `v` for every edge `(u, v)`.
- If the graph contains a cycle (including a self-loop) or if `num_nodes == 0`, return `[]`.
- Handle disconnected components and duplicate edges cleanly.
- Put your complete Python implementation in a fenced ```python block."""

PROMPT_EXT_RLE_CODEC = """Write two Python functions `rle_encode(s: str) -> str` and `rle_decode(encoded: str) -> str` implementing a lossless run-length encoding codec for arbitrary strings.

Requirements:
- For any input string `s` (including empty strings, digit characters `0`-`9`, punctuation, backslashes, tabs, and newlines), `rle_decode(rle_encode(s)) == s` must hold exactly.
- Long repeated runs must compress cleanly so that `len(rle_encode("a" * 50 + "b" * 40)) < 25`.
- Both functions must return `str`.
- Put your complete Python implementation in a fenced ```python block."""

PROMPT_EXT_EXPR_EVAL = """Write a Python function `eval_expr(expr: str) -> int` that parses and evaluates an integer arithmetic expression string.

Requirements:
- Support binary `+`, `-`, `*`, unary `-` (for example `-5`, `-(3 + 4)`, `2 * -3`, `-(-2 * 3)`), nested parentheses `(...)`, non-negative integer literals, and arbitrary whitespace.
- Operator precedence: unary `-` binds tighter than `*`, and `*` binds tighter than `+` and `-`; binary `+`, `-`, `*` are left-associative.
- Do NOT use `eval`, `exec`, `compile`, or the `ast` module; write a real parser/evaluator.
- Put your complete Python implementation in a fenced ```python block."""

PROMPT_EXT_MATH_CRT = """Find the smallest positive integer x that satisfies all three simultaneous congruences:
- x = 3 (mod 5)
- x = 4 (mod 7)
- x = 2 (mod 9)

Then determine how many integers x with 1 <= x <= 1000 satisfy all three congruences.
Show your step-by-step Chinese Remainder Theorem derivation and end your reply on a new line with the exact format:
FINAL_ANSWER: min_x=<int>, count=<int>"""

PROMPT_EXT_JSON_TOOL_CALL = """Extract the structured tool-call payload from the synthetic compiler crash log below into a single valid JSON object.

Compiler crash log:
[2026-04-11T09:14:22Z] DISPATCH tool_name=clang_diag_inspect
[2026-04-11T09:14:22Z] location file_path=crates/codegen/src/regalloc.rs line=418 severity=fatal
[2026-04-11T09:14:22Z] flags: -O2, -fstrict-aliasing, -Werror=uninitialized
[2026-04-11T09:14:22Z] detail: register pressure overflow during spill coloring

Return ONLY valid JSON (no markdown fences, no commentary) with exact keys:
- "tool_name": string
- "file_path": string
- "line": integer
- "severity": string
- "flags": array of strings"""

EXT_TASK_SPECS: List[Dict[str, Any]] = [
    {
        "id": "ext_coding_lru_cache",
        "suite": "ext",
        "category": "coding",
        "max_tokens": 1024,
        "description": "Write O(1) Python LRUCache(capacity) and pass 8 unit tests",
    },
    {
        "id": "ext_coding_toposort_cycle",
        "suite": "ext",
        "category": "coding",
        "max_tokens": 1024,
        "description": "Write Python topo_sort(num_nodes, edges) with cycle detection and pass 7 unit tests",
    },
    {
        "id": "ext_coding_rle_codec",
        "suite": "ext",
        "category": "coding",
        "max_tokens": 1024,
        "description": "Write lossless Python rle_encode/rle_decode handling digits/escapes and pass 9 tests + compression check",
    },
    {
        "id": "ext_coding_expr_eval",
        "suite": "ext",
        "category": "coding",
        "max_tokens": 1280,
        "description": "Write Python eval_expr(expr) parser without eval/exec/ast/compile and pass 10 tests",
    },
    {
        "id": "ext_math_crt",
        "suite": "ext",
        "category": "math",
        "max_tokens": 1024,
        "description": "Solve simultaneous congruences mod 5, 7, 9 for min_x and count in [1..1000]",
    },
    {
        "id": "ext_json_tool_call",
        "suite": "ext",
        "category": "structured",
        "max_tokens": 512,
        "description": "Extract exact compiler crash log tool-call payload into strict JSON",
    },
]

EXT_PROMPTS: Dict[str, str] = {
    "ext_coding_lru_cache": PROMPT_EXT_LRU_CACHE,
    "ext_coding_toposort_cycle": PROMPT_EXT_TOPOSORT_CYCLE,
    "ext_coding_rle_codec": PROMPT_EXT_RLE_CODEC,
    "ext_coding_expr_eval": PROMPT_EXT_EXPR_EVAL,
    "ext_math_crt": PROMPT_EXT_MATH_CRT,
    "ext_json_tool_call": PROMPT_EXT_JSON_TOOL_CALL,
}


def _extract_python_blocks(text: str, required_markers: Sequence[str]) -> List[str]:
    candidates: List[str] = []
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for block in fenced:
        if all(m in block for m in required_markers):
            s = block.strip()
            if s and s not in candidates:
                candidates.append(s)
    if not candidates:
        for block in fenced:
            s = block.strip()
            if s and s not in candidates:
                candidates.append(s)
    if not candidates:
        for marker in required_markers:
            m = re.search(rf"({re.escape(marker)}.*)", text, flags=re.DOTALL)
            if m:
                snippet = m.group(1).strip()
                if "```" in snippet:
                    snippet = snippet.split("```", 1)[0].strip()
                if snippet and snippet not in candidates:
                    candidates.append(snippet)
    return candidates


def grade_ext_lru_cache(text: str) -> nano_eval.GradeResult:
    candidates = _extract_python_blocks(text, ["class LRUCache"])
    if not candidates:
        return nano_eval.GradeResult(False, "no_python_code_found", {})
    harness = """
from collections import OrderedDict

# 1. Basic put/get and eviction order
c1 = LRUCache(2)
c1.put(1, 1)
c1.put(2, 2)
assert c1.get(1) == 1, "t1_get1"
c1.put(3, 3)
assert c1.get(2) == -1, "t1_evict2"
c1.put(4, 4)
assert c1.get(1) == -1, "t1_evict1"
assert c1.get(3) == 3, "t1_get3"
assert c1.get(4) == 4, "t1_get4"

# 2. Refresh-on-get
c2 = LRUCache(2)
c2.put(10, 100)
c2.put(20, 200)
assert c2.get(10) == 100, "t2_refresh"
c2.put(30, 300)
assert c2.get(20) == -1, "t2_evict20"
assert c2.get(10) == 100, "t2_keep10"
assert c2.get(30) == 300, "t2_keep30"

# 3. Overwrite existing key updates value and refreshes recency
c3 = LRUCache(2)
c3.put(1, 10)
c3.put(2, 20)
c3.put(1, 15)
c3.put(3, 30)
assert c3.get(2) == -1, "t3_evict2"
assert c3.get(1) == 15, "t3_updated1"
assert c3.get(3) == 30, "t3_get3"

# 4. Capacity 1
c4 = LRUCache(1)
assert c4.get(1) == -1, "t4_empty"
c4.put(1, 11)
assert c4.get(1) == 11, "t4_hit1"
c4.put(2, 22)
assert c4.get(1) == -1, "t4_evict1"
assert c4.get(2) == 22, "t4_hit2"
c4.put(2, 29)
assert c4.get(2) == 29, "t4_update2"

# 5. Repeated updates to same key do not spuriously evict sibling
c5 = LRUCache(2)
c5.put(1, 1)
c5.put(2, 2)
c5.put(2, 20)
c5.put(2, 200)
assert c5.get(1) == 1, "t5_keep1"
assert c5.get(2) == 200, "t5_val2"

# 6. Missing keys on empty and populated cache
c6 = LRUCache(3)
assert c6.get(999) == -1, "t6_empty_miss"
c6.put(5, 50)
assert c6.get(6) == -1, "t6_miss"
assert c6.get(5) == 50, "t6_hit5"

# 7. Capacity 3 ordering after multiple refreshes
c7 = LRUCache(3)
c7.put(1, 1)
c7.put(2, 2)
c7.put(3, 3)
assert c7.get(1) == 1, "t7_g1"
assert c7.get(2) == 2, "t7_g2"
c7.put(4, 4)
assert c7.get(3) == -1, "t7_evict3"
assert c7.get(1) == 1 and c7.get(2) == 2 and c7.get(4) == 4, "t7_rest"

# 8. Reference parity stress test (4000 ops, capacity 64)
cap = 64
c8 = LRUCache(cap)
ref = OrderedDict()
for step in range(4000):
    k = (step * 37 + 13) % 120
    if step % 3 == 0:
        got = c8.get(k)
        if k in ref:
            ref.move_to_end(k)
            exp = ref[k]
        else:
            exp = -1
        assert got == exp, f"t8_get_mismatch:{step}:{got}!={exp}"
    else:
        v = step * 7 - 5
        c8.put(k, v)
        if k in ref:
            ref.move_to_end(k)
        ref[k] = v
        if len(ref) > cap:
            ref.popitem(last=False)
for k in range(120):
    assert c8.get(k) == (ref[k] if k in ref else -1), f"t8_final:{k}"
print("PASS_LRU_8")
"""
    last_err = "no_candidate_passed"
    for idx, code in enumerate(candidates):
        ok, msg = nano_eval._run_python_sandbox(code, harness)
        if ok and "PASS_LRU_8" in msg:
            return nano_eval.GradeResult(True, "all_8_tests_passed", {"candidate_index": idx})
        last_err = msg
    return nano_eval.GradeResult(False, f"python_test_failed:{last_err}", {"candidates_tried": len(candidates)})


def grade_ext_toposort_cycle(text: str) -> nano_eval.GradeResult:
    candidates = _extract_python_blocks(text, ["def topo_sort"])
    if not candidates:
        return nano_eval.GradeResult(False, "no_python_code_found", {})
    harness = """
def verify_dag(n, edges, tag):
    out = topo_sort(n, edges)
    assert isinstance(out, list), f"{tag}_not_list"
    assert len(out) == n and sorted(out) == list(range(n)), f"{tag}_not_perm:{out}"
    pos = {node: i for i, node in enumerate(out)}
    for u, v in edges:
        assert pos[u] < pos[v], f"{tag}_edge_violated:{u}->{v}"

# 1. Empty graph and single node
assert topo_sort(0, []) == [], "t1_empty"
verify_dag(1, [], "t1_single")

# 2. Chain
assert topo_sort(4, [(0, 1), (1, 2), (2, 3)]) == [0, 1, 2, 3], "t2_chain"

# 3. Diamond
verify_dag(4, [(0, 1), (0, 2), (1, 3), (2, 3)], "t3_diamond")

# 4. Disconnected components
verify_dag(5, [(2, 0), (3, 4)], "t4_disconnected")

# 5. Self-loop
assert topo_sort(3, [(0, 1), (1, 1), (1, 2)]) == [], "t5_self_loop"

# 6. 3-cycle with outgoing tail
assert topo_sort(4, [(0, 1), (1, 2), (2, 0), (2, 3)]) == [], "t6_cycle3"

# 7. Complex DAG + duplicate edges
verify_dag(7, [(5, 2), (5, 0), (4, 0), (4, 1), (2, 3), (3, 1), (6, 4), (6, 5)], "t7_complex")
verify_dag(3, [(0, 1), (0, 1), (1, 2)], "t7_dup_edges")
print("PASS_TOPO_7")
"""
    last_err = "no_candidate_passed"
    for idx, code in enumerate(candidates):
        ok, msg = nano_eval._run_python_sandbox(code, harness)
        if ok and "PASS_TOPO_7" in msg:
            return nano_eval.GradeResult(True, "all_7_tests_passed", {"candidate_index": idx})
        last_err = msg
    return nano_eval.GradeResult(False, f"python_test_failed:{last_err}", {"candidates_tried": len(candidates)})


def grade_ext_rle_codec(text: str) -> nano_eval.GradeResult:
    candidates = _extract_python_blocks(text, ["def rle_encode", "def rle_decode"])
    if not candidates:
        return nano_eval.GradeResult(False, "no_python_code_found", {})
    harness = r"""
cases = [
    "",
    "a",
    "11122a",
    "0000111999",
    "a" * 50 + "b" * 40,
    "ab\\12\n333\\\\x",
    "   \t\t\t\n\n!!!",
    "1234567890",
    "zzzzzzzzzz0000000000####\n\n\n\n::::",
]
for idx, s in enumerate(cases):
    enc = rle_encode(s)
    assert isinstance(enc, str), f"enc_not_str:{idx}"
    dec = rle_decode(enc)
    assert isinstance(dec, str), f"dec_not_str:{idx}"
    assert dec == s, f"roundtrip_fail:{idx}:{dec!r}!={s!r}"

comp = rle_encode("a" * 50 + "b" * 40)
assert len(comp) < 25, f"insufficient_compression:len={len(comp)}:{comp!r}"
print(f"PASS_RLE_9:{len(comp)}")
"""
    last_err = "no_candidate_passed"
    for idx, code in enumerate(candidates):
        ok, msg = nano_eval._run_python_sandbox(code, harness)
        if ok and msg.startswith("PASS_RLE_9:"):
            comp_len = int(msg.split(":", 1)[1])
            return nano_eval.GradeResult(True, "all_9_tests_and_compression_passed", {"candidate_index": idx, "compressed_len": comp_len})
        last_err = msg
    return nano_eval.GradeResult(False, f"python_test_failed:{last_err}", {"candidates_tried": len(candidates)})


_EXPR_FORBIDDEN_NAMES = frozenset({"eval", "exec", "compile", "__import__", "getattr"})
_EXPR_FORBIDDEN_MODULES = frozenset({"ast", "builtins", "importlib", "os", "subprocess", "sys", "code", "codeop", "sympy"})


def _check_expr_ast_safe(code: str) -> Tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _EXPR_FORBIDDEN_MODULES:
                    return False, f"forbidden_import:{root}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".", 1)[0]
            if mod in _EXPR_FORBIDDEN_MODULES:
                return False, f"forbidden_import:{mod}"
        elif isinstance(node, ast.Name) and node.id in _EXPR_FORBIDDEN_NAMES:
            return False, f"forbidden_name:{node.id}"
        elif isinstance(node, ast.Attribute) and node.attr in _EXPR_FORBIDDEN_NAMES:
            return False, f"forbidden_attr:{node.attr}"
    return True, "ok"


def grade_ext_expr_eval(text: str) -> nano_eval.GradeResult:
    candidates = _extract_python_blocks(text, ["def eval_expr"])
    if not candidates:
        return nano_eval.GradeResult(False, "no_python_code_found", {})
    harness = """
import builtins as _b
_b.eval = None
_b.exec = None
_b.compile = None

tests = [
    ("42", 42),
    ("1 + 2 * 3", 7),
    ("(1 + 2) * 3", 9),
    ("10 - 3 - 2", 5),
    ("-5 + 12", 7),
    ("-(3 + 4) * 2", -14),
    ("2 * -3 + 4 * (-2 - 1)", -18),
    ("((2 + 3) * (4 - 1)) - ((6 - 2) * 3)", 3),
    ("   7 *   ( 2 + 3 * ( 4 - 1 ) )  ", 77),
    ("-(-2 * 3) + (1 - 2) * (3 - 4)", 7),
]
for expr, expected in tests:
    got = eval_expr(expr)
    assert got == expected, f"expr_fail:{expr!r}:got={got}:exp={expected}"
print("PASS_EXPR_10")
"""
    last_err = "no_candidate_passed"
    for idx, code in enumerate(candidates):
        safe, reason = _check_expr_ast_safe(code)
        if not safe:
            last_err = reason
            continue
        ok, msg = nano_eval._run_python_sandbox(code, harness)
        if ok and "PASS_EXPR_10" in msg:
            return nano_eval.GradeResult(True, "all_10_tests_passed", {"candidate_index": idx})
        last_err = msg
    return nano_eval.GradeResult(False, f"python_test_failed:{last_err}", {"candidates_tried": len(candidates)})


def grade_ext_math_crt(text: str) -> nano_eval.GradeResult:
    sols = [x for x in range(1, 1001) if x % 5 == 3 and x % 7 == 4 and x % 9 == 2]
    expected_min = sols[0]
    expected_count = len(sols)
    final_line = nano_eval._extract_final_answer_line(text)
    if final_line is None:
        return nano_eval.GradeResult(False, "missing_FINAL_ANSWER_line", {})
    cleaned = re.sub(r"[`*]", "", final_line)
    mm = re.search(r"\bmin_x\s*=\s*(-?\d+)\b", cleaned, flags=re.IGNORECASE)
    mc = re.search(r"\bcount\s*=\s*(-?\d+)\b", cleaned, flags=re.IGNORECASE)
    if not (mm and mc):
        return nano_eval.GradeResult(False, f"unparsed_crt:{final_line}", {})
    got_min, got_count = int(mm.group(1)), int(mc.group(1))
    if (got_min, got_count) == (expected_min, expected_count):
        return nano_eval.GradeResult(
            True,
            f"exact_crt_{expected_min}_{expected_count}",
            {"min_x": got_min, "count": got_count, "solutions": sols},
        )
    return nano_eval.GradeResult(
        False,
        f"wrong_crt:got=({got_min},{got_count}):exp=({expected_min},{expected_count})",
        {"got": [got_min, got_count], "expected": [expected_min, expected_count]},
    )


def grade_ext_json_tool_call(text: str) -> nano_eval.GradeResult:
    raw = text.strip()
    raw_json_ok = False
    parsed: Any = None
    try:
        parsed = json.loads(raw)
        raw_json_ok = True
    except Exception:
        fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n?\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            try:
                parsed = json.loads(fenced.group(1).strip())
            except Exception:
                parsed = None
    if not isinstance(parsed, dict):
        return nano_eval.GradeResult(False, "invalid_or_non_object_json", {"raw_json": raw_json_ok})
    expected_keys = {"tool_name", "file_path", "line", "severity", "flags"}
    if set(parsed.keys()) != expected_keys:
        return nano_eval.GradeResult(False, f"key_mismatch:{sorted(parsed.keys())}", {"raw_json": raw_json_ok})
    if parsed["tool_name"] != "clang_diag_inspect":
        return nano_eval.GradeResult(False, f"wrong_tool_name:{parsed['tool_name']!r}", {"raw_json": raw_json_ok})
    if parsed["file_path"] != "crates/codegen/src/regalloc.rs":
        return nano_eval.GradeResult(False, f"wrong_file_path:{parsed['file_path']!r}", {"raw_json": raw_json_ok})
    line = parsed["line"]
    if isinstance(line, bool) or not isinstance(line, int) or line != 418:
        return nano_eval.GradeResult(False, f"wrong_line:{line!r}", {"raw_json": raw_json_ok})
    if parsed["severity"] != "fatal":
        return nano_eval.GradeResult(False, f"wrong_severity:{parsed['severity']!r}", {"raw_json": raw_json_ok})
    expected_flags = ["-O2", "-fstrict-aliasing", "-Werror=uninitialized"]
    if parsed["flags"] != expected_flags:
        return nano_eval.GradeResult(False, f"wrong_flags:{parsed['flags']!r}", {"raw_json": raw_json_ok})
    return nano_eval.GradeResult(
        True,
        "exact_json_match" if raw_json_ok else "exact_json_match_fenced_fallback",
        {"raw_json": raw_json_ok},
    )


EXT_GRADERS = {
    "ext_coding_lru_cache": grade_ext_lru_cache,
    "ext_coding_toposort_cycle": grade_ext_toposort_cycle,
    "ext_coding_rle_codec": grade_ext_rle_codec,
    "ext_coding_expr_eval": grade_ext_expr_eval,
    "ext_math_crt": grade_ext_math_crt,
    "ext_json_tool_call": grade_ext_json_tool_call,
}

ALL_GRADERS = {**nano_eval.CORE_GRADERS, **EXT_GRADERS}


def get_eval_raw_prompts(suite: str = "all") -> Dict[str, str]:
    """Return raw user prompt strings for leak checks without requiring a binary."""
    code4k_parts = [f"{mod}\n{body}" for mod, body in nano_eval.CODE_4K_EXCERPTS]
    code4k_parts.append(nano_eval.CODE_4K_ANCHOR_SNIPPET)
    code4k_parts.append(nano_eval.CODE_4K_QUESTION)
    core_map = {
        "coding_merge_intervals": nano_eval.PROMPT_MERGE_INTERVALS,
        "coding_binary_search": nano_eval.PROMPT_BINARY_SEARCH,
        "math_mod7": nano_eval.PROMPT_MOD7,
        "math_batches": nano_eval.PROMPT_BATCHES,
        "json_extract": nano_eval.PROMPT_JSON_EXTRACT,
        "code_4k": "\n\n".join(code4k_parts),
    }
    if suite == "core":
        return dict(core_map)
    if suite == "ext":
        return dict(EXT_PROMPTS)
    if suite == "all":
        return {**core_map, **EXT_PROMPTS}
    raise ValueError(f"Unknown suite: {suite!r}")


def glimmer_esc(value: str) -> str:
    return (
        value.replace("\x00", "")
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
    )


def render_glimmer_prompt(user_content: str, strength: int = 8) -> str:
    """Single-turn Muse-Glimmer chat template (reasoning_effort='low' -> strength=8)."""
    return (
        "<|begin_of_text|><|start|>system<|message|>"
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
        "Knowledge cutoff: 2026-02-28.\n\n"
        f"Reasoning strength: {strength}.\n\n"
        "Use the appropriate recipient for each message:\n\n"
        '- "self": private reasoning and tool planning.\n'
        '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n'
        '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n\n'
        '# Valid recipients: "self", "commentary", "user".'
        "<|eot|><|start|>user<|message|>"
        f"{glimmer_esc(user_content)}"
        "<|eot|><|start|>assistant"
    )


def extract_visible_reply(decoded: str) -> Tuple[str, bool]:
    """Return `(visible_text, truncated_in_thinking)` from decoded special-preserving text."""
    marker = "to=user<|message|>"
    if marker in decoded:
        tail = decoded.rsplit(marker, 1)[1]
        cut = len(tail)
        for stop in ("<|eot|>", "<|eom|>", "<|end_of_text|>", "<|start|>"):
            idx = tail.find(stop)
            if idx != -1 and idx < cut:
                cut = idx
        return tail[:cut].strip(), False
    if "to=self<|message|>" in decoded:
        return "", True
    cleaned = decoded
    for tok in (
        "<|start|>assistant",
        "<|start|>",
        "<|message|>",
        "<|eot|>",
        "<|eom|>",
        "<|end_of_text|>",
    ):
        cleaned = cleaned.replace(tok, "")
    return cleaned.strip(), False


def recovery_count() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-c", "IOAccelerator"], text=True, stderr=subprocess.DEVNULL
        )
    except Exception:
        return None
    m = re.search(r'"recoveryCount"\s*=\s*(\d+)', out)
    return int(m.group(1)) if m else None


@contextlib.contextmanager
def gpu_lock(timeout_s: int = 600):
    t0 = time.monotonic()
    while True:
        try:
            LOCK_DIR.mkdir()
            with contextlib.suppress(OSError):
                (LOCK_DIR / "pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
            break
        except FileExistsError:
            stale = False
            pid_file = LOCK_DIR / "pid"
            try:
                if pid_file.is_file():
                    pid_txt = pid_file.read_text(encoding="utf-8").strip()
                    pid = int(pid_txt)
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        stale = True
                    except PermissionError:
                        stale = False
                else:
                    age = time.time() - LOCK_DIR.stat().st_mtime
                    if age > 2.0:
                        stale = True
            except (OSError, ValueError):
                stale = False
            if stale:
                shutil.rmtree(LOCK_DIR, ignore_errors=True)
                continue
            if time.monotonic() - t0 > timeout_s:
                raise TimeoutError(f"Timed out waiting for GPU lock {LOCK_DIR}")
            time.sleep(0.5)
    try:
        yield
    finally:
        shutil.rmtree(LOCK_DIR, ignore_errors=True)


def run_tokenize(binary: Path, model_dir: Path, shaders_dir: Path, text: str) -> List[int]:
    cmd = [
        str(binary),
        "--model",
        str(model_dir),
        "--shaders",
        str(shaders_dir),
        "--raw",
        "--tokenize",
        text,
    ]
    proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", check=True)
    for line in proc.stdout.splitlines():
        if line.startswith("TOKENS "):
            csv = line[len("TOKENS ") :].strip()
            return [int(x) for x in csv.split(",") if x]
    raise RuntimeError(f"Missing TOKENS line from nano-glimmer --tokenize: {proc.stderr[:400]}")


def run_detok(binary: Path, model_dir: Path, shaders_dir: Path, ids: Sequence[int]) -> str:
    if not ids:
        return ""
    csv = ",".join(str(x) for x in ids)
    cmd = [
        str(binary),
        "--model",
        str(model_dir),
        "--shaders",
        str(shaders_dir),
        "--detok",
        csv,
    ]
    proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", check=True)
    return proc.stdout


class GlimmerTokenizerAdapter:
    """Minimal duck-typed adapter for `nano_eval.build_core_tasks`."""

    def __init__(self, binary: Path, model_dir: Path, shaders_dir: Path, strength: int = 8) -> None:
        self.binary = binary
        self.model_dir = model_dir
        self.shaders_dir = shaders_dir
        self.strength = strength

    def chat_many(self, texts: Sequence[str], *, thinking: bool = False) -> List[List[int]]:
        del thinking
        return [
            run_tokenize(self.binary, self.model_dir, self.shaders_dir, render_glimmer_prompt(t, self.strength))
            for t in texts
        ]


def build_tasks_cached(
    binary: Path,
    model_dir: Path,
    shaders_dir: Path,
    cache_path: Optional[Path] = None,
    strength: int = 8,
    suite: str = "core",
) -> List[Dict[str, Any]]:
    if suite not in ("core", "ext", "all"):
        raise ValueError(f"Unsupported suite {suite!r}; expected core, ext, or all")

    core_ids = (
        "coding_merge_intervals",
        "coding_binary_search",
        "math_mod7",
        "math_batches",
        "json_extract",
        "code_4k",
    )
    ext_ids = tuple(s["id"] for s in EXT_TASK_SPECS)
    want_ids = core_ids if suite == "core" else (ext_ids if suite == "ext" else core_ids + ext_ids)

    cached_by_id: Dict[str, Dict[str, Any]] = {}
    if cache_path and cache_path.is_file():
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        for entry in loaded:
            if isinstance(entry, dict) and "id" in entry:
                cached_by_id[entry["id"]] = entry

    missing = [tid for tid in want_ids if tid not in cached_by_id]
    if missing:
        core_specs = {s["id"]: s for s in nano_eval.CORE_TASK_SPECS}
        ext_specs = {s["id"]: s for s in EXT_TASK_SPECS}
        all_specs = {**core_specs, **ext_specs}
        raw_prompts: Dict[str, str] = {
            "coding_merge_intervals": nano_eval.PROMPT_MERGE_INTERVALS,
            "coding_binary_search": nano_eval.PROMPT_BINARY_SEARCH,
            "math_mod7": nano_eval.PROMPT_MOD7,
            "math_batches": nano_eval.PROMPT_BATCHES,
            "json_extract": nano_eval.PROMPT_JSON_EXTRACT,
            **EXT_PROMPTS,
        }
        code4k_ids: Optional[List[int]] = None
        if "code_4k" in missing:
            adapter = GlimmerTokenizerAdapter(binary, model_dir, shaders_dir, strength=strength)
            _, code4k_ids = nano_eval.build_code_4k_prompt(adapter, thinking=False)
        for tid in missing:
            if tid == "code_4k":
                assert code4k_ids is not None
                ids = code4k_ids
            else:
                rendered = render_glimmer_prompt(raw_prompts[tid], strength=strength)
                ids = run_tokenize(binary, model_dir, shaders_dir, rendered)
            cached_by_id[tid] = {
                "id": tid,
                "suite": all_specs[tid].get("suite", "core"),
                "category": all_specs[tid]["category"],
                "max_tokens": int(all_specs[tid]["max_tokens"]),
                "prompt_tokens": ids,
                "n_prompt": len(ids),
            }
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            ordered_cache = [cached_by_id[tid] for tid in (core_ids + ext_ids) if tid in cached_by_id]
            for tid, entry in cached_by_id.items():
                if tid not in core_ids and tid not in ext_ids:
                    ordered_cache.append(entry)
            cache_path.write_text(json.dumps(ordered_cache, indent=2) + "\n", encoding="utf-8")

    out: List[Dict[str, Any]] = []
    for tid in want_ids:
        entry = dict(cached_by_id[tid])
        entry.setdefault("suite", "ext" if tid in ext_ids else "core")
        out.append(entry)
    return out


def parse_stats_line(stderr: str) -> Dict[str, Any]:
    last = ""
    for line in stderr.splitlines():
        if line.startswith("STATS "):
            last = line[len("STATS ") :]
    out: Dict[str, Any] = {}
    for k, v in STATS_RE.findall(last):
        if re.fullmatch(r"-?\d+", v):
            out[k] = int(v)
        else:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def parse_gen_tokens(stdout: str) -> List[int]:
    for line in stdout.splitlines():
        if line.startswith("GEN_TOKENS "):
            csv = line[len("GEN_TOKENS ") :].strip()
            return [int(x) for x in csv.split(",") if x]
    return []


def parse_gen_tokens_batch(stdout: str, batch_size: int) -> List[List[int]]:
    lanes: List[List[int]] = [[] for _ in range(batch_size)]
    for line in stdout.splitlines():
        if line.startswith("GEN_TOKENS_LANE "):
            parts = line.split(" ", 2)
            idx = int(parts[1])
            csv = parts[2].strip() if len(parts) > 2 else ""
            if 0 <= idx < batch_size:
                lanes[idx] = [int(x) for x in csv.split(",") if x]
    return lanes


def run_glimmer_once(
    *,
    binary: Path,
    model_dir: Path,
    draft_dir: Optional[Path],
    shaders_dir: Path,
    prompt_ids: Sequence[int],
    max_tokens: int,
    extra_args: Sequence[str] = (),
    dump_stats_path: Optional[Path] = None,
    disable_ane: bool = True,
    batch_size: int = 1,
    repeats: int = 1,
    warmup: bool = False,
) -> Dict[str, Any]:
    rec_before = recovery_count()
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
        prompt_csv = ",".join(str(x) for x in prompt_ids)
        if batch_size > 1:
            for _ in range(batch_size):
                tf.write(prompt_csv + "\n")
        else:
            tf.write(prompt_csv)
        tmp_path = Path(tf.name)
    try:
        cmd: List[str] = [
            str(binary),
            "--model",
            str(model_dir),
            "--shaders",
            str(shaders_dir),
            "--raw",
            "--max-tokens",
            str(max_tokens),
            "--repeats",
            str(repeats),
        ]
        if warmup:
            cmd.append("--warmup")
        if disable_ane:
            cmd.append("--disable-ane")
        if draft_dir is not None:
            cmd.extend(["--draft", str(draft_dir)])
        else:
            cmd.append("--no-draft")
        if batch_size > 1:
            cmd.extend(["--batch", str(batch_size), "--batch-prompt-tokens", str(tmp_path)])
        else:
            cmd.extend(["--prompt-tokens", prompt_csv])
        if dump_stats_path is not None:
            cmd.extend(["--dump-layer-stats", str(dump_stats_path)])
        cmd.extend(extra_args)

        t0 = time.monotonic()
        with gpu_lock():
            proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
        elapsed_s = round(time.monotonic() - t0, 3)
        rec_after = recovery_count()
        if rec_before is not None and rec_after is not None and rec_after != rec_before:
            raise RuntimeError(
                f"IOAccelerator recoveryCount incremented: {rec_before} -> {rec_after}!"
            )
        if proc.returncode != 0:
            raise RuntimeError(
                f"nano-glimmer failed (rc={proc.returncode}): {proc.stderr[-800:]}"
            )
        stats = parse_stats_line(proc.stderr)
        gen_ids = (
            parse_gen_tokens_batch(proc.stdout, batch_size)[0]
            if batch_size > 1
            else parse_gen_tokens(proc.stdout)
        )
        layer_stats = None
        if dump_stats_path is not None and dump_stats_path.is_file():
            layer_stats = json.loads(dump_stats_path.read_text(encoding="utf-8"))
        return {
            "gen_ids": gen_ids,
            "stats": stats,
            "elapsed_s": elapsed_s,
            "recovery_before": rec_before,
            "recovery_after": rec_after,
            "stderr_tail": proc.stderr[-400:],
            "layer_stats": layer_stats,
        }
    finally:
        with contextlib.suppress(OSError):
            tmp_path.unlink()


def resolve_config_with_globals(
    cfg: Dict[str, Any],
    *,
    default_loop_adapter: Optional[str] = None,
    default_trace_steps: Optional[str] = None,
) -> Dict[str, Any]:
    """Return a copy of `cfg` inheriting CLI globals for omitted loop_adapter/trace_steps.

    An explicit `null` (`None`) in `cfg` overrides to disabled instead of inheriting.
    """
    resolved = dict(cfg)
    meta = resolved.get("meta") if isinstance(resolved.get("meta"), dict) else {}
    if "loop_adapter" not in resolved and "loop_adapter" not in meta:
        resolved["loop_adapter"] = default_loop_adapter
    if "trace_steps" not in resolved and "trace_steps" not in meta:
        resolved["trace_steps"] = default_trace_steps
    return resolved


def build_config_extra_args(cfg: Dict[str, Any]) -> List[str]:
    """Assemble extra CLI args including optional `loop_adapter` and `trace_steps`."""
    extra = [str(x) for x in cfg.get("extra_args", [])]
    meta = cfg.get("meta") if isinstance(cfg.get("meta"), dict) else {}
    loop_adapter = cfg["loop_adapter"] if "loop_adapter" in cfg else meta.get("loop_adapter")
    trace_steps = cfg["trace_steps"] if "trace_steps" in cfg else meta.get("trace_steps")
    if loop_adapter and "--loop-adapter" not in extra:
        extra.extend(["--loop-adapter", str(loop_adapter)])
    if trace_steps is not None and trace_steps != "" and "--trace-steps" not in extra:
        if isinstance(trace_steps, (list, tuple)):
            csv = ",".join(str(int(x)) for x in trace_steps)
        else:
            csv = str(trace_steps)
        extra.extend(["--trace-steps", csv])
    return extra


def evaluate_config(
    *,
    name: str,
    binary: Path,
    model_dir: Path,
    draft_dir: Optional[Path],
    shaders_dir: Path,
    tasks: Sequence[Dict[str, Any]],
    extra_args: Sequence[str] = (),
    dump_layer_stats: bool = False,
    stats_dir: Optional[Path] = None,
    max_tokens_cap: Optional[int] = None,
    task_ids: Optional[Sequence[str]] = None,
    disable_ane: bool = True,
    max_tokens_mult: float = 1.0,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    n_pass = 0
    n_coh = 0
    for t in tasks:
        if task_ids and t["id"] not in task_ids:
            continue
        mt = int(round(t["max_tokens"] * max_tokens_mult))
        if max_tokens_cap is not None:
            mt = min(mt, max_tokens_cap)
        ds_path = None
        if dump_layer_stats:
            out_dir = stats_dir or Path(tempfile.gettempdir())
            out_dir.mkdir(parents=True, exist_ok=True)
            ds_path = out_dir / f"{name}_{t['id']}_stats.json"
        res = run_glimmer_once(
            binary=binary,
            model_dir=model_dir,
            draft_dir=draft_dir,
            shaders_dir=shaders_dir,
            prompt_ids=t["prompt_tokens"],
            max_tokens=mt,
            extra_args=extra_args,
            dump_stats_path=ds_path,
            disable_ane=disable_ane,
        )
        raw_text = run_detok(binary, model_dir, shaders_dir, res["gen_ids"])
        visible, trunc_think = extract_visible_reply(raw_text)
        if trunc_think:
            grade_passed = False
            grade_reason = "truncated_in_thinking"
            coh_ok, coh_reason = nano_eval.check_coherence(res["gen_ids"], raw_text)
        else:
            grade = ALL_GRADERS[t["id"]](visible)
            grade_passed = bool(grade.passed)
            grade_reason = grade.reason
            coh_ok, coh_reason = nano_eval.check_coherence(res["gen_ids"], visible or raw_text)
        passed = bool(grade_passed and coh_ok)
        if passed:
            n_pass += 1
        if coh_ok:
            n_coh += 1
        st = res["stats"]
        row = {
            "task": t["id"],
            "suite": t.get("suite", "ext" if t["id"] in EXT_GRADERS else "core"),
            "category": t["category"],
            "n_prompt": t["n_prompt"],
            "n_gen": len(res["gen_ids"]),
            "max_tokens": mt,
            "passed": passed,
            "grade_passed": grade_passed,
            "grade_reason": grade_reason,
            "coherent": coh_ok,
            "coherence_reason": coh_reason,
            "truncated_in_thinking": trunc_think,
            "prefill_tok_s": st.get("prefill_tok_s"),
            "decode_tok_s": st.get("decode_tok_s"),
            "mean_acc": (st.get("mean_acc_x100", 0) / 100.0) if "mean_acc_x100" in st else None,
            "metal_alloc_mib": st.get("metal_alloc_mib"),
            "vram_mib": st.get("vram_mib"),
            "recovery_before": res["recovery_before"],
            "recovery_after": res["recovery_after"],
            "gen_ids": res["gen_ids"],
            "visible_preview": visible[:320],
        }
        if ds_path is not None:
            row["layer_stats_path"] = str(ds_path)
        rows.append(row)
        print(
            f"[{name}] {t['id']}: pass={passed} ({grade_reason}) coh={coh_ok} ({coh_reason}) "
            f"gen={len(res['gen_ids'])}/{mt} dec={st.get('decode_tok_s')} tok/s "
            f"acc={row['mean_acc']} alloc={st.get('metal_alloc_mib')} MiB",
            flush=True,
        )
    dec_vals = [r["decode_tok_s"] for r in rows if r.get("decode_tok_s") is not None]
    pre_vals = [r["prefill_tok_s"] for r in rows if r.get("prefill_tok_s") is not None]
    acc_vals = [r["mean_acc"] for r in rows if r.get("mean_acc") is not None]
    alloc_vals = [r["metal_alloc_mib"] for r in rows if r.get("metal_alloc_mib") is not None]
    core_rows = [r for r in rows if r["suite"] == "core"]
    ext_rows = [r for r in rows if r["suite"] == "ext"]
    out_dict: Dict[str, Any] = {
        "name": name,
        "extra_args": list(extra_args),
        "n_tasks": len(rows),
        "n_pass": n_pass,
        "n_coherent": n_coh,
        "core_pass": sum(1 for r in core_rows if r["passed"]) if core_rows else None,
        "core_total": len(core_rows) if core_rows else None,
        "ext_pass": sum(1 for r in ext_rows if r["passed"]) if ext_rows else None,
        "ext_total": len(ext_rows) if ext_rows else None,
        "med_decode_tok_s": round(statistics.median(dec_vals), 2) if dec_vals else None,
        "mean_decode_tok_s": round(statistics.fmean(dec_vals), 2) if dec_vals else None,
        "med_prefill_tok_s": round(statistics.median(pre_vals), 2) if pre_vals else None,
        "mean_acc": round(statistics.fmean(acc_vals), 3) if acc_vals else None,
        "max_metal_alloc_mib": max(alloc_vals) if alloc_vals else None,
        "tasks": rows,
    }
    if meta:
        out_dict["meta"] = meta
    return out_dict


def aggregate_layer_stats(stats_paths: Sequence[Path]) -> Dict[str, Any]:
    """Pool raw per-task `--dump-layer-stats` JSON files into mean BI/rel/ang tables."""
    buckets: Dict[str, Dict[int, Dict[str, Any]]] = {"target": {}, "draft": {}}
    per_task: Dict[str, Any] = {}
    for p in stats_paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        per_task[p.stem] = data
        for kind in ("target", "draft"):
            for entry in data.get(kind, []):
                key = int(entry.get("phys", entry.get("step", 0)))
                agg = buckets[kind].setdefault(
                    key,
                    {
                        "phys": key,
                        "is_sliding": entry.get("is_sliding", True),
                        "prefill": {"rows": 0, "bi_attn": [], "bi_ffn": [], "bi_tot": [], "rel_attn": [], "rel_ffn": [], "rel_tot": [], "ang_dist": [], "norm_in": [], "norm_out": []},
                        "decode": {"rows": 0, "bi_attn": [], "bi_ffn": [], "bi_tot": [], "rel_attn": [], "rel_ffn": [], "rel_tot": [], "ang_dist": [], "norm_in": [], "norm_out": []},
                    },
                )
                for phase in ("prefill", "decode"):
                    ph = entry.get(phase) or {}
                    cnt = int(ph.get("count_rows", 0) or 0)
                    if cnt <= 0:
                        continue
                    dst = agg[phase]
                    dst["rows"] += cnt
                    for field in ("bi_attn", "bi_ffn", "bi_tot", "rel_attn", "rel_ffn", "rel_tot", "ang_dist"):
                        if field in ph and ph[field] is not None:
                            dst[field].append((float(ph[field]), cnt))
                    for src_k, dst_k in (("mean_norm_in", "norm_in"), ("mean_norm_out", "norm_out")):
                        if src_k in ph and ph[src_k] is not None:
                            dst[dst_k].append((float(ph[src_k]), cnt))

    def _finalize(kind: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for phys in sorted(buckets[kind]):
            src = buckets[kind][phys]
            rec: Dict[str, Any] = {
                "phys": phys,
                "is_sliding": src["is_sliding"],
                "is_dflash_tap": (kind == "target" and phys in DFLASH_TAPS),
            }
            for phase in ("prefill", "decode"):
                d = src[phase]
                total_w = d["rows"]
                ph_out: Dict[str, Any] = {"count_rows": total_w}
                for field in ("bi_attn", "bi_ffn", "bi_tot", "rel_attn", "rel_ffn", "rel_tot", "ang_dist", "norm_in", "norm_out"):
                    pairs = d[field]
                    if pairs:
                        wsum = sum(w for _, w in pairs)
                        ph_out[field] = round(sum(v * w for v, w in pairs) / wsum, 6)
                rec[phase] = ph_out
            # Combined ranking score weighted equally between prefill and decode mean BI.
            p_bi = rec["prefill"].get("bi_tot")
            d_bi = rec["decode"].get("bi_tot")
            if p_bi is not None and d_bi is not None:
                rec["combined_bi_tot"] = round(0.5 * (p_bi + d_bi), 6)
            else:
                rec["combined_bi_tot"] = p_bi if p_bi is not None else d_bi
            out.append(rec)
        return out

    return {"target": _finalize("target"), "draft": _finalize("draft")}


def run_loopcd_probe(
    *,
    binary: Path,
    model_dir: Path,
    shaders_dir: Path,
    prompt_ids: Sequence[int],
    weak_args: Sequence[str],
    omega: float = 0.35,
    max_new: int = 32,
) -> Dict[str, Any]:
    """Multi-step greedy logit contrast: L_strong + omega * (L_strong - L_weak)."""
    strong_ids = list(prompt_ids)
    cur_ids: List[int] = []
    strong_toks: List[int] = []
    flips = 0
    margin_deltas: List[float] = []
    with tempfile.TemporaryDirectory(prefix="loopcd_") as td:
        td_p = Path(td)
        for step in range(max_new):
            ls_p = td_p / f"s_{step}.bin"
            lw_p = td_p / f"w_{step}.bin"
            pos = len(strong_ids) - 1
            rs = run_glimmer_once(
                binary=binary,
                model_dir=model_dir,
                draft_dir=None,
                shaders_dir=shaders_dir,
                prompt_ids=strong_ids,
                max_tokens=1,
                extra_args=["--dump-logits", str(ls_p), "--dump-pos", str(pos)],
            )
            rw = run_glimmer_once(
                binary=binary,
                model_dir=model_dir,
                draft_dir=None,
                shaders_dir=shaders_dir,
                prompt_ids=strong_ids,
                max_tokens=1,
                extra_args=list(weak_args) + ["--dump-logits", str(lw_p), "--dump-pos", str(pos)],
            )
            del rs, rw
            ls = np.fromfile(ls_p, dtype=np.float32)
            lw = np.fromfile(lw_p, dtype=np.float32)
            lc = ls + float(omega) * (ls - lw)
            ts = int(np.argmax(ls))
            tc = int(np.argmax(lc))
            strong_toks.append(ts)
            cur_ids.append(tc)
            if tc != ts:
                flips += 1
            s_top2 = np.partition(ls, -2)[-2:]
            c_top2 = np.partition(lc, -2)[-2:]
            margin_deltas.append(float((c_top2[-1] - c_top2[-2]) - (s_top2[-1] - s_top2[-2])))
            strong_ids.append(tc)
            if tc in (200001, 200008):
                break
    return {
        "omega": omega,
        "weak_args": list(weak_args),
        "steps": len(cur_ids),
        "flips": flips,
        "mean_margin_delta": round(statistics.fmean(margin_deltas), 4) if margin_deltas else 0.0,
        "loopcd_ids": cur_ids,
        "strong_top1_along_traj": strong_toks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Climb 14/15 layer activation, pruning, looping & adapter eval harness.")
    ap.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--shaders", type=Path, default=DEFAULT_SHADERS)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    ap.add_argument("--suite", choices=("core", "ext", "all"), default="core")
    ap.add_argument("--tasks-cache", type=Path, default=None)
    ap.add_argument("--stats-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--name", default="baseline_52l_5d")
    ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--loop-adapter", default=None, help="Optional loop adapter .safetensors path")
    ap.add_argument("--trace-steps", default=None, help="Optional DFlash2 trace step CSV (5 step indices)")
    ap.add_argument("--extra-args", nargs="*", default=[])
    ap.add_argument("--dump-layer-stats", action="store_true")
    ap.add_argument("--max-tokens-mult", type=float, default=1.0)
    ap.add_argument("--max-tokens-cap", type=int, default=None)
    ap.add_argument("--task-ids", nargs="*", default=None)
    ap.add_argument(
        "--configs-json",
        type=Path,
        default=None,
        help="JSON list of {name, extra_args, loop_adapter?, trace_steps?, meta?, no_draft?, task_ids?, max_tokens_cap?}",
    )
    args = ap.parse_args()

    tasks = build_tasks_cached(
        args.binary,
        args.model,
        args.shaders,
        cache_path=args.tasks_cache,
        suite=args.suite,
    )
    if args.configs_json:
        cfgs = json.loads(args.configs_json.read_text(encoding="utf-8"))
    else:
        cfgs = [
            {
                "name": args.name,
                "extra_args": args.extra_args,
                "loop_adapter": args.loop_adapter,
                "trace_steps": args.trace_steps,
                "no_draft": args.no_draft,
                "task_ids": args.task_ids,
                "max_tokens_cap": args.max_tokens_cap,
            }
        ]

    results: List[Dict[str, Any]] = []
    for raw_cfg in cfgs:
        cfg = resolve_config_with_globals(
            raw_cfg,
            default_loop_adapter=args.loop_adapter,
            default_trace_steps=args.trace_steps,
        )
        d_dir = None if cfg.get("no_draft") else args.draft
        cfg_extra = build_config_extra_args(cfg)
        cfg_meta = dict(cfg.get("meta") or {})
        if cfg.get("loop_adapter") and "loop_adapter" not in cfg_meta:
            cfg_meta["loop_adapter"] = cfg["loop_adapter"]
        if cfg.get("trace_steps") is not None and "trace_steps" not in cfg_meta:
            cfg_meta["trace_steps"] = cfg["trace_steps"]
        res = evaluate_config(
            name=cfg["name"],
            binary=args.binary,
            model_dir=args.model,
            draft_dir=d_dir,
            shaders_dir=args.shaders,
            tasks=tasks,
            extra_args=cfg_extra,
            dump_layer_stats=bool(cfg.get("dump_layer_stats", args.dump_layer_stats)),
            stats_dir=args.stats_dir,
            max_tokens_cap=cfg.get("max_tokens_cap", args.max_tokens_cap),
            task_ids=cfg.get("task_ids", args.task_ids),
            max_tokens_mult=float(cfg.get("max_tokens_mult", args.max_tokens_mult)),
            meta=cfg_meta or None,
        )
        if cfg.get("dump_layer_stats", args.dump_layer_stats):
            paths = [Path(r["layer_stats_path"]) for r in res["tasks"] if r.get("layer_stats_path")]
            if paths:
                res["aggregated_layer_stats"] = aggregate_layer_stats(paths)
        results.append(res)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(
                {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "suite": args.suite,
                    "results": results,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suite": args.suite,
        "results": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
