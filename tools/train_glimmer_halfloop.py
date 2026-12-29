#!/usr/bin/env python3
"""Climb 15: 2-Stage MLX Post-Training for Half-Loop Muse-Glimmer-1.5-30B-INT4.

Implements:
  1. 64 leak-free synthetic prompts (36 coding/systems, 16 math/logic, 12 JSON)
     with programmatic zero-leakage assertions against all 12 eval tasks.
  2. Teacher rollout generation via native `nano-glimmer --batch B` (cached).
  3. One-time 52L teacher boundary hidden state & frozen Pass-1 precomputation.
  4. 2-stage MLX post-training (Stage 1 hidden-state alignment + Stage 2
     Coda full-vocab KL distillation) for Tiers 1-3:
       - tier1 (`pt_44l_52s`): 0-19,24-31x2,36-51 (44 phys layers, 52 steps)
       - tier2 (`pt_40l_52s`): 0-15,20-31x2,40-51 (40 phys layers, 52 steps)
       - tier3 (`pt_36l_48s`): 0-15,20-31x2,44-51 (36 phys layers, 48 steps)
  5. Exact `.safetensors` loop-adapter export matching `nano-glimmer --loop-adapter`.

No hardcoded machine paths: configure via CLI flags or environment variables
(`NANO_GLIMMER_MODEL`, `NANO_GLIMMER_DRAFT`, `MLX_GLIMMER_MODEL`).
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import eval_glimmer_layers_loops as ev  # noqa: E402

LOOP_MAGIC = 1280266064  # 0x4C4F4F50 ("LOOP")
LORA_SCALE = 4.0
HIDDEN_SIZE = 6656
Q_DIM = 4096
K_DIM = 256
V_DIM = 256
G_DIM = 4096
QKVG_DIM = Q_DIM + K_DIM + V_DIM + G_DIM  # 8704
BOS_TOKEN_ID = 200000

DEFAULT_OUT_DIR = REPO_ROOT / "build" / "glimmer_halfloop"
DEFAULT_MLX_MODEL = Path(
    os.environ.get(
        "MLX_GLIMMER_MODEL",
        os.path.expanduser("~/.cache/mlx-glimmer-int4"),
    )
)


# ============================================================================
# 1. Exact 3-Tier Schedule & Adapter Configurations
# ============================================================================


@dataclass(frozen=True)
class TierConfig:
    tier_id: str
    adapter_name: str
    schedule_spec: str
    sched_phys: Tuple[int, ...]
    anchor_step: int
    blend_step: int
    pass2_steps: Tuple[int, ...]
    coda_stitch_steps: Tuple[int, ...]
    trace_steps: Tuple[int, int, int, int, int]
    p1_cache_key: str
    anchor_teacher_layer: int
    s1_main_step: int
    s1_main_teacher_layer: int
    s1_aux_step: Optional[int]
    s1_aux_teacher_layer: Optional[int]
    s1_aux_weight: float
    default_s1_steps: int
    default_s2_steps: int

    @property
    def sched_len(self) -> int:
        return len(self.sched_phys)

    @property
    def adapted_steps(self) -> Tuple[int, ...]:
        return self.pass2_steps + self.coda_stitch_steps

    @property
    def coda_steps(self) -> Tuple[int, ...]:
        return tuple(range(self.pass2_steps[-1] + 1, self.sched_len))


def parse_schedule_spec(spec: str) -> Tuple[int, ...]:
    out: List[int] = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            raise ValueError(f"Empty token in schedule {spec!r}")
        if "x" in tok or "X" in tok:
            rng_part, rep_part = re.split(r"[xX]", tok, maxsplit=1)
            rep = int(rep_part)
        else:
            rng_part, rep = tok, 1
        if "-" in rng_part:
            a_s, b_s = rng_part.split("-", 1)
            a, b = int(a_s), int(b_s)
            chunk = list(range(a, b + 1))
        else:
            chunk = [int(rng_part)]
        for _ in range(rep):
            out.extend(chunk)
    return tuple(out)


TIER_CONFIGS: Dict[str, TierConfig] = {
    "tier1": TierConfig(
        tier_id="tier1",
        adapter_name="pt_44l_52s",
        schedule_spec="0-23,24-31x2,40-51",
        sched_phys=parse_schedule_spec("0-23,24-31x2,40-51"),
        anchor_step=24,
        blend_step=32,
        pass2_steps=tuple(range(32, 40)),
        coda_stitch_steps=(40, 41, 42, 43),
        trace_steps=(1, 13, 25, 37, 49),
        p1_cache_key="h_31",
        anchor_teacher_layer=23,
        s1_main_step=39,
        s1_main_teacher_layer=39,
        s1_aux_step=37,
        s1_aux_teacher_layer=37,
        s1_aux_weight=0.2,
        default_s1_steps=200,
        default_s2_steps=100,
    ),
    "tier2": TierConfig(
        tier_id="tier2",
        adapter_name="pt_40l_52s",
        schedule_spec="0-15,16-27x2,40-51",
        sched_phys=parse_schedule_spec("0-15,16-27x2,40-51"),
        anchor_step=16,
        blend_step=28,
        pass2_steps=tuple(range(28, 40)),
        coda_stitch_steps=(40, 41, 42, 43),
        trace_steps=(1, 13, 25, 37, 49),
        p1_cache_key="h_27",
        anchor_teacher_layer=15,
        s1_main_step=39,
        s1_main_teacher_layer=39,
        s1_aux_step=37,
        s1_aux_teacher_layer=37,
        s1_aux_weight=0.2,
        default_s1_steps=220,
        default_s2_steps=110,
    ),
    "tier3": TierConfig(
        tier_id="tier3",
        adapter_name="pt_36l_48s",
        schedule_spec="0-15,16-27x2,44-51",
        sched_phys=parse_schedule_spec("0-15,16-27x2,44-51"),
        anchor_step=16,
        blend_step=28,
        pass2_steps=tuple(range(28, 40)),
        coda_stitch_steps=(40, 41, 42, 43),
        trace_steps=(1, 13, 25, 37, 45),
        p1_cache_key="h_27",
        anchor_teacher_layer=15,
        s1_main_step=39,
        s1_main_teacher_layer=43,
        s1_aux_step=37,
        s1_aux_teacher_layer=37,
        s1_aux_weight=0.2,
        default_s1_steps=220,
        default_s2_steps=110,
    ),
}

# Sanity-check schedule invariants at import time.
assert TIER_CONFIGS["tier1"].sched_len == 52
assert [TIER_CONFIGS["tier1"].sched_phys[s] for s in TIER_CONFIGS["tier1"].trace_steps] == [1, 13, 25, 29, 49]
assert TIER_CONFIGS["tier2"].sched_len == 52
assert [TIER_CONFIGS["tier2"].sched_phys[s] for s in TIER_CONFIGS["tier2"].trace_steps] == [1, 13, 25, 25, 49]
assert TIER_CONFIGS["tier3"].sched_len == 48
assert [TIER_CONFIGS["tier3"].sched_phys[s] for s in TIER_CONFIGS["tier3"].trace_steps] == [1, 13, 25, 25, 49]
assert [TIER_CONFIGS["tier3"].sched_phys[s] for s in TIER_CONFIGS["tier3"].coda_stitch_steps] == [44, 45, 46, 47]


# ============================================================================
# 2. 64 Leak-Free Training Prompts (36 Coding/Systems, 16 Math, 12 JSON)
# ============================================================================

TRAIN_PROMPTS: List[Dict[str, Any]] = [
    # ---- 36 Coding & Systems Code-Comprehension Prompts ----
    {
        "id": "coding_01",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Implement a Python class `PrefixTrie` with methods `insert(word: str)`, "
            "`contains(word: str) -> bool`, `has_prefix(prefix: str) -> bool`, and "
            "`count_with_prefix(prefix: str) -> int`. Maintain per-node prefix counters so "
            "each operation runs in O(len(word)) time. Provide clean code and a brief complexity note."
        ),
    },
    {
        "id": "coding_02",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Write a Python function `dijkstra_distances(n: int, adj: dict[int, list[tuple[int, int]]], src: int) -> list[int | None]` "
            "using a min-heap (`heapq`) to compute shortest-path distances from `src` in a directed graph with "
            "non-negative edge weights. Return `None` for unreachable vertices and skip stale heap entries."
        ),
    },
    {
        "id": "coding_03",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Build a 1-indexed Fenwick tree (`BinaryIndexedTree`) in Python supporting `add(idx, delta)`, "
            "`prefix_sum(idx)`, and `range_sum(left, right)` in O(log n) time. Explain how `idx & -idx` "
            "navigates parent and sibling intervals."
        ),
    },
    {
        "id": "coding_04",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Write a Python routine `sliding_window_max(values: list[int], k: int) -> list[int]` that returns "
            "the maximum in every contiguous subarray of width `k` in O(n) time using a monotonic deque storing indices."
        ),
    },
    {
        "id": "coding_05",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Implement Knuth-Morris-Pratt substring matching in Python as `kmp_find_all(haystack: str, needle: str) -> list[int]`. "
            "Construct the longest-proper-prefix-suffix (LPS) table first and return all starting indices where `needle` occurs."
        ),
    },
    {
        "id": "coding_06",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Create a Python `DisjointSet` structure supporting `find(x)` with path compression, `union(a, b)` by rank, "
            "`connected(a, b) -> bool`, and `num_components() -> int` over `0..n-1`."
        ),
    },
    {
        "id": "coding_07",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Implement Tarjan's strongly connected components algorithm in Python as `tarjan_scc(n: int, adj: list[list[int]]) -> list[list[int]]`. "
            "Track discovery indices, low-link values, and on-stack membership explicitly."
        ),
    },
    {
        "id": "coding_08",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Write a Python function `longest_common_subsequence(a: str, b: str) -> str` that uses dynamic programming "
            "to compute and reconstruct an actual longest common subsequence string, not just its length."
        ),
    },
    {
        "id": "coding_09",
        "category": "coding",
        "is_val": True,
        "prompt": (
            "Write a Python validator `is_valid_utf8(data: bytes) -> bool` conforming to RFC 3629 without calling `.decode()`. "
            "Reject overlong encodings, UTF-16 surrogate code points (U+D800..U+DFFF), values above U+10FFFF, and truncated sequences."
        ),
    },
    {
        "id": "coding_10",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Write a C11 lock-free single-producer single-consumer bounded queue (`spsc_push` / `spsc_pop`) over a power-of-two array "
            "using `<stdatomic.h>`. Explain why `memory_order_acquire` and `memory_order_release` suffice without `seq_cst`."
        ),
    },
    {
        "id": "coding_11",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Review this Zig function and fix the memory-management bug:\n"
            "```zig\n"
            "fn buildScratch(alloc: std.mem.Allocator, count: usize) ![]u64 {\n"
            "    const tmp = try alloc.alloc(u64, count);\n"
            "    const out = try alloc.alloc(u64, count);\n"
            "    for (0..count) |i| tmp[i] = i * 3;\n"
            "    @memcpy(out, tmp);\n"
            "    alloc.free(tmp);\n"
            "    return out;\n"
            "}\n"
            "```\n"
            "Identify what leaks when the second allocation fails, rewrite with `defer`/`errdefer`, and add an aligned bump-allocator `allocAligned` helper."
        ),
    },
    {
        "id": "coding_12",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Implement `int_to_roman(n: int) -> str` and `roman_to_int(s: str) -> int` in Python for integers `1..3999`, "
            "validating canonical subtractive notation and raising `ValueError` on malformed Roman strings."
        ),
    },
    {
        "id": "coding_13",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Write a Python IPv4 CIDR router `longest_prefix_match(routes: list[tuple[str, str]], ip: str) -> str | None` "
            "without using the `ipaddress` module. Parse dotted-quad strings into 32-bit integers, apply prefix masks, "
            "and return the next-hop for the most specific matching route."
        ),
    },
    {
        "id": "coding_14",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Implement IEEE 802.3 CRC32 in Python (`crc32_bytes(data: bytes) -> int`) using the reflected polynomial `0xEDB88320` "
            "and a precomputed 256-entry lookup table, without calling `zlib` or `binascii`."
        ),
    },
    {
        "id": "coding_15",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Build a Python `BloomFilter(num_bits: int, num_hashes: int)` backed by a `bytearray` using double hashing "
            "(`h1 + i * h2`) from `hashlib.blake2b`. Include `add(item: bytes)` and `might_contain(item: bytes) -> bool`, "
            "plus a short formula for optimal `num_hashes`."
        ),
    },
    {
        "id": "coding_16",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Implement an iterative bottom-up Segment Tree in Python supporting `update(index: int, value: int)` and "
            "`query_min(left: int, right: int) -> int` on half-open intervals `[left, right)` in O(log n) time."
        ),
    },
    {
        "id": "coding_17",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Write a standalone Python `BinaryMinHeap` class implementing `push`, `pop`, `peek`, and O(n) `build_from(items)` "
            "with sift-up and sift-down helpers, without importing `heapq`."
        ),
    },
    {
        "id": "coding_18",
        "category": "coding",
        "is_val": True,
        "prompt": (
            "Implement an RFC 6901 JSON Pointer resolver `resolve_json_pointer(doc, pointer: str)` in Python. "
            "Handle the empty root pointer `\"\"`, `~1` -> `/` and `~0` -> `~` unescaping in the right order, "
            "non-negative integer list indices (rejecting leading zeros like `01`), and raise `KeyError` on invalid paths."
        ),
    },
    {
        "id": "coding_19",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Write RFC 4648 Base64 encoding and decoding functions `b64_encode(data: bytes) -> str` and "
            "`b64_decode(text: str) -> bytes` in pure Python without using the `base64` or `codecs` libraries, "
            "handling `=` padding and rejecting non-canonical alphabet characters."
        ),
    },
    {
        "id": "coding_20",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Implement a Hamming(7, 4) error-correcting codec in Python with `hamming74_encode(nibble: int) -> int` "
            "and `hamming74_decode(codeword: int) -> tuple[int, int]` returning `(recovered_nibble, flipped_bit_pos)` "
            "where `flipped_bit_pos` is `0` when no error occurred."
        ),
    },
    {
        "id": "coding_21",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Write a cache-blocked C matrix multiplication routine `gemm_tiled(const float *A, const float *B, float *C, int M, int N, int K)` "
            "with 32x32 tiles and inner `ikj` accumulation. Explain why `ikj` outperforms naive `ijk` for L1 cache spatial locality."
        ),
    },
    {
        "id": "coding_22",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Write a Metal Shading Language (MSL) kernel `block_sum_f32` that sums a float array per threadgroup of 256 threads "
            "using `simd_shuffle_down` within each 32-lane simdgroup followed by an 8-element `threadgroup` scratch reduction. "
            "Explain where `threadgroup_barrier(mem_flags::mem_threadgroup)` is required and why."
        ),
    },
    {
        "id": "coding_23",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Explain why this Rust snippet fails the borrow checker and provide two idiomatic fixes (one using `split_at_mut` "
            "and one using index partitioning):\n"
            "```rust\n"
            "fn add_prefix(xs: &mut [i32], mid: usize) {\n"
            "    let left = &xs[..mid];\n"
            "    let right = &mut xs[mid..];\n"
            "    for (r, l) in right.iter_mut().zip(left.iter()) {\n"
            "        *r += *l;\n"
            "    }\n"
            "}\n"
            "```"
        ),
    },
    {
        "id": "coding_24",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Design a TypeScript discriminated-union state machine for an HTTP retry client (`Idle | InFlight | Backoff | Succeeded | Failed`) "
            "with a pure `transition(state, event)` reducer and deterministic capped exponential backoff helper."
        ),
    },
    {
        "id": "coding_25",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Write a Python A* grid pathfinder `astar_grid(grid: list[list[int]], start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]` "
            "for 4-directional movement where `0` is passable and `1` is blocked, using Manhattan distance as the admissible heuristic."
        ),
    },
    {
        "id": "coding_26",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Implement Kruskal's Minimum Spanning Tree algorithm in Python as `kruskal_mst(num_vertices: int, weighted_edges: list[tuple[int, int, int]]) -> tuple[int, list[tuple[int, int, int]]]` "
            "returning total weight and chosen edges, raising `ValueError` if the undirected graph is disconnected."
        ),
    },
    {
        "id": "coding_27",
        "category": "coding",
        "is_val": True,
        "prompt": (
            "Write a Python function `levenshtein_distance(s: str, t: str) -> int` computing minimum single-character "
            "insertions, deletions, and substitutions in O(len(s) * len(t)) time and O(min(len(s), len(t))) extra space."
        ),
    },
    {
        "id": "coding_28",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Implement a Python `ConsistentHashRing(replicas: int = 64)` using `bisect` and SHA-256 virtual node keys "
            "supporting `add_node(node_id)`, `remove_node(node_id)`, and `locate(key: str) -> str | None`."
        ),
    },
    {
        "id": "coding_29",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Write a Python `TokenBucket(capacity: float, refill_per_sec: float)` rate limiter that accepts an injectable "
            "monotonic timestamp `now: float` in `allow(cost: float, now: float) -> bool` for deterministic unit testing."
        ),
    },
    {
        "id": "coding_30",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Implement Huffman coding in Python with `build_huffman_codes(text: str) -> dict[str, str]`, "
            "`huffman_compress(text: str) -> tuple[str, dict[str, str]]`, and `huffman_decompress(bits: str, codes: dict[str, str]) -> str`, "
            "correctly handling single-unique-character inputs."
        ),
    },
    {
        "id": "coding_31",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Write C functions `encode_uleb128(uint64_t val, uint8_t *dst, size_t cap)` and "
            "`decode_uleb128(const uint8_t *src, size_t len, uint64_t *out)` that check buffer bounds and reject "
            "10-byte encodings that overflow 64 bits."
        ),
    },
    {
        "id": "coding_32",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Audit this Zig bitset helper for subtle integer shift traps and rewrite it safely:\n"
            "```zig\n"
            "fn setBit(words: []u64, bit_index: usize) void {\n"
            "    const w = bit_index / 64;\n"
            "    const b = bit_index % 64;\n"
            "    words[w] |= (@as(u64, 1) << b);\n"
            "}\n"
            "```\n"
            "Explain Zig's `u6` shift-amount typing requirement, add bounds checking, and implement `countSetBits(words: []const u64) usize` using `@popCount`."
        ),
    },
    {
        "id": "coding_33",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Write an O(n) Python function `largest_histogram_area(heights: list[int]) -> int` using a monotonic increasing "
            "index stack, and trace it step-by-step on `[2, 1, 5, 6, 2, 3]`."
        ),
    },
    {
        "id": "coding_34",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Implement Algorithm R reservoir sampling in Python as `reservoir_sample(stream, k: int, rng: random.Random) -> list` "
            "and give an inductive proof that every element of an n-item stream is included with probability `k / n`."
        ),
    },
    {
        "id": "coding_35",
        "category": "coding",
        "is_val": False,
        "prompt": (
            "Write a Rust CSV single-record parser `parse_csv_line(line: &str) -> Result<Vec<String>, &'static str>` "
            "handling quoted fields containing commas and doubled-quote escapes (`\"\"`), returning an error on unterminated quotes."
        ),
    },
    {
        "id": "coding_36",
        "category": "coding",
        "is_val": True,
        "prompt": (
            "Implement Compressed Sparse Row (CSR) matrix-vector multiplication in Python as "
            "`csr_matvec(indptr: list[int], indices: list[int], values: list[float], x: list[float]) -> list[float]`, "
            "plus a helper `dense_to_csr(matrix: list[list[float]])` that skips exact zeros."
        ),
    },
    # ---- 16 Discrete/Linear/Combinatorial Math & Logic Puzzles ----
    {
        "id": "math_01",
        "category": "math",
        "is_val": False,
        "prompt": (
            "Use the Extended Euclidean Algorithm to find the unique integer `u` in `1..72` such that "
            "`19 * u = 1 (mod 73)`. Show every division and back-substitution step, then verify `19 * u mod 73`."
        ),
    },
    {
        "id": "math_02",
        "category": "math",
        "is_val": False,
        "prompt": (
            "Consider the linear recurrence `a_0 = 2`, `a_1 = 5`, and `a_n = 3*a_{n-1} - 2*a_{n-2}` for `n >= 2`. "
            "Derive the closed-form formula using the characteristic polynomial and compute the exact value of `a_8`."
        ),
    },
    {
        "id": "math_03",
        "category": "math",
        "is_val": False,
        "prompt": (
            "How many integers between `1` and `600` inclusive are divisible by at least one of `4`, `6`, or `15`? "
            "Apply the Principle of Inclusion-Exclusion carefully using pairwise and triple LCMs."
        ),
    },
    {
        "id": "math_04",
        "category": "math",
        "is_val": False,
        "prompt": (
            "A simple undirected graph has 14 vertices: 6 vertices have degree 3 and 8 vertices have degree 4. "
            "Compute the exact number of edges using the Handshaking Lemma, and determine how many edges would need to be "
            "removed to obtain a spanning tree (assuming the graph is connected)."
        ),
    },
    {
        "id": "math_05",
        "category": "math",
        "is_val": False,
        "prompt": (
            "Two fair six-sided dice are rolled independently and `M` is the maximum of the two faces shown. "
            "Tabulate `P(M = k)` for `k = 1..6` and compute the exact expected value `E[M]` as a simplified fraction."
        ),
    },
    {
        "id": "math_06",
        "category": "math",
        "is_val": False,
        "prompt": (
            "A bin holds 12 red, 12 blue, 12 green, 12 yellow, and 12 black marbles. "
            "Using the Pigeonhole Principle, find the minimum number of marbles you must draw without looking to guarantee "
            "at least 4 marbles of the same color. Justify both necessity and sufficiency."
        ),
    },
    {
        "id": "math_07",
        "category": "math",
        "is_val": False,
        "prompt": (
            "Solve the 3x3 linear system by Gaussian elimination:\n"
            "  2x + y - z = 8\n"
            " -3x - y + 2z = -11\n"
            " -2x + y + 2z = -3\n"
            "Show row operations and verify your `(x, y, z)` triple in all three equations."
        ),
    },
    {
        "id": "math_08",
        "category": "math",
        "is_val": True,
        "prompt": (
            "A semiconductor plant splits wafer production between Line Alpha (60% of volume, 2% defect rate) and "
            "Line Beta (40% of volume, 5% defect rate). Given that a randomly inspected wafer is defective, "
            "use Bayes' Theorem to compute the exact probability it came from Line Beta as a reduced fraction and percentage."
        ),
    },
    {
        "id": "math_09",
        "category": "math",
        "is_val": False,
        "prompt": (
            "Convert the decimal integer `2025` into base 16 (hexadecimal) and into base 3 (ternary). "
            "Verify both representations by expanding back to base 10."
        ),
    },
    {
        "id": "math_10",
        "category": "math",
        "is_val": False,
        "prompt": (
            "Find the prime factorization of `2520`. From the exponents, compute both the exact number of positive divisors "
            "`d(2520)` and the exact sum of all positive divisors `sigma(2520)`."
        ),
    },
    {
        "id": "math_11",
        "category": "math",
        "is_val": False,
        "prompt": (
            "Solve this 0/1 knapsack problem with maximum weight capacity `W = 11`:\n"
            "- Item 1: weight 2, value 6\n"
            "- Item 2: weight 3, value 10\n"
            "- Item 3: weight 4, value 12\n"
            "- Item 4: weight 5, value 16\n"
            "- Item 5: weight 6, value 18\n"
            "Find the maximum achievable value and list an optimal subset of items."
        ),
    },
    {
        "id": "math_12",
        "category": "math",
        "is_val": False,
        "prompt": (
            "Count the number of shortest grid paths from `(0, 0)` to `(5, 3)` moving only right `(+1, 0)` or up `(0, +1)` "
            "that do NOT pass through the blocked intersection `(2, 1)`."
        ),
    },
    {
        "id": "math_13",
        "category": "math",
        "is_val": False,
        "prompt": (
            "Compute `7^35 mod 13` cleanly using Fermat's Little Theorem to reduce the exponent, then verify the remainder "
            "with binary exponentiation by squaring."
        ),
    },
    {
        "id": "math_14",
        "category": "math",
        "is_val": False,
        "prompt": (
            "For the symmetric matrix `A = [[5, 2], [2, 2]]`, compute its trace, determinant, characteristic polynomial, "
            "both exact eigenvalues, and a pair of orthogonal eigenvectors."
        ),
    },
    {
        "id": "math_15",
        "category": "math",
        "is_val": False,
        "prompt": (
            "Evaluate both exact sums:\n"
            "1. Telescoping sum: `S_1 = sum_{k=1}^{20} 1 / (k * (k + 1))` as a reduced fraction.\n"
            "2. Finite geometric sum: `S_2 = sum_{k=0}^{6} 3 * 2^k` as an exact integer."
        ),
    },
    {
        "id": "math_16",
        "category": "math",
        "is_val": True,
        "prompt": (
            "Four engineers (Ada, Ben, Cora, Dev) are assigned to four distinct on-call slots: Slot 1, Slot 2, Slot 3, Slot 4.\n"
            "Constraints:\n"
            "- Ada is earlier than Cora.\n"
            "- Ben is immediately after Dev (Slot(Ben) = Slot(Dev) + 1).\n"
            "- Cora is not in Slot 4.\n"
            "- Dev is not in Slot 1.\n"
            "Deduce the unique valid slot assignment for all four engineers and verify each constraint."
        ),
    },
    # ---- 12 Structured JSON / Schema / Tool-Routing Tasks ----
    {
        "id": "json_01",
        "category": "structured",
        "is_val": False,
        "prompt": (
            "Convert this Kubernetes canary status note into a single raw JSON object with no surrounding text or code fences.\n\n"
            "Note: Service `checkout-api` in namespace `prod-us-west` reached 25 percent canary traffic with p99 latency 42.5 ms, "
            "zero 5xx errors, and `auto_promote` enabled.\n\n"
            "Required schema keys: `service` (string), `namespace` (string), `canary_pct` (integer), "
            "`p99_ms` (number), `error_5xx` (integer), `auto_promote` (boolean)."
        ),
    },
    {
        "id": "json_02",
        "category": "structured",
        "is_val": False,
        "prompt": (
            "Emit a raw JSON tool call (no prose, no markdown fences) to invoke `apply_sql_migration` based on this change ticket:\n"
            "Target database `billing_primary`, migration id `20260409_add_invoice_idx`, lock timeout 1500 ms, "
            "run concurrently set to true, and reviewers `[\"mchen\", \"rpatel\"]`.\n\n"
            "Required keys: `tool` (string), `database` (string), `migration_id` (string), "
            "`lock_timeout_ms` (integer), `concurrent` (boolean), `reviewers` (array of strings)."
        ),
    },
    {
        "id": "json_03",
        "category": "structured",
        "is_val": False,
        "prompt": (
            "Parse the refund note below into one strict JSON object without fences or explanation.\n\n"
            "Ticket SUP-88412: Customer requested refund of 74.50 USD for damaged speaker housing. "
            "Purchase date within 30-day window so refund is eligible. Apply tags `hardware`, `shipping-damage`.\n\n"
            "Required keys: `ticket_id` (string), `currency` (string), `amount_cents` (integer), "
            "`eligible` (boolean), `tags` (array of strings)."
        ),
    },
    {
        "id": "json_04",
        "category": "structured",
        "is_val": False,
        "prompt": (
            "Translate this scheduling request into a raw JSON payload (no commentary, no fences) for tool `create_calendar_event`.\n"
            "Request: Book 'Q3 Capacity Review' on 2026-05-14 starting at 10:30 UTC for 45 minutes with attendees "
            "alex@acme.test and priya@acme.test, recording turned off.\n\n"
            "Required keys: `action` (string), `title` (string), `start_iso` (string), "
            "`duration_minutes` (integer), `attendees` (array of strings), `record` (boolean)."
        ),
    },
    {
        "id": "json_05",
        "category": "structured",
        "is_val": False,
        "prompt": (
            "Normalize this warehouse restock alert into strict JSON with no extra text or fences.\n\n"
            "Alert: Hub `SEA-04` reports SKU `NVME-4TB-GEN5` below safety stock. Order quantity 320 units at priority `high` "
            "from approved vendors `KioxiaDist` and `MicronDirect`.\n\n"
            "Required keys: `hub` (string), `sku` (string), `reorder_qty` (integer), "
            "`priority` (string), `vendors` (array of strings)."
        ),
    },
    {
        "id": "json_06",
        "category": "structured",
        "is_val": True,
        "prompt": (
            "Convert this network operations request into a single raw JSON object (no fences, no commentary).\n\n"
            "Request: Allow inbound TCP traffic on ports 8443 through 8445 from CIDR ranges `10.24.0.0/16` and `172.18.4.0/24` "
            "in dry-run validation mode.\n\n"
            "Required keys: `effect` (string), `protocol` (string), `port_start` (integer), "
            "`port_end` (integer), `cidrs` (array of strings), `dry_run` (boolean)."
        ),
    },
    {
        "id": "json_07",
        "category": "structured",
        "is_val": False,
        "prompt": (
            "Extract the training checkpoint summary below as a strict JSON object with no surrounding prose.\n\n"
            "Summary: Run `distill_exp_19` completed epoch 4 with validation loss 1.248, learning rate 0.00025, "
            "gradient clipping 1.0, and bf16 export enabled.\n\n"
            "Required keys: `run_id` (string), `epoch` (integer), `val_loss` (number), "
            "`learning_rate` (number), `grad_clip` (number), `bf16_export` (boolean)."
        ),
    },
    {
        "id": "json_08",
        "category": "structured",
        "is_val": False,
        "prompt": (
            "Parse this flight itinerary confirmation into a single raw JSON object without code fences.\n\n"
            "Confirmation: Carrier `Pacific Air`, flight `PA402`, departing `SFO`, arriving `HND`, "
            "with zero layovers and seat `14A` confirmed.\n\n"
            "Required keys: `carrier` (string), `flight_number` (string), `origin` (string), "
            "`destination` (string), `layovers` (integer), `seat` (string)."
        ),
    },
    {
        "id": "json_09",
        "category": "structured",
        "is_val": False,
        "prompt": (
            "Produce a strict JSON tool invocation (no prose, no fences) for `label_pull_request` from this triage note:\n"
            "Repository `acme/runtime`, pull request #1294, assign reviewer `sliu`, add labels `perf`, `metal-kernel`, `needs-bench`, "
            "and leave `auto_merge` false.\n\n"
            "Required keys: `tool` (string), `repo` (string), `pr_number` (integer), "
            "`reviewer` (string), `labels` (array of strings), `auto_merge` (boolean)."
        ),
    },
    {
        "id": "json_10",
        "category": "structured",
        "is_val": False,
        "prompt": (
            "Encode this telemetry threshold breach into one raw JSON object without markdown formatting.\n\n"
            "Breach: Sensor `rack-c12-inlet` measured `temperature` at 39.4 celsius, exceeding limit 35.0 celsius; "
            "paging status is true.\n\n"
            "Required keys: `sensor_id` (string), `metric` (string), `reading` (number), "
            "`threshold` (number), `unit` (string), `paged` (boolean)."
        ),
    },
    {
        "id": "json_11",
        "category": "structured",
        "is_val": False,
        "prompt": (
            "Serialize this build artifact record into strict JSON with no extra text.\n\n"
            "Record: Artifact `libtensor-core.tar.zst`, sha256 prefix `9f4c2a1b`, byte size 18432000, "
            "supported targets `darwin-arm64` and `linux-x86_64`, cryptographically signed is true.\n\n"
            "Required keys: `artifact_name` (string), `sha256_prefix` (string), `size_bytes` (integer), "
            "`targets` (array of strings), `signed` (boolean)."
        ),
    },
    {
        "id": "json_12",
        "category": "structured",
        "is_val": True,
        "prompt": (
            "Structure this clinic scheduling note into a single raw JSON object with no fences or commentary.\n\n"
            "Note: Department `cardiology`, provider `Dr. Elena Vance`, appointment length 30 minutes, "
            "telehealth visit is false, prep checklist items `fasting-8h` and `bring-ecg`.\n\n"
            "Required keys: `department` (string), `provider` (string), `duration_min` (integer), "
            "`telehealth` (boolean), `prep_items` (array of strings)."
        ),
    },
]

assert len(TRAIN_PROMPTS) == 64
assert sum(1 for p in TRAIN_PROMPTS if p["category"] == "coding") == 36
assert sum(1 for p in TRAIN_PROMPTS if p["category"] == "math") == 16
assert sum(1 for p in TRAIN_PROMPTS if p["category"] == "structured") == 12
assert sum(1 for p in TRAIN_PROMPTS if p["is_val"]) == 8
assert sum(1 for p in TRAIN_PROMPTS if p["is_val"] and p["category"] == "coding") == 4
assert sum(1 for p in TRAIN_PROMPTS if p["is_val"] and p["category"] == "math") == 2
assert sum(1 for p in TRAIN_PROMPTS if p["is_val"] and p["category"] == "structured") == 2


# ============================================================================
# 3. Hard Programmatic Zero-Leakage Assertion
# ============================================================================

BANNED_LEAK_REGEXES: Tuple[Tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pat, flags=re.IGNORECASE | re.DOTALL))
    for name, pat in (
        ("merge_intervals", r"\bmerge_intervals\b"),
        ("first_occurrence", r"\bfirst_occurrence\b"),
        ("LRUCache", r"\bLRUCache\b"),
        ("lru_cache", r"\blru_cache\b"),
        ("least_recently_used", r"\bleast\s+recently\s+used\b"),
        ("topo_sort", r"\btopo_sort\b"),
        ("toposort", r"\btoposort\b"),
        ("topological_sort", r"\btopological\s+(?:sort|order)"),
        ("rle_encode", r"\brle_encode\b"),
        ("rle_decode", r"\brle_decode\b"),
        ("run_length_encoding", r"\brun[- ]length\s+encod"),
        ("eval_expr", r"\beval_expr\b"),
        ("SpecRingConfig", r"\bSpecRingConfig\b"),
        ("RING_GUARD_SLOTS", r"\bRING_GUARD_SLOTS\b"),
        ("rollbackRejectedSuffix", r"\brollbackRejectedSuffix\b"),
        ("clearLsaSlotValid", r"\bclearLsaSlotValid\b"),
        ("mod_7", r"\bmod\s*7\b"),
        ("poly_mod7", r"n\^2\s*\+\s*3n\s*\+\s*11"),
        ("98_units", r"\b98\s+units\b"),
        ("crt_5_7_9", r"mod\s*5.*mod\s*7.*mod\s*9"),
        ("chinese_remainder", r"\bchinese\s+remainder\b"),
        ("v0.3.1", r"\bv0\.3\.1\b"),
        ("3p_hidden", r"\b3p_hidden\b"),
        ("LoopCD", r"\bLoopCD\b"),
        ("exact_parity", r"\bexact_parity\b"),
        ("133.26", r"\b133\.26\b"),
        ("clang_diag_inspect", r"\bclang_diag_inspect\b"),
        ("regalloc.rs", r"\bregalloc\.rs\b"),
    )
)


def _normalize_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(words: Sequence[str], n: int = 7) -> set[Tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def assert_no_leakage(
    train_prompts: Sequence[Dict[str, Any]],
    eval_prompts: Dict[str, str],
    ngram_n: int = 7,
) -> Dict[str, Any]:
    """Fail hard if any banned regex or normalized 7-gram overlaps eval prompts."""
    violations: List[str] = []

    eval_ngrams: Dict[str, set[Tuple[str, ...]]] = {
        eid: _ngrams(_normalize_words(etext), n=ngram_n)
        for eid, etext in eval_prompts.items()
    }

    for entry in train_prompts:
        pid = entry["id"]
        text = entry["prompt"]
        for rname, pat in BANNED_LEAK_REGEXES:
            if pat.search(text):
                violations.append(f"regex:{rname} matched in {pid}")
        t_grams = _ngrams(_normalize_words(text), n=ngram_n)
        for eid, e_grams in eval_ngrams.items():
            shared = t_grams & e_grams
            if shared:
                sample = " ".join(next(iter(shared)))
                violations.append(f"{ngram_n}gram_overlap:{pid}<->{eid}:'{sample}' (count={len(shared)})")

    if violations:
        msg = "\n  ".join(violations[:25])
        raise AssertionError(f"LEAKAGE DETECTED ({len(violations)} violations):\n  {msg}")

    return {
        "n_train_prompts": len(train_prompts),
        "n_eval_prompts": len(eval_prompts),
        "n_regex_rules": len(BANNED_LEAK_REGEXES),
        "ngram_n": ngram_n,
        "regex_hits": 0,
        "ngram_overlaps": 0,
        "status": "PASS_ZERO_LEAKAGE",
    }


def prompts_fingerprint(train_prompts: Sequence[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for p in train_prompts:
        h.update(f"{p['id']}|{p['category']}|{p['is_val']}|{p['prompt']}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def model_identity_fingerprint(model_dir: Path) -> str:
    """Hash teacher model config.json bytes + safetensors index/shard names, sizes, and mtimes."""
    h = hashlib.sha256()
    resolved = model_dir.resolve()
    cfg_path = resolved / "config.json"
    if cfg_path.is_file():
        h.update(b"config.json\0")
        h.update(cfg_path.read_bytes())
    else:
        h.update(b"config.json:MISSING\0")

    idx_path = resolved / "model.safetensors.index.json"
    if idx_path.is_file():
        h.update(b"index.json\0")
        h.update(idx_path.read_bytes())

    for sp in sorted(resolved.glob("*.safetensors")):
        st = sp.stat()
        h.update(f"shard|{sp.name}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def precompute_fingerprint(
    *,
    train_prompts: Sequence[Dict[str, Any]],
    rollouts: Sequence[Dict[str, Any]],
    max_tokens: Optional[int],
    model_dir: Path,
) -> str:
    """Hash prompt text, max_tokens, actual rollout token IDs, and teacher model identity."""
    h = hashlib.sha256()
    h.update(f"prompts={prompts_fingerprint(train_prompts)}\n".encode("utf-8"))
    h.update(f"max_tokens={max_tokens}\n".encode("utf-8"))
    h.update(f"model={model_identity_fingerprint(model_dir)}\n".encode("utf-8"))
    for rec in rollouts:
        pid = rec.get("prompt_id", "")
        p_toks = rec.get("prompt_tokens", [])
        g_toks = rec.get("gen_tokens", [])
        f_toks = rec.get("full_tokens", [])
        h.update(f"rec|{pid}|{int(bool(rec.get('is_val', False)))}|{rec.get('assistant_start', len(p_toks))}\n".encode("utf-8"))
        h.update(json.dumps(p_toks, separators=(",", ":")).encode("utf-8"))
        h.update(b"|")
        h.update(json.dumps(g_toks, separators=(",", ":")).encode("utf-8"))
        h.update(b"|")
        h.update(json.dumps(f_toks, separators=(",", ":")).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:32]


def validate_lora_ranks(r_qkvg: int, r_o: int, r_mlp: int) -> None:
    """Validate LoRA ranks match `nano-glimmer --loop-adapter` constraints (`0..256`)."""
    for name, val in (("r_qkvg", r_qkvg), ("r_o", r_o), ("r_mlp", r_mlp)):
        if not isinstance(val, int) or isinstance(val, bool) or val < 0 or val > 256:
            raise ValueError(f"Invalid LoRA rank {name}={val}: must be an integer in 0..256")


def tier_rng_seed(base_seed: int, tier_id: str) -> int:
    """Deterministic per-tier RNG seed independent of PYTHONHASHSEED."""
    offset = int.from_bytes(hashlib.sha256(tier_id.encode("utf-8")).digest()[:4], "little") % 10000
    return int(base_seed) + offset


# ============================================================================
# 4. Teacher Rollout Generator (`nano-glimmer --batch B`)
# ============================================================================


def _run_glimmer_batch_rollouts(
    *,
    binary: Path,
    model_dir: Path,
    draft_dir: Optional[Path],
    shaders_dir: Path,
    prompt_token_lists: Sequence[Sequence[int]],
    max_tokens: int,
    max_ctx: int,
    draft_block: int = 8,
) -> Tuple[List[List[int]], Dict[str, Any]]:
    b_size = len(prompt_token_lists)
    if b_size not in (1, 2, 4, 8):
        raise ValueError(f"nano-glimmer --batch must be 1, 2, 4, or 8; got {b_size}")

    rec_before = ev.recovery_count()
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
        for toks in prompt_token_lists:
            tf.write(",".join(str(int(x)) for x in toks) + "\n")
        tmp_path = Path(tf.name)

    try:
        cmd: List[str] = [
            str(binary),
            "--model",
            str(model_dir),
            "--shaders",
            str(shaders_dir),
            "--raw",
            "--disable-ane",
            "--max-tokens",
            str(max_tokens),
            "--max-ctx",
            str(max_ctx),
            "--repeats",
            "1",
        ]
        if draft_dir is not None:
            cmd.extend(["--draft", str(draft_dir), "--draft-block", str(draft_block)])
        else:
            cmd.append("--no-draft")

        if b_size > 1:
            cmd.extend(["--batch", str(b_size), "--batch-prompt-tokens", str(tmp_path)])
        else:
            cmd.extend(["--prompt-tokens", ",".join(str(int(x)) for x in prompt_token_lists[0])])

        with ev.gpu_lock():
            proc = subprocess.run(
                cmd,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=900,
            )
        rec_after = ev.recovery_count()
        if rec_before is not None and rec_after is not None and rec_after != rec_before:
            raise RuntimeError(f"IOAccelerator recoveryCount incremented: {rec_before} -> {rec_after}!")
        if proc.returncode != 0:
            raise RuntimeError(f"nano-glimmer failed (rc={proc.returncode}): {proc.stderr[-1000:]}")
        stats = ev.parse_stats_line(proc.stderr)
        if b_size > 1:
            lanes = ev.parse_gen_tokens_batch(proc.stdout, b_size)
        else:
            lanes = [ev.parse_gen_tokens(proc.stdout)]
        return lanes, stats
    finally:
        with contextlib.suppress(OSError):
            tmp_path.unlink()


def generate_teacher_rollouts(args: argparse.Namespace) -> Path:
    eval_prompts = ev.get_eval_raw_prompts("all")
    leak_info = assert_no_leakage(TRAIN_PROMPTS, eval_prompts)
    print(f"[rollouts] Zero-leakage check passed: {leak_info}", flush=True)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = out_dir / "teacher_rollouts.json"
    fp = prompts_fingerprint(TRAIN_PROMPTS)

    if rollouts_path.is_file() and not args.force_rollouts:
        existing = json.loads(rollouts_path.read_text(encoding="utf-8"))
        if (
            existing.get("fingerprint") == fp
            and existing.get("max_tokens") == args.max_tokens
            and len(existing.get("rollouts", [])) == len(TRAIN_PROMPTS)
        ):
            print(f"[rollouts] Reusing cached {rollouts_path} ({len(existing['rollouts'])} rollouts)", flush=True)
            return rollouts_path

    # 1. Tokenize all 64 prompts via nano-glimmer --raw --tokenize
    tokenized: List[Tuple[Dict[str, Any], List[int]]] = []
    for entry in TRAIN_PROMPTS:
        rendered = ev.render_glimmer_prompt(entry["prompt"], strength=8)
        ids = ev.run_tokenize(args.nano_bin, args.nano_model, args.nano_shaders, rendered)
        if not ids:
            raise RuntimeError(f"Empty prompt tokens for {entry['id']}")
        if ids[0] != BOS_TOKEN_ID:
            raise RuntimeError(f"Expected leading BOS {BOS_TOKEN_ID} for {entry['id']}, got {ids[0]}")
        if len(ids) >= 2 and ids[0] == BOS_TOKEN_ID and ids[1] == BOS_TOKEN_ID:
            raise RuntimeError(f"Double BOS detected for {entry['id']}: {ids[:4]}")
        tokenized.append((entry, ids))

    draft_dir = None if args.no_draft else (args.nano_draft if args.nano_draft.is_dir() else None)
    b_size = int(args.batch_size)
    if b_size not in (1, 2, 4, 8):
        raise ValueError(f"--batch-size must be 1, 2, 4, or 8; got {b_size}")

    records: List[Dict[str, Any]] = []
    t0 = time.monotonic()
    for start in range(0, len(tokenized), b_size):
        chunk = tokenized[start : start + b_size]
        # Pad final partial chunk if ever not divisible by b_size (64 is divisible by 1,2,4,8).
        sub_b = len(chunk)
        if sub_b not in (1, 2, 4, 8):
            for entry, p_ids in chunk:
                lanes, st = _run_glimmer_batch_rollouts(
                    binary=args.nano_bin,
                    model_dir=args.nano_model,
                    draft_dir=draft_dir,
                    shaders_dir=args.nano_shaders,
                    prompt_token_lists=[p_ids],
                    max_tokens=args.max_tokens,
                    max_ctx=args.max_ctx,
                    draft_block=args.draft_block,
                )
                gen = lanes[0]
                if not gen:
                    raise RuntimeError(f"Empty generation for {entry['id']}")
                records.append(_make_rollout_record(entry, p_ids, gen))
        else:
            lanes, st = _run_glimmer_batch_rollouts(
                binary=args.nano_bin,
                model_dir=args.nano_model,
                draft_dir=draft_dir,
                shaders_dir=args.nano_shaders,
                prompt_token_lists=[p_ids for _, p_ids in chunk],
                max_tokens=args.max_tokens,
                max_ctx=args.max_ctx,
                draft_block=args.draft_block,
            )
            for (entry, p_ids), gen in zip(chunk, lanes):
                if not gen:
                    raise RuntimeError(f"Empty generation for {entry['id']}")
                records.append(_make_rollout_record(entry, p_ids, gen))
            print(
                f"[rollouts] batch {start // b_size + 1}/{(len(tokenized) + b_size - 1) // b_size} "
                f"({len(records)}/{len(tokenized)}) dec={st.get('decode_tok_s')} tok/s "
                f"acc={st.get('mean_acc_x100')} alloc={st.get('metal_alloc_mib')} MiB",
                flush=True,
            )

    p_lens = [r["n_prompt"] for r in records]
    g_lens = [r["n_gen"] for r in records]
    f_lens = [len(r["full_tokens"]) for r in records]
    summary = {
        "n_total": len(records),
        "n_train": sum(1 for r in records if not r["is_val"]),
        "n_val": sum(1 for r in records if r["is_val"]),
        "prompt_len_min_med_max": [min(p_lens), round(statistics.median(p_lens), 1), max(p_lens)],
        "gen_len_min_med_max": [min(g_lens), round(statistics.median(g_lens), 1), max(g_lens)],
        "full_len_min_med_max": [min(f_lens), round(statistics.median(f_lens), 1), max(f_lens)],
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fingerprint": fp,
        "max_tokens": args.max_tokens,
        "max_ctx": args.max_ctx,
        "summary": summary,
        "rollouts": records,
    }
    rollouts_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[rollouts] Saved {rollouts_path}: {json.dumps(summary)}", flush=True)
    return rollouts_path


def _make_rollout_record(entry: Dict[str, Any], prompt_tokens: List[int], gen_tokens: List[int]) -> Dict[str, Any]:
    full = list(prompt_tokens) + list(gen_tokens)
    if len(full) >= 2 and full[0] == BOS_TOKEN_ID and full[1] == BOS_TOKEN_ID:
        raise RuntimeError(f"Double BOS in full_tokens for {entry['id']}")
    return {
        "prompt_id": entry["id"],
        "category": entry["category"],
        "is_val": bool(entry["is_val"]),
        "prompt_tokens": list(prompt_tokens),
        "gen_tokens": list(gen_tokens),
        "full_tokens": full,
        "assistant_start": len(prompt_tokens),
        "n_prompt": len(prompt_tokens),
        "n_gen": len(gen_tokens),
    }


# ============================================================================
# 5. MLX Model Loading, Precomputation, 2-Stage Training & Export
# ============================================================================


def _import_mlx():
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_vlm.models.base import create_attention_mask, scaled_dot_product_attention
    from mlx_vlm.models.muse_glimmer.config import ModelConfig
    from mlx_vlm.models.muse_glimmer.language import LanguageModel, _centered_rms_norm

    return (
        mx,
        nn,
        optim,
        create_attention_mask,
        scaled_dot_product_attention,
        ModelConfig,
        LanguageModel,
        _centered_rms_norm,
    )


def load_frozen_mlx_glimmer(mlx_model_dir: Path):
    """Load 4-bit MLX Muse-Glimmer LanguageModel (`model.language_model.* -> model.*`)."""
    mx, nn, _, _, _, ModelConfig, LanguageModel, _ = _import_mlx()

    cfg_path = mlx_model_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing MLX model config.json: {cfg_path}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_cfg = ModelConfig.from_dict(raw_cfg)
    text_cfg = model_cfg.text_config

    lm = LanguageModel(text_cfg)
    qcfg = raw_cfg.get("quantization") or raw_cfg.get("quantization_config") or {}
    group_size = int(qcfg.get("group_size", 64))
    bits = int(qcfg.get("bits", 4))
    mode = str(qcfg.get("mode", "affine"))
    nn.quantize(lm, group_size=group_size, bits=bits, mode=mode)

    index_path = mlx_model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_files = sorted(
            {
                fname
                for k, fname in weight_map.items()
                if k.startswith("model.language_model.") or k.startswith("lm_head.")
            }
        )
    else:
        shard_files = sorted(p.name for p in mlx_model_dir.glob("*.safetensors"))

    mapped: List[Tuple[str, Any]] = []
    for shard in shard_files:
        weights = mx.load(str(mlx_model_dir / shard))
        for k, v in weights.items():
            if k.startswith("model.language_model."):
                mapped.append(("model." + k[len("model.language_model.") :], v))
            elif k.startswith("lm_head."):
                mapped.append((k, v))

    lm.load_weights(mapped, strict=True)
    lm.freeze()
    mx.eval(lm.parameters())
    print(
        f"[mlx] Loaded frozen LanguageModel from {mlx_model_dir} "
        f"(layers={len(lm.layers)}, bits={bits}, gs={group_size}, mode={mode}, "
        f"active={mx.get_active_memory() / 1024**3:.2f} GiB)",
        flush=True,
    )
    return lm


def make_causal_masks(lm, x_seq):
    """Build exact causal full & sliding-window masks matching LanguageModel.__call__."""
    _, _, _, create_attention_mask, _, _, _, _ = _import_mlx()
    full_mask = create_attention_mask(x_seq, None)
    sliding_mask = create_attention_mask(x_seq, None, window_size=lm.model.sliding_window)
    return full_mask, sliding_mask


def precompute_teacher_and_pass1(
    *,
    lm,
    rollouts: Sequence[Dict[str, Any]],
    out_dir: Path,
    max_seq_len: int,
    fingerprint: str,
    force: bool = False,
) -> Path:
    """Run 52L teacher once per rollout (or incrementally add h_23/h_27/h_31 from h_19)."""
    mx, _, _, _, _, _, _, _ = _import_mlx()
    cache_dir = out_dir / "precomputed"
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    required_keys = {"h_15", "h_19", "h_23", "h_27", "h_31", "h_35", "h_37", "h_39", "h_43", "h_final_normed"}

    if manifest_path.is_file() and not force:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("fingerprint") == fingerprint
            and manifest.get("max_seq_len") == max_seq_len
            and len(manifest.get("items", [])) == len(rollouts)
            and all((cache_dir / item["file"]).is_file() for item in manifest["items"])
        ):
            sample0 = mx.load(str(cache_dir / manifest["items"][0]["file"]))
            if required_keys.issubset(sample0.keys()):
                print(f"[precompute] Reusing cached {cache_dir} ({len(manifest['items'])} sequences)", flush=True)
                return manifest_path
            if "h_19" in sample0 and {"h_15", "h_35", "h_37", "h_39", "h_43", "h_final_normed"}.issubset(sample0.keys()):
                print(f"[precompute] Incrementally augmenting h_23/h_27/h_31 from h_19 for {len(rollouts)} sequences...", flush=True)
                t0 = time.monotonic()
                for idx, item in enumerate(manifest["items"]):
                    fpath = cache_dir / item["file"]
                    saved = dict(mx.load(str(fpath)))
                    h = saved["h_19"][None, :, :]
                    full_mask, sliding_mask = make_causal_masks(lm, h)
                    for phys_idx in range(20, 32):
                        layer = lm.layers[phys_idx]
                        mask = sliding_mask if layer.is_sliding else full_mask
                        h = layer(h, mask=mask, cache=None)
                        if phys_idx in (23, 27, 31):
                            saved[f"h_{phys_idx}"] = h[0].astype(mx.bfloat16)
                    mx.eval(saved)
                    mx.save_safetensors(str(fpath), saved)
                    if (idx + 1) % 16 == 0 or (idx + 1) == len(manifest["items"]):
                        mx.clear_cache()
                        print(f"[precompute-aug] {idx + 1}/{len(manifest['items'])} done elapsed={time.monotonic() - t0:.1f}s", flush=True)
                manifest["augmented_layers"] = [23, 27, 31]
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                mx.clear_cache()
                return manifest_path

    capture_layers = {15, 19, 23, 27, 31, 35, 37, 39, 43}
    items: List[Dict[str, Any]] = []
    t0 = time.monotonic()

    for idx, rec in enumerate(rollouts):
        full_tokens = rec["full_tokens"][:max_seq_len]
        seq_len = len(full_tokens)
        asst_start = min(int(rec["assistant_start"]), max(0, seq_len - 1))
        fname = f"seq_{idx:03d}.safetensors"
        fpath = cache_dir / fname

        ids_mx = mx.array([full_tokens], dtype=mx.int32)
        h = lm.model.embed_norm(lm.model.embed_tokens(ids_mx))
        full_mask, sliding_mask = make_causal_masks(lm, h)

        saved: Dict[str, Any] = {}
        for phys_idx, layer in enumerate(lm.layers):
            mask = sliding_mask if layer.is_sliding else full_mask
            h = layer(h, mask=mask, cache=None)
            if phys_idx in capture_layers:
                saved[f"h_{phys_idx}"] = h[0].astype(mx.bfloat16)
        saved["h_final_normed"] = lm.model.norm(h)[0].astype(mx.bfloat16)

        mx.eval(saved)
        mx.save_safetensors(str(fpath), saved)

        items.append(
            {
                "idx": idx,
                "prompt_id": rec["prompt_id"],
                "category": rec["category"],
                "is_val": bool(rec["is_val"]),
                "seq_len": seq_len,
                "assistant_start": asst_start,
                "file": fname,
            }
        )
        if (idx + 1) % 8 == 0 or (idx + 1) == len(rollouts):
            mx.clear_cache()
            print(
                f"[precompute] {idx + 1}/{len(rollouts)} seqs done "
                f"(last L={seq_len}, peak={mx.get_peak_memory() / 1024**3:.2f} GiB, "
                f"elapsed={time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fingerprint": fingerprint,
        "max_seq_len": max_seq_len,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "items": items,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    mx.clear_cache()
    return manifest_path


def init_tier_params(
    *,
    lm,
    tier: TierConfig,
    r_qkvg: int,
    r_o: int,
    r_mlp: int,
    seed: int,
) -> Dict[str, Any]:
    """Initialize FP32 master adapter parameters matching Step 1 schema & Climb 15 spec."""
    validate_lora_ranks(r_qkvg, r_o, r_mlp)
    mx, _, _, _, _, _, _, _ = _import_mlx()
    mx.random.seed(seed)

    params: Dict[str, Any] = {
        "blend.alpha": mx.full((HIDDEN_SIZE,), 0.15, dtype=mx.float32),
    }

    pass2_set = set(tier.pass2_steps)
    std_h = 1.0 / math.sqrt(float(HIDDEN_SIZE))
    std_o = 1.0 / math.sqrt(float(Q_DIM))

    for s in tier.adapted_steps:
        phys = tier.sched_phys[s]
        layer = lm.layers[phys]
        w_in = layer.input_layernorm.weight.astype(mx.float32)
        w_pa = layer.post_attention_layernorm.weight.astype(mx.float32)
        w_pf = layer.pre_feedforward_layernorm.weight.astype(mx.float32)
        w_pff = layer.post_feedforward_layernorm.weight.astype(mx.float32)

        if s in pass2_set:
            # 0.5x gentle residual contraction on Pass-2 post norms at step 0
            pa_init = 0.5 * (1.0 + w_pa) - 1.0
            pff_init = 0.5 * (1.0 + w_pff) - 1.0
        else:
            # Exact 1.0x identity init on Coda stitch layers
            pa_init = w_pa
            pff_init = w_pff

        step_p: Dict[str, Any] = {
            "in_norm": w_in,
            "pa_norm": pa_init,
            "pf_norm": w_pf,
            "pff_norm": pff_init,
        }
        if r_qkvg > 0:
            step_p["a_qkvg"] = mx.random.normal((r_qkvg, HIDDEN_SIZE), dtype=mx.float32) * std_h
            step_p["b_qkvg"] = mx.zeros((QKVG_DIM, r_qkvg), dtype=mx.float32)
        if r_o > 0:
            step_p["a_o"] = mx.random.normal((r_o, Q_DIM), dtype=mx.float32) * std_o
            step_p["b_o"] = mx.zeros((HIDDEN_SIZE, r_o), dtype=mx.float32)
        if r_mlp > 0:
            step_p["a_gu"] = mx.random.normal((2 * r_mlp, HIDDEN_SIZE), dtype=mx.float32) * std_h
            step_p["b_mlp"] = mx.zeros((HIDDEN_SIZE, r_mlp), dtype=mx.float32)
        params[f"step.{s}"] = step_p

    mx.eval(params)
    return params


def build_meta_cfg_words(
    tier: TierConfig,
    r_qkvg: int,
    r_o: int,
    r_mlp: int,
) -> List[int]:
    """Construct exact Step 1 `meta.cfg` uint32[16] header."""
    validate_lora_ranks(r_qkvg, r_o, r_mlp)
    words = [
        LOOP_MAGIC,
        tier.sched_len,
        int(r_qkvg),
        int(r_o),
        int(r_mlp),
        int(tier.anchor_step),
        int(tier.blend_step),
        int(tier.trace_steps[0]),
        int(tier.trace_steps[1]),
        int(tier.trace_steps[2]),
        int(tier.trace_steps[3]),
        int(tier.trace_steps[4]),
        0,
        0,
        0,
        0,
    ]
    assert len(words) == 16
    assert words[0] == 0x4C4F4F50
    return words


def save_loop_adapter(
    *,
    params: Dict[str, Any],
    tier: TierConfig,
    r_qkvg: int,
    r_o: int,
    r_mlp: int,
    out_path: Path,
) -> Path:
    """Export trained master FP32 params to Step 1's exact BF16 `.safetensors` schema."""
    validate_lora_ranks(r_qkvg, r_o, r_mlp)
    mx, _, _, _, _, _, _, _ = _import_mlx()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg_words = build_meta_cfg_words(tier, r_qkvg, r_o, r_mlp)
    tensors: Dict[str, Any] = {
        "meta.cfg": mx.array(cfg_words, dtype=mx.uint32),
        "blend.alpha": params["blend.alpha"].astype(mx.bfloat16),
    }
    assert tensors["meta.cfg"].shape == (16,)
    assert tensors["blend.alpha"].shape == (HIDDEN_SIZE,)

    expected_shapes: Dict[str, Tuple[int, ...]] = {
        "in_norm": (HIDDEN_SIZE,),
        "pa_norm": (HIDDEN_SIZE,),
        "pf_norm": (HIDDEN_SIZE,),
        "pff_norm": (HIDDEN_SIZE,),
    }
    if r_qkvg > 0:
        expected_shapes["a_qkvg"] = (r_qkvg, HIDDEN_SIZE)
        expected_shapes["b_qkvg"] = (QKVG_DIM, r_qkvg)
    if r_o > 0:
        expected_shapes["a_o"] = (r_o, Q_DIM)
        expected_shapes["b_o"] = (HIDDEN_SIZE, r_o)
    if r_mlp > 0:
        expected_shapes["a_gu"] = (2 * r_mlp, HIDDEN_SIZE)
        expected_shapes["b_mlp"] = (HIDDEN_SIZE, r_mlp)

    for s in tier.adapted_steps:
        sp = params[f"step.{s}"]
        for key, exp_shape in expected_shapes.items():
            raw = sp[key]
            if key in ("b_qkvg", "b_o", "b_mlp"):
                raw = raw * LORA_SCALE
            t = raw.astype(mx.bfloat16)
            if tuple(t.shape) != exp_shape:
                raise ValueError(f"Shape mismatch for step.{s}.{key}: {t.shape} != {exp_shape}")
            tensors[f"step.{s}.{key}"] = t

    mx.eval(tensors)
    mx.save_safetensors(str(out_path), tensors)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[export] Saved {out_path} ({len(tensors)} tensors, {size_mb:.2f} MiB)", flush=True)
    return out_path


def adapted_layer_forward(layer, x, sp: Dict[str, Any], mask):
    """Exact MLX forward of one adapted Muse-Glimmer layer matching Step 1 Metal kernels."""
    mx, nn, _, _, scaled_dot_product_attention, _, _, _centered_rms_norm = _import_mlx()

    in_w = sp["in_norm"].astype(mx.bfloat16)
    pa_w = sp["pa_norm"].astype(mx.bfloat16)
    pf_w = sp["pf_norm"].astype(mx.bfloat16)
    pff_w = sp["pff_norm"].astype(mx.bfloat16)

    residual = x
    x_in = _centered_rms_norm(x, in_w, layer.input_layernorm.eps)

    attn = layer.self_attn
    batch, length, _ = x_in.shape
    q = attn.q_proj(x_in)
    k = attn.k_proj(x_in)
    v = attn.v_proj(x_in)
    g = attn.gate_proj(x_in)

    # Low-rank QKVG delta added in FP32: [Q(4096), K(256), V(256), G(4096)]
    if "a_qkvg" in sp and "b_qkvg" in sp and sp["a_qkvg"].shape[0] > 0:
        a_qkvg = sp["a_qkvg"].astype(mx.bfloat16)
        b_qkvg = sp["b_qkvg"].astype(mx.bfloat16)
        q_dim = attn.n_heads * attn.head_dim
        kv_dim = attn.n_kv_heads * attn.head_dim
        k_end = q_dim + kv_dim
        v_end = k_end + kv_dim
        g_end = v_end + q_dim
        h_qkvg = x_in @ a_qkvg.T
        dqkvg = (h_qkvg.astype(mx.float32) @ b_qkvg.astype(mx.float32).T) * LORA_SCALE
        q = (q.astype(mx.float32) + dqkvg[..., 0:q_dim]).astype(mx.bfloat16)
        k = (k.astype(mx.float32) + dqkvg[..., q_dim:k_end]).astype(mx.bfloat16)
        v = (v.astype(mx.float32) + dqkvg[..., k_end:v_end]).astype(mx.bfloat16)
        g = (g.astype(mx.float32) + dqkvg[..., v_end:g_end]).astype(mx.bfloat16)

    queries = q.reshape(batch, length, attn.n_heads, attn.head_dim)
    keys = k.reshape(batch, length, attn.n_kv_heads, attn.head_dim)
    values = v.reshape(batch, length, attn.n_kv_heads, attn.head_dim)

    queries = attn.qk_norm(queries)
    queries = (queries.astype(mx.float32) * attn.qk_scale_factor).astype(queries.dtype)
    queries = queries.transpose(0, 2, 1, 3)
    keys = attn.qk_norm(keys).transpose(0, 2, 1, 3)
    values = values.transpose(0, 2, 1, 3)

    if attn.use_rope:
        queries = attn.rope(queries, offset=0)
        keys = attn.rope(keys, offset=0)

    output = scaled_dot_product_attention(
        queries,
        keys,
        values,
        cache=None,
        scale=attn.scale,
        mask=mask,
    )
    output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
    aout = output * mx.sigmoid(g)

    # Low-rank O delta added in FP32
    o_base = attn.o_proj(aout)
    if "a_o" in sp and "b_o" in sp and sp["a_o"].shape[0] > 0:
        a_o = sp["a_o"].astype(mx.bfloat16)
        b_o = sp["b_o"].astype(mx.bfloat16)
        do = ((aout @ a_o.T).astype(mx.float32) @ b_o.astype(mx.float32).T) * LORA_SCALE
        attn_out = (o_base.astype(mx.float32) + do).astype(mx.bfloat16)
    else:
        attn_out = o_base

    residual = residual + _centered_rms_norm(attn_out, pa_w, layer.post_attention_layernorm.eps)
    x_pf = _centered_rms_norm(residual, pf_w, layer.pre_feedforward_layernorm.eps)

    # Parallel low-rank SwiGLU added in FP32 to down_proj output
    mlp_base = layer.mlp(x_pf)
    if "a_gu" in sp and "b_mlp" in sp and sp["b_mlp"].shape[1] > 0:
        a_gu = sp["a_gu"].astype(mx.bfloat16)
        b_mlp = sp["b_mlp"].astype(mx.bfloat16)
        gu = (x_pf @ a_gu.T).astype(mx.float32)
        r_mlp = b_mlp.shape[1]
        z = nn.silu(gu[..., :r_mlp]) * gu[..., r_mlp:]
        dmlp = (z @ b_mlp.astype(mx.float32).T) * LORA_SCALE
        mlp_out = (mlp_base.astype(mx.float32) + dmlp).astype(mx.bfloat16)
    else:
        mlp_out = mlp_base

    return residual + _centered_rms_norm(mlp_out, pff_w, layer.post_feedforward_layernorm.eps)


def blend_hidden(h_p1, h_anchor, alpha_master):
    mx, _, _, _, _, _, _, _ = _import_mlx()
    alpha_f32 = alpha_master.astype(mx.bfloat16).astype(mx.float32)
    out = h_p1.astype(mx.float32) + alpha_f32 * (h_anchor.astype(mx.float32) - h_p1.astype(mx.float32))
    return out.astype(mx.bfloat16)


def hidden_match_loss(pred, tgt):
    mx, _, _, _, _, _, _, _ = _import_mlx()
    p = pred.astype(mx.float32)
    t = tgt.astype(mx.float32)
    rel_l1 = mx.mean(mx.abs(p - t)) / (mx.mean(mx.abs(t)) + 1e-6)
    dot = mx.sum(p * t, axis=-1)
    p_norm = mx.sqrt(mx.sum(p * p, axis=-1) + 1e-8)
    t_norm = mx.sqrt(mx.sum(t * t, axis=-1) + 1e-8)
    cos_loss = mx.mean(1.0 - dot / (p_norm * t_norm))
    return rel_l1 + cos_loss


def project_glimmer_logits(lm, h_normed):
    mx, _, _, _, _, _, _, _ = _import_mlx()
    logits = lm.lm_head(h_normed).astype(mx.float32) * float(lm.output_multiplier)
    softcap = float(lm.final_logit_softcapping)
    return mx.tanh(logits / softcap) * softcap


def select_kl_positions(seq_len: int, assistant_start: int, max_pos: int, rng: random.Random) -> List[int]:
    """Select up to `max_pos` token positions prioritizing assistant rollout tokens."""
    if seq_len <= max_pos:
        return list(range(seq_len))
    asst_positions = list(range(assistant_start, seq_len))
    if len(asst_positions) >= max_pos:
        # Always keep the first 32 assistant tokens (thinking/header transition) + random sample of the rest.
        head_k = min(32, max_pos // 4)
        head = asst_positions[:head_k]
        tail_sample = sorted(rng.sample(asst_positions[head_k:], max_pos - head_k))
        return head + tail_sample
    need_prompt = max_pos - len(asst_positions)
    prompt_positions = list(range(0, assistant_start))
    if len(prompt_positions) <= need_prompt:
        return prompt_positions + asst_positions
    prompt_sample = sorted(rng.sample(prompt_positions, need_prompt))
    return prompt_sample + asst_positions


def _tree_add(a, b):
    if isinstance(a, dict):
        return {k: _tree_add(a[k], b[k]) for k in a}
    return a + b


def _tree_scale(a, scale: float):
    if isinstance(a, dict):
        return {k: _tree_scale(a[k], scale) for k in a}
    return a * scale


def _tree_zero_like(a):
    mx, _, _, _, _, _, _, _ = _import_mlx()
    if isinstance(a, dict):
        return {k: _tree_zero_like(v) for k, v in a.items()}
    return mx.zeros_like(a)


def _clip_grad_tree(grads, max_norm: float):
    mx, _, _, _, _, _, _, _ = _import_mlx()
    from mlx.utils import tree_flatten

    leaves = [v for _, v in tree_flatten(grads)]
    sq_sum = mx.array(0.0, dtype=mx.float32)
    for g in leaves:
        sq_sum = sq_sum + mx.sum(g.astype(mx.float32) * g.astype(mx.float32))
    total_norm = mx.sqrt(sq_sum + 1e-12)
    clip_coef = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(max_norm, dtype=mx.float32) / (total_norm + 1e-6))
    return _tree_scale(grads, clip_coef), total_norm


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def load_tier_dataset(manifest_path: Path, tier: TierConfig) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load only the precomputed tensors required for `tier` into train/val lists."""
    mx, _, _, _, _, _, _, _ = _import_mlx()
    cache_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    need_keys = {
        "h_anchor": f"h_{tier.anchor_teacher_layer}",
        "h_p1": tier.p1_cache_key,
        "tgt_main": f"h_{tier.s1_main_teacher_layer}",
        "h_final_normed": "h_final_normed",
    }
    if tier.s1_aux_teacher_layer is not None:
        need_keys["tgt_aux"] = f"h_{tier.s1_aux_teacher_layer}"

    train_ds: List[Dict[str, Any]] = []
    val_ds: List[Dict[str, Any]] = []
    for item in manifest["items"]:
        raw = mx.load(str(cache_dir / item["file"]))
        rec: Dict[str, Any] = {
            "prompt_id": item["prompt_id"],
            "category": item["category"],
            "seq_len": int(item["seq_len"]),
            "assistant_start": int(item["assistant_start"]),
        }
        for dst_k, src_k in need_keys.items():
            rec[dst_k] = raw[src_k]
        if item["is_val"]:
            val_ds.append(rec)
        else:
            train_ds.append(rec)
    return train_ds, val_ds


def _ckpt_paths(out_dir: Path, tier_id: str) -> Tuple[Path, Path]:
    return out_dir / f"ckpt_{tier_id}_master.safetensors", out_dir / f"ckpt_{tier_id}_state.json"


def _save_master_ckpt(
    out_dir: Path,
    tier_id: str,
    params: Dict[str, Any],
    stage: str,
    step: int,
    s1_curve: List[Dict[str, Any]],
    s2_curve: List[Dict[str, Any]],
) -> None:
    mx, _, _, _, _, _, _, _ = _import_mlx()
    out_dir.mkdir(parents=True, exist_ok=True)
    w_path, s_path = _ckpt_paths(out_dir, tier_id)
    w_tmp = out_dir / f".ckpt_{tier_id}_master.tmp.safetensors"
    s_tmp = out_dir / f".ckpt_{tier_id}_state.tmp.json"
    flat: Dict[str, Any] = {"blend.alpha": params["blend.alpha"].astype(mx.float32)}
    for k, v in params.items():
        if k.startswith("step.") and isinstance(v, dict):
            for sk, sv in v.items():
                flat[f"{k}.{sk}"] = sv.astype(mx.float32)
    mx.eval(flat)
    mx.save_safetensors(str(w_tmp), flat)
    os.replace(w_tmp, w_path)
    state = {
        "stage": stage,
        "step": int(step),
        "s1_curve": s1_curve,
        "s2_curve": s2_curve,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    s_tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(s_tmp, s_path)


def _load_master_ckpt(out_dir: Path, tier_id: str) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    mx, _, _, _, _, _, _, _ = _import_mlx()
    w_path, s_path = _ckpt_paths(out_dir, tier_id)
    if not (w_path.is_file() and s_path.is_file()):
        return None
    state = json.loads(s_path.read_text(encoding="utf-8"))
    flat = mx.load(str(w_path))
    params: Dict[str, Any] = {"blend.alpha": flat["blend.alpha"].astype(mx.float32)}
    for fk, fv in flat.items():
        if fk.startswith("step."):
            parts = fk.split(".", 2)
            step_key = f"{parts[0]}.{parts[1]}"
            params.setdefault(step_key, {})[parts[2]] = fv.astype(mx.float32)
    mx.eval(params)
    return params, state


def _clear_master_ckpt(out_dir: Path, tier_id: str) -> None:
    w_path, s_path = _ckpt_paths(out_dir, tier_id)
    with contextlib.suppress(OSError):
        w_path.unlink()
    with contextlib.suppress(OSError):
        s_path.unlink()


def train_one_tier(
    *,
    lm,
    tier: TierConfig,
    manifest_path: Path,
    args: argparse.Namespace,
    wall_start: float,
) -> Dict[str, Any]:
    """Run Stage 1 (Pass-2 alignment) + Stage 2 (Coda full-vocab KL) and export `.safetensors`."""
    mx, _, optim, _, _, _, _, _ = _import_mlx()

    validate_lora_ranks(args.r_qkvg, args.r_o, args.r_mlp)
    adapter_path = args.out_dir / f"{tier.adapter_name}.safetensors"
    metrics_path = args.out_dir / "train_metrics.json"
    if not args.force_train and adapter_path.is_file() and metrics_path.is_file():
        existing_m = json.loads(metrics_path.read_text(encoding="utf-8"))
        existing_tier = existing_m.get("tiers", {}).get(tier.tier_id)
        if existing_tier is not None and existing_tier.get("status", "completed") == "completed":
            print(f"[{tier.tier_id}] Completed checkpoint {adapter_path} already present; skipping (use --force-train to rerun).", flush=True)
            return existing_tier

    rec_before = ev.recovery_count()
    t_tier0 = time.monotonic()
    mx.reset_peak_memory()

    train_ds, val_ds = load_tier_dataset(manifest_path, tier)
    s1_steps = int(args.s1_steps if args.s1_steps is not None else tier.default_s1_steps)
    s2_steps = int(args.s2_steps if args.s2_steps is not None else tier.default_s2_steps)
    grad_accum = max(1, int(args.grad_accum))
    val_every = max(1, int(args.val_every))
    rng = random.Random(tier_rng_seed(args.seed, tier.tier_id))

    resumed = None if args.force_train else _load_master_ckpt(args.out_dir, tier.tier_id)
    if resumed is not None:
        params, ckpt_state = resumed
        resume_stage = str(ckpt_state.get("stage", "s1"))
        resume_step = int(ckpt_state.get("step", 0))
        s1_curve: List[Dict[str, Any]] = list(ckpt_state.get("s1_curve", []))
        s2_curve: List[Dict[str, Any]] = list(ckpt_state.get("s2_curve", []))
        print(f"[{tier.tier_id}] Resuming from master checkpoint stage={resume_stage} step={resume_step}", flush=True)
    else:
        params = init_tier_params(
            lm=lm,
            tier=tier,
            r_qkvg=args.r_qkvg,
            r_o=args.r_o,
            r_mlp=args.r_mlp,
            seed=args.seed,
        )
        resume_stage = "s1"
        resume_step = 0
        s1_curve = []
        s2_curve = []

    # Single-layer wrappers (checkpointing opt-in via --grad-checkpoint; default OFF on 256 GiB)
    if args.grad_checkpoint:
        ckpt_adapted = {
            s: mx.checkpoint(lambda x_, sp_, m_, _ly=lm.layers[tier.sched_phys[s]]: adapted_layer_forward(_ly, x_, sp_, m_))
            for s in tier.adapted_steps
        }
        frozen_coda_steps = [s for s in tier.coda_steps if s not in set(tier.coda_stitch_steps)]
        ckpt_frozen = {
            s: mx.checkpoint(lambda x_, m_, _ly=lm.layers[tier.sched_phys[s]]: _ly(x_, mask=m_, cache=None))
            for s in frozen_coda_steps
        }
    else:
        ckpt_adapted = {
            s: (lambda x_, sp_, m_, _ly=lm.layers[tier.sched_phys[s]]: adapted_layer_forward(_ly, x_, sp_, m_))
            for s in tier.adapted_steps
        }
        frozen_coda_steps = [s for s in tier.coda_steps if s not in set(tier.coda_stitch_steps)]
        ckpt_frozen = {
            s: (lambda x_, m_, _ly=lm.layers[tier.sched_phys[s]]: _ly(x_, mask=m_, cache=None))
            for s in frozen_coda_steps
        }

    def forward_pass2(p_dict, h_p1_2d, h_anchor_2d, full_mask, sliding_mask):
        x = blend_hidden(h_p1_2d[None, :, :], h_anchor_2d[None, :, :], p_dict["blend.alpha"])
        aux_out = None
        for s in tier.pass2_steps:
            layer = lm.layers[tier.sched_phys[s]]
            mask = sliding_mask if layer.is_sliding else full_mask
            x = ckpt_adapted[s](x, p_dict[f"step.{s}"], mask)
            if tier.s1_aux_step is not None and s == tier.s1_aux_step:
                aux_out = x[0]
        return x[0], aux_out

    def stage1_loss_fn(p_dict, sample):
        h_p1 = sample["h_p1"]
        full_mask, sliding_mask = make_causal_masks(lm, h_p1[None, :, :])
        main_out, aux_out = forward_pass2(p_dict, h_p1, sample["h_anchor"], full_mask, sliding_mask)
        loss = hidden_match_loss(main_out, sample["tgt_main"])
        if tier.s1_aux_step is not None and aux_out is not None:
            loss = loss + tier.s1_aux_weight * hidden_match_loss(aux_out, sample["tgt_aux"])
        return loss

    def stage2_loss_fn(p_dict, sample, pos_idx_mx):
        h_p1 = sample["h_p1"]
        full_mask, sliding_mask = make_causal_masks(lm, h_p1[None, :, :])
        main_out, aux_out = forward_pass2(p_dict, h_p1, sample["h_anchor"], full_mask, sliding_mask)
        l_s1 = hidden_match_loss(main_out, sample["tgt_main"])
        if tier.s1_aux_step is not None and aux_out is not None:
            l_s1 = l_s1 + tier.s1_aux_weight * hidden_match_loss(aux_out, sample["tgt_aux"])

        x = main_out[None, :, :]
        stitch_set = set(tier.coda_stitch_steps)
        for s in tier.coda_steps:
            layer = lm.layers[tier.sched_phys[s]]
            mask = sliding_mask if layer.is_sliding else full_mask
            if s in stitch_set:
                x = ckpt_adapted[s](x, p_dict[f"step.{s}"], mask)
            else:
                x = ckpt_frozen[s](x, mask)

        s_normed = lm.model.norm(x)[0]  # [L, 6656]
        asst_s = int(sample["assistant_start"])
        l_final = hidden_match_loss(s_normed[asst_s:], sample["h_final_normed"][asst_s:])
        s_sub = mx.take(s_normed, pos_idx_mx, axis=0)
        t_sub = mx.take(sample["h_final_normed"], pos_idx_mx, axis=0)

        t_logits = mx.stop_gradient(project_glimmer_logits(lm, t_sub))
        s_logits = project_glimmer_logits(lm, s_sub)

        log_pt = t_logits - mx.logsumexp(t_logits, axis=-1, keepdims=True)
        pt = mx.exp(log_pt)
        log_ps = s_logits - mx.logsumexp(s_logits, axis=-1, keepdims=True)
        kl = mx.mean(mx.sum(pt * (log_pt - log_ps), axis=-1))
        return kl + 1.0 * l_final + 0.25 * l_s1

    s1_vg = mx.value_and_grad(stage1_loss_fn)
    s2_vg = mx.value_and_grad(stage2_loss_fn)

    def eval_stage1(p_dict) -> float:
        vals = []
        for smp in val_ds:
            lv = stage1_loss_fn(p_dict, smp)
            mx.eval(lv)
            vals.append(float(lv.item()))
        return round(statistics.fmean(vals), 5)

    def eval_stage2(p_dict) -> Tuple[float, float]:
        tot_vals = []
        kl_vals = []
        eval_rng = random.Random(args.seed + 777)
        for smp in val_ds:
            pos = select_kl_positions(smp["seq_len"], smp["assistant_start"], args.s2_sub_tokens, eval_rng)
            pos_mx = mx.array(pos, dtype=mx.int32)
            # Compute both total and pure KL for clean diagnostics
            h_p1 = smp["h_p1"]
            full_mask, sliding_mask = make_causal_masks(lm, h_p1[None, :, :])
            main_out, aux_out = forward_pass2(p_dict, h_p1, smp["h_anchor"], full_mask, sliding_mask)
            l_s1 = hidden_match_loss(main_out, smp["tgt_main"])
            if tier.s1_aux_step is not None and aux_out is not None:
                l_s1 = l_s1 + tier.s1_aux_weight * hidden_match_loss(aux_out, smp["tgt_aux"])
            x = main_out[None, :, :]
            stitch_set = set(tier.coda_stitch_steps)
            for s in tier.coda_steps:
                layer = lm.layers[tier.sched_phys[s]]
                mask = sliding_mask if layer.is_sliding else full_mask
                if s in stitch_set:
                    x = adapted_layer_forward(layer, x, p_dict[f"step.{s}"], mask)
                else:
                    x = layer(x, mask=mask, cache=None)
            s_normed = lm.model.norm(x)[0]
            asst_s = int(smp["assistant_start"])
            l_final = hidden_match_loss(s_normed[asst_s:], smp["h_final_normed"][asst_s:])
            s_sub = mx.take(s_normed, pos_mx, axis=0)
            t_sub = mx.take(smp["h_final_normed"], pos_mx, axis=0)
            t_logits = project_glimmer_logits(lm, t_sub)
            s_logits = project_glimmer_logits(lm, s_sub)
            log_pt = t_logits - mx.logsumexp(t_logits, axis=-1, keepdims=True)
            pt = mx.exp(log_pt)
            log_ps = s_logits - mx.logsumexp(s_logits, axis=-1, keepdims=True)
            kl = mx.mean(mx.sum(pt * (log_pt - log_ps), axis=-1))
            tot = kl + 1.0 * l_final + 0.25 * l_s1
            mx.eval(kl, tot)
            kl_vals.append(float(kl.item()))
            tot_vals.append(float(tot.item()))
        return round(statistics.fmean(tot_vals), 5), round(statistics.fmean(kl_vals), 5)

    # ---------------- Stage 1: Pass-2 Hidden-State Alignment ----------------
    # Only optimize `blend.alpha` + Pass-2 steps in Stage 1 so Coda stitch layers
    # stay untouched at exact 1.0x pretrained norms and B=0 until Stage 2 begins.
    timed_out = False
    timeout_stage: Optional[str] = None
    timeout_step = 0
    s1_keys = ["blend.alpha"] + [f"step.{s}" for s in tier.pass2_steps]
    s1_start = (s1_steps + 1) if resume_stage == "s2" else (resume_step + 1 if resume_stage == "s1" and resume_step > 0 else 1)
    if s1_start <= s1_steps:
        s1_params = {k: params[k] for k in s1_keys}
        print(
            f"\n[{tier.tier_id}/{tier.adapter_name}] Starting Stage 1 "
            f"(step {s1_start}..{s1_steps}, lr={args.s1_lr}, grad_accum={grad_accum}, "
            f"sched={tier.schedule_spec}, pass2={list(tier.pass2_steps)}, coda_stitch={list(tier.coda_stitch_steps)})",
            flush=True,
        )
        opt1 = optim.AdamW(learning_rate=args.s1_lr, weight_decay=1e-3)
        if not s1_curve:
            init_val_s1 = eval_stage1(s1_params)
            print(f"[{tier.tier_id}][S1] step=0 val_loss={init_val_s1:.5f} peak={mx.get_peak_memory() / 1024**3:.2f} GiB", flush=True)
            s1_curve.append({"step": 0, "train_loss": None, "val_loss": init_val_s1, "peak_gib": round(mx.get_peak_memory() / 1024**3, 3)})

        t_s1 = time.monotonic()
        s1_window: List[float] = []
        last_completed_s1 = s1_start - 1
        for step in range(s1_start, s1_steps + 1):
            if time.monotonic() - wall_start > args.max_wall_s:
                timed_out = True
                timeout_stage = "s1"
                timeout_step = last_completed_s1
                print(
                    f"[{tier.tier_id}][S1] Hit --max-wall-s={args.max_wall_s}s before step {step}; "
                    f"saving resumable checkpoint at stage=s1 step={last_completed_s1} and stopping.",
                    flush=True,
                )
                break
            lr_now = cosine_lr(step - 1, s1_steps, args.s1_lr, args.warmup_steps)
            opt1.learning_rate = lr_now

            acc_grads = None
            acc_loss = 0.0
            for _ in range(grad_accum):
                smp = train_ds[rng.randrange(len(train_ds))]
                loss, grads = s1_vg(s1_params, smp)
                mx.eval(loss, grads)
                acc_loss += float(loss.item())
                acc_grads = grads if acc_grads is None else _tree_add(acc_grads, grads)

            acc_grads = _tree_scale(acc_grads, 1.0 / float(grad_accum))
            acc_grads, gnorm = _clip_grad_tree(acc_grads, max_norm=2.0)
            opt1.update(s1_params, acc_grads)
            mx.eval(s1_params, opt1.state, gnorm)
            last_completed_s1 = step
            s1_window.append(acc_loss / float(grad_accum))

            if step % val_every == 0 or step == s1_steps:
                val_loss = eval_stage1(s1_params)
                tr_loss = round(statistics.fmean(s1_window), 5)
                s1_window.clear()
                peak_gib = round(mx.get_peak_memory() / 1024**3, 3)
                rec = {
                    "step": step,
                    "lr": round(lr_now, 7),
                    "train_loss": tr_loss,
                    "val_loss": val_loss,
                    "grad_norm": round(float(gnorm.item()), 4),
                    "peak_gib": peak_gib,
                    "elapsed_s": round(time.monotonic() - t_s1, 1),
                }
                s1_curve.append(rec)
                for k in s1_keys:
                    params[k] = s1_params[k]
                _save_master_ckpt(args.out_dir, tier.tier_id, params, "s1", step, s1_curve, s2_curve)
                print(
                    f"[{tier.tier_id}][S1] step={step}/{s1_steps} lr={lr_now:.2e} "
                    f"train={tr_loss:.5f} val={val_loss:.5f} gnorm={rec['grad_norm']:.3f} "
                    f"peak={peak_gib:.2f} GiB t={rec['elapsed_s']}s [ckpt]",
                    flush=True,
                )

        for k in s1_keys:
            params[k] = s1_params[k]
        if timed_out:
            _save_master_ckpt(args.out_dir, tier.tier_id, params, "s1", last_completed_s1, s1_curve, s2_curve)
        else:
            _save_master_ckpt(args.out_dir, tier.tier_id, params, "s2", 0, s1_curve, s2_curve)
        del opt1, s1_params
        mx.clear_cache()
        gc.collect()

    # ---------------- Stage 2: Coda Stitch + Full-Vocab KL ----------------
    opt2 = None
    s2_start = (resume_step + 1) if (resume_stage == "s2" and resume_step > 0) else 1
    if not timed_out and s2_start <= s2_steps:
        if time.monotonic() - wall_start > args.max_wall_s:
            timed_out = True
            timeout_stage = "s2"
            timeout_step = s2_start - 1
            _save_master_ckpt(args.out_dir, tier.tier_id, params, "s2", timeout_step, s1_curve, s2_curve)
            print(
                f"[{tier.tier_id}][S2] Hit --max-wall-s={args.max_wall_s}s before Stage 2 step {s2_start}; "
                f"kept resumable checkpoint at stage=s2 step={timeout_step} and stopping.",
                flush=True,
            )
        else:
            print(
                f"\n[{tier.tier_id}/{tier.adapter_name}] Starting Stage 2 "
                f"(step {s2_start}..{s2_steps}, lr={args.s2_lr}, grad_accum={grad_accum}, sub_tokens={args.s2_sub_tokens})",
                flush=True,
            )
            opt2 = optim.AdamW(learning_rate=args.s2_lr, weight_decay=1e-3)
            if not s2_curve:
                init_val_s2_tot, init_val_s2_kl = eval_stage2(params)
                print(
                    f"[{tier.tier_id}][S2] step=0 val_tot={init_val_s2_tot:.5f} val_kl={init_val_s2_kl:.5f} "
                    f"peak={mx.get_peak_memory() / 1024**3:.2f} GiB",
                    flush=True,
                )
                s2_curve.append(
                    {
                        "step": 0,
                        "train_loss": None,
                        "val_loss": init_val_s2_tot,
                        "val_kl": init_val_s2_kl,
                        "peak_gib": round(mx.get_peak_memory() / 1024**3, 3),
                    }
                )

            t_s2 = time.monotonic()
            s2_window: List[float] = []
            last_completed_s2 = s2_start - 1
            for step in range(s2_start, s2_steps + 1):
                if time.monotonic() - wall_start > args.max_wall_s:
                    timed_out = True
                    timeout_stage = "s2"
                    timeout_step = last_completed_s2
                    print(
                        f"[{tier.tier_id}][S2] Hit --max-wall-s={args.max_wall_s}s before step {step}; "
                        f"saving resumable checkpoint at stage=s2 step={last_completed_s2} and stopping.",
                        flush=True,
                    )
                    break
                lr_now = cosine_lr(step - 1, s2_steps, args.s2_lr, args.warmup_steps)
                opt2.learning_rate = lr_now

                acc_grads = None
                acc_loss = 0.0
                for _ in range(grad_accum):
                    smp = train_ds[rng.randrange(len(train_ds))]
                    pos = select_kl_positions(smp["seq_len"], smp["assistant_start"], args.s2_sub_tokens, rng)
                    pos_mx = mx.array(pos, dtype=mx.int32)
                    loss, grads = s2_vg(params, smp, pos_mx)
                    mx.eval(loss, grads)
                    acc_loss += float(loss.item())
                    acc_grads = grads if acc_grads is None else _tree_add(acc_grads, grads)

                acc_grads = _tree_scale(acc_grads, 1.0 / float(grad_accum))
                acc_grads, gnorm = _clip_grad_tree(acc_grads, max_norm=2.0)
                opt2.update(params, acc_grads)
                mx.eval(params, opt2.state, gnorm)
                last_completed_s2 = step
                s2_window.append(acc_loss / float(grad_accum))

                if step % val_every == 0 or step == s2_steps:
                    val_tot, val_kl = eval_stage2(params)
                    tr_loss = round(statistics.fmean(s2_window), 5)
                    s2_window.clear()
                    peak_gib = round(mx.get_peak_memory() / 1024**3, 3)
                    rec = {
                        "step": step,
                        "lr": round(lr_now, 7),
                        "train_loss": tr_loss,
                        "val_loss": val_tot,
                        "val_kl": val_kl,
                        "grad_norm": round(float(gnorm.item()), 4),
                        "peak_gib": peak_gib,
                        "elapsed_s": round(time.monotonic() - t_s2, 1),
                    }
                    s2_curve.append(rec)
                    _save_master_ckpt(args.out_dir, tier.tier_id, params, "s2", step, s1_curve, s2_curve)
                    print(
                        f"[{tier.tier_id}][S2] step={step}/{s2_steps} lr={lr_now:.2e} "
                        f"train={tr_loss:.5f} val_tot={val_tot:.5f} val_kl={val_kl:.5f} "
                        f"gnorm={rec['grad_norm']:.3f} peak={peak_gib:.2f} GiB t={rec['elapsed_s']}s [ckpt]",
                        flush=True,
                    )

            if timed_out:
                _save_master_ckpt(args.out_dir, tier.tier_id, params, "s2", last_completed_s2, s1_curve, s2_curve)

    if not timed_out:
        save_loop_adapter(
            params=params,
            tier=tier,
            r_qkvg=args.r_qkvg,
            r_o=args.r_o,
            r_mlp=args.r_mlp,
            out_path=adapter_path,
        )
        _clear_master_ckpt(args.out_dir, tier.tier_id)

    rec_after = ev.recovery_count()
    if rec_before is not None and rec_after is not None and rec_after != rec_before:
        raise RuntimeError(f"IOAccelerator recoveryCount incremented during {tier.tier_id}: {rec_before} -> {rec_after}!")

    peak_gib_final = round(mx.get_peak_memory() / 1024**3, 3)
    del opt2, params, train_ds, val_ds
    mx.clear_cache()
    gc.collect()

    return {
        "status": "incomplete_timeout" if timed_out else "completed",
        "timed_out": timed_out,
        "resume_stage": timeout_stage,
        "resume_step": timeout_step,
        "adapter_exported": not timed_out,
        "tier_id": tier.tier_id,
        "adapter_name": tier.adapter_name,
        "adapter_path": str(adapter_path),
        "schedule_spec": tier.schedule_spec,
        "sched_len": tier.sched_len,
        "anchor_step": tier.anchor_step,
        "blend_step": tier.blend_step,
        "adapted_steps": list(tier.adapted_steps),
        "trace_steps": list(tier.trace_steps),
        "ranks": {"r_qkvg": args.r_qkvg, "r_o": args.r_o, "r_mlp": args.r_mlp},
        "s1_steps_target": s1_steps,
        "s2_steps_target": s2_steps,
        "s1_curve": s1_curve,
        "s2_curve": s2_curve,
        "peak_gib": peak_gib_final,
        "elapsed_s": round(time.monotonic() - t_tier0, 1),
        "recovery_before": rec_before,
        "recovery_after": rec_after,
    }


def _update_metrics_json(out_dir: Path, tier_report: Dict[str, Any]) -> Path:
    metrics_path = out_dir / "train_metrics.json"
    if metrics_path.is_file():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        payload = {"tiers": {}}
    payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    payload.setdefault("tiers", {})[tier_report["tier_id"]] = tier_report
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return metrics_path


# ============================================================================
# 6. CLI Entry Point
# ============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Climb 15 Half-Loop Muse-Glimmer-1.5-30B-INT4 MLX Post-Trainer.")
    ap.add_argument(
        "--mode",
        choices=("check-leak", "rollouts", "precompute", "train", "all"),
        default="check-leak",
        help="Execution stage: check-leak (CPU-only), rollouts, precompute, train, or all.",
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--mlx-model", type=Path, default=DEFAULT_MLX_MODEL)
    ap.add_argument("--nano-bin", type=Path, default=ev.DEFAULT_BIN)
    ap.add_argument("--nano-shaders", type=Path, default=ev.DEFAULT_SHADERS)
    ap.add_argument("--nano-model", type=Path, default=ev.DEFAULT_MODEL)
    ap.add_argument("--nano-draft", type=Path, default=ev.DEFAULT_DRAFT)
    ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--draft-block", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8, choices=(1, 2, 4, 8))
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--force-rollouts", action="store_true")
    ap.add_argument("--force-precompute", action="store_true")
    ap.add_argument("--force-train", action="store_true")
    ap.add_argument("--tier", choices=("tier1", "tier2", "tier3", "all"), default="all")
    ap.add_argument("--r-qkvg", type=int, default=64)
    ap.add_argument("--r-o", type=int, default=64)
    ap.add_argument("--r-mlp", type=int, default=128)
    ap.add_argument("--s1-steps", type=int, default=None)
    ap.add_argument("--s2-steps", type=int, default=None)
    ap.add_argument("--s1-lr", type=float, default=1e-3)
    ap.add_argument("--s2-lr", type=float, default=5e-4)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--s2-sub-tokens", type=int, default=128)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--val-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-wall-s", type=float, default=7200.0)
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()
    validate_lora_ranks(args.r_qkvg, args.r_o, args.r_mlp)
    eval_prompts = ev.get_eval_raw_prompts("all")
    leak_report = assert_no_leakage(TRAIN_PROMPTS, eval_prompts)

    if args.mode == "check-leak":
        tier_summary = {
            tid: {
                "adapter_name": tc.adapter_name,
                "schedule_spec": tc.schedule_spec,
                "sched_len": tc.sched_len,
                "anchor_step": tc.anchor_step,
                "blend_step": tc.blend_step,
                "adapted_steps": list(tc.adapted_steps),
                "trace_steps": list(tc.trace_steps),
                "trace_phys": [tc.sched_phys[s] for s in tc.trace_steps],
                "meta_cfg": build_meta_cfg_words(tc, args.r_qkvg, args.r_o, args.r_mlp),
            }
            for tid, tc in TIER_CONFIGS.items()
        }
        print(
            json.dumps(
                {
                    "leak_check": leak_report,
                    "prompt_counts": {
                        "total": len(TRAIN_PROMPTS),
                        "train": sum(1 for p in TRAIN_PROMPTS if not p["is_val"]),
                        "val": sum(1 for p in TRAIN_PROMPTS if p["is_val"]),
                        "coding": sum(1 for p in TRAIN_PROMPTS if p["category"] == "coding"),
                        "math": sum(1 for p in TRAIN_PROMPTS if p["category"] == "math"),
                        "structured": sum(1 for p in TRAIN_PROMPTS if p["category"] == "structured"),
                    },
                    "fingerprint": prompts_fingerprint(TRAIN_PROMPTS),
                    "tiers": tier_summary,
                },
                indent=2,
            )
        )
        return 0

    wall_start = time.monotonic()
    rollouts_path = args.out_dir / "teacher_rollouts.json"

    if args.mode in ("rollouts", "all"):
        rollouts_path = generate_teacher_rollouts(args)
        if args.mode == "rollouts":
            return 0

    if not rollouts_path.is_file():
        raise FileNotFoundError(f"Missing teacher rollouts file: {rollouts_path} (run --mode rollouts first)")

    rollout_payload = json.loads(rollouts_path.read_text(encoding="utf-8"))
    rollouts = rollout_payload["rollouts"]
    rollout_max_tokens = rollout_payload.get("max_tokens", args.max_tokens)
    fp = precompute_fingerprint(
        train_prompts=TRAIN_PROMPTS,
        rollouts=rollouts,
        max_tokens=rollout_max_tokens,
        model_dir=args.mlx_model,
    )

    with ev.gpu_lock():
        rec0 = ev.recovery_count()
        lm = load_frozen_mlx_glimmer(args.mlx_model)
        manifest_path = precompute_teacher_and_pass1(
            lm=lm,
            rollouts=rollouts,
            out_dir=args.out_dir,
            max_seq_len=args.max_seq_len,
            fingerprint=fp,
            force=args.force_precompute,
        )
        if args.mode == "precompute":
            rec1 = ev.recovery_count()
            if rec0 is not None and rec1 is not None and rec1 != rec0:
                raise RuntimeError(f"IOAccelerator recoveryCount incremented during precompute: {rec0} -> {rec1}!")
            return 0

        tiers_to_run = ["tier1", "tier2", "tier3"] if args.tier == "all" else [args.tier]
        for tid in tiers_to_run:
            if time.monotonic() - wall_start > args.max_wall_s:
                print(
                    f"[{tid}] Hit --max-wall-s={args.max_wall_s}s before starting tier; "
                    "stopping cleanly without advancing.",
                    flush=True,
                )
                return 2
            report = train_one_tier(
                lm=lm,
                tier=TIER_CONFIGS[tid],
                manifest_path=manifest_path,
                args=args,
                wall_start=wall_start,
            )
            if report.get("timed_out"):
                print(
                    f"[{tid}] Stopped early due to --max-wall-s={args.max_wall_s}s "
                    f"(resumable ckpt saved at stage={report.get('resume_stage')} step={report.get('resume_step')}); "
                    "not exporting adapter and exiting incomplete.",
                    flush=True,
                )
                return 2
            mpath = _update_metrics_json(args.out_dir, report)
            print(f"[{tid}] Updated {mpath}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
