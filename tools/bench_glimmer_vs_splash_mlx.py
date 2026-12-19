#!/usr/bin/env python3
"""Standardized Step 6 head-to-head benchmark harness for Muse Glimmer 1.5 30B INT4:
  - `nano-glimmer` (Firelang + Metal, DFlash2 OFF and ON)
  - `Splash by Inco` (local native Metal server, DFlash2 ON; checks `--no-draft` availability)
  - `MLX` (`mlx_vlm`, DFlash2 OFF and ON, 1 warmup + 3 timed repeats per workload)

Runs STRICTLY SEQUENTIALLY (verifies idle GPU via `ps aux` before each engine, never
overlapping GPU processes). Measures 5 standardized greedy (`temperature=0`, `B=1`)
workloads including long-context scaling (`1024`, `4096`, `8192` prompt tokens + `256`
decode tokens), writes structured JSON to
`benchmarks/muse-glimmer-1.5-30b-vs-splash-mlx.json`, and prints a comparison table.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import platform
import re
import shlex
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = os.environ.get(
    "SCRATCH",
    "/Users/rachpradhan/.gemini/antigravity-cli/brain/8d5ae741-85b5-464a-a5fa-467490f26b12/scratch",
)

DEFAULT_NANO_BIN = str(REPO_ROOT / "build/glimmer/nano-glimmer")
DEFAULT_MODEL_DIR = "/Users/rachpradhan/.cache/muse-glimmer-1.5-30b-int4"
DEFAULT_NANO_DRAFT_DIR = "/Users/rachpradhan/.cache/muse-glimmer-1.5-30b-int4-assistant"
DEFAULT_SPLASH_BIN = os.path.join(DEFAULT_SCRATCH, "splash-inco/splash")
DEFAULT_SPLASH_DRAFT_DIR = "/Users/rachpradhan/.cache/muse-glimmer-1.5-30b-assistant"
DEFAULT_MLX_PYTHON = os.path.join(DEFAULT_SCRATCH, "mlx-venv/bin/python")
DEFAULT_MLX_MODEL_DIR = os.path.join(DEFAULT_SCRATCH, "mlx-glimmer-int4")
DEFAULT_MLX_DRAFT_DIR = os.path.join(DEFAULT_SCRATCH, "mlx-glimmer-int4-assistant")
DEFAULT_OUTPUT_JSON = str(REPO_ROOT / "benchmarks/muse-glimmer-1.5-30b-vs-splash-mlx.json")

GIB = 1024.0**3
MIB = 1024.0**2

ALL_ENGINES = ("nano_ar", "nano_dflash2", "splash_dflash2", "mlx_ar", "mlx_dflash2")
OPTIONAL_ENGINES = ("nano_dflash2_tree", "splash_ar")

# ---------------------------------------------------------------------------
# Standardized 5 Workloads (temperature=0, greedy, B=1, 256 decode tokens)
# ---------------------------------------------------------------------------

CORE_WORKLOADS: List[Dict[str, Any]] = [
    {
        "id": "code_gen",
        "category": "Code Generation",
        "max_tokens": 256,
        "prompt": (
            "Implement two production-grade data structures in Rust and C11:\n"
            "1. A lock-free single-producer single-consumer (SPSC) ring buffer in C11 using "
            "<stdatomic.h> with cache-line padding (64 bytes), power-of-two capacity masking, "
            "and acquire/release memory ordering on head/tail indices.\n"
            "2. A zero-allocation B-tree range iterator in Rust supporting cursor seek, "
            "in-order forward traversal across internal/leaf nodes, and explicit stack frames.\n"
            "Provide complete, well-commented code for both implementations.\n\n"
            "```c\n"
        ),
    },
    {
        "id": "json_tool",
        "category": "Structured JSON / Tool Calling",
        "max_tokens": 256,
        "prompt": (
            "Extract a strict, nested multi-tool execution plan as a single valid JSON object "
            "(no markdown fences, no commentary) for diagnosing a GPU latency regression on "
            "cluster 'us-west-metal-04' between 2026-12-18T00:00Z and 2026-12-19T12:00Z.\n"
            "Include top-level keys: 'plan_id', 'priority', 'targets', 'tool_calls' (an array of "
            "4 sequential tool calls with 'id', 'tool_name', 'depends_on', 'timeout_ms', 'retry_policy', "
            "and nested 'arguments' schemas covering Prometheus metric queries, Metal shader trace "
            "capture, thermal throttling inspection, and automated regression bisection), and "
            "'rollback_criteria'.\n\n{"
        ),
    },
    {
        "id": "math_reasoning",
        "category": "Math & Algorithmic Reasoning",
        "max_tokens": 256,
        "prompt": (
            "Solve both parts rigorously with complete derivations and modular arithmetic proofs:\n"
            "Part A (Combinatorics): Count the number of length-12 ternary strings over {0, 1, 2} "
            "containing no two adjacent 0s and an even total number of 1s. Derive both a closed-form "
            "linear recurrence and the exact numerical value using generating functions.\n"
            "Part B (Number Theory & Algorithms): Compute 17^2027 mod 1000 using Euler's theorem, "
            "the Chinese Remainder Theorem (mod 8 and mod 125), and binary modular exponentiation, "
            "verifying every intermediate squaring step.\n\n"
            "Solution:\nPart A:\n"
        ),
    },
    {
        "id": "tech_prose",
        "category": "Technical Prose",
        "max_tokens": 256,
        "prompt": (
            "Write a deep technical engineering analysis of LLM inference performance on Apple Silicon "
            "unified memory GPUs (M1/M2/M3/M4 Max & Ultra). Cover:\n"
            "1. Unified memory physical page residency, DRAM bandwidth saturation during batch=1 "
            "autoregressive decode, and how 4-bit fractional quantization cuts effective bytes/token.\n"
            "2. Threadgroup memory (SRAM) tiling, simdgroup matrix-multiply accumulation, register "
            "pressure, and GPU occupancy cliffs when scaling from single-token GEMV to speculative "
            "verify GEMM blocks (B=16).\n"
            "3. Hybrid sliding-window (SWA-2048) vs global NoPE KV-cache memory scaling across "
            "1K to 128K context lengths.\n\n"
            "## Unified Memory Architecture and Bandwidth Bounds\n"
        ),
    },
]

# Diverse, non-repetitive technical corpus paragraphs used to construct exact
# 1024, 4096, and 8192 token long-context prompts without trivial repetition.
LONG_CONTEXT_SECTIONS: List[str] = [
    (
        "Section {n}.1 — Memory Hierarchy & Coherency in Unified SoCs: "
        "Unlike discrete accelerators connected across PCIe Gen5 lanes, unified-memory GPUs share "
        "a single LPDDR5X physical address space with performance and efficiency CPU cores. "
        "Allocation flags such as MTLResourceStorageModeShared allow zero-copy tensor staging from "
        "mmap-backed safetensors shards directly into GPU command buffers, provided page alignment "
        "respects the 16 KiB Apple Silicon granule and dirty pages are not forced into compressed swap. "
        "When total resident weights approach 75% of physical RAM, macOS memory pressure transitions "
        "from normal to warning, triggering Jetsam pressure callbacks and silent TLB shootdowns that "
        "manifest as 20-80 ms decode tail-latency spikes."
    ),
    (
        "Section {n}.2 — Fractional Q4 Group-256 Weight Packing & Dequantization: "
        "Quantization-aware training with fractional zero-points stores 4-bit unsigned codes packed "
        "two per byte (low nibble even column, high nibble odd column) alongside FP16 per-group scales "
        "and FP16 fractional offsets over K/256 groups. At decode time, reconstructing each weight via "
        "(q + offset) * scale avoids the +3.5% perplexity penalty caused by re-quantizing onto a "
        "finer gs=32 or gs=64 grid. Fusing nibble extraction directly into the simdgroup_multiply_accumulate "
        "inner loop keeps register pressure under 96 registers per thread while sustaining over 85% of "
        "theoretical LPDDR5X read bandwidth across 32 to 80 GPU cores."
    ),
    (
        "Section {n}.3 — Hybrid Sliding-Window and Global NoPE Attention Scheduling: "
        "In a 52-layer hybrid decoder where 39 layers enforce a 2048-token sliding window with RoPE "
        "(theta=500,000) and every fourth layer (3, 7, 11, ..., 51) performs unrotated global attention "
        "(NoPE) with 2 KV heads and 32 query heads (GQA ratio 16:1), KV cache growth is heavily "
        "sublinear in sequence length. Sliding layers cap their ring buffer at exactly 2048 slots per "
        "layer regardless of prompt length, while only the 13 global layers grow linearly with context. "
        "Applying fractional 4-bit KV quantization (gs=32 along head_dim=128) to the 13 global layers "
        "reduces long-context KV footprint by roughly 3.5x while preserving retrieval fidelity."
    ),
    (
        "Section {n}.4 — DFlash2 Block-Diffusion Speculative Verification: "
        "Instead of running a serial autoregressive draft model K times per target verification step, "
        "a 5-layer bidirectional DFlash2 drafter attends in parallel to captured target hidden states "
        "from layers [1, 13, 25, 37, 49] fused via a learned projection and 1D depthwise convolution. "
        "Proposing 15 candidate tokens in a single forward pass amortizes target weight reads across "
        "a 16-token verification block. Because verification uses the exact target forward pass with "
        "causal masking and rolls back rejected KV slots cleanly, greedy acceptance is mathematically "
        "lossless: the emitted token stream is bit-for-bit identical to standard autoregressive decode."
    ),
    (
        "Section {n}.5 — Command Buffer Fusion, Barriers, and CPU-GPU Synchronization: "
        "Each Metal command buffer submission incurs host encoding overhead and kernel launch latency. "
        "When 52 transformer layers each dispatch 12 separate compute encoders with per-encoder waits, "
        "host-side overhead easily exceeds 6 milliseconds per token—capping single-stream decode below "
        "150 tok/s even on infinitely fast memory. Merging Q/K/V/Gate projections into a single wide "
        "GEMV/GEMM dispatch, fusing CenteredRMSNorm into residual epilogues, and eliminating mid-layer "
        "command-buffer commits reduces per-token CPU time to under 150 microseconds and keeps the GPU "
        "command queue saturated across speculative verification cycles."
    ),
    (
        "Section {n}.6 — Centered RMSNorm Precision & QK-Norm Stability: "
        "Models trained with zero-centered RMSNorm weights compute effective scale (1.0 + w) in FP32 "
        "before narrowing back to BF16/FP16 activations. Prematurely casting (1.0 + w) to FP16 loses "
        "mantissa precision for small residual weights near zero, causing drift across 52 stacked "
        "post-attention and post-feedforward residual blocks (where post_norm_eps=1e-8). Likewise, "
        "applying unscaled RMSNorm to Q and K heads followed by the fixed qk_scale_factor=3.87 keeps "
        "attention logits well-conditioned prior to final softcapping at +/-20.0 via tanh."
    ),
    (
        "Section {n}.7 — Chunked Prefill Scratch Sizing & FlashAttention Tiling: "
        "During 8192-token prefill, materializing an N x N attention score matrix across 32 heads would "
        "consume 32 * 8192 * 8192 * 2 bytes = 4.0 GiB in a single layer. Processing prompts in bounded "
        "chunks of 512 tokens with online softmax (FlashAttention-2 style streaming over KV blocks) "
        "caps scratch activation memory below 256 MiB while keeping every GEMM large enough (M=512) "
        "to remain compute-bound on Apple Silicon tensor/simdgroup matrix pipelines."
    ),
    (
        "Section {n}.8 — Output Head Softcapping & Argmax Reduction: "
        "With a 202,048-token vocabulary and hidden dimension 6656, the untied lm_head matrix accounts "
        "for roughly 1.34 billion parameters (~710 MiB in fractional Q4). During greedy decoding, "
        "fusing output_multiplier=0.1961161351, softcap=20.0, and a two-stage hierarchical threadgroup "
        "argmax directly after the lm_head GEMV avoids writing 808 KiB of FP32 logits to global memory "
        "and reading them back on the CPU, cutting single-token tail latency and eliminating extra "
        "synchronization points."
    ),
]


# ---------------------------------------------------------------------------
# System / GPU Idle / Memory Footprint Utilities
# ---------------------------------------------------------------------------


def collect_hardware_info() -> Dict[str, Any]:
    def sysctl_val(key: str) -> Optional[str]:
        res = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True)
        return res.stdout.strip() if res.returncode == 0 else None

    mem_bytes = sysctl_val("hw.memsize")
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "macos_version": platform.mac_ver()[0],
        "cpu_brand": sysctl_val("machdep.cpu.brand_string"),
        "perf_cores": sysctl_val("hw.perflevel0.physicalcpu"),
        "eff_cores": sysctl_val("hw.perflevel1.physicalcpu"),
        "ram_bytes": int(mem_bytes) if mem_bytes and mem_bytes.isdigit() else None,
        "ram_gib": round(int(mem_bytes) / GIB, 2) if mem_bytes and mem_bytes.isdigit() else None,
    }


def verify_gpu_idle(allow_busy: bool = False) -> List[str]:
    """Check `ps aux` to verify no other GPU LLM inference processes are running."""
    my_pid = os.getpid()
    parent_pid = os.getppid()
    proc = subprocess.run(["ps", "aux"], capture_output=True, text=True, check=True)
    busy_patterns = (
        r"\bnano-glimmer\b",
        r"\bsplash\s+serve\b",
        r"\bserve-native\b",
        r"\bmlx_vlm\b",
        r"\bmlx_lm\b",
        r"\bllama-server\b",
        r"\bollama\s+runner\b",
        r"\b--_mlx-worker\b",
    )
    rx = re.compile("|".join(busy_patterns))
    matches: List[str] = []
    for line in proc.stdout.splitlines()[1:]:
        parts = line.split(None, 10)
        if len(parts) < 11:
            continue
        try:
            pid = int(parts[1])
        except ValueError:
            continue
        if pid in (my_pid, parent_pid):
            continue
        cmd = parts[10]
        if "bench_glimmer_vs_splash_mlx.py" in cmd and "--_mlx-worker" not in cmd:
            continue
        if rx.search(cmd):
            matches.append(f"pid={pid}: {cmd[:140]}")
    if matches and not allow_busy:
        raise RuntimeError(
            "GPU appears busy with active inference process(es); refusing to overlap GPU workloads "
            "(pass --allow-busy to override):\n  " + "\n  ".join(matches)
        )
    return matches


def compute_static_weight_bytes(
    model_dir: str,
    nano_draft_dir: str,
    splash_draft_dir: str,
    mlx_model_dir: str,
    mlx_draft_dir: str,
) -> Dict[str, float]:
    """Sum on-disk safetensors weight bytes for accurate KV+Scratch overhead calculation."""

    def sum_files(patterns: Sequence[str]) -> int:
        total = 0
        for pat in patterns:
            for p in glob.glob(pat):
                if os.path.isfile(p):
                    total += os.path.getsize(p)
        return total

    # Shards 1-3 = language model only (shard 4 is vision encoder, skipped in language-only mode)
    lm_shards = [
        os.path.join(model_dir, f"model-0000{i}-of-00004.safetensors") for i in (1, 2, 3)
    ]
    lm_bytes = sum_files(lm_shards)
    nano_draft_bytes = sum_files([os.path.join(nano_draft_dir, "*.safetensors")])
    splash_draft_bytes = sum_files([os.path.join(splash_draft_dir, "*.safetensors")])
    mlx_all_bytes = sum_files([os.path.join(mlx_model_dir, "*.safetensors")])
    mlx_lm_bytes = sum_files(
        [os.path.join(mlx_model_dir, f"model-0000{i}-of-00004.safetensors") for i in (1, 2, 3)]
    )
    mlx_draft_bytes = sum_files([os.path.join(mlx_draft_dir, "*.safetensors")])

    return {
        "target_lm_gib": round(lm_bytes / GIB, 3),
        "nano_draft_gib": round(nano_draft_bytes / GIB, 3),
        "splash_draft_gib": round(splash_draft_bytes / GIB, 3),
        "mlx_target_all_gib": round(mlx_all_bytes / GIB, 3),
        "mlx_target_lm_gib": round(mlx_lm_bytes / GIB, 3),
        "mlx_draft_gib": round(mlx_draft_bytes / GIB, 3),
    }


def parse_time_l(stderr: str) -> Dict[str, Optional[float]]:
    """Parse macOS `/usr/bin/time -l` stderr for max_rss, peak_memory_footprint, real/user/sys."""
    out: Dict[str, Optional[float]] = {
        "real_s": None,
        "user_s": None,
        "sys_s": None,
        "max_rss_bytes": None,
        "peak_footprint_bytes": None,
    }
    m = re.search(r"([0-9.]+)\s+real\s+([0-9.]+)\s+user\s+([0-9.]+)\s+sys", stderr)
    if m:
        out["real_s"] = float(m.group(1))
        out["user_s"] = float(m.group(2))
        out["sys_s"] = float(m.group(3))
    m_rss = re.search(r"(\d+)\s+maximum resident set size", stderr)
    if m_rss:
        out["max_rss_bytes"] = float(int(m_rss.group(1)))
    m_fp = re.search(r"(\d+)\s+peak memory footprint", stderr)
    if m_fp:
        out["peak_footprint_bytes"] = float(int(m_fp.group(1)))
    return out


def _parse_nano_stats_line(line: str) -> Dict[str, Any]:
    """Parse a single `STATS key=val ...` line from nano-glimmer stderr."""
    stats: Dict[str, Any] = {}
    for tok in line.split()[1:]:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        v = v.rstrip(",;")
        try:
            if "." in v or "e" in v.lower():
                stats[k] = float(v)
            else:
                stats[k] = int(v)
        except ValueError:
            stats[k] = v
    d_steps = stats.get("draft_steps")
    has_draft_steps = (d_steps is None) or (isinstance(d_steps, (int, float)) and d_steps > 0)
    if "mean_acc" in stats and isinstance(stats["mean_acc"], (int, float)) and has_draft_steps:
        stats["mean_accepted_per_step"] = float(stats["mean_acc"])
    elif (
        "mean_acc_x100" in stats
        and isinstance(stats["mean_acc_x100"], (int, float))
        and has_draft_steps
        and (d_steps is not None or stats["mean_acc_x100"] > 0)
    ):
        stats["mean_accepted_per_step"] = float(stats["mean_acc_x100"]) / 100.0
    elif (
        isinstance(stats.get("draft_acc"), (int, float))
        and isinstance(d_steps, (int, float))
        and d_steps > 0
    ):
        stats["mean_accepted_per_step"] = float(stats["draft_acc"] + d_steps) / float(d_steps)
    return stats


def parse_all_nano_stats(stderr: str) -> List[Dict[str, Any]]:
    """Parse all `STATS key=val ...` lines from nano-glimmer stderr (supports resident `--repeats N`)."""
    out: List[Dict[str, Any]] = []
    for line in stderr.splitlines():
        s = line.strip()
        if not s.startswith("STATS "):
            continue
        st = _parse_nano_stats_line(s)
        if st:
            out.append(st)
    return out


def parse_nano_stats(stderr: str) -> Dict[str, Any]:
    """Parse the last `STATS key=val ...` line from nano-glimmer stderr."""
    all_stats = parse_all_nano_stats(stderr)
    return all_stats[-1] if all_stats else {}


def sample_process_tree_memory(root_pid: int) -> Dict[str, Any]:
    """Sum RSS (`ps`) and phys_footprint (`footprint`) across root_pid + all descendant PIDs."""
    ps_proc = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,rss=,command="],
        capture_output=True,
        text=True,
        check=True,
    )
    children: Dict[int, List[int]] = {}
    rss_kib: Dict[int, int] = {}
    cmds: Dict[int, str] = {}
    for line in ps_proc.stdout.splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            rss = int(parts[2])
        except ValueError:
            continue
        children.setdefault(ppid, []).append(pid)
        rss_kib[pid] = rss
        cmds[pid] = parts[3] if len(parts) > 3 else ""

    tree_pids: List[int] = []
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        if p in rss_kib:
            tree_pids.append(p)
            stack.extend(children.get(p, []))

    total_rss_bytes = sum(rss_kib[p] * 1024 for p in tree_pids)
    total_fp_bytes = 0
    per_pid: List[Dict[str, Any]] = []
    for p in sorted(tree_pids):
        fp_b: Optional[int] = None
        fp_proc = subprocess.run(
            ["footprint", "-p", str(p), "--format", "bytes"],
            capture_output=True,
            text=True,
        )
        if fp_proc.returncode == 0:
            m = re.search(r"Footprint:\s*(\d+)\s*B", fp_proc.stdout)
            if m:
                fp_b = int(m.group(1))
        total_fp_bytes += fp_b if fp_b is not None else (rss_kib[p] * 1024)
        per_pid.append(
            {
                "pid": p,
                "rss_mib": round((rss_kib[p] * 1024) / MIB, 2),
                "phys_footprint_mib": round(fp_b / MIB, 2) if fp_b is not None else None,
                "cmd": cmds.get(p, "")[:100],
            }
        )

    return {
        "pids": sorted(tree_pids),
        "total_rss_bytes": total_rss_bytes,
        "total_rss_gib": round(total_rss_bytes / GIB, 3),
        "total_phys_footprint_bytes": total_fp_bytes,
        "total_phys_footprint_gib": round(total_fp_bytes / GIB, 3),
        "processes": per_pid,
    }


def median_or_none(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None]
    return float(statistics.median(clean)) if clean else None


# ---------------------------------------------------------------------------
# Deterministic Workload Builder (Exact Token Counts for 1024 / 4096 / 8192)
# ---------------------------------------------------------------------------


def build_workloads(
    model_dir: str,
    mlx_python: str,
    max_tokens: int,
    long_context_lengths: Sequence[int],
    selected_ids: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Build standardized workloads and precompute exact token IDs via AutoTokenizer (CPU-only)."""
    helper = r"""
import json, sys
from transformers import AutoTokenizer

req = json.loads(sys.stdin.read())
tok = AutoTokenizer.from_pretrained(req["model_dir"], trust_remote_code=False)
bos_id = tok.bos_token_id if tok.bos_token_id is not None else 200000
sections = req["sections"]

out = []
for w in req["core_workloads"]:
    ids = list(tok.encode(w["prompt"], add_special_tokens=False))
    out.append({
        "id": w["id"],
        "category": w["category"],
        "prompt": w["prompt"],
        "prompt_tokens_no_bos": ids,
        "prompt_tokens": [bos_id] + ids,
        "target_prompt_len": len(ids),
        "max_tokens": req["max_tokens"],
    })

question = (
    "\n\nBased strictly on the architectural notes above, synthesize a comprehensive "
    "8-point optimization checklist ranked by expected speedup on Apple Silicon M-series GPUs, "
    "citing exact parameter numbers, memory formulas, and layer indices.\n\n1."
)
q_ids = list(tok.encode(question, add_special_tokens=False))

for target_len in req["long_context_lengths"]:
    # Reserve 1 token for BOS + len(q_ids) for the closing question.
    body_budget = target_len - 1 - len(q_ids)
    assert body_budget > 32, f"target_len {target_len} too small"
    chunks = []
    body_ids = []
    block_idx = 1
    while len(body_ids) < body_budget + 64:
        for tmpl in sections:
            para = tmpl.format(n=block_idx) + "\n\n"
            chunks.append(para)
            body_ids.extend(tok.encode(para, add_special_tokens=False))
            if len(body_ids) >= body_budget + 64:
                break
        block_idx += 1
    body_ids = body_ids[:body_budget]
    body_text = tok.decode(body_ids, skip_special_tokens=False)
    full_text = body_text + question
    # Re-encode and adjust +/- a few tokens to hit exact target_len (including BOS).
    enc = list(tok.encode(full_text, add_special_tokens=False))
    desired_no_bos = target_len - 1
    while len(enc) > desired_no_bos:
        body_ids = body_ids[:-1]
        full_text = tok.decode(body_ids, skip_special_tokens=False) + question
        enc = list(tok.encode(full_text, add_special_tokens=False))
    pad_tok = tok.encode(" Note", add_special_tokens=False)[0]
    while len(enc) < desired_no_bos:
        body_ids.append(pad_tok)
        full_text = tok.decode(body_ids, skip_special_tokens=False) + question
        enc = list(tok.encode(full_text, add_special_tokens=False))
    out.append({
        "id": f"long_context_{target_len}",
        "category": f"Long-Context Scaling ({target_len})",
        "prompt": full_text,
        "prompt_tokens_no_bos": enc,
        "prompt_tokens": [bos_id] + enc,
        "target_prompt_len": target_len,
        "max_tokens": req["max_tokens"],
    })

print(json.dumps(out))
"""
    payload = json.dumps(
        {
            "model_dir": model_dir,
            "core_workloads": CORE_WORKLOADS,
            "sections": LONG_CONTEXT_SECTIONS,
            "max_tokens": max_tokens,
            "long_context_lengths": list(long_context_lengths),
        }
    )
    py = mlx_python if os.path.exists(mlx_python) else sys.executable
    proc = subprocess.run([py, "-c", helper], input=payload, capture_output=True, text=True, check=True)
    workloads: List[Dict[str, Any]] = json.loads(proc.stdout)
    if selected_ids:
        sel = set(selected_ids)
        workloads = [w for w in workloads if w["id"] in sel]
    return workloads


# ---------------------------------------------------------------------------
# Adapter 1: nano-glimmer (`build/glimmer/nano-glimmer`)
# ---------------------------------------------------------------------------


def _nano_extra_has_flag(extra_args: Sequence[str], flag: str) -> bool:
    for tok in extra_args:
        if tok == flag or tok.startswith(flag + "="):
            return True
    return False


def _build_nano_repeat_record(
    rep_idx: int,
    st: Dict[str, Any],
    tl: Dict[str, Optional[float]],
    prompt_len: int,
    max_tokens: int,
    weight_gib: float,
) -> Dict[str, Any]:
    metal_mib = st.get("metal_alloc_mib", st.get("vram_mib"))
    metal_gib = (float(metal_mib) / 1024.0) if isinstance(metal_mib, (int, float)) else None
    fp_bytes = tl["peak_footprint_bytes"] or tl["max_rss_bytes"]
    fp_gib = (fp_bytes / GIB) if fp_bytes is not None else None
    rss_gib = (tl["max_rss_bytes"] / GIB) if tl["max_rss_bytes"] is not None else None
    kv_scratch_gib = max(0.0, metal_gib - weight_gib) if metal_gib is not None else None
    return {
        "repeat": rep_idx,
        "prompt_tokens": int(st.get("prompt_tok", prompt_len)),
        "gen_tokens": int(st.get("gen_tok", max_tokens)),
        "load_ms": st.get("load_ms"),
        "prefill_ms": st.get("prefill_ms"),
        "ttft_ms": st.get("prefill_ms"),
        "prefill_tps": st.get("prefill_tok_s"),
        "decode_ms": st.get("decode_ms"),
        "decode_tps": st.get("decode_tok_s"),
        "mean_accepted_per_step": st.get("mean_accepted_per_step"),
        "metal_alloc_mib": metal_mib,
        "vram_mib": st.get("vram_mib"),
        "metal_alloc_gib": round(metal_gib, 3) if metal_gib is not None else None,
        "max_rss_gib": round(rss_gib, 3) if rss_gib is not None else None,
        "process_footprint_gib": round(fp_gib, 3) if fp_gib is not None else None,
        "kv_scratch_gib": round(kv_scratch_gib, 3) if kv_scratch_gib is not None else None,
        "raw_stats": st,
    }


def run_nano_glimmer_engine(
    mode: str,
    workloads: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    weight_gib: float,
) -> Dict[str, Any]:
    """Run `nano-glimmer` (AR or DFlash2) sequentially with `/usr/bin/time -l`."""
    bin_path = args.nano_bin
    if not os.path.exists(bin_path):
        raise FileNotFoundError(f"nano-glimmer binary not found: {bin_path}")
    use_draft = mode in ("nano_dflash2", "nano_dflash2_tree")
    use_tree = mode == "nano_dflash2_tree"
    if use_draft and not os.path.exists(args.nano_draft):
        raise FileNotFoundError(f"nano-glimmer draft dir not found: {args.nano_draft}")

    extra_args = shlex.split(args.nano_extra_args) if args.nano_extra_args else []
    use_resident_repeats = bool(args.nano_resident) or _nano_extra_has_flag(extra_args, "--repeats")

    print(f"\n=== Benchmarking engine: {mode} ({bin_path}) ===", flush=True)
    if extra_args:
        print(f"  nano extra args: {' '.join(extra_args)}", flush=True)
    wl_results: Dict[str, Any] = {}

    for wl in workloads:
        wid = wl["id"]
        prompt_ids: List[int] = wl["prompt_tokens"]
        max_tokens = int(wl["max_tokens"])
        max_ctx = max(args.max_context, len(prompt_ids) + max_tokens + 64)

        base_cmd = [
            "/usr/bin/time",
            "-l",
            bin_path,
            "--model",
            args.model_dir,
            "--prompt-tokens",
            ",".join(str(x) for x in prompt_ids),
            "--max-tokens",
            str(max_tokens),
            "--max-ctx",
            str(max_ctx),
            "--bench",
        ]
        if use_draft:
            base_cmd.extend(["--draft", args.nano_draft])
            if use_tree and not _nano_extra_has_flag(extra_args, "--draft-tree") and not _nano_extra_has_flag(extra_args, "--draft-chain"):
                base_cmd.append("--draft-tree")
        else:
            base_cmd.append("--no-draft")
        if args.nano_shaders:
            base_cmd.extend(["--shaders", args.nano_shaders])
        if args.ignore_eos:
            base_cmd.append("--ignore-eos")
        if extra_args:
            base_cmd.extend(extra_args)

        repeats: List[Dict[str, Any]] = []
        if use_resident_repeats:
            # Resident single-process warmup + repeats mode (`--repeats N` in nano-glimmer)
            res_cmd = list(base_cmd)
            if args.warmup > 0 and not _nano_extra_has_flag(extra_args, "--warmup"):
                res_cmd.append("--warmup")
            if not _nano_extra_has_flag(extra_args, "--repeats"):
                res_cmd.extend(["--repeats", str(args.repeats)])
            proc = subprocess.run(res_cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"{mode} resident run failed on {wid} (rc={proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            tl = parse_time_l(proc.stderr)
            all_st = [
                st for st in parse_all_nano_stats(proc.stderr) if st.get("warmup", 0) == 0
            ]
            if not all_st:
                raise RuntimeError(
                    f"{mode} resident run emitted no STATS lines on {wid}:\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            for idx, st in enumerate(all_st, start=1):
                repeats.append(
                    _build_nano_repeat_record(
                        idx, st, tl, len(prompt_ids), max_tokens, weight_gib
                    )
                )
        else:
            # Per-invocation warmup + timed repeats loop
            for _ in range(args.warmup):
                proc = subprocess.run(base_cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"{mode} warmup failed on {wid} (rc={proc.returncode}):\n"
                        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                    )

            for rep in range(args.repeats):
                proc = subprocess.run(base_cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"{mode} repeat {rep + 1} failed on {wid} (rc={proc.returncode}):\n"
                        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                    )
                st = parse_nano_stats(proc.stderr)
                tl = parse_time_l(proc.stderr)
                repeats.append(
                    _build_nano_repeat_record(
                        rep + 1, st, tl, len(prompt_ids), max_tokens, weight_gib
                    )
                )

        summary = {
            "category": wl["category"],
            "prompt_tokens": int(median_or_none([r["prompt_tokens"] for r in repeats]) or len(prompt_ids)),
            "gen_tokens": int(median_or_none([r["gen_tokens"] for r in repeats]) or 0),
            "prefill_tps": median_or_none([r["prefill_tps"] for r in repeats]),
            "ttft_ms": median_or_none([r["ttft_ms"] for r in repeats]),
            "decode_tps": median_or_none([r["decode_tps"] for r in repeats]),
            "mean_accepted_per_step": median_or_none([r["mean_accepted_per_step"] for r in repeats]),
            "metal_alloc_gib": median_or_none([r["metal_alloc_gib"] for r in repeats]),
            "process_footprint_gib": median_or_none([r["process_footprint_gib"] for r in repeats]),
            "kv_scratch_gib": median_or_none([r["kv_scratch_gib"] for r in repeats]),
            "repeats": repeats,
        }
        wl_results[wid] = summary
        print(
            f"  [{mode:14s}] {wid:18s} | P={summary['prompt_tokens']:4d} | "
            f"prefill={summary['prefill_tps']} tok/s | TTFT={summary['ttft_ms']} ms | "
            f"decode={summary['decode_tps']} tok/s | acc={summary['mean_accepted_per_step']} | "
            f"metal={summary['metal_alloc_gib']} GiB | fp={summary['process_footprint_gib']} GiB",
            flush=True,
        )

    return {
        "engine": mode,
        "binary": bin_path,
        "draft_enabled": use_draft,
        "draft_tree": use_draft and not _nano_extra_has_flag(extra_args, "--draft-chain"),
        "nano_extra_args": extra_args,
        "resident_repeats": use_resident_repeats,
        "static_weights_gib": round(weight_gib, 3),
        "workloads": wl_results,
    }


# ---------------------------------------------------------------------------
# Adapter 2: Splash by Inco (`$SCRATCH/splash-inco/splash serve`)
# ---------------------------------------------------------------------------


def probe_splash_serve_help(splash_bin: str) -> Dict[str, Any]:
    proc = subprocess.run([splash_bin, "serve", "--help"], capture_output=True, text=True)
    help_text = proc.stdout + "\n" + proc.stderr
    flags = sorted(set(re.findall(r"--[a-z][a-z0-9-]*", help_text)))
    return {
        "returncode": proc.returncode,
        "has_no_draft": "--no-draft" in flags,
        "has_draft_model": "--draft-model" in flags,
        "has_max_cache_disk": "--max-cache-disk" in flags,
        "flags": flags,
    }


def _http_get_json(url: str, timeout: float = 10.0) -> Tuple[int, Any]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception:
        return 0, None


def _http_get_text(url: str, timeout: float = 10.0) -> Optional[str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None


def _stream_splash_request(
    base_url: str,
    endpoint: str,
    model_id: str,
    prompt_text: str,
    max_tokens: int,
    cache_salt: str,
    timeout: float = 600.0,
) -> Dict[str, Any]:
    """Stream SSE `/v1/completions` or `/v1/chat/completions` from Splash and extract timings."""
    if endpoint == "chat":
        url = f"{base_url}/v1/chat/completions"
        body: Dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt_text}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "cache_salt": cache_salt,
        }
    else:
        url = f"{base_url}/v1/completions"
        body = {
            "model": model_id,
            "prompt": prompt_text,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "cache_salt": cache_salt,
        }

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    t_start = time.perf_counter()
    t_first_tok: Optional[float] = None
    timings: Dict[str, Any] = {}
    usage: Dict[str, Any] = {}
    metrics: Dict[str, Any] = {}
    text_chunks: List[str] = []

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if "error" in ev:
                raise RuntimeError(f"Splash SSE returned error: {ev['error']}")
            choices = ev.get("choices") or []
            if choices:
                c0 = choices[0]
                delta_text = ""
                if endpoint == "chat":
                    delta = c0.get("delta") or {}
                    delta_text = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                else:
                    delta_text = c0.get("text") or ""
                if delta_text:
                    if t_first_tok is None:
                        t_first_tok = time.perf_counter()
                    text_chunks.append(delta_text)
            if "timings" in ev and isinstance(ev["timings"], dict):
                timings = ev["timings"]
            if "usage" in ev and isinstance(ev["usage"], dict):
                usage = ev["usage"]
            if "metrics" in ev and isinstance(ev["metrics"], dict):
                metrics = ev["metrics"]

    t_end = time.perf_counter()
    wall_ms = (t_end - t_start) * 1000.0
    client_ttft_ms = ((t_first_tok - t_start) * 1000.0) if t_first_tok is not None else wall_ms
    client_decode_ms = ((t_end - t_first_tok) * 1000.0) if t_first_tok is not None else 0.0

    prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    gen_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    cache_n = int(timings.get("cache_n") or 0)

    req_lat = metrics.get("request_latency") or {}
    ttft_ms = float(req_lat.get("ttft_ms") or timings.get("prompt_ms") or client_ttft_ms)
    prefill_tps = float(timings.get("prompt_per_second") or 0.0)
    if prefill_tps <= 0.0 and prompt_n > 0 and ttft_ms > 0.0:
        prefill_tps = (prompt_n * 1000.0) / ttft_ms

    decode_tps = float(timings.get("predicted_per_second") or req_lat.get("stream_tokens_per_second") or 0.0)
    if decode_tps <= 0.0 and gen_n > 1 and client_decode_ms > 0.0:
        decode_tps = ((gen_n - 1) * 1000.0) / client_decode_ms

    spec = metrics.get("speculation") or {}
    drafted = int(spec.get("drafted_tokens") or timings.get("draft_n") or 0)
    accepted = int(spec.get("accepted_draft_tokens") or timings.get("draft_n_accepted") or 0)
    cycles = int(spec.get("cycles") or 0)
    mean_acc = ((accepted + cycles) / cycles) if cycles > 0 else None

    return {
        "prompt_tokens": prompt_n,
        "gen_tokens": gen_n,
        "cached_tokens": cache_n,
        "ttft_ms": round(ttft_ms, 2),
        "client_ttft_ms": round(client_ttft_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "prefill_tps": round(prefill_tps, 2),
        "decode_tps": round(decode_tps, 2),
        "drafted_tokens": drafted,
        "accepted_draft_tokens": accepted,
        "draft_cycles": cycles,
        "mean_accepted_per_step": round(mean_acc, 3) if mean_acc is not None else None,
        "timings": timings,
        "metrics": metrics,
        "usage": usage,
    }


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


def run_splash_engine(
    mode: str,
    workloads: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    weight_gib: float,
) -> Dict[str, Any]:
    """Start Splash by Inco, stream all workloads via SSE, sample /status + OS footprint, and tear down."""
    splash_bin = args.splash_bin
    if not os.path.exists(splash_bin):
        raise FileNotFoundError(f"Splash binary not found: {splash_bin}")
    help_info = probe_splash_serve_help(splash_bin)
    disable_draft = mode == "splash_ar"
    if disable_draft and not help_info["has_no_draft"]:
        print(
            "\n=== Skipping splash_ar: `splash serve --help` does not expose `--no-draft` "
            "(Splash runs with DFlash2 ON) ===",
            flush=True,
        )
        return {
            "engine": mode,
            "skipped": True,
            "reason": "`splash serve --help` does not expose `--no-draft`",
            "serve_help": help_info,
            "workloads": {},
        }

    model_api_id = "local/muse-glimmer"
    cmd = [
        splash_bin,
        "serve",
        "--model",
        model_api_id,
        "--model-dir",
        args.model_dir,
        "--language-only",
        "--offline",
        "--port",
        str(args.splash_port),
        "--max-context",
        str(args.max_context),
        "--max-concurrent-requests",
        "1",
    ]
    if help_info["has_max_cache_disk"]:
        cmd.extend(["--max-cache-disk", "0"])
    if disable_draft:
        cmd.append("--no-draft")
    else:
        if not os.path.exists(args.splash_draft):
            raise FileNotFoundError(f"Splash draft dir not found: {args.splash_draft}")
        cmd.extend(["--draft-model", args.splash_draft])

    print(f"\n=== Benchmarking engine: {mode} ===", flush=True)
    print(f"  Launching: {' '.join(cmd)}", flush=True)

    base_url = f"http://127.0.0.1:{args.splash_port}"
    log_file = tempfile.NamedTemporaryFile(
        prefix="splash_bench_", suffix=".log", mode="w+", delete=False
    )
    log_path = log_file.name
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )

    try:
        # Wait for /ready -> 200
        deadline = time.monotonic() + args.splash_startup_timeout
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_file.flush()
                tail = pathlib.Path(log_path).read_text(errors="replace")[-3000:]
                raise RuntimeError(
                    f"Splash exited early with code {proc.returncode} before /ready:\n{tail}"
                )
            code, _ = _http_get_json(f"{base_url}/ready", timeout=2.0)
            if code == 200:
                ready = True
                break
            time.sleep(0.5)
        if not ready:
            raise TimeoutError(f"Splash did not become ready within {args.splash_startup_timeout}s")

        _, init_status = _http_get_json(f"{base_url}/status")
        init_mem = sample_process_tree_memory(proc.pid)
        print(
            f"  Splash ready (PIDs={init_mem['pids']}, "
            f"phys_footprint={init_mem['total_phys_footprint_gib']} GiB, "
            f"rss={init_mem['total_rss_gib']} GiB)",
            flush=True,
        )

        wl_results: Dict[str, Any] = {}
        peak_tree_fp_gib = init_mem["total_phys_footprint_gib"]
        peak_metal_gib = 0.0

        for wl in workloads:
            wid = wl["id"]
            prompt_text = wl["prompt"]
            max_tokens = int(wl["max_tokens"])

            # Warmup
            for w_idx in range(args.warmup):
                _stream_splash_request(
                    base_url,
                    args.splash_endpoint,
                    model_api_id,
                    prompt_text,
                    max_tokens,
                    cache_salt=f"warmup-{wid}-{w_idx}-{time.time_ns()}",
                )

            repeats: List[Dict[str, Any]] = []
            for rep in range(args.repeats):
                res = _stream_splash_request(
                    base_url,
                    args.splash_endpoint,
                    model_api_id,
                    prompt_text,
                    max_tokens,
                    cache_salt=f"bench-{wid}-rep{rep}-{time.time_ns()}",
                )
                _, st = _http_get_json(f"{base_url}/status")
                tree_mem = sample_process_tree_memory(proc.pid)

                mem_actual = (st or {}).get("memory_actual") or {}
                metal_cur_b = mem_actual.get("current_bytes")
                metal_peak_b = mem_actual.get("peak_bytes")
                metal_b = metal_peak_b or metal_cur_b
                metal_gib = (float(metal_b) / GIB) if metal_b is not None else None
                if metal_gib is not None:
                    peak_metal_gib = max(peak_metal_gib, metal_gib)
                peak_tree_fp_gib = max(peak_tree_fp_gib, tree_mem["total_phys_footprint_gib"])

                kv_bytes = ((st or {}).get("kv") or {}).get("allocated_bytes")
                plan_mem = (((st or {}).get("memory_plan") or {}).get("model") or {}).get("memory") or {}
                splash_w_b = (plan_mem.get("target_weights_bytes") or 0) + (
                    plan_mem.get("draft_weights_bytes") or 0
                )
                eff_weight_gib = (float(splash_w_b) / GIB) if splash_w_b > 0 else weight_gib
                kv_scratch_gib = (
                    max(0.0, metal_gib - eff_weight_gib) if metal_gib is not None else None
                )

                res["repeat"] = rep + 1
                res["metal_alloc_gib"] = round(metal_gib, 3) if metal_gib is not None else None
                res["splash_kv_allocated_gib"] = (
                    round(float(kv_bytes) / GIB, 3) if kv_bytes is not None else None
                )
                res["process_footprint_gib"] = tree_mem["total_phys_footprint_gib"]
                res["process_rss_gib"] = tree_mem["total_rss_gib"]
                res["kv_scratch_gib"] = round(kv_scratch_gib, 3) if kv_scratch_gib is not None else None
                res["process_tree"] = tree_mem
                repeats.append(res)

            summary = {
                "category": wl["category"],
                "prompt_tokens": int(median_or_none([r["prompt_tokens"] for r in repeats]) or 0),
                "gen_tokens": int(median_or_none([r["gen_tokens"] for r in repeats]) or 0),
                "prefill_tps": median_or_none([r["prefill_tps"] for r in repeats]),
                "ttft_ms": median_or_none([r["ttft_ms"] for r in repeats]),
                "decode_tps": median_or_none([r["decode_tps"] for r in repeats]),
                "mean_accepted_per_step": median_or_none([r["mean_accepted_per_step"] for r in repeats]),
                "metal_alloc_gib": median_or_none([r["metal_alloc_gib"] for r in repeats]),
                "process_footprint_gib": median_or_none([r["process_footprint_gib"] for r in repeats]),
                "kv_scratch_gib": median_or_none([r["kv_scratch_gib"] for r in repeats]),
                "repeats": repeats,
            }
            wl_results[wid] = summary
            print(
                f"  [{mode:14s}] {wid:18s} | P={summary['prompt_tokens']:4d} | "
                f"prefill={summary['prefill_tps']} tok/s | TTFT={summary['ttft_ms']} ms | "
                f"decode={summary['decode_tps']} tok/s | acc={summary['mean_accepted_per_step']} | "
                f"metal={summary['metal_alloc_gib']} GiB | fp={summary['process_footprint_gib']} GiB",
                flush=True,
            )

        _, final_status = _http_get_json(f"{base_url}/status")
        final_metrics_prom = _http_get_text(f"{base_url}/metrics")
        return {
            "engine": mode,
            "binary": splash_bin,
            "draft_enabled": not disable_draft,
            "endpoint": args.splash_endpoint,
            "serve_help": help_info,
            "static_weights_gib": round(weight_gib, 3),
            "peak_metal_alloc_gib": round(peak_metal_gib, 3),
            "peak_process_footprint_gib": round(peak_tree_fp_gib, 3),
            "status_initial": init_status,
            "status_final": final_status,
            "metrics_prometheus_sample": (final_metrics_prom or "")[:8192],
            "workloads": wl_results,
        }
    finally:
        _terminate_process_group(proc)
        log_file.close()
        if os.path.exists(log_path):
            os.unlink(log_path)


# ---------------------------------------------------------------------------
# Adapter 3: MLX (`mlx_vlm` inside `$SCRATCH/mlx-venv/bin/python`)
# ---------------------------------------------------------------------------


def _run_mlx_worker_main(worker_args: argparse.Namespace) -> int:
    """In-process MLX benchmark worker (invoked under `/usr/bin/time -l` by parent)."""
    import mlx.core as mx  # type: ignore
    import mlx_vlm  # type: ignore
    from mlx_vlm.speculative.common import (  # type: ignore
        speculative_stats_since,
        speculative_stats_snapshot,
    )

    workloads = json.loads(pathlib.Path(worker_args.workloads_json).read_text())
    t_load0 = time.perf_counter()
    model, processor = mlx_vlm.load(worker_args.mlx_model)
    draft_model = None
    draft_kind = None
    if worker_args._mlx_use_draft and worker_args.mlx_draft:
        from mlx_vlm.speculative.drafters import (  # type: ignore
            load_drafter,
            validate_drafter_compatibility,
        )

        draft_model, draft_kind = load_drafter(worker_args.mlx_draft)
        validate_drafter_compatibility(model, draft_model, draft_kind)
    load_s = time.perf_counter() - t_load0
    mx.synchronize()
    post_load_active_bytes = int(mx.get_active_memory())
    post_load_peak_bytes = int(mx.get_peak_memory())

    wl_results: Dict[str, Any] = {}
    overall_peak_bytes = post_load_peak_bytes

    def run_once(prompt_text: str, max_tokens: int) -> Dict[str, Any]:
        mx.clear_cache()
        mx.reset_peak_memory()
        spec_snap = (
            speculative_stats_snapshot(draft_model) if draft_model is not None else None
        )

        gen_kwargs: Dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        if draft_model is not None:
            gen_kwargs["draft_model"] = draft_model
            gen_kwargs["draft_kind"] = draft_kind
            if worker_args.draft_block_size is not None:
                gen_kwargs["draft_block_size"] = int(worker_args.draft_block_size)

        t0 = time.perf_counter()
        t_first: Optional[float] = None
        last_res = None
        for chunk in mlx_vlm.stream_generate(model, processor, prompt=prompt_text, **gen_kwargs):
            if t_first is None:
                t_first = time.perf_counter()
            last_res = chunk
        mx.synchronize()
        t_end = time.perf_counter()

        peak_b = int(mx.get_peak_memory())
        active_b = int(mx.get_active_memory())
        wall_ms = (t_end - t0) * 1000.0
        ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else wall_ms

        prompt_toks = int(getattr(last_res, "prompt_tokens", 0) or 0)
        gen_toks = int(getattr(last_res, "generation_tokens", 0) or 0)
        prompt_tps = float(getattr(last_res, "prompt_tps", 0.0) or 0.0)
        gen_tps = float(getattr(last_res, "generation_tps", 0.0) or 0.0)

        mean_acc: Optional[float] = None
        accept_rate: Optional[float] = None
        rounds = 0
        if draft_model is not None and spec_snap is not None:
            s_rounds, a_sum, d_sum = speculative_stats_since(draft_model, spec_snap)
            if s_rounds is not None and s_rounds > 0:
                rounds = int(s_rounds)
                a_val = int(a_sum or 0)
                d_val = int(d_sum or 0)
                # Each round commits `accepted_draft + 1` bonus target token.
                mean_acc = (a_val + rounds) / float(rounds)
                if d_val > 0:
                    accept_rate = a_val / float(d_val)

        return {
            "prompt_tokens": prompt_toks,
            "gen_tokens": gen_toks,
            "prefill_tps": round(prompt_tps, 2),
            "decode_tps": round(gen_tps, 2),
            "ttft_ms": round(ttft_ms, 2),
            "wall_ms": round(wall_ms, 2),
            "peak_memory_bytes": peak_b,
            "active_memory_bytes": active_b,
            "metal_alloc_gib": round(peak_b / GIB, 3),
            "spec_rounds": rounds,
            "mean_accepted_per_step": round(mean_acc, 3) if mean_acc is not None else None,
            "draft_accept_rate": round(accept_rate, 4) if accept_rate is not None else None,
        }

    for wl in workloads:
        wid = wl["id"]
        prompt_text = wl["prompt"]
        max_tokens = int(wl["max_tokens"])

        for _ in range(worker_args.warmup):
            _ = run_once(prompt_text, max_tokens)

        repeats: List[Dict[str, Any]] = []
        for rep in range(worker_args.repeats):
            r = run_once(prompt_text, max_tokens)
            r["repeat"] = rep + 1
            overall_peak_bytes = max(overall_peak_bytes, r["peak_memory_bytes"])
            repeats.append(r)

        wl_results[wid] = {
            "category": wl["category"],
            "prompt_tokens": int(median_or_none([r["prompt_tokens"] for r in repeats]) or 0),
            "gen_tokens": int(median_or_none([r["gen_tokens"] for r in repeats]) or 0),
            "prefill_tps": median_or_none([r["prefill_tps"] for r in repeats]),
            "ttft_ms": median_or_none([r["ttft_ms"] for r in repeats]),
            "decode_tps": median_or_none([r["decode_tps"] for r in repeats]),
            "mean_accepted_per_step": median_or_none([r["mean_accepted_per_step"] for r in repeats]),
            "metal_alloc_gib": median_or_none([r["metal_alloc_gib"] for r in repeats]),
            "repeats": repeats,
        }

    payload = {
        "load_s": round(load_s, 3),
        "draft_kind": draft_kind,
        "post_load_active_gib": round(post_load_active_bytes / GIB, 3),
        "post_load_peak_gib": round(post_load_peak_bytes / GIB, 3),
        "overall_peak_metal_gib": round(overall_peak_bytes / GIB, 3),
        "workloads": wl_results,
    }
    pathlib.Path(worker_args.result_json).write_text(json.dumps(payload, indent=2) + "\n")
    return 0


def run_mlx_engine(
    mode: str,
    workloads: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    weight_gib: float,
) -> Dict[str, Any]:
    """Run MLX (`mlx_ar` or `mlx_dflash2`) in a clean subprocess wrapped with `/usr/bin/time -l`."""
    use_draft = mode == "mlx_dflash2"
    if not os.path.exists(args.mlx_python):
        raise FileNotFoundError(f"MLX python not found: {args.mlx_python}")
    if not os.path.exists(args.mlx_model):
        raise FileNotFoundError(f"MLX model dir not found: {args.mlx_model}")
    if use_draft and not os.path.exists(args.mlx_draft):
        raise FileNotFoundError(f"MLX draft dir not found: {args.mlx_draft}")

    print(f"\n=== Benchmarking engine: {mode} ({args.mlx_model}) ===", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"bench_{mode}_") as td:
        wl_path = os.path.join(td, "workloads.json")
        res_path = os.path.join(td, "result.json")
        pathlib.Path(wl_path).write_text(json.dumps(list(workloads)))

        cmd = [
            "/usr/bin/time",
            "-l",
            args.mlx_python,
            str(pathlib.Path(__file__).resolve()),
            "--_mlx-worker",
            "--mlx-model",
            args.mlx_model,
            "--workloads-json",
            wl_path,
            "--result-json",
            res_path,
            "--warmup",
            str(args.warmup),
            "--repeats",
            str(args.repeats),
        ]
        if use_draft:
            cmd.append("--_mlx-use-draft")
            cmd.extend(["--mlx-draft", args.mlx_draft])
            if args.draft_block_size is not None:
                cmd.extend(["--draft-block-size", str(args.draft_block_size)])

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"{mode} worker failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        tl = parse_time_l(proc.stderr)
        worker_out = json.loads(pathlib.Path(res_path).read_text())

    fp_bytes = tl["peak_footprint_bytes"] or tl["max_rss_bytes"]
    fp_gib = round(fp_bytes / GIB, 3) if fp_bytes is not None else None
    rss_gib = round(tl["max_rss_bytes"] / GIB, 3) if tl["max_rss_bytes"] is not None else None

    for wid, wsum in worker_out["workloads"].items():
        wsum["process_footprint_gib"] = fp_gib
        metal_gib = wsum.get("metal_alloc_gib")
        wsum["kv_scratch_gib"] = (
            round(max(0.0, float(metal_gib) - weight_gib), 3) if metal_gib is not None else None
        )
        print(
            f"  [{mode:14s}] {wid:18s} | P={wsum['prompt_tokens']:4d} | "
            f"prefill={wsum['prefill_tps']} tok/s | TTFT={wsum['ttft_ms']} ms | "
            f"decode={wsum['decode_tps']} tok/s | acc={wsum['mean_accepted_per_step']} | "
            f"metal={wsum['metal_alloc_gib']} GiB | fp={fp_gib} GiB",
            flush=True,
        )

    return {
        "engine": mode,
        "python": args.mlx_python,
        "model": args.mlx_model,
        "draft": args.mlx_draft if use_draft else None,
        "draft_enabled": use_draft,
        "draft_kind": worker_out.get("draft_kind"),
        "draft_block_size": args.draft_block_size if use_draft else None,
        "load_s": worker_out.get("load_s"),
        "static_weights_gib": round(weight_gib, 3),
        "post_load_active_gib": worker_out.get("post_load_active_gib"),
        "overall_peak_metal_gib": worker_out.get("overall_peak_metal_gib"),
        "process_max_rss_gib": rss_gib,
        "process_peak_footprint_gib": fp_gib,
        "time_l": tl,
        "workloads": worker_out["workloads"],
    }


# ---------------------------------------------------------------------------
# Summary Table Printer
# ---------------------------------------------------------------------------


def fmt_num(val: Optional[float], decimals: int = 1) -> str:
    if val is None:
        return "-"
    return f"{val:.{decimals}f}"


def print_comparison_table(results: Dict[str, Any], workload_ids: Sequence[str]) -> None:
    print("\n" + "=" * 124)
    print("MUSE GLIMMER 1.5 30B INT4 — HEAD-TO-HEAD BENCHMARK SUMMARY (median of timed repeats, temp=0, B=1)")
    print("=" * 124)
    header = (
        f"{'Engine':16s} | {'Workload':18s} | {'PTok':>5s} | {'Prefill':>9s} | "
        f"{'TTFT ms':>8s} | {'Decode':>8s} | {'Acc/st':>6s} | "
        f"{'Metal GiB':>9s} | {'Footpr GiB':>10s} | {'KV+Scr GiB':>10s}"
    )
    print(header)
    print("-" * len(header))

    engines = results.get("engines", {})
    for wid in workload_ids:
        any_row = False
        for eng_name, eng_data in engines.items():
            if eng_data.get("skipped"):
                continue
            w = (eng_data.get("workloads") or {}).get(wid)
            if not w:
                continue
            any_row = True
            print(
                f"{eng_name:16s} | {wid:18s} | {int(w.get('prompt_tokens') or 0):5d} | "
                f"{fmt_num(w.get('prefill_tps'), 1):>9s} | "
                f"{fmt_num(w.get('ttft_ms'), 1):>8s} | "
                f"{fmt_num(w.get('decode_tps'), 1):>8s} | "
                f"{fmt_num(w.get('mean_accepted_per_step'), 2):>6s} | "
                f"{fmt_num(w.get('metal_alloc_gib'), 2):>9s} | "
                f"{fmt_num(w.get('process_footprint_gib'), 2):>10s} | "
                f"{fmt_num(w.get('kv_scratch_gib'), 2):>10s}"
            )
        if any_row:
            print("-" * len(header))
    print("=" * 124 + "\n")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Hidden worker mode for MLX subprocess (so /usr/bin/time -l measures the full MLX process)
    p.add_argument("--_mlx-worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--_mlx-use-draft", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--workloads-json", default=None, help=argparse.SUPPRESS)
    p.add_argument("--result-json", default=None, help=argparse.SUPPRESS)

    # Engine selection & scheduling
    p.add_argument(
        "--engines",
        default=",".join(ALL_ENGINES),
        help=(
            f"Comma-separated engines to run sequentially. Available: "
            f"{', '.join(ALL_ENGINES + OPTIONAL_ENGINES)} (default: {','.join(ALL_ENGINES)})"
        ),
    )
    p.add_argument(
        "--workloads",
        default=None,
        help="Optional comma-separated workload IDs to run (e.g. code_gen,json_tool,long_context_1024)",
    )
    p.add_argument("--max-tokens", type=int, default=256, help="Decode tokens per workload (default: 256)")
    p.add_argument(
        "--long-context-lengths",
        default="1024,4096,8192",
        help="Comma-separated prompt lengths for long-context scaling workload (default: 1024,4096,8192)",
    )
    p.add_argument("--max-context", type=int, default=16384, help="Max context window (default: 16384)")
    p.add_argument("--warmup", type=int, default=1, help="Warmup passes per workload (default: 1)")
    p.add_argument("--repeats", type=int, default=3, help="Timed repeats per workload (default: 3)")
    p.add_argument("--cooldown-sec", type=float, default=2.0, help="Cooldown seconds between engines (default: 2.0)")
    p.add_argument("--allow-busy", action="store_true", help="Skip strict idle-GPU check via `ps aux`")
    p.add_argument("--ignore-eos", action="store_true", help="Pass --ignore-eos to nano-glimmer")

    # Paths
    p.add_argument("--nano-bin", default=DEFAULT_NANO_BIN, help=f"Path to nano-glimmer binary (default: {DEFAULT_NANO_BIN})")
    p.add_argument("--nano-shaders", default=None, help="Optional --shaders directory for nano-glimmer")
    p.add_argument(
        "--nano-extra-args",
        default=None,
        help="Optional extra CLI flags forwarded to nano-glimmer (shell-quoted string, e.g. '--draft-tree --repeats 3')",
    )
    p.add_argument(
        "--nano-resident",
        action="store_true",
        help="Run nano-glimmer once per workload using resident `--warmup` and `--repeats N` (also auto-enabled if `--repeats` is in `--nano-extra-args`)",
    )
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help=f"Target INT4 model dir (default: {DEFAULT_MODEL_DIR})")
    p.add_argument("--nano-draft", default=DEFAULT_NANO_DRAFT_DIR, help=f"INT4 DFlash2 draft dir for nano-glimmer (default: {DEFAULT_NANO_DRAFT_DIR})")
    p.add_argument("--splash-bin", default=DEFAULT_SPLASH_BIN, help=f"Splash CLI path (default: {DEFAULT_SPLASH_BIN})")
    p.add_argument("--splash-draft", default=DEFAULT_SPLASH_DRAFT_DIR, help=f"BF16 DFlash2 draft dir for Splash (default: {DEFAULT_SPLASH_DRAFT_DIR})")
    p.add_argument("--splash-port", type=int, default=18899, help="Local port for Splash server (default: 18899)")
    p.add_argument(
        "--splash-endpoint",
        choices=("completions", "chat"),
        default="completions",
        help="Splash OpenAI SSE endpoint: completions (raw prompt parity, default) or chat",
    )
    p.add_argument("--splash-startup-timeout", type=float, default=240.0, help="Seconds to wait for Splash /ready (default: 240)")
    p.add_argument("--mlx-python", default=DEFAULT_MLX_PYTHON, help=f"Path to mlx-venv python (default: {DEFAULT_MLX_PYTHON})")
    p.add_argument("--mlx-model", default=DEFAULT_MLX_MODEL_DIR, help=f"Repacked MLX INT4 model dir (default: {DEFAULT_MLX_MODEL_DIR})")
    p.add_argument("--mlx-draft", default=DEFAULT_MLX_DRAFT_DIR, help=f"Repacked MLX INT4 draft dir (default: {DEFAULT_MLX_DRAFT_DIR})")
    p.add_argument("--draft-block-size", type=int, default=None, help="Optional draft_block_size override passed to mlx_vlm.stream_generate (default: None -> mlx_vlm runtime_block_size=5)")

    # Output
    p.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_JSON,
        help=f"Output JSON path (default: {DEFAULT_OUTPUT_JSON})",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args._mlx_worker:
        return _run_mlx_worker_main(args)

    requested_engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    valid_engines = set(ALL_ENGINES) | set(OPTIONAL_ENGINES)
    for eng in requested_engines:
        if eng not in valid_engines:
            parser.error(f"Unknown engine '{eng}'. Choose from: {', '.join(sorted(valid_engines))}")

    long_lens = [int(x.strip()) for x in args.long_context_lengths.split(",") if x.strip()]
    selected_wls = [x.strip() for x in args.workloads.split(",") if x.strip()] if args.workloads else None

    hw = collect_hardware_info()
    weights_gib = compute_static_weight_bytes(
        args.model_dir,
        args.nano_draft,
        args.splash_draft,
        args.mlx_model,
        args.mlx_draft,
    )
    workloads = build_workloads(
        args.model_dir,
        args.mlx_python,
        args.max_tokens,
        long_lens,
        selected_ids=selected_wls,
    )
    if not workloads:
        raise ValueError("No workloads selected")

    print(
        f"Prepared {len(workloads)} standardized workloads: "
        + ", ".join(f"{w['id']}({len(w['prompt_tokens'])}t)" for w in workloads),
        flush=True,
    )
    print(f"Hardware: {hw}", flush=True)
    print(f"Static weights (GiB): {weights_gib}", flush=True)

    results: Dict[str, Any] = {
        "benchmark": "muse-glimmer-1.5-30b-vs-splash-mlx",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hw,
        "static_weights_gib": weights_gib,
        "config": {
            "temperature": 0.0,
            "batch_size": 1,
            "max_tokens": args.max_tokens,
            "max_context": args.max_context,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "engines_requested": requested_engines,
            "nano_extra_args": args.nano_extra_args,
            "nano_resident": args.nano_resident,
            "splash_endpoint": args.splash_endpoint,
            "mlx_draft_block_size": args.draft_block_size,
        },
        "workloads_meta": [
            {
                "id": w["id"],
                "category": w["category"],
                "prompt_tokens": len(w["prompt_tokens"]),
                "max_tokens": w["max_tokens"],
            }
            for w in workloads
        ],
        "engines": {},
    }

    for idx, eng in enumerate(requested_engines):
        if idx > 0 and args.cooldown_sec > 0:
            time.sleep(args.cooldown_sec)
        verify_gpu_idle(allow_busy=args.allow_busy)

        if eng in ("nano_ar", "nano_dflash2", "nano_dflash2_tree"):
            w_gib = weights_gib["target_lm_gib"] + (
                weights_gib["nano_draft_gib"] if eng != "nano_ar" else 0.0
            )
            results["engines"][eng] = run_nano_glimmer_engine(eng, workloads, args, w_gib)
        elif eng in ("splash_dflash2", "splash_ar"):
            w_gib = weights_gib["target_lm_gib"] + (
                weights_gib["splash_draft_gib"] if eng == "splash_dflash2" else 0.0
            )
            results["engines"][eng] = run_splash_engine(eng, workloads, args, w_gib)
        elif eng in ("mlx_ar", "mlx_dflash2"):
            w_gib = weights_gib["mlx_target_all_gib"] + (
                weights_gib["mlx_draft_gib"] if eng == "mlx_dflash2" else 0.0
            )
            results["engines"][eng] = run_mlx_engine(eng, workloads, args, w_gib)

        # Persist incrementally after each engine finishes so partial runs are never lost.
        out_p = pathlib.Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n")

    print_comparison_table(results, [w["id"] for w in workloads])
    print(f"Wrote benchmark JSON to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
