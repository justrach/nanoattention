#!/usr/bin/env python3
"""Head-to-head batched (B=1, 2, 4, 8) + Climb 13 regression benchmark harness for
Muse-Glimmer-1.5-30B-INT4:
  - `nano-glimmer` (AR, DFlash2 INT4, DFlash2 BF16->gs64, opt-in latent-pruned R=160 INT8)
  - Official `Splash` (`splash serve --max-concurrent-requests B --max-context 36864`, BF16 & INT4 drafts)
  - `MLX` (`mlx_vlm.generate.BatchGenerator`, AR & DFlash2)

Hard safety & fairness guarantees:
  - Strict GPU serialization via atomic `/tmp/nano_glimmer_gpu.lockdir`
  - Idle GPU verification (`ps aux`) before every engine block (NEVER overlaps engines)
  - `IOAccelerator` `recoveryCount` checked before and after EVERY block (aborts if delta > 0)
  - Exact same raw prompt token IDs (`[200000, ...]`, no double-BOS, no chat-template drift),
    `temperature=0` (greedy), `1` warmup + `3` timed repeats (`repeats=2` only if single run > 45s)
  - Incremental JSON persistence after every completed entry (`--resume` supported)
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import json
import os
import pathlib
import platform
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
LOCKDIR = pathlib.Path("/tmp/nano_glimmer_gpu.lockdir")

GIB = 1024.0**3
MIB = 1024.0**2

DEFAULT_NANO_BIN = str(REPO_ROOT / "build/glimmer/nano-glimmer")
DEFAULT_NANO_SHADERS = str(REPO_ROOT / "build/glimmer")
DEFAULT_MODEL_DIR = os.environ.get(
    "NANO_GLIMMER_MODEL_DIR",
    os.path.expanduser("~/.cache/muse-glimmer-1.5-30b-int4"),
)
DEFAULT_INT4_DRAFT = os.environ.get(
    "NANO_GLIMMER_INT4_DRAFT",
    os.path.expanduser("~/.cache/muse-glimmer-1.5-30b-int4-assistant"),
)
DEFAULT_BF16_DRAFT = os.environ.get(
    "NANO_GLIMMER_BF16_DRAFT",
    os.path.expanduser("~/.cache/muse-glimmer-1.5-30b-assistant"),
)
DEFAULT_SPLASH_BIN = os.environ.get("SPLASH_BIN", "splash")
DEFAULT_MLX_PYTHON = os.environ.get("MLX_PYTHON", sys.executable)
DEFAULT_MLX_MODEL = os.environ.get("MLX_MODEL_DIR", "")
DEFAULT_MLX_DRAFT = os.environ.get("MLX_DRAFT_DIR", "")
DEFAULT_ANE_CACHE = os.environ.get("NANO_GLIMMER_ANE_CACHE", "")

MATH_128T_PROMPT = (
    "Compute 7^2025 mod 100 step by step using Euler's totient theorem and binary "
    "exponentiation, showing every intermediate remainder clearly."
)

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
# GPU Safety, Lockdir, AGX recoveryCount, Hardware & Memory Utilities
# ---------------------------------------------------------------------------

_LOCK_HELD = False


def _cleanup_lock_atexit() -> None:
    global _LOCK_HELD
    if _LOCK_HELD:
        try:
            LOCKDIR.rmdir()
        except OSError:
            pass
        _LOCK_HELD = False


atexit.register(_cleanup_lock_atexit)


@contextlib.contextmanager
def gpu_lock(timeout_s: float = 1800.0):
    global _LOCK_HELD
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            LOCKDIR.mkdir()
            _LOCK_HELD = True
            break
        except FileExistsError:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Timed out waiting for GPU lockdir {LOCKDIR}")
            time.sleep(0.25)
    try:
        yield
    finally:
        try:
            LOCKDIR.rmdir()
        except OSError:
            pass
        _LOCK_HELD = False


def get_ioaccelerator_stats() -> Tuple[int, int]:
    """Return (max_util_pct, recoveryCount) from IOAccelerator."""
    proc = subprocess.run(
        ["ioreg", "-r", "-c", "IOAccelerator"],
        capture_output=True,
        text=True,
        check=True,
    )
    utils = [
        int(m.group(1))
        for m in re.finditer(r'"(?:Device|Renderer|Tiler) Utilization %"=(\d+)', proc.stdout)
    ]
    m_rec = re.search(r'"recoveryCount"=(\d+)', proc.stdout)
    return (max(utils) if utils else 0), (int(m_rec.group(1)) if m_rec else -1)


def get_recovery_count() -> int:
    _, rec = get_ioaccelerator_stats()
    return rec


def assert_no_gpu_recovery(before: int, label: str) -> int:
    after = get_recovery_count()
    if before >= 0 and after > before:
        raise RuntimeError(
            f"AGX GPU RECOVERY DETECTED during {label}: recoveryCount {before} -> {after} (+{after - before})! Aborting."
        )
    return after


COMPETING_GPU_RX = re.compile(
    r"(\bnano-glimmer\b|\bsplash\s+serve\b|\bserve-native\b|\bmlx_vlm\b|\bmlx_lm\b|"
    r"\bllama-server\b|\bollama\s+runner\b|\b--_mlx-worker\b|picorender\s+(?:render|bench)\b|"
    r"\bfire-a5\b|\bbindless\b)"
)


def find_competing_gpu_procs(ignore_pids: Optional[set[int]] = None) -> List[str]:
    my_pid = os.getpid()
    parent_pid = os.getppid()
    skip = {my_pid, parent_pid} | (ignore_pids or set())
    proc = subprocess.run(["ps", "aux"], capture_output=True, text=True, check=True)
    hits: List[str] = []
    for line in proc.stdout.splitlines()[1:]:
        parts = line.split(None, 10)
        if len(parts) < 11:
            continue
        try:
            pid = int(parts[1])
        except ValueError:
            continue
        if pid in skip:
            continue
        cmd = parts[10]
        if "bench_glimmer_bn.py" in cmd and "--_mlx-worker" not in cmd:
            continue
        if "bench_bn_climb13.py" in cmd and "--_mlx-worker" not in cmd:
            continue
        if "splashboardd" in cmd:
            continue
        if COMPETING_GPU_RX.search(cmd):
            hits.append(f"pid={pid}: {cmd[:120]}")
    return hits


def verify_gpu_idle(allow_busy: bool = False, wait_s: float = 900.0, ignore_pids: Optional[set[int]] = None) -> None:
    deadline = time.monotonic() + wait_s
    logged = False
    while True:
        hits = find_competing_gpu_procs(ignore_pids=ignore_pids)
        if not hits or allow_busy:
            if logged:
                time.sleep(2.0)
                print("  [gpu-idle] Competing GPU process cleared; resuming.", flush=True)
            return
        if time.monotonic() > deadline:
            raise RuntimeError(
                "Timed out waiting for competing GPU process(es) to finish:\n  "
                + "\n  ".join(hits)
            )
        if not logged:
            print(f"  [gpu-idle] Waiting for competing GPU process(es): {hits[0]}", flush=True)
            logged = True
        time.sleep(2.0)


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


def detect_splash_version(splash_bin: str) -> Dict[str, Any]:
    splash_dir = str(pathlib.Path(splash_bin).resolve().parent)
    tag = None
    commit = None
    try:
        p = subprocess.run(
            ["git", "-C", splash_dir, "describe", "--tags", "--always"],
            capture_output=True,
            text=True,
        )
        if p.returncode == 0:
            tag = p.stdout.strip()
    except Exception:
        pass
    try:
        p = subprocess.run(
            ["git", "-C", splash_dir, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
        )
        if p.returncode == 0:
            commit = p.stdout.strip()
    except Exception:
        pass
    return {
        "tag": tag or "unknown",
        "commit": commit or "unknown",
        "label": f"{tag} ({commit})" if tag and commit else (tag or commit or "unknown"),
    }


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def parse_time_l(stderr: str) -> Dict[str, Optional[float]]:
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


def sample_process_tree_memory(root_pid: int) -> Dict[str, Any]:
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

    return {
        "pids": sorted(tree_pids),
        "total_rss_gib": round(total_rss_bytes / GIB, 4),
        "total_phys_footprint_gib": round(total_fp_bytes / GIB, 4),
    }


def sample_single_pid_memory(pid: int) -> Tuple[Optional[float], Optional[float]]:
    rss_gib = None
    fp_gib = None
    p = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    if p.returncode == 0 and p.stdout.strip().isdigit():
        rss_gib = round((int(p.stdout.strip()) * 1024) / GIB, 4)
    fp = subprocess.run(["footprint", "-p", str(pid), "--format", "bytes"], capture_output=True, text=True)
    if fp.returncode == 0:
        m = re.search(r"Footprint:\s*(\d+)\s*B", fp.stdout)
        if m:
            fp_gib = round(int(m.group(1)) / GIB, 4)
    return fp_gib, rss_gib


def median_or_none(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None]
    return round(float(statistics.median(clean)), 3) if clean else None


def round_opt(v: Optional[float], digits: int = 3) -> Optional[float]:
    return round(float(v), digits) if v is not None else None


# ---------------------------------------------------------------------------
# Deterministic Prompt Builder (Exact Shared Token IDs Across All Engines)
# ---------------------------------------------------------------------------


def build_all_prompts(model_dir: str, mlx_python: str, include_24k: bool = True) -> Dict[str, Any]:
    helper = r"""
import json, sys
from transformers import AutoTokenizer

req = json.loads(sys.stdin.read())
tok = AutoTokenizer.from_pretrained(req["model_dir"], trust_remote_code=False)
bos_id = tok.bos_token_id if tok.bos_token_id is not None else 200000

out = {}
math_ids = list(tok.encode(req["math_128t"], add_special_tokens=True))
assert len(math_ids) == 29 and math_ids[0] == bos_id, f"math_128t mismatch: {len(math_ids)} {math_ids[:4]}"
out["math_128t"] = {
    "id": "math_128t",
    "category": "Math 128t",
    "prompt": req["math_128t"],
    "prompt_tokens": math_ids,
    "max_tokens": 128,
}

for w in req["core_workloads"]:
    ids = list(tok.encode(w["prompt"], add_special_tokens=False))
    full_ids = [bos_id] + ids
    assert full_ids[0] == bos_id and full_ids[1] != bos_id
    out[w["id"]] = {
        "id": w["id"],
        "category": w["category"],
        "prompt": w["prompt"],
        "prompt_tokens": full_ids,
        "max_tokens": int(w["max_tokens"]),
    }

if req.get("include_24k"):
    target_len = 24576
    question = (
        "\n\nBased strictly on the architectural notes above, synthesize a comprehensive "
        "8-point optimization checklist ranked by expected speedup on Apple Silicon M-series GPUs, "
        "citing exact parameter numbers, memory formulas, and layer indices.\n\n1."
    )
    q_ids = list(tok.encode(question, add_special_tokens=False))
    body_budget = target_len - 1 - len(q_ids)
    body_ids = []
    block_idx = 1
    sections = req["sections"]
    while len(body_ids) < body_budget + 64:
        for tmpl in sections:
            para = tmpl.format(n=block_idx) + "\n\n"
            body_ids.extend(tok.encode(para, add_special_tokens=False))
            if len(body_ids) >= body_budget + 64:
                break
        block_idx += 1
    body_ids = body_ids[:body_budget]
    full_text = tok.decode(body_ids, skip_special_tokens=False) + question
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
    full_ids = [bos_id] + enc
    assert len(full_ids) == target_len and full_ids[0] == bos_id and full_ids[1] != bos_id
    out["long_context_24576"] = {
        "id": "long_context_24576",
        "category": "Long-Context 24576t -> 128t",
        "prompt": full_text,
        "prompt_tokens": full_ids,
        "max_tokens": 128,
    }

print(json.dumps(out))
"""
    payload = json.dumps(
        {
            "model_dir": model_dir,
            "math_128t": MATH_128T_PROMPT,
            "core_workloads": CORE_WORKLOADS,
            "sections": LONG_CONTEXT_SECTIONS,
            "include_24k": include_24k,
        }
    )
    py = mlx_python if os.path.exists(mlx_python) else sys.executable
    proc = subprocess.run([py, "-c", helper], input=payload, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# Engine Adapter 1: nano-glimmer (`build/glimmer/nano-glimmer`)
# ---------------------------------------------------------------------------


def _parse_stats_line(line: str) -> Dict[str, Any]:
    st: Dict[str, Any] = {}
    for tok in line.split()[1:]:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        v = v.rstrip(",;")
        try:
            st[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
        except ValueError:
            st[k] = v
    d_steps = st.get("draft_steps")
    if isinstance(d_steps, (int, float)) and d_steps > 0:
        if "mean_acc_x100" in st:
            st["mean_accepted_per_step"] = round(float(st["mean_acc_x100"]) / 100.0, 3)
        elif "draft_acc" in st:
            st["mean_accepted_per_step"] = round(float(st["draft_acc"] + d_steps) / float(d_steps), 3)
        if st.get("decode_ms"):
            st["ms_per_step"] = round(float(st["decode_ms"]) / float(d_steps), 3)
    return st


def parse_nano_runs(stderr: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    med: Dict[str, Any] = {}
    for line in stderr.splitlines():
        s = line.strip()
        if s.startswith("STATS_RUN "):
            runs.append(_parse_stats_line(s))
        elif s.startswith("STATS "):
            med = _parse_stats_line(s)
    if not runs and med:
        runs = [med]
    return runs, med


def compute_steady_rss(samples: List[Tuple[float, int]], load_ms: Optional[float]) -> Tuple[Optional[float], Optional[float], int]:
    if not samples:
        return None, None, 0
    t0 = samples[0][0]
    cutoff = (float(load_ms) / 1000.0 + 0.35) if load_ms else 0.0
    post = [rss_kib for (t, rss_kib) in samples if (t - t0) >= cutoff]
    if len(post) < 3:
        post = [rss_kib for (_, rss_kib) in samples[len(samples) // 2 :]]
    if not post:
        post = [rss_kib for (_, rss_kib) in samples]
    med_gib = round((float(statistics.median(post)) * 1024.0) / GIB, 4)
    min_gib = round((float(min(post)) * 1024.0) / GIB, 4)
    return med_gib, min_gib, len(post)


def run_nano_case(
    *,
    label: str,
    nano_bin: str,
    shaders_dir: str,
    model_dir: str,
    draft_dir: Optional[str],
    prompt_token_lists: List[List[int]],
    max_tokens: int,
    warmup: int,
    repeats: int,
    tree_size: Optional[int] = None,
    extra_args: Optional[List[str]] = None,
    ane_cache: Optional[str] = None,
    max_ctx: Optional[int] = None,
    allow_busy: bool = False,
) -> Dict[str, Any]:
    B = len(prompt_token_lists)
    assert B in (1, 2, 4, 8), f"Unsupported batch size: {B}"

    tmp_tok_file: Optional[str] = None
    cmd = [
        "/usr/bin/time",
        "-l",
        nano_bin,
        "--model",
        model_dir,
        "--shaders",
        shaders_dir,
        "--max-tokens",
        str(max_tokens),
        "--bench",
    ]
    if B == 1:
        cmd += ["--prompt-tokens", ",".join(str(x) for x in prompt_token_lists[0])]
    else:
        tf = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        for seq in prompt_token_lists:
            tf.write(",".join(str(x) for x in seq) + "\n")
        tf.close()
        tmp_tok_file = tf.name
        cmd += ["--batch", str(B), "--batch-prompt-tokens", tmp_tok_file]

    if draft_dir:
        cmd += ["--draft", draft_dir]
        if tree_size is not None:
            cmd += ["--tree-size", str(tree_size)]
    else:
        cmd.append("--no-draft")

    if max_ctx is not None:
        cmd += ["--max-ctx", str(max_ctx)]
    if ane_cache and os.path.isdir(ane_cache):
        cmd += ["--ane-cache", ane_cache]
    if warmup > 0:
        cmd.append("--warmup")
    if repeats > 1:
        cmd += ["--repeats", str(repeats)]
    if extra_args:
        cmd += list(extra_args)

    try:
        for attempt in range(1, 8):
            with gpu_lock():
                verify_gpu_idle(allow_busy=allow_busy)
                u_pre, rec_before = get_ioaccelerator_stats()
                rss_samples: List[Tuple[float, int]] = []
                stop_evt = threading.Event()
                contended_hits: List[str] = []

                t_wall0 = time.perf_counter()
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

                def sampler_loop() -> None:
                    while not stop_evt.is_set():
                        try:
                            ps_out = subprocess.check_output(
                                ["ps", "-axo", "pid=,ppid=,rss=,command="],
                                text=True,
                                stderr=subprocess.DEVNULL,
                            )
                            now = time.perf_counter()
                            for ln in ps_out.splitlines():
                                parts = ln.strip().split(None, 3)
                                if len(parts) < 4:
                                    continue
                                try:
                                    pid = int(parts[0])
                                    ppid = int(parts[1])
                                    rss = int(parts[2])
                                except ValueError:
                                    continue
                                cstr = parts[3]
                                if ppid == proc.pid and "nano-glimmer" in cstr:
                                    rss_samples.append((now, rss))
                                elif pid != proc.pid and ppid != proc.pid and "splashboardd" not in cstr and (
                                    "bench_glimmer_bn.py" not in cstr or "--_mlx-worker" in cstr
                                ) and COMPETING_GPU_RX.search(cstr):
                                    contended_hits.append(f"pid={pid}: {cstr[:80]}")
                        except Exception:
                            pass
                        stop_evt.wait(0.06)

                th = threading.Thread(target=sampler_loop, daemon=True)
                th.start()
                stdout, stderr = proc.communicate()
                stop_evt.set()
                th.join(timeout=2.0)
                wall_total_s = time.perf_counter() - t_wall0

                u_post, _ = get_ioaccelerator_stats()
                rec_after = assert_no_gpu_recovery(rec_before, label)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"nano-glimmer failed ({label}, rc={proc.returncode}):\n"
                        f"CMD: {' '.join(cmd)}\nSTDOUT:\n{stdout[-2000:]}\nSTDERR:\n{stderr[-2000:]}"
                    )
            if contended_hits and not allow_busy and attempt < 7:
                print(
                    f"  [retry {attempt}/6] {label}: mid-run GPU contention detected ({contended_hits[0]}); retrying when idle...",
                    flush=True,
                )
                continue
            break
    finally:
        if tmp_tok_file and os.path.exists(tmp_tok_file):
            os.unlink(tmp_tok_file)

    runs, med = parse_nano_runs(stderr)
    tl = parse_time_l(stderr)
    steady_med, steady_min, steady_n = compute_steady_rss(rss_samples, med.get("load_ms"))

    fp_b = tl.get("peak_footprint_bytes") or tl.get("max_rss_bytes")
    fp_gib = round(fp_b / GIB, 4) if fp_b else None
    max_rss_gib = round(tl["max_rss_bytes"] / GIB, 4) if tl.get("max_rss_bytes") else None
    metal_gib = round(float(med["metal_alloc_mib"]) / 1024.0, 4) if med.get("metal_alloc_mib") else None
    vram_gib = round(float(med["vram_mib"]) / 1024.0, 4) if med.get("vram_mib") else None

    dec_list = [float(r["decode_tok_s"]) for r in runs if r.get("decode_tok_s") is not None]
    lane_list = [
        float(r.get("per_lane_decode_tok_s", float(r["decode_tok_s"]) / B))
        for r in runs
        if r.get("decode_tok_s") is not None
    ]
    pre_list = [float(r["prefill_tok_s"]) for r in runs if r.get("prefill_tok_s") is not None]
    pre_ms_list = [float(r["prefill_ms"]) for r in runs if r.get("prefill_ms") is not None]
    dec_ms_list = [float(r["decode_ms"]) for r in runs if r.get("decode_ms") is not None]
    wall_ms_list = [
        float(r["prefill_ms"]) + float(r["decode_ms"])
        for r in runs
        if r.get("prefill_ms") is not None and r.get("decode_ms") is not None
    ]
    acc_list = [float(r["mean_accepted_per_step"]) for r in runs if r.get("mean_accepted_per_step") is not None]
    ms_st_list = [float(r["ms_per_step"]) for r in runs if r.get("ms_per_step") is not None]

    res = {
        "label": label,
        "batch_size": B,
        "tree_size": tree_size,
        "extra_args": extra_args or [],
        "prompt_tokens_total": sum(len(x) for x in prompt_token_lists),
        "prompt_tokens_per_lane": [len(x) for x in prompt_token_lists],
        "gen_tokens_total": int(med.get("gen_tok", max_tokens * B)),
        "max_tokens_per_lane": max_tokens,
        "warmup": warmup,
        "repeats": len(runs),
        "load_ms": med.get("load_ms"),
        "prefill_tps": round(statistics.median(pre_list), 2) if pre_list else None,
        "prefill_ms": round(statistics.median(pre_ms_list), 2) if pre_ms_list else None,
        "decode_tps": round(statistics.median(dec_list), 2) if dec_list else None,
        "decode_tps_best": round(max(dec_list), 2) if dec_list else None,
        "per_lane_decode_tps": round(statistics.median(lane_list), 2) if lane_list else None,
        "decode_ms": round(statistics.median(dec_ms_list), 2) if dec_ms_list else None,
        "wall_ms": round(statistics.median(wall_ms_list), 2) if wall_ms_list else None,
        "proc_wall_s": round(wall_total_s, 2),
        "mean_accepted_per_step": round(statistics.median(acc_list), 3) if acc_list else None,
        "ms_per_step": round(statistics.median(ms_st_list), 3) if ms_st_list else None,
        "metal_alloc_mib": med.get("metal_alloc_mib"),
        "metal_alloc_gib": metal_gib,
        "vram_gib": vram_gib,
        "phys_footprint_gib": fp_gib,
        "max_rss_gib": max_rss_gib,
        "steady_rss_gib": steady_med,
        "steady_rss_min_gib": steady_min,
        "steady_rss_samples": steady_n,
        "pre_gpu_util_pct": u_pre,
        "post_gpu_util_pct": u_post,
        "recovery_before": rec_before,
        "recovery_after": rec_after,
        "contended": bool(contended_hits),
        "repeat_runs": runs,
    }
    print(
        f"  [nano] {label:34s} | B={B} K={str(tree_size or 'auto'):4s} | "
        f"dec={res['decode_tps']:>7} (lane={res['per_lane_decode_tps']:>6}) | "
        f"pre={res['prefill_tps']:>6} | acc={str(res['mean_accepted_per_step'] or '-'):>5} | "
        f"wall={res['wall_ms']:>7}ms | metal={res['metal_alloc_gib']}G fp={res['phys_footprint_gib']}G rss={res['steady_rss_gib']}G | "
        f"rc={rec_before}->{rec_after}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Engine Adapter 2: Official Splash 1.9.1 (`splash serve`)
# ---------------------------------------------------------------------------


def _http_get_json(url: str, timeout: float = 10.0) -> Tuple[int, Any]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception:
        return 0, None


def _stream_splash_lane(
    base_url: str,
    model_id: str,
    prompt_tokens: List[int],
    max_tokens: int,
    cache_salt: str,
    barrier: threading.Barrier,
    timeout: float = 600.0,
) -> Dict[str, Any]:
    url = f"{base_url}/v1/completions"
    body = {
        "model": model_id,
        "prompt": prompt_tokens,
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

    barrier.wait()
    t_start = time.perf_counter()
    t_first: Optional[float] = None
    timings: Dict[str, Any] = {}
    usage: Dict[str, Any] = {}
    metrics: Dict[str, Any] = {}
    chunks = 0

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
                raise RuntimeError(f"Splash error: {ev['error']}")
            choices = ev.get("choices") or []
            if choices:
                txt = choices[0].get("text") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
            if isinstance(ev.get("timings"), dict):
                timings = ev["timings"]
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            if isinstance(ev.get("metrics"), dict):
                metrics = ev["metrics"]

    t_end = time.perf_counter()
    prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or len(prompt_tokens))
    gen_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or chunks)
    cache_n = int(timings.get("cache_n") or 0)

    req_lat = metrics.get("request_latency") or {}
    server_ttft_ms = float(req_lat.get("ttft_ms") or timings.get("prompt_ms") or ((t_first - t_start) * 1000.0 if t_first else (t_end - t_start) * 1000.0))
    server_prefill_tps = float(timings.get("prompt_per_second") or 0.0)
    server_decode_tps = float(timings.get("predicted_per_second") or req_lat.get("stream_tokens_per_second") or 0.0)

    spec = metrics.get("speculation") or {}
    drafted = int(spec.get("drafted_tokens") or timings.get("draft_n") or 0)
    accepted = int(spec.get("accepted_draft_tokens") or timings.get("draft_n_accepted") or 0)
    cycles = int(spec.get("cycles") or 0)

    return {
        "t_start": t_start,
        "t_first": t_first if t_first is not None else t_end,
        "t_end": t_end,
        "prompt_tokens": prompt_n,
        "gen_tokens": gen_n,
        "cached_tokens": cache_n,
        "server_ttft_ms": round(server_ttft_ms, 2),
        "server_prefill_tps": round(server_prefill_tps, 2),
        "server_decode_tps": round(server_decode_tps, 2),
        "drafted_tokens": drafted,
        "accepted_draft_tokens": accepted,
        "draft_cycles": cycles,
        "timings": timings,
    }


def _terminate_proc_group(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=15.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5.0)


class SplashBatchSession:
    def __init__(
        self,
        *,
        splash_bin: str,
        model_dir: str,
        draft_dir: str,
        max_concurrent: int,
        max_context: int,
        session_name: str,
        allow_busy: bool = False,
    ) -> None:
        self.splash_bin = splash_bin
        self.model_dir = model_dir
        self.draft_dir = draft_dir
        self.max_concurrent = max_concurrent
        self.max_context = max_context
        self.session_name = session_name
        self.allow_busy = allow_busy
        self.port = find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.model_api_id = "local/muse-glimmer"
        self.proc: Optional[subprocess.Popen[str]] = None
        self.log_file = None
        self.log_path: Optional[str] = None
        self.rec_start = -1

    def __enter__(self) -> "SplashBatchSession":
        verify_gpu_idle(allow_busy=self.allow_busy)
        self.rec_start = get_recovery_count()
        cmd = [
            self.splash_bin,
            "serve",
            "--model",
            self.model_api_id,
            "--model-dir",
            self.model_dir,
            "--draft-model",
            self.draft_dir,
            "--language-only",
            "--offline",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--max-context",
            str(self.max_context),
            "--max-concurrent-requests",
            str(self.max_concurrent),
            "--max-cache-disk",
            "0",
            "--idle-release",
            "off",
        ]
        print(
            f"\n=== Launching Splash ({self.session_name}, B={self.max_concurrent}, port={self.port}) ===",
            flush=True,
        )
        self.log_file = tempfile.NamedTemporaryFile(
            prefix=f"splash_{self.session_name}_b{self.max_concurrent}_",
            suffix=".log",
            mode="w+",
            delete=False,
        )
        self.log_path = self.log_file.name
        self.proc = subprocess.Popen(
            cmd,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        deadline = time.monotonic() + 240.0
        ready = False
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self.log_file.flush()
                tail = pathlib.Path(self.log_path).read_text(errors="replace")[-3000:]
                raise RuntimeError(f"Splash exited early (rc={self.proc.returncode}):\n{tail}")
            code, _ = _http_get_json(f"{self.base_url}/ready", timeout=2.0)
            if code == 200:
                ready = True
                break
            time.sleep(0.5)
        if not ready:
            raise TimeoutError("Splash did not become ready within 240s")
        mem = self.sample_memory()
        print(
            f"  Splash ready (B={self.max_concurrent}): metal={mem['metal_alloc_gib']}G "
            f"fp={mem['phys_footprint_gib']}G rss={mem['steady_rss_gib']}G",
            flush=True,
        )
        return self

    def sample_memory(self) -> Dict[str, Optional[float]]:
        assert self.proc is not None
        _, st = _http_get_json(f"{self.base_url}/status")
        tree = sample_process_tree_memory(self.proc.pid)
        mem_actual = (st or {}).get("memory_actual") or {}
        metal_b = mem_actual.get("peak_bytes") or mem_actual.get("current_bytes")
        metal_gib = round(float(metal_b) / GIB, 4) if metal_b else None
        return {
            "metal_alloc_gib": metal_gib,
            "phys_footprint_gib": tree["total_phys_footprint_gib"],
            "steady_rss_gib": tree["total_rss_gib"],
        }

    def run_batch_once(
        self,
        prompt_token_lists: List[List[int]],
        max_tokens: int,
        salt_prefix: str,
    ) -> Dict[str, Any]:
        B = len(prompt_token_lists)
        barrier = threading.Barrier(B)
        results: List[Optional[Dict[str, Any]]] = [None] * B
        errors: List[BaseException] = []

        def worker(idx: int) -> None:
            try:
                results[idx] = _stream_splash_lane(
                    self.base_url,
                    self.model_api_id,
                    prompt_token_lists[idx],
                    max_tokens,
                    cache_salt=f"{salt_prefix}-lane{idx}-{time.time_ns()}",
                    barrier=barrier,
                )
            except BaseException as exc:
                errors.append(exc)
                try:
                    barrier.abort()
                except Exception:
                    pass

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(B)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise RuntimeError(f"Splash concurrent batch failed: {errors[0]}")

        lanes = [r for r in results if r is not None]
        assert len(lanes) == B

        min_start = min(r["t_start"] for r in lanes)
        min_first = min(r["t_first"] for r in lanes)
        max_first = max(r["t_first"] for r in lanes)
        max_end = max(r["t_end"] for r in lanes)

        sum_prompt = sum(r["prompt_tokens"] for r in lanes)
        sum_gen = sum(r["gen_tokens"] for r in lanes)
        sum_dec_toks = sum(max(0, r["gen_tokens"] - 1) for r in lanes)
        sum_cached = sum(r["cached_tokens"] for r in lanes)

        wall_s = max(1e-9, max_end - min_start)
        dec_span_min_first = max(1e-9, max_end - min_first)
        dec_span_max_first = max(1e-9, max_end - max_first)
        pre_span = max(1e-9, max_first - min_start)

        agg_decode_tps = sum_dec_toks / dec_span_min_first
        agg_decode_tps_post_all = (sum_dec_toks / dec_span_max_first) if (max_end > max_first) else agg_decode_tps
        wall_total_tps = sum_gen / wall_s
        agg_prefill_tps = sum_prompt / pre_span

        server_sum_decode = sum(r["server_decode_tps"] for r in lanes)
        server_mean_lane_decode = server_sum_decode / B
        server_mean_prefill = sum(r["server_prefill_tps"] for r in lanes) / B

        sum_acc = sum(r["accepted_draft_tokens"] for r in lanes)
        sum_cyc = sum(r["draft_cycles"] for r in lanes)
        mean_acc = ((sum_acc + sum_cyc) / float(sum_cyc)) if sum_cyc > 0 else None

        mem = self.sample_memory()
        return {
            "prompt_tokens_total": sum_prompt,
            "gen_tokens_total": sum_gen,
            "cached_tokens_total": sum_cached,
            "wall_ms": round(wall_s * 1000.0, 2),
            "prefill_ms": round(pre_span * 1000.0, 2),
            "decode_ms": round(dec_span_min_first * 1000.0, 2),
            "agg_prefill_tps": round(agg_prefill_tps, 2),
            "decode_tps": round(agg_decode_tps, 2),
            "per_lane_decode_tps": round(agg_decode_tps / B, 2),
            "agg_decode_tps_post_all_ttft": round(agg_decode_tps_post_all, 2),
            "wall_total_tps": round(wall_total_tps, 2),
            "server_sum_decode_tps": round(server_sum_decode, 2),
            "server_mean_lane_decode_tps": round(server_mean_lane_decode, 2),
            "server_mean_prefill_tps": round(server_mean_prefill, 2),
            "mean_accepted_per_step": round(mean_acc, 3) if mean_acc is not None else None,
            "metal_alloc_gib": mem["metal_alloc_gib"],
            "phys_footprint_gib": mem["phys_footprint_gib"],
            "steady_rss_gib": mem["steady_rss_gib"],
            "lanes_summary": [
                {
                    "prompt_tokens": r["prompt_tokens"],
                    "gen_tokens": r["gen_tokens"],
                    "server_ttft_ms": r["server_ttft_ms"],
                    "server_decode_tps": r["server_decode_tps"],
                    "server_prefill_tps": r["server_prefill_tps"],
                    "draft_cycles": r["draft_cycles"],
                    "accepted_draft_tokens": r["accepted_draft_tokens"],
                }
                for r in lanes
            ],
        }

    def run_workload(
        self,
        *,
        label: str,
        prompt_token_lists: List[List[int]],
        max_tokens: int,
        warmup: int,
        repeats: int,
    ) -> Dict[str, Any]:
        B = len(prompt_token_lists)
        assert self.proc is not None
        for attempt in range(1, 8):
            tree_pre = sample_process_tree_memory(self.proc.pid)
            verify_gpu_idle(allow_busy=self.allow_busy, ignore_pids=set(tree_pre["pids"]))
            u_pre, rec_b = get_ioaccelerator_stats()
            eff_repeats = repeats
            adaptive_note = None
            comp_hits: List[str] = []
            stop_evt = threading.Event()
            my_pids = set(tree_pre["pids"])

            def watch_loop() -> None:
                while not stop_evt.is_set():
                    try:
                        h = find_competing_gpu_procs(ignore_pids=my_pids)
                        if h:
                            comp_hits.extend(h)
                    except Exception:
                        pass
                    stop_evt.wait(0.2)

            wt = threading.Thread(target=watch_loop, daemon=True)
            wt.start()
            try:
                for w in range(warmup):
                    w_res = self.run_batch_once(prompt_token_lists, max_tokens, f"{label}-w{w}")
                    if w_res["wall_ms"] > 45000.0 and eff_repeats > 2:
                        eff_repeats = 2
                        adaptive_note = f"repeats capped to 2 because single warmup exceeded 45s ({w_res['wall_ms']} ms)"

                rep_list: List[Dict[str, Any]] = []
                for rep in range(1, eff_repeats + 1):
                    r = self.run_batch_once(prompt_token_lists, max_tokens, f"{label}-r{rep}")
                    r["repeat"] = rep
                    rep_list.append(r)
                    if rep == 1 and r["wall_ms"] > 45000.0 and eff_repeats > 2:
                        eff_repeats = 2
                        adaptive_note = f"repeats capped to 2 because rep1 exceeded 45s ({r['wall_ms']} ms)"
                    if rep >= eff_repeats:
                        break
            finally:
                stop_evt.set()
                wt.join(timeout=2.0)

            u_post, _ = get_ioaccelerator_stats()
            rec_a = assert_no_gpu_recovery(rec_b, label)
            if comp_hits and not self.allow_busy and attempt < 7:
                print(
                    f"  [retry {attempt}/6] {label}: mid-run GPU contention detected ({comp_hits[0]}); retrying when idle...",
                    flush=True,
                )
                continue
            comp = comp_hits
            break

        res = {
            "label": label,
            "batch_size": B,
            "prompt_tokens_total": int(statistics.median([r["prompt_tokens_total"] for r in rep_list])),
            "prompt_tokens_per_lane": [len(x) for x in prompt_token_lists],
            "gen_tokens_total": int(statistics.median([r["gen_tokens_total"] for r in rep_list])),
            "max_tokens_per_lane": max_tokens,
            "warmup": warmup,
            "repeats": len(rep_list),
            "adaptive_repeats_note": adaptive_note,
            "prefill_tps": round(statistics.median([r["agg_prefill_tps"] for r in rep_list]), 2),
            "prefill_ms": round(statistics.median([r["prefill_ms"] for r in rep_list]), 2),
            "decode_tps": round(statistics.median([r["decode_tps"] for r in rep_list]), 2),
            "decode_tps_best": round(max(r["decode_tps"] for r in rep_list), 2),
            "per_lane_decode_tps": round(statistics.median([r["per_lane_decode_tps"] for r in rep_list]), 2),
            "agg_decode_tps_post_all_ttft": round(statistics.median([r["agg_decode_tps_post_all_ttft"] for r in rep_list]), 2),
            "server_sum_decode_tps": round(statistics.median([r["server_sum_decode_tps"] for r in rep_list]), 2),
            "server_mean_lane_decode_tps": round(statistics.median([r["server_mean_lane_decode_tps"] for r in rep_list]), 2),
            "wall_total_tps": round(statistics.median([r["wall_total_tps"] for r in rep_list]), 2),
            "decode_ms": round(statistics.median([r["decode_ms"] for r in rep_list]), 2),
            "wall_ms": round(statistics.median([r["wall_ms"] for r in rep_list]), 2),
            "mean_accepted_per_step": median_or_none([r["mean_accepted_per_step"] for r in rep_list]),
            "metal_alloc_gib": median_or_none([r["metal_alloc_gib"] for r in rep_list]),
            "phys_footprint_gib": median_or_none([r["phys_footprint_gib"] for r in rep_list]),
            "steady_rss_gib": median_or_none([r["steady_rss_gib"] for r in rep_list]),
            "pre_gpu_util_pct": u_pre,
            "post_gpu_util_pct": u_post,
            "recovery_before": rec_b,
            "recovery_after": rec_a,
            "contended": bool(comp),
            "repeat_runs": rep_list,
        }
        print(
            f"  [splash] {label:32s} | B={B} | "
            f"dec={res['decode_tps']:>7} (srv_sum={res['server_sum_decode_tps']:>7}, lane={res['per_lane_decode_tps']:>6}) | "
            f"pre={res['prefill_tps']:>6} | acc={str(res['mean_accepted_per_step'] or '-'):>5} | "
            f"wall={res['wall_ms']:>7}ms | metal={res['metal_alloc_gib']}G fp={res['phys_footprint_gib']}G rss={res['steady_rss_gib']}G | "
            f"rc={rec_b}->{rec_a}",
            flush=True,
        )
        return res

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None:
            _terminate_proc_group(self.proc)
        if self.log_file is not None:
            try:
                self.log_file.close()
            except Exception:
                pass
        if self.log_path and os.path.exists(self.log_path):
            try:
                os.unlink(self.log_path)
            except OSError:
                pass
        time.sleep(2.0)
        assert_no_gpu_recovery(self.rec_start, f"splash_{self.session_name}_b{self.max_concurrent}")


# ---------------------------------------------------------------------------
# Engine Adapter 3: MLX (`mlx_vlm.generate.BatchGenerator`)
# ---------------------------------------------------------------------------


def _run_mlx_bn_worker(args: argparse.Namespace) -> int:
    import mlx.core as mx  # type: ignore
    import mlx_vlm  # type: ignore
    from mlx_vlm.generate import BatchGenerator  # type: ignore
    from mlx_vlm.generate.ar import _split_prompt_kwargs_per_row  # type: ignore
    from mlx_vlm.speculative.common import (  # type: ignore
        speculative_stats_since,
        speculative_stats_snapshot,
    )

    spec = json.loads(pathlib.Path(args.worker_spec_json).read_text())
    t_load0 = time.perf_counter()
    model, processor = mlx_vlm.load(args.mlx_model)
    draft_model = None
    draft_kind = None
    if args._mlx_use_draft and args.mlx_draft:
        from mlx_vlm.speculative.drafters import (  # type: ignore
            load_drafter,
            validate_drafter_compatibility,
        )

        draft_model, draft_kind = load_drafter(args.mlx_draft)
        validate_drafter_compatibility(model, draft_model, draft_kind)
    mx.synchronize()
    load_s = time.perf_counter() - t_load0

    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = 0
    pid = os.getpid()

    def run_once(id_lists: List[List[int]], max_tokens: int) -> Dict[str, Any]:
        mx.clear_cache()
        mx.reset_peak_memory()
        B = len(id_lists)
        max_len = max(len(x) for x in id_lists)
        padded = [x + [pad_id] * (max_len - len(x)) for x in id_lists]
        amask = [[1] * len(x) + [0] * (max_len - len(x)) for x in id_lists]
        input_ids = mx.array(padded, dtype=mx.int32)
        mask = mx.array(amask, dtype=mx.int32)

        emb = model.get_input_embeddings(input_ids, None, mask=mask)
        gen_kwargs = {k: v for k, v in emb.to_dict().items() if v is not None}
        prompt_kwargs = _split_prompt_kwargs_per_row(gen_kwargs, B)

        spec_snap = speculative_stats_snapshot(draft_model) if draft_model is not None else None
        gen = BatchGenerator(
            model.language_model,
            processor,
            prefill_batch_size=B,
            completion_batch_size=B,
            compute_logprobs=False,
            sampler=lambda x: mx.argmax(x, axis=-1),
            greedy_sampling=True,
            draft_model=draft_model,
            draft_kind=draft_kind,
            draft_block_size=args.mlx_draft_block_size if draft_model is not None else None,
        )
        uids = gen.insert(input_ids, [max_tokens] * B, prompt_kwargs=prompt_kwargs, attention_mask=mask)
        out = {u: [] for u in uids}
        t0 = time.perf_counter()
        try:
            while gen.has_work:
                _, resps = gen.next()
                for r in resps:
                    if r.token is not None and r.finish_reason != "stop":
                        out[r.uid].append(r.token)
            mx.synchronize()
            wall_s = time.perf_counter() - t0
            st = gen.stats()
            gen_time = max(1e-9, wall_s - st.prompt_time)
            gen_tps = (st.generation_tokens / gen_time) if st.generation_tokens > 0 else 0.0
        finally:
            gen.close()

        peak_b = int(mx.get_peak_memory())
        fp_gib, rss_gib = sample_single_pid_memory(pid)

        mean_acc = None
        if draft_model is not None and spec_snap is not None:
            s_rounds, a_sum, _ = speculative_stats_since(draft_model, spec_snap)
            if s_rounds is not None and s_rounds > 0:
                mean_acc = round((int(a_sum or 0) + int(s_rounds)) / float(s_rounds), 3)

        return {
            "prompt_tokens_total": int(st.prompt_tokens),
            "gen_tokens_total": int(st.generation_tokens),
            "prefill_tps": round(float(st.prompt_tps), 2),
            "prefill_ms": round(float(st.prompt_time) * 1000.0, 2),
            "decode_tps": round(float(gen_tps), 2),
            "per_lane_decode_tps": round(float(gen_tps) / B, 2),
            "decode_ms": round(gen_time * 1000.0, 2),
            "wall_ms": round(wall_s * 1000.0, 2),
            "mean_accepted_per_step": mean_acc,
            "metal_alloc_gib": round(peak_b / GIB, 4),
            "mlx_peak_memory_gb": round(float(st.peak_memory), 4),
            "phys_footprint_gib": fp_gib,
            "steady_rss_gib": rss_gib,
        }

    out_cases: Dict[str, Any] = {}
    for case in spec["cases"]:
        cid = case["id"]
        id_lists = case["prompt_token_lists"]
        max_tokens = int(case["max_tokens"])
        B = len(id_lists)
        warmup = int(case["warmup"])
        repeats = int(case["repeats"])
        for attempt in range(1, 8):
            verify_gpu_idle(allow_busy=args.allow_busy, ignore_pids={pid})
            u_pre, rec_b = get_ioaccelerator_stats()
            eff_repeats = repeats
            adaptive_note = None
            comp_hits: List[str] = []
            stop_evt = threading.Event()

            def watch_mlx() -> None:
                while not stop_evt.is_set():
                    try:
                        h = find_competing_gpu_procs(ignore_pids={pid})
                        if h:
                            comp_hits.extend(h)
                    except Exception:
                        pass
                    stop_evt.wait(0.2)

            wt = threading.Thread(target=watch_mlx, daemon=True)
            wt.start()
            try:
                for _ in range(warmup):
                    w_r = run_once(id_lists, max_tokens)
                    if w_r["wall_ms"] > 45000.0 and eff_repeats > 2:
                        eff_repeats = 2
                        adaptive_note = f"repeats capped to 2 because single warmup exceeded 45s ({w_r['wall_ms']} ms)"

                rep_list: List[Dict[str, Any]] = []
                for rep in range(1, eff_repeats + 1):
                    r = run_once(id_lists, max_tokens)
                    r["repeat"] = rep
                    rep_list.append(r)
                    if rep == 1 and r["wall_ms"] > 45000.0 and eff_repeats > 2:
                        eff_repeats = 2
                        adaptive_note = f"repeats capped to 2 because rep1 exceeded 45s ({r['wall_ms']} ms)"
                    if rep >= eff_repeats:
                        break
            finally:
                stop_evt.set()
                wt.join(timeout=2.0)

            u_post, _ = get_ioaccelerator_stats()
            rec_a = assert_no_gpu_recovery(rec_b, f"mlx_{cid}")
            if comp_hits and not args.allow_busy and attempt < 7:
                print(
                    f"  [retry {attempt}/6] mlx/{cid}: mid-run GPU contention detected ({comp_hits[0]}); retrying when idle...",
                    flush=True,
                )
                continue
            break

        entry = {
            "label": cid,
            "batch_size": B,
            "prompt_tokens_total": int(statistics.median([r["prompt_tokens_total"] for r in rep_list])),
            "prompt_tokens_per_lane": [len(x) for x in id_lists],
            "gen_tokens_total": int(statistics.median([r["gen_tokens_total"] for r in rep_list])),
            "max_tokens_per_lane": max_tokens,
            "warmup": warmup,
            "repeats": len(rep_list),
            "adaptive_repeats_note": adaptive_note,
            "prefill_tps": round(statistics.median([r["prefill_tps"] for r in rep_list]), 2),
            "prefill_ms": round(statistics.median([r["prefill_ms"] for r in rep_list]), 2),
            "decode_tps": round(statistics.median([r["decode_tps"] for r in rep_list]), 2),
            "decode_tps_best": round(max(r["decode_tps"] for r in rep_list), 2),
            "per_lane_decode_tps": round(statistics.median([r["per_lane_decode_tps"] for r in rep_list]), 2),
            "decode_ms": round(statistics.median([r["decode_ms"] for r in rep_list]), 2),
            "wall_ms": round(statistics.median([r["wall_ms"] for r in rep_list]), 2),
            "mean_accepted_per_step": median_or_none([r["mean_accepted_per_step"] for r in rep_list]),
            "metal_alloc_gib": median_or_none([r["metal_alloc_gib"] for r in rep_list]),
            "phys_footprint_gib": median_or_none([r["phys_footprint_gib"] for r in rep_list]),
            "steady_rss_gib": median_or_none([r["steady_rss_gib"] for r in rep_list]),
            "pre_gpu_util_pct": u_pre,
            "post_gpu_util_pct": u_post,
            "recovery_before": rec_b,
            "recovery_after": rec_a,
            "contended": bool(comp_hits),
            "repeat_runs": rep_list,
        }
        out_cases[cid] = entry
        print(
            f"  [mlx]  {cid:34s} | B={B} | "
            f"dec={entry['decode_tps']:>7} (lane={entry['per_lane_decode_tps']:>6}) | "
            f"pre={entry['prefill_tps']:>6} | acc={str(entry['mean_accepted_per_step'] or '-'):>5} | "
            f"wall={entry['wall_ms']:>7}ms | metal={entry['metal_alloc_gib']}G fp={entry['phys_footprint_gib']}G rss={entry['steady_rss_gib']}G | "
            f"rc={rec_b}->{rec_a}",
            flush=True,
        )
        # Incremental write inside worker
        pathlib.Path(args.worker_out_json).write_text(
            json.dumps({"load_s": round(load_s, 3), "draft_kind": draft_kind, "cases": out_cases}, indent=2) + "\n"
        )
    return 0


def run_mlx_suite(
    *,
    mode: str,
    cases: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    use_draft = mode == "mlx_dflash2"
    with tempfile.TemporaryDirectory(prefix=f"bench_{mode}_") as td:
        spec_p = os.path.join(td, "spec.json")
        out_p = os.path.join(td, "out.json")
        pathlib.Path(spec_p).write_text(json.dumps({"cases": cases}))

        cmd = [
            "/usr/bin/time",
            "-l",
            args.mlx_python,
            str(pathlib.Path(__file__).resolve()),
            "--_mlx-worker",
            "--mlx-model",
            args.mlx_model,
            "--worker-spec-json",
            spec_p,
            "--worker-out-json",
            out_p,
            "--mlx-draft-block-size",
            str(args.mlx_draft_block_size),
        ]
        if use_draft:
            cmd += ["--_mlx-use-draft", "--mlx-draft", args.mlx_draft]

        print(f"\n=== Running MLX suite: {mode} ({len(cases)} cases) ===", flush=True)
        with gpu_lock():
            verify_gpu_idle(allow_busy=args.allow_busy)
            rec_b = get_recovery_count()
            proc = subprocess.Popen(cmd, stdout=None, stderr=subprocess.PIPE, text=True)
            _, stderr = proc.communicate()
            rec_a = assert_no_gpu_recovery(rec_b, mode)
            if proc.returncode != 0:
                raise RuntimeError(f"MLX worker {mode} failed (rc={proc.returncode}):\n{stderr[-3000:]}")

        tl = parse_time_l(stderr)
        wout = json.loads(pathlib.Path(out_p).read_text())

    fp_b = tl.get("peak_footprint_bytes") or tl.get("max_rss_bytes")
    return {
        "engine": mode,
        "draft_enabled": use_draft,
        "draft_kind": wout.get("draft_kind"),
        "draft_block_size": args.mlx_draft_block_size if use_draft else None,
        "load_s": wout.get("load_s"),
        "process_peak_footprint_gib": round(fp_b / GIB, 4) if fp_b else None,
        "process_max_rss_gib": round(tl["max_rss_bytes"] / GIB, 4) if tl.get("max_rss_bytes") else None,
        "recovery_before": rec_b,
        "recovery_after": rec_a,
        "cases": wout["cases"],
    }


# ---------------------------------------------------------------------------
# Full Matrix Orchestrator
# ---------------------------------------------------------------------------


def save_json(path: pathlib.Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--_mlx-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--_mlx-use-draft", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker-spec-json", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-out-json", default=None, help=argparse.SUPPRESS)

    ap.add_argument(
        "--engines",
        default="nano_ar,nano_dflash2,nano_dflash2_gs64,nano_b1_regression,splash_bf16,splash_int4,mlx_ar,mlx_dflash2",
        help="Comma-separated suites to execute sequentially",
    )
    ap.add_argument("--batch-sizes", default="1,2,4,8", help="Homogeneous batch sizes (default: 1,2,4,8)")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--skip-24k", action="store_true", help="Skip B=1 24K decode regression check")
    ap.add_argument("--resume", action="store_true", help="Resume from existing --output JSON")
    ap.add_argument("--allow-busy", action="store_true")

    ap.add_argument("--nano-bin", default=DEFAULT_NANO_BIN)
    ap.add_argument("--nano-shaders", default=DEFAULT_NANO_SHADERS)
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--int4-draft", default=DEFAULT_INT4_DRAFT)
    ap.add_argument("--bf16-draft", default=DEFAULT_BF16_DRAFT)
    ap.add_argument("--ane-cache", default=DEFAULT_ANE_CACHE)
    ap.add_argument("--splash-bin", default=DEFAULT_SPLASH_BIN)
    ap.add_argument("--splash-max-context", type=int, default=36864)
    ap.add_argument("--mlx-python", default=DEFAULT_MLX_PYTHON)
    ap.add_argument("--mlx-model", default=DEFAULT_MLX_MODEL)
    ap.add_argument("--mlx-draft", default=DEFAULT_MLX_DRAFT)
    ap.add_argument("--mlx-draft-block-size", type=int, default=8)
    ap.add_argument("--output", default=None, help="Output JSON path")
    args = ap.parse_args(argv)

    if args._mlx_worker:
        return _run_mlx_bn_worker(args)
    if not args.output:
        ap.error("--output is required")

    out_path = pathlib.Path(args.output)
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]

    rec_global_start = get_recovery_count()
    hw = collect_hardware_info()
    splash_ver = detect_splash_version(args.splash_bin) if os.path.exists(args.splash_bin) else {"tag": "missing", "commit": "missing", "label": "missing"}
    prompts = build_all_prompts(args.model_dir, args.mlx_python, include_24k=not args.skip_24k)

    print(f"Hardware: {hw['cpu_brand']} ({hw['ram_gib']} GiB, macOS {hw['macos_version']})", flush=True)
    print(f"Splash version: {splash_ver['label']}", flush=True)
    print(f"Start IOAccelerator recoveryCount: {rec_global_start}", flush=True)
    print(
        "Prompts: " + ", ".join(f"{k}({len(v['prompt_tokens'])}t->{v['max_tokens']}t)" for k, v in prompts.items()),
        flush=True,
    )

    if args.resume and out_path.exists():
        data = json.loads(out_path.read_text())
    else:
        data = {
            "benchmark": "climb13_batch_bn_and_latent_pruning",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hardware": hw,
            "splash_version": splash_ver,
            "config": {
                "temperature": 0.0,
                "batch_sizes": batch_sizes,
                "warmup": args.warmup,
                "repeats": args.repeats,
                "splash_max_context": args.splash_max_context,
                "splash_verify_rows": "auto",
                "mlx_draft_block_size": args.mlx_draft_block_size,
            },
            "prompts_meta": {
                k: {"prompt_tokens": len(v["prompt_tokens"]), "max_tokens": v["max_tokens"]}
                for k, v in prompts.items()
            },
            "gpu_recovery": {"start": rec_global_start, "end": rec_global_start, "delta": 0},
            "nano_ar": {},
            "nano_dflash2": {},
            "nano_dflash2_gs64": {},
            "nano_b1_regression": {},
            "splash_bf16": {},
            "splash_int4": {},
            "mlx_ar": {},
            "mlx_dflash2": {},
        }
        save_json(out_path, data)

    def hetero4_lists() -> List[List[int]]:
        return [
            prompts["code_gen"]["prompt_tokens"],
            prompts["json_tool"]["prompt_tokens"],
            prompts["math_reasoning"]["prompt_tokens"],
            prompts["tech_prose"]["prompt_tokens"],
        ]

    def hetero8_lists() -> List[List[int]]:
        h4 = hetero4_lists()
        return h4 + h4

    # ------------------------------------------------------------------
    # 1. nano_ar (B=1,2,4,8 on math_128t, code_gen + hetero_b4, hetero_b8)
    # ------------------------------------------------------------------
    if "nano_ar" in engines:
        print("\n=== SUITE: nano_ar ===", flush=True)
        store = data.setdefault("nano_ar", {})
        cases: List[Tuple[str, List[List[int]], int]] = []
        for wid in ("math_128t", "code_gen"):
            for B in batch_sizes:
                cases.append((f"{wid}_b{B}", [prompts[wid]["prompt_tokens"]] * B, prompts[wid]["max_tokens"]))
        if 4 in batch_sizes:
            cases.append(("hetero_b4", hetero4_lists(), 256))
        if 8 in batch_sizes:
            cases.append(("hetero_b8", hetero8_lists(), 128))
        for cid, plist, max_t in cases:
            if cid in store and not store[cid].get("contended", True):
                print(f"  [skip] nano_ar/{cid} already recorded", flush=True)
                continue
            store[cid] = run_nano_case(
                label=f"nano_ar/{cid}",
                nano_bin=args.nano_bin,
                shaders_dir=args.nano_shaders,
                model_dir=args.model_dir,
                draft_dir=None,
                prompt_token_lists=plist,
                max_tokens=max_t,
                warmup=args.warmup,
                repeats=args.repeats,
                ane_cache=args.ane_cache,
                allow_busy=args.allow_busy,
            )
            save_json(out_path, data)

    # ------------------------------------------------------------------
    # 2. nano_dflash2 (INT4 draft R=256)
    # ------------------------------------------------------------------
    if "nano_dflash2" in engines:
        print("\n=== SUITE: nano_dflash2 (INT4 R=256) ===", flush=True)
        store = data.setdefault("nano_dflash2", {})
        cases_df: List[Tuple[str, List[List[int]], int, int]] = []
        k_map_int4 = {1: [8], 2: [4], 4: [4, 2], 8: [2]}
        for wid in ("math_128t", "code_gen"):
            for B in batch_sizes:
                for K in k_map_int4.get(B, [2]):
                    cases_df.append((f"{wid}_b{B}_k{K}", [prompts[wid]["prompt_tokens"]] * B, prompts[wid]["max_tokens"], K))
        if 4 in batch_sizes:
            cases_df.append(("hetero_b4_k4", hetero4_lists(), 256, 4))
            cases_df.append(("hetero_b4_k2", hetero4_lists(), 256, 2))
        if 8 in batch_sizes:
            cases_df.append(("hetero_b8_k2", hetero8_lists(), 128, 2))
        for cid, plist, max_t, K in cases_df:
            if cid in store and not store[cid].get("contended", True):
                print(f"  [skip] nano_dflash2/{cid} already recorded", flush=True)
                continue
            store[cid] = run_nano_case(
                label=f"nano_dflash2/{cid}",
                nano_bin=args.nano_bin,
                shaders_dir=args.nano_shaders,
                model_dir=args.model_dir,
                draft_dir=args.int4_draft,
                prompt_token_lists=plist,
                max_tokens=max_t,
                warmup=args.warmup,
                repeats=args.repeats,
                tree_size=K,
                ane_cache=args.ane_cache,
                allow_busy=args.allow_busy,
            )
            save_json(out_path, data)

    # ------------------------------------------------------------------
    # 3. nano_dflash2_gs64 (BF16->gs64 draft R=256)
    # ------------------------------------------------------------------
    if "nano_dflash2_gs64" in engines:
        print("\n=== SUITE: nano_dflash2_gs64 (BF16->gs64 R=256) ===", flush=True)
        store = data.setdefault("nano_dflash2_gs64", {})
        cases_gs: List[Tuple[str, List[List[int]], int, int]] = []
        k_map_gs64 = {1: [8], 2: [4, 8], 4: [4], 8: [2]}
        for wid in ("math_128t", "code_gen"):
            for B in batch_sizes:
                for K in k_map_gs64.get(B, [2]):
                    cases_gs.append((f"{wid}_b{B}_k{K}", [prompts[wid]["prompt_tokens"]] * B, prompts[wid]["max_tokens"], K))
        if 4 in batch_sizes:
            cases_gs.append(("hetero_b4_k4", hetero4_lists(), 256, 4))
            cases_gs.append(("hetero_b4_k2", hetero4_lists(), 256, 2))
        if 8 in batch_sizes:
            cases_gs.append(("hetero_b8_k2", hetero8_lists(), 128, 2))
        for cid, plist, max_t, K in cases_gs:
            if cid in store and not store[cid].get("contended", True):
                print(f"  [skip] nano_dflash2_gs64/{cid} already recorded", flush=True)
                continue
            store[cid] = run_nano_case(
                label=f"nano_dflash2_gs64/{cid}",
                nano_bin=args.nano_bin,
                shaders_dir=args.nano_shaders,
                model_dir=args.model_dir,
                draft_dir=args.bf16_draft,
                prompt_token_lists=plist,
                max_tokens=max_t,
                warmup=args.warmup,
                repeats=args.repeats,
                tree_size=K,
                ane_cache=args.ane_cache,
                allow_busy=args.allow_busy,
            )
            save_json(out_path, data)

    # ------------------------------------------------------------------
    # 4. B=1 Climb 13 Regression & Opt-in Latent-Pruning Receipt
    # ------------------------------------------------------------------
    if "nano_b1_regression" in engines:
        print("\n=== SUITE: B=1 Climb 13 Regression & Latent-Pruning Receipt ===", flush=True)
        store = data.setdefault("nano_b1_regression", {})
        b1_modes = [
            ("nano_dflash2_gs64", args.bf16_draft, []),
            ("nano_dflash2", args.int4_draft, []),
            ("nano_dflash2_r160_int8", args.int4_draft, ["--selector-rank", "160", "--selector-int8"]),
        ]
        b1_wls = ["math_128t", "code_gen", "json_tool", "math_reasoning", "tech_prose"]
        for mname, ddir, extra in b1_modes:
            mstore = store.setdefault(mname, {})
            for wid in b1_wls:
                if wid in mstore and not mstore[wid].get("contended", True):
                    print(f"  [skip] b1/{mname}/{wid} already recorded", flush=True)
                    continue
                mstore[wid] = run_nano_case(
                    label=f"b1/{mname}/{wid}",
                    nano_bin=args.nano_bin,
                    shaders_dir=args.nano_shaders,
                    model_dir=args.model_dir,
                    draft_dir=ddir,
                    prompt_token_lists=[prompts[wid]["prompt_tokens"]],
                    max_tokens=prompts[wid]["max_tokens"],
                    warmup=args.warmup,
                    repeats=args.repeats,
                    tree_size=8,
                    extra_args=extra,
                    ane_cache=args.ane_cache,
                    allow_busy=args.allow_busy,
                )
                save_json(out_path, data)

        if not args.skip_24k and "long_context_24576" in prompts:
            for mname, ddir in [("nano_dflash2_gs64", args.bf16_draft), ("nano_dflash2", args.int4_draft)]:
                mstore = store.setdefault(mname, {})
                wid = "long_context_24576"
                if wid in mstore and not mstore[wid].get("contended", True):
                    print(f"  [skip] b1/{mname}/{wid} already recorded", flush=True)
                    continue
                # Quick 24K check (1 uncached run with ANE cache, ~52s each -> < 2 min total for both)
                mstore[wid] = run_nano_case(
                    label=f"b1/{mname}/{wid}",
                    nano_bin=args.nano_bin,
                    shaders_dir=args.nano_shaders,
                    model_dir=args.model_dir,
                    draft_dir=ddir,
                    prompt_token_lists=[prompts[wid]["prompt_tokens"]],
                    max_tokens=128,
                    warmup=0,
                    repeats=1,
                    tree_size=8,
                    max_ctx=26624,
                    ane_cache=args.ane_cache,
                    allow_busy=args.allow_busy,
                )
                save_json(out_path, data)

    # ------------------------------------------------------------------
    # 5. Official Splash 1.9.1 (BF16 draft & INT4 draft)
    # ------------------------------------------------------------------
    for s_key, ddir in [("splash_bf16", args.bf16_draft), ("splash_int4", args.int4_draft)]:
        if s_key not in engines:
            continue
        print(f"\n=== SUITE: {s_key} (Splash {splash_ver['label']}) ===", flush=True)
        store = data.setdefault(s_key, {})
        for B in batch_sizes:
            b_cases: List[Tuple[str, List[List[int]], int]] = [
                (f"math_128t_b{B}", [prompts["math_128t"]["prompt_tokens"]] * B, 128),
                (f"code_gen_b{B}", [prompts["code_gen"]["prompt_tokens"]] * B, 256),
            ]
            if B == 4:
                b_cases.append(("hetero_b4", hetero4_lists(), 256))
            if B == 8:
                b_cases.append(("hetero_b8", hetero8_lists(), 128))

            pending = [(cid, pl, mt) for cid, pl, mt in b_cases if cid not in store or store[cid].get("contended", True)]
            if not pending:
                print(f"  [skip] {s_key} B={B} all recorded", flush=True)
                continue

            with gpu_lock():
                with SplashBatchSession(
                    splash_bin=args.splash_bin,
                    model_dir=args.model_dir,
                    draft_dir=ddir,
                    max_concurrent=B,
                    max_context=args.splash_max_context,
                    session_name=s_key,
                    allow_busy=args.allow_busy,
                ) as sess:
                    for cid, pl, mt in pending:
                        store[cid] = sess.run_workload(
                            label=f"{s_key}/{cid}",
                            prompt_token_lists=pl,
                            max_tokens=mt,
                            warmup=args.warmup,
                            repeats=args.repeats,
                        )
                        save_json(out_path, data)

    # ------------------------------------------------------------------
    # 6. MLX (`mlx_ar`, `mlx_dflash2`)
    # ------------------------------------------------------------------
    for m_key in ("mlx_ar", "mlx_dflash2"):
        if m_key not in engines:
            continue
        if not args.mlx_model or not os.path.exists(args.mlx_model):
            print(f"  [skip] {m_key}: --mlx-model not provided/found", flush=True)
            continue
        store = data.setdefault(m_key, {})
        existing_cases = store.get("cases", {}) if isinstance(store, dict) else {}
        mlx_cases: List[Dict[str, Any]] = []
        for wid in ("math_128t", "code_gen"):
            for B in batch_sizes:
                cid = f"{wid}_b{B}"
                if cid not in existing_cases or existing_cases[cid].get("contended", True):
                    mlx_cases.append(
                        {
                            "id": cid,
                            "prompt_token_lists": [prompts[wid]["prompt_tokens"]] * B,
                            "max_tokens": prompts[wid]["max_tokens"],
                            "warmup": args.warmup,
                            "repeats": args.repeats,
                        }
                    )
        if 4 in batch_sizes and ("hetero_b4" not in existing_cases or existing_cases["hetero_b4"].get("contended", True)):
            mlx_cases.append(
                {
                    "id": "hetero_b4",
                    "prompt_token_lists": hetero4_lists(),
                    "max_tokens": 256,
                    "warmup": args.warmup,
                    "repeats": args.repeats,
                }
            )
        if 8 in batch_sizes and ("hetero_b8" not in existing_cases or existing_cases["hetero_b8"].get("contended", True)):
            mlx_cases.append(
                {
                    "id": "hetero_b8",
                    "prompt_token_lists": hetero8_lists(),
                    "max_tokens": 128,
                    "warmup": args.warmup,
                    "repeats": args.repeats,
                }
            )
        if not mlx_cases:
            print(f"  [skip] {m_key}: all cases already recorded", flush=True)
            continue
        res_mlx = run_mlx_suite(mode=m_key, cases=mlx_cases, args=args)
        merged_cases = dict(existing_cases)
        merged_cases.update(res_mlx["cases"])
        res_mlx["cases"] = merged_cases
        data[m_key] = res_mlx
        save_json(out_path, data)

    rec_global_end = assert_no_gpu_recovery(rec_global_start, "global_suite")
    data["gpu_recovery"] = {
        "start": rec_global_start,
        "end": rec_global_end,
        "delta": rec_global_end - rec_global_start,
    }
    save_json(out_path, data)
    print(
        f"\nALL REQUESTED SUITES COMPLETE! recoveryCount: {rec_global_start} -> {rec_global_end} (delta={rec_global_end - rec_global_start})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
