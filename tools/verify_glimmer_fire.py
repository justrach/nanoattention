#!/usr/bin/env python3
"""Offline numerical, tokenizer, chunked-prefill, and lossless DFlash2 parity verifier
for `build/glimmer/nano-glimmer` (Muse Glimmer 1.5 30B INT4).

Modes (combine freely or pass --all):
  --tokenizer   Compare `nano-glimmer --model <dir> --tokenize "<text>"` against
                HuggingFace AutoTokenizer on 6 diverse prompts (code, JSON, math,
                prose, Unicode/punctuation, and chat-template special tokens).
  --logits      Compute CPU-only reference logits (exact pure-NumPy `fractional_q4`
                from shards 1-3 handling cross-shard `weight_offset`, OR `mlx-vlm`
                strictly on `mx.cpu`) and compare against `nano-glimmer --dump-logits`.
  --parity      Verify (a) `--chunk 1` vs `--chunk 512` greedy token parity,
                (b) `--no-draft` vs `--draft` lossless DFlash2 parity across
                coding, JSON, math, and prose prompts, and
                (c) optional `--draft-tree` vs `--no-draft` (`--check-draft-tree`).

NOTE: `--tokenizer` and `--logits --ref-only` are strictly CPU-only. GPU inference
only runs when invoking `build/glimmer/nano-glimmer` in `--logits` or `--parity`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import mmap
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = os.environ.get(
    "SCRATCH",
    "/Users/rachpradhan/.gemini/antigravity-cli/brain/8d5ae741-85b5-464a-a5fa-467490f26b12/scratch",
)
DEFAULT_BIN = str(REPO_ROOT / "build/glimmer/nano-glimmer")
DEFAULT_MODEL = "/Users/rachpradhan/.cache/muse-glimmer-1.5-30b-int4"
DEFAULT_DRAFT = "/Users/rachpradhan/.cache/muse-glimmer-1.5-30b-int4-assistant"
DEFAULT_MLX_MODEL = os.path.join(DEFAULT_SCRATCH, "mlx-glimmer-int4")
DEFAULT_MLX_PYTHON = os.path.join(DEFAULT_SCRATCH, "mlx-venv/bin/python")

# 6 diverse tokenizer test cases covering code, JSON, math, prose, Unicode/punctuation,
# and Muse Glimmer chat-template special tokens.
TOKENIZER_CASES: List[Tuple[str, str]] = [
    (
        "code",
        (
            "fn push_ring<T>(buf: &mut [T], head: &AtomicUsize, val: T) -> bool {\n"
            "    let h = head.load(Ordering::Relaxed);\n"
            "    if (h + 1) & (buf.len() - 1) == 0 { return false; }\n"
            "    buf[h] = val;\n"
            "    true\n"
            "}\n"
        ),
    ),
    (
        "json",
        (
            '{"tool_calls":[{"id":"call_01","name":"query_metrics",'
            '"arguments":{"host":"m4-max.local","window_sec":300,'
            '"filters":["prefill_tps","decode_tps"],"strict":true,"threshold":0.995}}]}'
        ),
    ),
    (
        "math",
        (
            "Prove that for every prime p > 3, p^2 ≡ 1 (mod 24), and evaluate "
            "∑_{k=0}^{n} C(n, k) · 2^k = 3^n. Show √(x² + y²) ≤ |x| + |y|."
        ),
    ),
    (
        "prose",
        (
            "Apple Silicon's unified memory architecture eliminates PCIe copies—meaning "
            "CPU and GPU share the exact same physical pages, though cache-line coherency "
            "and tile occupancy still govern real-world bandwidth."
        ),
    ),
    (
        "unicode",
        (
            "Multilingual & symbols: naïve café résumé — “smart quotes” ‘single’ … "
            "日本語のテスト, Привет мир, Ω ≈ 3.14159, arrows → ⇒ ↔, emoji 🚀🔥🧪!"
        ),
    ),
    (
        "special_tokens",
        (
            "<|begin_of_text|><|start|>user<|message|>Hello world!<|eot|>"
            "<|start|>assistant<|message|>to=self<|message|>Plan.<|eom|>"
            "to=user<|message|>Hi!<|end_of_text|>"
        ),
    ),
]

# 4 diverse prompts for lossless DFlash2 parity verification.
PARITY_PROMPTS: Dict[str, str] = {
    "coding": (
        "Write a compact, lock-free single-producer single-consumer (SPSC) ring buffer "
        "in C11 using stdatomic.h with acquire/release memory ordering and power-of-two masking."
    ),
    "json": (
        "Return a valid JSON object representing a multi-step deployment plan with keys "
        "'service', 'replicas', 'env', 'healthcheck', and 'rollout_stages' (an array of 3 stages)."
    ),
    "math": (
        "Compute 7^2025 mod 100 step by step using Euler's totient theorem and binary "
        "exponentiation, showing every intermediate remainder clearly."
    ),
    "prose": (
        "Explain how unified memory bandwidth, threadgroup SRAM residency, and sliding-window "
        "KV caches interact during long-context LLM decoding on Apple Silicon GPUs."
    ),
}

CHUNK_PARITY_PROMPT = (
    "In modern GPU inference engines for hybrid sliding-window and global attention transformers, "
    "prefill processes prompt tokens in bounded chunks to cap scratch activation memory while "
    "preserving exact causal attention over all previously cached keys and values. "
    "Summarize the three main invariants required for chunked prefill to match token-by-token "
    "prefill identically."
)


# ---------------------------------------------------------------------------
# Generic parsing & helper utilities
# ---------------------------------------------------------------------------


def resolve_bin(bin_path: str) -> str:
    p = pathlib.Path(bin_path)
    if not p.is_absolute():
        cand = REPO_ROOT / p
        if cand.exists():
            return str(cand)
    return str(p)


def parse_stats_stderr(stderr: str) -> Dict[str, Any]:
    """Parse `STATS key=value ...` lines emitted by nano-glimmer to stderr."""
    stats: Dict[str, Any] = {}
    for line in stderr.splitlines():
        s = line.strip()
        if not s.startswith("STATS "):
            continue
        for tok in s.split()[1:]:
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
    # Normalize mean_accepted_per_step across naming variants.
    if "mean_acc" in stats and isinstance(stats["mean_acc"], (int, float)):
        stats["mean_accepted_per_step"] = float(stats["mean_acc"])
    elif "mean_acc_x100" in stats and isinstance(stats["mean_acc_x100"], (int, float)):
        stats["mean_accepted_per_step"] = float(stats["mean_acc_x100"]) / 100.0
    elif (
        "draft_acc" in stats
        and "draft_steps" in stats
        and isinstance(stats["draft_steps"], (int, float))
        and stats["draft_steps"] > 0
    ):
        stats["mean_accepted_per_step"] = float(stats["draft_acc"]) / float(stats["draft_steps"])
    elif (
        "accepted" in stats
        and "steps" in stats
        and isinstance(stats["steps"], (int, float))
        and stats["steps"] > 0
    ):
        stats["mean_accepted_per_step"] = float(stats["accepted"]) / float(stats["steps"])
    return stats


def parse_token_ids_from_output(stdout: str, stderr: str = "") -> List[int]:
    """Extract token IDs from nano-glimmer stdout (`TOKENS ...`, `GEN_TOKENS ...`, JSON, or CSV)."""
    combined_lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    for prefix in ("GEN_TOKENS ", "TOKENS "):
        for ln in reversed(combined_lines):
            if ln.startswith(prefix):
                payload = ln[len(prefix) :].strip()
                if not payload:
                    return []
                return [int(x) for x in re.split(r"[,\s]+", payload) if x]
            if ln == prefix.strip():
                return []

    # Try JSON line/blob
    stripped = stdout.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, list):
                return [int(x) for x in obj]
            if isinstance(obj, dict):
                for key in ("tokens", "token_ids", "ids", "gen_tokens"):
                    if key in obj and isinstance(obj[key], list):
                        return [int(x) for x in obj[key]]
        except json.JSONDecodeError:
            pass

    # Fallback: last line consisting purely of comma/space-separated integers
    for ln in reversed(combined_lines):
        if re.fullmatch(r"\d+(?:[,\s]+\d+)*", ln):
            return [int(x) for x in re.split(r"[,\s]+", ln) if x]

    raise RuntimeError(
        f"Could not parse token IDs from nano-glimmer output.\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    )


def hf_encode_batch(
    model_dir: str,
    texts: Sequence[str],
    mlx_python: str,
    add_special_tokens: bool = False,
) -> Tuple[List[List[int]], Dict[int, str]]:
    """Tokenize texts using HuggingFace AutoTokenizer (in-process or via mlx-venv)."""
    try:
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
        encoded = [list(tok.encode(t, add_special_tokens=add_special_tokens)) for t in texts]
        vocab_preview: Dict[int, str] = {}
        for seq in encoded:
            for tid in seq:
                if tid not in vocab_preview:
                    vocab_preview[tid] = tok.decode([tid])
        return encoded, vocab_preview
    except ImportError:
        pass

    if not os.path.exists(mlx_python):
        raise RuntimeError(
            f"transformers not installed in {sys.executable} and --mlx-python not found at {mlx_python}"
        )

    helper = (
        "import json, sys\n"
        "from transformers import AutoTokenizer\n"
        "req = json.loads(sys.stdin.read())\n"
        "tok = AutoTokenizer.from_pretrained(req['model_dir'], trust_remote_code=False)\n"
        "ids = [list(tok.encode(t, add_special_tokens=req['add_special'])) for t in req['texts']]\n"
        "pieces = {}\n"
        "for seq in ids:\n"
        "    for tid in seq:\n"
        "        if str(tid) not in pieces:\n"
        "            pieces[str(tid)] = tok.decode([tid])\n"
        "print(json.dumps({'ids': ids, 'pieces': pieces}))\n"
    )
    req_json = json.dumps(
        {
            "model_dir": model_dir,
            "texts": list(texts),
            "add_special": add_special_tokens,
        }
    )
    proc = subprocess.run(
        [mlx_python, "-c", helper],
        input=req_json,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    pieces = {int(k): v for k, v in data["pieces"].items()}
    return data["ids"], pieces


def hf_decode_ids(model_dir: str, token_ids: Sequence[int], mlx_python: str) -> str:
    """Decode token IDs to text using AutoTokenizer (best-effort)."""
    try:
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
        return tok.decode(list(token_ids), skip_special_tokens=False)
    except Exception:
        pass
    if os.path.exists(mlx_python):
        helper = (
            "import json, sys\n"
            "from transformers import AutoTokenizer\n"
            "req = json.loads(sys.stdin.read())\n"
            "tok = AutoTokenizer.from_pretrained(req['model_dir'], trust_remote_code=False)\n"
            "print(json.dumps(tok.decode(req['ids'], skip_special_tokens=False)))\n"
        )
        proc = subprocess.run(
            [mlx_python, "-c", helper],
            input=json.dumps({"model_dir": model_dir, "ids": list(token_ids)}),
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    return str(list(token_ids))


# ---------------------------------------------------------------------------
# Mode 1: --tokenizer
# ---------------------------------------------------------------------------


def run_tokenizer_check(args: argparse.Namespace) -> Dict[str, Any]:
    print("=== [1] Tokenizer Parity Check (nano-glimmer vs HF AutoTokenizer) ===", flush=True)
    bin_path = resolve_bin(args.bin)
    if not os.path.exists(bin_path):
        raise FileNotFoundError(f"nano-glimmer binary not found: {bin_path}")

    names = [name for name, _ in TOKENIZER_CASES]
    texts = [text for _, text in TOKENIZER_CASES]
    ref_seqs, pieces = hf_encode_batch(args.model, texts, args.mlx_python, add_special_tokens=False)

    # Probe whether `--raw` is accepted with `--tokenize`.
    use_raw = not args.no_raw_tokenize
    results: List[Dict[str, Any]] = []
    all_passed = True

    for idx, (name, text) in enumerate(TOKENIZER_CASES):
        ref_ids = ref_seqs[idx]
        cmd = [bin_path, "--model", args.model, "--tokenize", text]
        if use_raw:
            cmd.append("--raw")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 and use_raw and "unknown flag" in (proc.stderr + proc.stdout).lower():
            use_raw = False
            cmd = [bin_path, "--model", args.model, "--tokenize", text]
            proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"nano-glimmer --tokenize failed on case '{name}' (rc={proc.returncode}):\n"
                f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
            )
        got_ids = parse_token_ids_from_output(proc.stdout, proc.stderr)
        matched = got_ids == ref_ids
        entry: Dict[str, Any] = {
            "case": name,
            "passed": matched,
            "ref_len": len(ref_ids),
            "got_len": len(got_ids),
        }
        if matched:
            print(f"  [PASS] {name:15s} ({len(ref_ids):3d} tokens exact match)", flush=True)
        else:
            all_passed = False
            first_diff = None
            for i, (a, b) in enumerate(zip(ref_ids, got_ids)):
                if a != b:
                    first_diff = i
                    break
            if first_diff is None:
                first_diff = min(len(ref_ids), len(got_ids))
            entry["first_diff_idx"] = first_diff
            entry["ref_slice"] = ref_ids[max(0, first_diff - 2) : first_diff + 6]
            entry["got_slice"] = got_ids[max(0, first_diff - 2) : first_diff + 6]
            ref_tok_str = pieces.get(ref_ids[first_diff], "?") if first_diff < len(ref_ids) else "<EOF>"
            got_tok_id = got_ids[first_diff] if first_diff < len(got_ids) else None
            print(
                f"  [FAIL] {name:15s} ref_len={len(ref_ids)} got_len={len(got_ids)} "
                f"first_diff@{first_diff}: ref={entry['ref_slice']} (tok={ref_tok_str!r}) "
                f"vs got={entry['got_slice']} (got_id={got_tok_id})",
                flush=True,
            )
        results.append(entry)

    if not all_passed:
        print("TOKENIZER CHECK FAILED", flush=True)
    else:
        print(f"ALL {len(TOKENIZER_CASES)} TOKENIZER CASES PASSED (100% exact)", flush=True)
    return {"passed": all_passed, "cases": results}


# ---------------------------------------------------------------------------
# Mode 2: --logits (Pure-NumPy fractional_q4 shards 1-3 OR MLX-CPU reference)
# ---------------------------------------------------------------------------


class ShardedSafetensorsReader:
    """Zero-copy mmap safetensors reader supporting cross-shard lookup via index.json."""

    def __init__(self, model_dir: str, allowed_shards: Optional[Sequence[str]] = None):
        self.model_dir = pathlib.Path(model_dir)
        index_path = self.model_dir / "model.safetensors.index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"Missing index file: {index_path}")
        index_data = json.loads(index_path.read_text())
        weight_map: Dict[str, str] = index_data["weight_map"]
        allowed_set = set(allowed_shards) if allowed_shards is not None else None

        self.weight_map: Dict[str, str] = {}
        shard_names: set[str] = set()
        for k, shard in weight_map.items():
            if allowed_set is not None and shard not in allowed_set:
                continue
            self.weight_map[k] = shard
            shard_names.add(shard)

        self._files: Dict[str, Any] = {}
        self._mmaps: Dict[str, mmap.mmap] = {}
        self._headers: Dict[str, Dict[str, Any]] = {}
        self._data_starts: Dict[str, int] = {}

        for shard in sorted(shard_names):
            sp = self.model_dir / shard
            if not sp.exists():
                raise FileNotFoundError(f"Missing shard file: {sp}")
            f = open(sp, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            hdr_len = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hdr_len])
            self._files[shard] = f
            self._mmaps[shard] = mm
            self._headers[shard] = hdr
            self._data_starts[shard] = 8 + hdr_len

    def close(self) -> None:
        for mm in self._mmaps.values():
            mm.close()
        for f in self._files.values():
            f.close()
        self._mmaps.clear()
        self._files.clear()

    def __enter__(self) -> "ShardedSafetensorsReader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def has_tensor(self, name: str) -> bool:
        return name in self.weight_map

    def _raw_view(self, name: str) -> Tuple[memoryview, str, List[int]]:
        shard = self.weight_map[name]
        info = self._headers[shard][name]
        s0, s1 = info["data_offsets"]
        base = self._data_starts[shard]
        mv = memoryview(self._mmaps[shard])[base + s0 : base + s1]
        return mv, info["dtype"], list(info["shape"])

    def read_f32(self, name: str) -> np.ndarray:
        mv, dtype, shape = self._raw_view(name)
        if dtype == "BF16":
            u16 = np.frombuffer(mv, dtype="<u2").reshape(shape)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        if dtype == "F16":
            return np.frombuffer(mv, dtype="<f2").reshape(shape).astype(np.float32)
        if dtype == "F32":
            return np.frombuffer(mv, dtype="<f4").reshape(shape).copy()
        raise ValueError(f"Unsupported float tensor dtype {dtype} for {name}")

    def read_u8(self, name: str) -> np.ndarray:
        mv, dtype, shape = self._raw_view(name)
        if dtype != "U8":
            raise ValueError(f"Expected U8 for {name}, got {dtype}")
        return np.frombuffer(mv, dtype=np.uint8).reshape(shape)

    def read_f16(self, name: str) -> np.ndarray:
        mv, dtype, shape = self._raw_view(name)
        if dtype != "F16":
            raise ValueError(f"Expected F16 for {name}, got {dtype}")
        return np.frombuffer(mv, dtype="<f2").reshape(shape)

    def dequant_fractional_q4_rows(
        self,
        prefix: str,
        row_indices: Optional[np.ndarray] = None,
        row_slice: Optional[Tuple[int, int]] = None,
        group_size: int = 256,
    ) -> np.ndarray:
        """Dequantize fractional_q4 module (handles cross-shard weight_offset via index).

        Formula (exact per packed_quant_config.json):
          q_even = packed & 0x0F; q_odd = packed >> 4
          W = ((q.f32 + offset.f32) * scale.f32)
        """
        packed = self.read_u8(f"{prefix}.weight_packed")
        scale_f16 = self.read_f16(f"{prefix}.weight_scale")
        offset_f16 = self.read_f16(f"{prefix}.weight_offset")

        if row_indices is not None:
            packed = packed[row_indices]
            scale_f16 = scale_f16[row_indices]
            offset_f16 = offset_f16[row_indices]
        elif row_slice is not None:
            r0, r1 = row_slice
            packed = packed[r0:r1]
            scale_f16 = scale_f16[r0:r1]
            offset_f16 = offset_f16[r0:r1]

        n, k_half = packed.shape
        k = k_half * 2
        q = np.empty((n, k), dtype=np.float32)
        q[:, 0::2] = (packed & 0x0F).astype(np.float32)
        q[:, 1::2] = (packed >> 4).astype(np.float32)

        scale = scale_f16.astype(np.float32)
        offset = offset_f16.astype(np.float32)
        ng = k // group_size
        w = (q.reshape(n, ng, group_size) + offset[..., None]) * scale[..., None]
        return w.reshape(n, k)


def _np_rmsnorm_no_scale(x: np.ndarray, eps: float) -> np.ndarray:
    x32 = x.astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps))
    return x32 * inv


def _np_rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    return _np_rmsnorm_no_scale(x, eps) * weight.astype(np.float32)


def _np_centered_rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    return _np_rmsnorm_no_scale(x, eps) * (np.float32(1.0) + weight.astype(np.float32))


def _np_silu(x: np.ndarray) -> np.ndarray:
    return x / (np.float32(1.0) + np.exp(-x))


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x))).astype(
        np.float32
    )


def _np_quantize_act_int8(x: np.ndarray) -> np.ndarray:
    """Optional QAT dynamic per-token symmetric INT8 activation quantization (qat_quantization_spec.json)."""
    x32 = x.astype(np.float32)
    amax = np.max(np.abs(x32), axis=-1, keepdims=True)
    scale = np.maximum(amax / np.float32(127.0), np.float32(2.0**-24)).astype(np.float16).astype(
        np.float32
    )
    q = np.clip(np.rint(x32 / scale), -127.0, 127.0)
    return q * scale


def _np_apply_rope_half_split(x: np.ndarray, theta: float) -> np.ndarray:
    """Apply HF rotate_half RoPE to x of shape [T, H, D]."""
    t, _, d = x.shape
    half = d // 2
    inv_freq = 1.0 / (theta ** (2.0 * np.arange(half, dtype=np.float64) / d))
    pos = np.arange(t, dtype=np.float64)[:, None]
    ang = pos * inv_freq[None, :]
    cos = np.cos(ang).astype(np.float32)[:, None, :]
    sin = np.sin(ang).astype(np.float32)[:, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    out = np.empty_like(x)
    out[..., :half] = x1 * cos - x2 * sin
    out[..., half:] = x2 * cos + x1 * sin
    return out


def compute_reference_logits_numpy(
    model_dir: str,
    prompt_tokens: Sequence[int],
    qat_activations: bool = False,
    verbose: bool = True,
) -> np.ndarray:
    """Pure-NumPy CPU reference forward pass loading exact fractional_q4 weights from shards 1-3."""
    t0 = time.monotonic()
    cfg = json.loads((pathlib.Path(model_dir) / "config.json").read_text())
    tc = cfg["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    n_heads = int(tc["num_attention_heads"])
    n_kv_heads = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    hidden_size = int(tc["hidden_size"])
    vocab_size = int(tc["vocab_size"])
    rms_eps = float(tc["rms_norm_eps"])
    post_eps = float(tc["post_norm_eps"])
    qk_scale = float(tc["qk_scale_factor"])
    out_mult = float(tc["output_multiplier"])
    softcap = float(tc["final_logit_softcapping"])
    sliding_window = int(tc["sliding_window"])
    layer_types: List[str] = list(tc["layer_types"])
    layer_rope_theta: List[float] = [float(x) for x in tc["layer_rope_theta"]]
    group_size = int(cfg.get("quantization_config", {}).get("group_size", 256))
    gqa = n_heads // n_kv_heads
    attn_scale = np.float32(1.0 / math.sqrt(head_dim))

    lm_shards = [
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
    ]
    tok_arr = np.asarray(prompt_tokens, dtype=np.int64)
    seq_len = len(tok_arr)
    if verbose:
        print(
            f"  [numpy-ref] Loading shards 1-3 from {model_dir} "
            f"(T={seq_len}, L={n_layers}, H={hidden_size}, qat_act={qat_activations})",
            flush=True,
        )

    def maybe_qact(arr: np.ndarray) -> np.ndarray:
        return _np_quantize_act_int8(arr) if qat_activations else arr

    with ShardedSafetensorsReader(model_dir, allowed_shards=lm_shards) as reader:
        # 1. Embed only the prompt tokens + unscaled embed_norm
        x = reader.dequant_fractional_q4_rows(
            "model.language_model.embed_tokens", row_indices=tok_arr, group_size=group_size
        )
        x = _np_rmsnorm_no_scale(x, rms_eps)  # [T, H]

        # Precompute causal / sliding masks for sequence length T
        q_pos = np.arange(seq_len)[:, None]
        k_pos = np.arange(seq_len)[None, :]
        causal_mask = k_pos > q_pos
        sliding_mask = causal_mask | ((q_pos - k_pos) >= sliding_window)

        # 2. Stream through all 52 decoder layers (freeing each layer's dequantized matrices immediately)
        for layer_idx in range(n_layers):
            p = f"model.language_model.layers.{layer_idx}"
            residual = x

            in_norm_w = reader.read_f32(f"{p}.input_layernorm.weight")
            x_norm = _np_centered_rmsnorm(x, in_norm_w, rms_eps)
            x_attn_in = maybe_qact(x_norm)

            w_q = reader.dequant_fractional_q4_rows(f"{p}.self_attn.q_proj", group_size=group_size)
            q = (x_attn_in @ w_q.T).reshape(seq_len, n_heads, head_dim)
            del w_q

            w_k = reader.dequant_fractional_q4_rows(f"{p}.self_attn.k_proj", group_size=group_size)
            k = (x_attn_in @ w_k.T).reshape(seq_len, n_kv_heads, head_dim)
            del w_k

            w_v = reader.dequant_fractional_q4_rows(f"{p}.self_attn.v_proj", group_size=group_size)
            v = (x_attn_in @ w_v.T).reshape(seq_len, n_kv_heads, head_dim)
            del w_v

            w_g = reader.dequant_fractional_q4_rows(
                f"{p}.self_attn.gate_proj", group_size=group_size
            )
            gate = _np_sigmoid(x_attn_in @ w_g.T)
            del w_g

            q = _np_rmsnorm_no_scale(q, rms_eps) * np.float32(qk_scale)
            k = _np_rmsnorm_no_scale(k, rms_eps)

            theta = layer_rope_theta[layer_idx]
            if theta > 0.0:
                q = _np_apply_rope_half_split(q, theta)
                k = _np_apply_rope_half_split(k, theta)

            # GQA SDPA in float32
            is_sliding = layer_types[layer_idx] == "sliding_attention"
            mask = sliding_mask if is_sliding else causal_mask
            k_rep = np.repeat(k, gqa, axis=1)  # [T, n_heads, D]
            v_rep = np.repeat(v, gqa, axis=1)  # [T, n_heads, D]
            # [n_heads, T, D]
            q_h = np.transpose(q, (1, 0, 2))
            k_h = np.transpose(k_rep, (1, 0, 2))
            v_h = np.transpose(v_rep, (1, 0, 2))
            scores = np.matmul(q_h, np.transpose(k_h, (0, 2, 1))) * attn_scale
            scores = np.where(mask[None, :, :], np.float32(-1e30), scores)
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            attn_out = np.matmul(probs, v_h)  # [n_heads, T, D]
            attn_out = np.transpose(attn_out, (1, 0, 2)).reshape(seq_len, n_heads * head_dim)
            attn_out = attn_out * gate

            w_o = reader.dequant_fractional_q4_rows(f"{p}.self_attn.o_proj", group_size=group_size)
            o_out = maybe_qact(attn_out) @ w_o.T
            del w_o

            post_attn_w = reader.read_f32(f"{p}.post_attention_layernorm.weight")
            hidden = residual + _np_centered_rmsnorm(o_out, post_attn_w, post_eps)

            pre_ff_w = reader.read_f32(f"{p}.pre_feedforward_layernorm.weight")
            mlp_in = maybe_qact(_np_centered_rmsnorm(hidden, pre_ff_w, rms_eps))

            w_mg = reader.dequant_fractional_q4_rows(f"{p}.mlp.gate_proj", group_size=group_size)
            mg = mlp_in @ w_mg.T
            del w_mg

            w_mu = reader.dequant_fractional_q4_rows(f"{p}.mlp.up_proj", group_size=group_size)
            mu = mlp_in @ w_mu.T
            del w_mu

            swiglu_out = _np_silu(mg) * mu
            del mg, mu

            w_md = reader.dequant_fractional_q4_rows(f"{p}.mlp.down_proj", group_size=group_size)
            mlp_out = maybe_qact(swiglu_out) @ w_md.T
            del w_md, swiglu_out

            post_ff_w = reader.read_f32(f"{p}.post_feedforward_layernorm.weight")
            x = hidden + _np_centered_rmsnorm(mlp_out, post_ff_w, post_eps)

            if verbose and ((layer_idx + 1) % 13 == 0 or layer_idx == n_layers - 1):
                elapsed = time.monotonic() - t0
                print(
                    f"  [numpy-ref] layer {layer_idx + 1:2d}/{n_layers} ({elapsed:.1f}s)",
                    flush=True,
                )

        # 3. Final RMSNorm (standard, NOT centered) on the last token only
        final_norm_w = reader.read_f32("model.language_model.norm.weight")
        last_h = _np_rmsnorm(x[-1:], final_norm_w, rms_eps)  # [1, H]
        last_h = maybe_qact(last_h)[0]  # [H]

        # 4. Streamed lm_head projection in chunks of 8192 vocab rows
        logits = np.empty((vocab_size,), dtype=np.float32)
        chunk = 8192
        for r0 in range(0, vocab_size, chunk):
            r1 = min(vocab_size, r0 + chunk)
            w_lm = reader.dequant_fractional_q4_rows(
                "lm_head", row_slice=(r0, r1), group_size=group_size
            )
            logits[r0:r1] = w_lm @ last_h
            del w_lm
        gc.collect()

    logits = logits * np.float32(out_mult)
    logits = np.tanh(logits / np.float32(softcap)) * np.float32(softcap)
    if verbose:
        print(
            f"  [numpy-ref] done in {time.monotonic() - t0:.1f}s; "
            f"top1={int(np.argmax(logits))} max_logit={float(np.max(logits)):.4f}",
            flush=True,
        )
    return logits


def compute_reference_logits_mlx_cpu(
    mlx_model_dir: str,
    prompt_tokens: Sequence[int],
    mlx_python: str,
    verbose: bool = True,
) -> np.ndarray:
    """Compute last-token reference logits using mlx-vlm strictly on mx.cpu (zero GPU)."""
    if not os.path.exists(mlx_model_dir):
        raise FileNotFoundError(f"MLX model dir not found: {mlx_model_dir}")
    if verbose:
        print(
            f"  [mlx-cpu-ref] Running mlx_vlm on mx.cpu for {mlx_model_dir} "
            f"(T={len(prompt_tokens)})",
            flush=True,
        )

    with tempfile.NamedTemporaryFile(prefix="glimmer_mlx_cpu_logits_", suffix=".npy", delete=False) as tf:
        out_npy = tf.name

    script = (
        "import json, sys, time\n"
        "import numpy as np\n"
        "import mlx.core as mx\n"
        "mx.set_default_device(mx.cpu)\n"
        "import mlx_vlm\n"
        "req = json.loads(sys.stdin.read())\n"
        "t0 = time.monotonic()\n"
        "model, _ = mlx_vlm.load(req['model_dir'], lazy=True)\n"
        "ids = mx.array([req['tokens']], dtype=mx.int32)\n"
        "out = model.language_model(ids)\n"
        "logits = out.logits[0, -1, :].astype(mx.float32)\n"
        "mx.eval(logits)\n"
        "arr = np.array(logits, dtype=np.float32)\n"
        "np.save(req['out_npy'], arr)\n"
        "print(json.dumps({'elapsed_s': time.monotonic() - t0, 'top1': int(np.argmax(arr))}))\n"
    )
    try:
        py = mlx_python if os.path.exists(mlx_python) else sys.executable
        proc = subprocess.run(
            [py, "-c", script],
            input=json.dumps(
                {"model_dir": mlx_model_dir, "tokens": list(prompt_tokens), "out_npy": out_npy}
            ),
            capture_output=True,
            text=True,
            check=True,
        )
        if verbose:
            info = json.loads(proc.stdout.strip().splitlines()[-1])
            print(
                f"  [mlx-cpu-ref] done in {info['elapsed_s']:.1f}s; top1={info['top1']}",
                flush=True,
            )
        return np.load(out_npy).astype(np.float32)
    finally:
        if os.path.exists(out_npy):
            os.unlink(out_npy)


def load_dumped_logits(path: str, vocab_size: int) -> np.ndarray:
    """Load raw f32 logits written by `nano-glimmer --dump-logits <path>`."""
    raw = np.fromfile(path, dtype="<f4")
    if raw.size == vocab_size:
        return raw
    if raw.size > vocab_size and raw.size % vocab_size == 0:
        # First dumped row corresponds to the prefill logits (last prompt token).
        return raw[:vocab_size].copy()
    raise ValueError(
        f"Dumped logits file {path} has {raw.size} float32 elements, expected multiple of vocab_size={vocab_size}"
    )


def compare_logits(ref: np.ndarray, got: np.ndarray) -> Dict[str, Any]:
    ref64 = ref.astype(np.float64)
    got64 = got.astype(np.float64)
    diff = got64 - ref64
    max_abs = float(np.max(np.abs(diff)))
    rms = float(np.sqrt(np.mean(diff * diff)))
    denom = float(np.linalg.norm(ref64) * np.linalg.norm(got64))
    cos = float(np.dot(ref64, got64) / denom) if denom > 0 else 0.0

    # Stable log-softmax & KL divergences in float64
    ref_lse = float(np.max(ref64)) + math.log(float(np.sum(np.exp(ref64 - np.max(ref64)))))
    got_lse = float(np.max(got64)) + math.log(float(np.sum(np.exp(got64 - np.max(got64)))))
    log_p = ref64 - ref_lse
    log_q = got64 - got_lse
    p = np.exp(log_p)
    q = np.exp(log_q)
    kl_ref_got = float(np.sum(p * (log_p - log_q)))
    kl_got_ref = float(np.sum(q * (log_q - log_p)))

    top5_ref = [int(x) for x in np.argsort(ref64)[-5:][::-1]]
    top5_got = [int(x) for x in np.argsort(got64)[-5:][::-1]]
    top1_ref = top5_ref[0]
    top1_got = top5_got[0]
    ref_top1_rank_in_got = int(np.sum(got64 > got64[top1_ref])) + 1

    return {
        "top1_ref": top1_ref,
        "top1_got": top1_got,
        "top1_match": top1_ref == top1_got,
        "ref_top1_rank_in_got": ref_top1_rank_in_got,
        "top5_ref": top5_ref,
        "top5_got": top5_got,
        "top5_overlap": len(set(top5_ref) & set(top5_got)),
        "max_abs_diff": max_abs,
        "rms_diff": rms,
        "cosine_sim": cos,
        "kl_ref_to_got": kl_ref_got,
        "kl_got_to_ref": kl_got_ref,
    }


def run_logits_check(args: argparse.Namespace) -> Dict[str, Any]:
    print("=== [2] Logit Numerical Verification ===", flush=True)
    cfg = json.loads((pathlib.Path(args.model) / "config.json").read_text())
    tc = cfg["text_config"]
    vocab_size = int(tc["vocab_size"])
    bos_id = int(tc.get("bos_token_id", 200000))

    if args.prompt_tokens:
        prompt_ids = [int(x) for x in re.split(r"[,\s]+", args.prompt_tokens.strip()) if x]
    else:
        encoded, _ = hf_encode_batch(
            args.model, [args.logits_prompt], args.mlx_python, add_special_tokens=False
        )
        prompt_ids = [bos_id] + encoded[0]
    print(f"  Prompt tokens ({len(prompt_ids)}): {prompt_ids}", flush=True)

    # Load or compute CPU reference logits
    ref_logits: Optional[np.ndarray] = None
    if args.ref_cache and os.path.exists(args.ref_cache):
        cached = np.load(args.ref_cache)
        if cached.shape == (vocab_size,):
            print(f"  Loaded cached reference logits from {args.ref_cache}", flush=True)
            ref_logits = cached.astype(np.float32)

    if ref_logits is None:
        if args.ref_backend == "numpy":
            ref_logits = compute_reference_logits_numpy(
                args.model, prompt_ids, qat_activations=args.qat_activations
            )
        elif args.ref_backend == "mlx-cpu":
            ref_logits = compute_reference_logits_mlx_cpu(
                args.mlx_model, prompt_ids, args.mlx_python
            )
        else:
            raise ValueError(f"Unknown --ref-backend: {args.ref_backend}")
        if args.ref_cache:
            pathlib.Path(args.ref_cache).parent.mkdir(parents=True, exist_ok=True)
            np.save(args.ref_cache, ref_logits)
            print(f"  Saved reference logits cache to {args.ref_cache}", flush=True)

    if args.ref_only:
        top5 = [int(x) for x in np.argsort(ref_logits)[-5:][::-1]]
        top5_txt = [hf_decode_ids(args.model, [t], args.mlx_python) for t in top5]
        print(f"  [ref-only] top5={list(zip(top5, top5_txt))}", flush=True)
        return {"passed": True, "ref_only": True, "prompt_ids": prompt_ids, "top5_ref": top5}

    bin_path = resolve_bin(args.bin)
    if not os.path.exists(bin_path):
        raise FileNotFoundError(f"nano-glimmer binary not found: {bin_path}")

    with tempfile.NamedTemporaryFile(prefix="glimmer_dump_logits_", suffix=".bin", delete=False) as tf:
        dump_path = tf.name

    try:
        cmd = [
            bin_path,
            "--model",
            args.model,
            "--prompt-tokens",
            ",".join(str(x) for x in prompt_ids),
            "--max-tokens",
            "1",
            "--no-draft",
            "--bench",
            "--dump-logits",
            dump_path,
        ]
        if args.max_ctx:
            cmd.extend(["--max-ctx", str(args.max_ctx)])
        if args.shaders:
            cmd.extend(["--shaders", args.shaders])
        print(f"  Running: {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        stats = parse_stats_stderr(proc.stderr)
        got_logits = load_dumped_logits(dump_path, vocab_size)
    finally:
        if os.path.exists(dump_path):
            os.unlink(dump_path)

    metrics = compare_logits(ref_logits, got_logits)
    top1_ref_txt = hf_decode_ids(args.model, [metrics["top1_ref"]], args.mlx_python)
    top1_got_txt = hf_decode_ids(args.model, [metrics["top1_got"]], args.mlx_python)
    metrics["top1_ref_text"] = top1_ref_txt
    metrics["top1_got_text"] = top1_got_txt
    metrics["stats"] = stats

    passed = True
    if args.require_top1 and not metrics["top1_match"]:
        passed = False
    if args.max_abs_tol is not None and metrics["max_abs_diff"] > args.max_abs_tol:
        passed = False
    if args.rms_tol is not None and metrics["rms_diff"] > args.rms_tol:
        passed = False
    if args.kl_tol is not None and metrics["kl_ref_to_got"] > args.kl_tol:
        passed = False

    status = "PASS" if passed else "FAIL"
    print(
        f"  [{status}] top1_match={metrics['top1_match']} "
        f"(ref={metrics['top1_ref']}:{top1_ref_txt!r}, got={metrics['top1_got']}:{top1_got_txt!r}, "
        f"ref_rank_in_got={metrics['ref_top1_rank_in_got']})",
        flush=True,
    )
    print(
        f"         max_abs={metrics['max_abs_diff']:.5f}  rms={metrics['rms_diff']:.5f}  "
        f"cos={metrics['cosine_sim']:.6f}  KL(ref||got)={metrics['kl_ref_to_got']:.6f}  "
        f"KL(got||ref)={metrics['kl_got_to_ref']:.6f}  top5_overlap={metrics['top5_overlap']}/5",
        flush=True,
    )
    return {"passed": passed, "prompt_ids": prompt_ids, "metrics": metrics}


# ---------------------------------------------------------------------------
# Mode 3: --parity (chunked prefill + lossless DFlash2 + optional draft-tree)
# ---------------------------------------------------------------------------


def invoke_nano_glimmer(
    bin_path: str,
    model_dir: str,
    prompt_ids: Sequence[int],
    max_tokens: int,
    max_ctx: int,
    *,
    draft_dir: Optional[str] = None,
    draft_tree: bool = False,
    chunk: Optional[int] = None,
    shaders: Optional[str] = None,
    ignore_eos: bool = False,
) -> Tuple[List[int], Dict[str, Any], str]:
    cmd = [
        bin_path,
        "--model",
        model_dir,
        "--prompt-tokens",
        ",".join(str(x) for x in prompt_ids),
        "--max-tokens",
        str(max_tokens),
        "--max-ctx",
        str(max_ctx),
        "--bench",
    ]
    if draft_dir is not None:
        cmd.extend(["--draft", draft_dir])
        if draft_tree:
            cmd.append("--draft-tree")
    else:
        cmd.append("--no-draft")
    if chunk is not None:
        cmd.extend(["--chunk", str(chunk)])
    if shaders:
        cmd.extend(["--shaders", shaders])
    if ignore_eos:
        cmd.append("--ignore-eos")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"nano-glimmer failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    toks = parse_token_ids_from_output(proc.stdout, proc.stderr)
    stats = parse_stats_stderr(proc.stderr)
    return toks, stats, proc.stderr


def assert_exact_sequence(
    label: str,
    base_toks: List[int],
    cand_toks: List[int],
    model_dir: str,
    mlx_python: str,
) -> Tuple[bool, Optional[int]]:
    if base_toks == cand_toks:
        return True, None
    first = None
    for i, (a, b) in enumerate(zip(base_toks, cand_toks)):
        if a != b:
            first = i
            break
    if first is None:
        first = min(len(base_toks), len(cand_toks))
    ctx_txt = hf_decode_ids(model_dir, base_toks[max(0, first - 8) : first], mlx_python)
    b_txt = hf_decode_ids(model_dir, base_toks[first : first + 4], mlx_python)
    c_txt = hf_decode_ids(model_dir, cand_toks[first : first + 4], mlx_python)
    print(
        f"  [FAIL] {label}: mismatch at index {first} (base_len={len(base_toks)}, cand_len={len(cand_toks)})\n"
        f"         prefix={ctx_txt!r}\n"
        f"         base={base_toks[first:first+4]} ({b_txt!r})\n"
        f"         cand={cand_toks[first:first+4]} ({c_txt!r})",
        flush=True,
    )
    return False, first


def run_parity_check(args: argparse.Namespace) -> Dict[str, Any]:
    print("=== [3] Chunked-Prefill & Lossless DFlash2 Parity Check ===", flush=True)
    bin_path = resolve_bin(args.bin)
    if not os.path.exists(bin_path):
        raise FileNotFoundError(f"nano-glimmer binary not found: {bin_path}")

    cfg = json.loads((pathlib.Path(args.model) / "config.json").read_text())
    bos_id = int(cfg["text_config"].get("bos_token_id", 200000))

    all_passed = True
    report: Dict[str, Any] = {"chunk_parity": {}, "dflash2_parity": {}, "draft_tree_parity": {}}

    # (a) Chunked prefill parity: --chunk 1 vs --chunk 512
    if not args.skip_chunk_parity:
        print("--- (a) Chunked Prefill Parity: --chunk 1 vs --chunk 512 ---", flush=True)
        enc, _ = hf_encode_batch(
            args.model, [CHUNK_PARITY_PROMPT], args.mlx_python, add_special_tokens=False
        )
        chunk_prompt_ids = [bos_id] + enc[0]
        c1_toks, c1_stats, _ = invoke_nano_glimmer(
            bin_path,
            args.model,
            chunk_prompt_ids,
            args.chunk_max_tokens,
            args.max_ctx,
            draft_dir=None,
            chunk=1,
            shaders=args.shaders,
            ignore_eos=args.ignore_eos,
        )
        c512_toks, c512_stats, _ = invoke_nano_glimmer(
            bin_path,
            args.model,
            chunk_prompt_ids,
            args.chunk_max_tokens,
            args.max_ctx,
            draft_dir=None,
            chunk=512,
            shaders=args.shaders,
            ignore_eos=args.ignore_eos,
        )
        ok, diff_idx = assert_exact_sequence(
            "chunk1_vs_chunk512", c1_toks, c512_toks, args.model, args.mlx_python
        )
        all_passed = all_passed and ok
        if ok:
            print(
                f"  [PASS] --chunk 1 vs --chunk 512: {len(c1_toks)}/{len(c512_toks)} exact tokens | "
                f"c1 prefill={c1_stats.get('prefill_tok_s', '?')} tok/s, "
                f"c512 prefill={c512_stats.get('prefill_tok_s', '?')} tok/s, "
                f"metal_alloc_mib={c512_stats.get('metal_alloc_mib', c512_stats.get('vram_mib', '?'))}",
                flush=True,
            )
        report["chunk_parity"] = {
            "passed": ok,
            "first_diff_idx": diff_idx,
            "prompt_tokens": len(chunk_prompt_ids),
            "gen_tokens": len(c1_toks),
            "chunk1_stats": c1_stats,
            "chunk512_stats": c512_stats,
        }

    # (b) Lossless DFlash2 parity across coding, JSON, math, and prose
    if not args.skip_draft_parity:
        if not os.path.exists(args.draft):
            raise FileNotFoundError(f"Draft model directory not found: {args.draft}")
        print(
            f"--- (b) Lossless DFlash2 Parity: --no-draft vs --draft {args.draft} ---",
            flush=True,
        )
        prompt_names = list(PARITY_PROMPTS.keys())
        prompt_texts = [PARITY_PROMPTS[k] for k in prompt_names]
        enc_list, _ = hf_encode_batch(
            args.model, prompt_texts, args.mlx_python, add_special_tokens=False
        )

        for name, enc_ids in zip(prompt_names, enc_list):
            prompt_ids = [bos_id] + enc_ids
            base_toks, base_stats, _ = invoke_nano_glimmer(
                bin_path,
                args.model,
                prompt_ids,
                args.parity_max_tokens,
                args.max_ctx,
                draft_dir=None,
                shaders=args.shaders,
                ignore_eos=args.ignore_eos,
            )
            draft_toks, draft_stats, _ = invoke_nano_glimmer(
                bin_path,
                args.model,
                prompt_ids,
                args.parity_max_tokens,
                args.max_ctx,
                draft_dir=args.draft,
                shaders=args.shaders,
                ignore_eos=args.ignore_eos,
            )
            ok, diff_idx = assert_exact_sequence(
                f"dflash2[{name}]", base_toks, draft_toks, args.model, args.mlx_python
            )
            mean_acc = draft_stats.get("mean_accepted_per_step")
            if ok and args.min_accept > 0.0 and (mean_acc is None or mean_acc < args.min_accept):
                ok = False
                print(
                    f"  [FAIL] dflash2[{name}]: mean_accepted_per_step={mean_acc} < min_accept={args.min_accept}",
                    flush=True,
                )
            all_passed = all_passed and ok

            base_dec = base_stats.get("decode_tok_s")
            draft_dec = draft_stats.get("decode_tok_s")
            speedup = (
                f"{draft_dec / base_dec:.2f}x"
                if isinstance(base_dec, (int, float))
                and isinstance(draft_dec, (int, float))
                and base_dec > 0
                else "n/a"
            )
            metal_mib = draft_stats.get("metal_alloc_mib", draft_stats.get("vram_mib", "?"))
            if ok:
                print(
                    f"  [PASS] {name:8s} ({len(base_toks):3d} tok exact) | "
                    f"mean_acc={mean_acc if mean_acc is not None else '?'} | "
                    f"decode={draft_dec} tok/s (AR={base_dec}, {speedup}) | "
                    f"prefill={draft_stats.get('prefill_tok_s', '?')} tok/s | "
                    f"metal_alloc_mib={metal_mib}",
                    flush=True,
                )
            report["dflash2_parity"][name] = {
                "passed": ok,
                "first_diff_idx": diff_idx,
                "prompt_tokens": len(prompt_ids),
                "gen_tokens": len(base_toks),
                "mean_accepted_per_step": mean_acc,
                "ar_stats": base_stats,
                "draft_stats": draft_stats,
            }

            # (c) Optional --draft-tree vs --no-draft (Climb 5)
            if args.check_draft_tree:
                tree_toks, tree_stats, _ = invoke_nano_glimmer(
                    bin_path,
                    args.model,
                    prompt_ids,
                    args.parity_max_tokens,
                    args.max_ctx,
                    draft_dir=args.draft,
                    draft_tree=True,
                    shaders=args.shaders,
                    ignore_eos=args.ignore_eos,
                )
                tok_ok, tree_diff_idx = assert_exact_sequence(
                    f"draft-tree[{name}]", base_toks, tree_toks, args.model, args.mlx_python
                )
                all_passed = all_passed and tok_ok
                t_acc = tree_stats.get("mean_accepted_per_step")
                t_dec = tree_stats.get("decode_tok_s")
                t_mib = tree_stats.get("metal_alloc_mib", tree_stats.get("vram_mib", "?"))
                if tok_ok:
                    print(
                        f"  [PASS] {name:8s} [tree] ({len(tree_toks):3d} tok exact) | "
                        f"mean_acc={t_acc if t_acc is not None else '?'} | "
                        f"decode={t_dec} tok/s | prefill={tree_stats.get('prefill_tok_s', '?')} tok/s | "
                        f"metal_alloc_mib={t_mib}",
                        flush=True,
                    )
                report["draft_tree_parity"][name] = {
                    "passed": tok_ok,
                    "first_diff_idx": tree_diff_idx,
                    "mean_accepted_per_step": t_acc,
                    "tree_stats": tree_stats,
                }

    report["passed"] = all_passed
    if all_passed:
        print("ALL PARITY CHECKS PASSED", flush=True)
    else:
        print("PARITY CHECK FAILED", flush=True)
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Modes
    p.add_argument("--tokenizer", action="store_true", help="Run tokenizer parity check (6 prompts)")
    p.add_argument("--logits", action="store_true", help="Run CPU reference vs nano-glimmer logit check")
    p.add_argument(
        "--parity",
        action="store_true",
        help="Run chunked prefill (--chunk 1 vs 512) and lossless DFlash2 parity checks",
    )
    p.add_argument("--all", action="store_true", help="Run --tokenizer, --logits, and --parity")

    # Paths
    p.add_argument("--bin", default=DEFAULT_BIN, help=f"Path to nano-glimmer binary (default: {DEFAULT_BIN})")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Path to Muse Glimmer INT4 dir (default: {DEFAULT_MODEL})")
    p.add_argument("--draft", default=DEFAULT_DRAFT, help=f"Path to DFlash2 INT4 draft dir (default: {DEFAULT_DRAFT})")
    p.add_argument("--mlx-model", default=DEFAULT_MLX_MODEL, help=f"MLX repacked model dir for --ref-backend mlx-cpu (default: {DEFAULT_MLX_MODEL})")
    p.add_argument("--mlx-python", default=DEFAULT_MLX_PYTHON, help=f"Path to mlx-venv python (default: {DEFAULT_MLX_PYTHON})")
    p.add_argument("--shaders", default=None, help="Optional --shaders directory override for nano-glimmer")

    # Tokenizer options
    p.add_argument(
        "--no-raw-tokenize",
        action="store_true",
        help="Do not pass --raw to `nano-glimmer --tokenize`",
    )

    # Logits options
    p.add_argument(
        "--ref-backend",
        choices=("numpy", "mlx-cpu"),
        default="numpy",
        help="CPU reference backend for --logits: exact fractional_q4 shards 1-3 in NumPy (default) or mlx-vlm on mx.cpu",
    )
    p.add_argument(
        "--qat-activations",
        action="store_true",
        help="Apply QAT dynamic per-token INT8 activation quantization in the NumPy reference",
    )
    p.add_argument(
        "--logits-prompt",
        default="The capital of France is",
        help="Short prompt text (prefixed with BOS) for --logits when --prompt-tokens is not given",
    )
    p.add_argument(
        "--prompt-tokens",
        default=None,
        help="Explicit comma-separated token IDs for --logits (overrides --logits-prompt)",
    )
    p.add_argument("--ref-cache", default=None, help="Optional .npy path to cache/load reference logits")
    p.add_argument(
        "--ref-only",
        action="store_true",
        help="Compute/cache CPU reference logits only without running nano-glimmer",
    )
    p.add_argument("--require-top1", action="store_true", default=True, help="Require top-1 agreement in --logits (default: True)")
    p.add_argument("--no-require-top1", dest="require_top1", action="store_false")
    p.add_argument("--max-abs-tol", type=float, default=None, help="Optional max abs logit diff threshold")
    p.add_argument("--rms-tol", type=float, default=0.35, help="RMS logit diff threshold (default: 0.35)")
    p.add_argument("--kl-tol", type=float, default=0.10, help="KL(ref||got) threshold (default: 0.10)")

    # Parity options
    p.add_argument("--max-ctx", type=int, default=4096, help="Context size for nano-glimmer (default: 4096)")
    p.add_argument("--chunk-max-tokens", type=int, default=64, help="Decode length for chunk parity (default: 64)")
    p.add_argument("--parity-max-tokens", type=int, default=128, help="Decode length for DFlash2 parity (default: 128)")
    p.add_argument("--skip-chunk-parity", action="store_true", help="Skip --chunk 1 vs 512 check in --parity")
    p.add_argument("--skip-draft-parity", action="store_true", help="Skip --no-draft vs --draft check in --parity")
    p.add_argument(
        "--check-draft-tree",
        action="store_true",
        help="Also verify --draft-tree vs --no-draft lossless parity (Climb 5)",
    )
    p.add_argument("--ignore-eos", action="store_true", help="Pass --ignore-eos during parity runs")
    p.add_argument("--min-accept", type=float, default=0.0, help="Optional minimum mean_accepted_per_step threshold")

    # Output
    p.add_argument("--json-out", default=None, help="Optional path to write structured JSON verification report")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not (args.tokenizer or args.logits or args.parity or args.all):
        parser.print_help()
        print("\nSpecify at least one mode: --tokenizer, --logits, --parity, or --all.", file=sys.stderr)
        return 2

    run_tok = args.tokenizer or args.all
    run_log = args.logits or args.all
    run_par = args.parity or args.all

    summary: Dict[str, Any] = {
        "bin": resolve_bin(args.bin),
        "model": args.model,
        "draft": args.draft,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    overall_ok = True

    if run_tok:
        res = run_tokenizer_check(args)
        summary["tokenizer"] = res
        overall_ok = overall_ok and res["passed"]

    if run_log:
        res = run_logits_check(args)
        summary["logits"] = res
        overall_ok = overall_ok and res["passed"]

    if run_par:
        res = run_parity_check(args)
        summary["parity"] = res
        overall_ok = overall_ok and res["passed"]

    summary["passed"] = overall_ok
    if args.json_out:
        out_p = pathlib.Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote verification report to {out_p}", flush=True)

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
