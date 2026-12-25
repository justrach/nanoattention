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
import contextlib
import json
import math
import os
from pathlib import Path
import re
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
            break
        except FileExistsError:
            if time.monotonic() - t0 > timeout_s:
                raise TimeoutError(f"Timed out waiting for GPU lock {LOCK_DIR}")
            time.sleep(0.5)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            LOCK_DIR.rmdir()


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
) -> List[Dict[str, Any]]:
    if cache_path and cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    adapter = GlimmerTokenizerAdapter(binary, model_dir, shaders_dir, strength=strength)
    code4k_text, code4k_ids = nano_eval.build_code_4k_prompt(adapter, thinking=False)
    specs = {s["id"]: s for s in nano_eval.CORE_TASK_SPECS}
    raw_prompts = {
        "coding_merge_intervals": nano_eval.PROMPT_MERGE_INTERVALS,
        "coding_binary_search": nano_eval.PROMPT_BINARY_SEARCH,
        "math_mod7": nano_eval.PROMPT_MOD7,
        "math_batches": nano_eval.PROMPT_BATCHES,
        "json_extract": nano_eval.PROMPT_JSON_EXTRACT,
        "code_4k": code4k_text,
    }
    tasks: List[Dict[str, Any]] = []
    for tid in (
        "coding_merge_intervals",
        "coding_binary_search",
        "math_mod7",
        "math_batches",
        "json_extract",
        "code_4k",
    ):
        rendered = render_glimmer_prompt(raw_prompts[tid], strength=strength)
        ids = code4k_ids if tid == "code_4k" else run_tokenize(binary, model_dir, shaders_dir, rendered)
        tasks.append(
            {
                "id": tid,
                "category": specs[tid]["category"],
                "max_tokens": int(specs[tid]["max_tokens"]),
                "prompt_tokens": ids,
                "n_prompt": len(ids),
            }
        )
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(tasks, indent=2) + "\n", encoding="utf-8")
    return tasks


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
            grade = nano_eval.CORE_GRADERS[t["id"]](visible)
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
    return {
        "name": name,
        "extra_args": list(extra_args),
        "n_tasks": len(rows),
        "n_pass": n_pass,
        "n_coherent": n_coh,
        "med_decode_tok_s": round(statistics.median(dec_vals), 2) if dec_vals else None,
        "mean_decode_tok_s": round(statistics.fmean(dec_vals), 2) if dec_vals else None,
        "med_prefill_tok_s": round(statistics.median(pre_vals), 2) if pre_vals else None,
        "mean_acc": round(statistics.fmean(acc_vals), 3) if acc_vals else None,
        "max_metal_alloc_mib": max(alloc_vals) if alloc_vals else None,
        "tasks": rows,
    }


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
    ap = argparse.ArgumentParser(description="Climb 14 layer activation, pruning & looping harness.")
    ap.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--shaders", type=Path, default=DEFAULT_SHADERS)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    ap.add_argument("--tasks-cache", type=Path, default=None)
    ap.add_argument("--stats-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--name", default="baseline_52l_5d")
    ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--extra-args", nargs="*", default=[])
    ap.add_argument("--dump-layer-stats", action="store_true")
    ap.add_argument("--max-tokens-mult", type=float, default=1.0)
    ap.add_argument("--max-tokens-cap", type=int, default=None)
    ap.add_argument("--task-ids", nargs="*", default=None)
    ap.add_argument("--configs-json", type=Path, default=None, help="JSON list of {name, extra_args, no_draft?, task_ids?, max_tokens_cap?}")
    args = ap.parse_args()

    tasks = build_tasks_cached(
        args.binary,
        args.model,
        args.shaders,
        cache_path=args.tasks_cache,
    )
    if args.configs_json:
        cfgs = json.loads(args.configs_json.read_text(encoding="utf-8"))
    else:
        cfgs = [
            {
                "name": args.name,
                "extra_args": args.extra_args,
                "no_draft": args.no_draft,
                "task_ids": args.task_ids,
                "max_tokens_cap": args.max_tokens_cap,
            }
        ]

    results: List[Dict[str, Any]] = []
    for cfg in cfgs:
        d_dir = None if cfg.get("no_draft") else args.draft
        res = evaluate_config(
            name=cfg["name"],
            binary=args.binary,
            model_dir=args.model,
            draft_dir=d_dir,
            shaders_dir=args.shaders,
            tasks=tasks,
            extra_args=cfg.get("extra_args", []),
            dump_layer_stats=bool(cfg.get("dump_layer_stats", args.dump_layer_stats)),
            stats_dir=args.stats_dir,
            max_tokens_cap=cfg.get("max_tokens_cap", args.max_tokens_cap),
            task_ids=cfg.get("task_ids", args.task_ids),
            max_tokens_mult=float(cfg.get("max_tokens_mult", args.max_tokens_mult)),
        )
        if cfg.get("dump_layer_stats", args.dump_layer_stats):
            paths = [Path(r["layer_stats_path"]) for r in res["tasks"] if r.get("layer_stats_path")]
            if paths:
                res["aggregated_layer_stats"] = aggregate_layer_stats(paths)
        results.append(res)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "results": results}, indent=2) + "\n",
            encoding="utf-8",
        )

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
