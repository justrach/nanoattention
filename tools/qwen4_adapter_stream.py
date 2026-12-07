#!/usr/bin/env python3
"""True token-by-token streaming OpenAI loopback adapter for Qwen4-35B-A3B (+ DFlash2) on `nano`.

Extends `tools/qwen4_adapter.py` with live streaming and lossless multi-session prompt caching:
- Streams `delta.reasoning_content` and `delta.content` live over SSE as `nano` emits
  `{"id":..., "delta":<tok>, "eos":...}` lines (both raw decode and DFlash2 speculative decode).
- Buffers only once `<tool_call>` starts so structured `tool_calls` are validated identically
  to upstream `qwen4_tool_protocol.parse_completion`.
- Preserves exact multi-turn raw-byte KV/GDN/DFlash2 prefix cache reuse (`self.records`).
- Optional LRU disk/RAM KV+GDN+DFlash2 cartridge cache (`--cache-dir`, `--cache-max-gb`) with
  lazy session-swap flushing and automatic shared system-prompt checkpointing.
- Enables `TCP_NODELAY` on client sockets for zero-Nagle SSE latency over SSH tunnels.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import signal
import socket
import struct
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
for _cand in (
    Path(__file__).resolve().parent,
    Path(__file__).resolve().parents[2] / "source-m1/tools",
    Path(__file__).resolve().parents[2] / "source/tools",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import codegraff_adapter as base
from codegraff_adapter import AdapterError, AdapterServer
from coding_multiturn import NativeSession, ProtocolError
import qwen4_adapter as qa
import qwen4_tool_protocol

THINK_OPEN = qwen4_tool_protocol.THINK_OPEN
THINK_CLOSE = qwen4_tool_protocol.THINK_CLOSE
TOOL_OPEN = qwen4_tool_protocol.TOOL_OPEN
IM_END = qwen4_tool_protocol.IM_END
ENDOFTEXT = qwen4_tool_protocol.ENDOFTEXT


def _holdback_len(buf, tags):
    """Return length of longest suffix of `buf` that is a proper prefix of any tag in `tags`."""
    best = 0
    for tag in tags:
        max_k = min(len(buf), len(tag) - 1)
        for k in range(max_k, best, -1):
            if buf.endswith(tag[:k]):
                best = k
                break
    return best


class IncrementalQwen4Splitter:
    """Splits streamed decoded text into live `reasoning_content` and `content` deltas."""

    def __init__(self, tokenizer, thinking_prefilled):
        self.tokenizer = tokenizer
        self.thinking_prefilled = thinking_prefilled
        self.mode = "think" if thinking_prefilled else "content"
        self.leading_checked = False
        self.pending_tokens = []
        self.buf = ""
        self.emitted_reasoning = []
        self.emitted_content = []

    def feed_token(self, tok, is_eos):
        """Return list of `(field, text)` deltas ready to emit immediately."""
        if is_eos or self.mode == "done":
            return []
        self.pending_tokens.append(tok)
        piece = self.tokenizer.decode(
            self.pending_tokens,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        # Hold split multi-byte UTF-8 sequences until complete.
        if "\ufffd" in piece and len(self.pending_tokens) < 8:
            return []
        self.pending_tokens.clear()
        if not piece:
            return []
        if self.mode == "tool_buffer":
            return []
        self.buf += piece
        return self._drain()

    def _drain(self):
        out = []
        while self.buf and self.mode in ("think", "content"):
            if self.mode == "think":
                if not self.leading_checked and self.thinking_prefilled:
                    if len(self.buf) < len(THINK_OPEN) and THINK_OPEN.startswith(self.buf):
                        break
                    self.leading_checked = True
                    if self.buf.startswith(THINK_OPEN):
                        self.buf = self.buf[len(THINK_OPEN):]
                        continue
                # Check stop/transition tags in think mode
                tags = (THINK_CLOSE, IM_END, ENDOFTEXT)
                idx = -1
                hit = None
                for tag in tags:
                    pos = self.buf.find(tag)
                    if pos >= 0 and (idx < 0 or pos < idx):
                        idx = pos
                        hit = tag
                if idx >= 0:
                    if idx > 0:
                        chunk = self.buf[:idx]
                        self.emitted_reasoning.append(chunk)
                        out.append(("reasoning_content", chunk))
                    self.buf = self.buf[idx + len(hit):]
                    if hit == THINK_CLOSE:
                        self.mode = "content"
                        continue
                    self.mode = "done"
                    self.buf = ""
                    break
                hb = _holdback_len(self.buf, tags)
                emit_n = len(self.buf) - hb
                if emit_n > 0:
                    chunk = self.buf[:emit_n]
                    self.emitted_reasoning.append(chunk)
                    out.append(("reasoning_content", chunk))
                    self.buf = self.buf[emit_n:]
                break

            else:  # self.mode == "content"
                tags = (TOOL_OPEN, THINK_OPEN, IM_END, ENDOFTEXT)
                idx = -1
                hit = None
                for tag in tags:
                    pos = self.buf.find(tag)
                    if pos >= 0 and (idx < 0 or pos < idx):
                        idx = pos
                        hit = tag
                if idx >= 0:
                    if idx > 0:
                        chunk = self.buf[:idx]
                        self.emitted_content.append(chunk)
                        out.append(("content", chunk))
                    if hit == TOOL_OPEN:
                        self.mode = "tool_buffer"
                        self.buf = ""
                        break
                    self.buf = self.buf[idx + len(hit):]
                    if hit == THINK_OPEN:
                        self.mode = "think"
                        self.leading_checked = True
                        continue
                    self.mode = "done"
                    self.buf = ""
                    break
                hb = _holdback_len(self.buf, tags)
                emit_n = len(self.buf) - hb
                if emit_n > 0:
                    chunk = self.buf[:emit_n]
                    self.emitted_content.append(chunk)
                    out.append(("content", chunk))
                    self.buf = self.buf[emit_n:]
                break
        return out

    def already_reasoning(self):
        return "".join(self.emitted_reasoning)

    def already_content(self):
        return "".join(self.emitted_content)


class StreamingNativeSession(NativeSession):
    """NativeSession supporting incremental `{"id", "delta", "eos"}` lines before final response."""

    def request_stream(self, payload, on_delta=None):
        if self.process is None or self.process.poll() is not None:
            raise ProtocolError("native session is not running")
        result = queue.Queue(maxsize=1)

        def exchange():
            try:
                self.process.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
                self.process.stdin.flush()
                while True:
                    line = self.process.stdout.readline()
                    if not line:
                        raise ProtocolError("native session ended before response")
                    obj = json.loads(line)
                    if "delta" in obj and "tokens" not in obj:
                        if on_delta is not None:
                            on_delta(obj["delta"], bool(obj.get("eos", False)))
                        continue
                    result.put((True, obj))
                    return
            except BaseException as error:
                result.put((False, error))

        worker = threading.Thread(target=exchange, daemon=True)
        worker.start()
        try:
            ok, value = result.get(timeout=self.timeout)
            if not ok:
                raise ProtocolError("native JSONL exchange failed") from value
            return value
        except queue.Empty:
            raise ProtocolError("native JSONL exchange timed out")


class CartridgeCache:
    """LRU disk/RAM KV+GDN+DFlash2 cartridge cache for multi-session prefix reuse."""

    def __init__(self, cache_dir, max_bytes, checkpoint_id, context, has_draft, min_tokens=256, dtype="f32"):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.max_bytes = max(0, int(max_bytes))
        self.checkpoint_id = str(checkpoint_id)
        self.context = int(context)
        self.has_draft = bool(has_draft)
        self.min_tokens = int(min_tokens)
        self.dtype = dtype
        self.entries = {}  # key (sha256 hex) -> dict(tokens, path, size, last_used)
        self.enabled = self.cache_dir is not None and self.max_bytes > 0
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._load_index()

    @staticmethod
    def key_for(tokens):
        h = hashlib.sha256()
        h.update(struct.pack("<I", len(tokens)))
        if tokens:
            h.update(struct.pack(f"<{len(tokens)}I", *tokens))
        return h.hexdigest()[:24]

    def _index_path(self):
        return self.cache_dir / "index.json"

    def _files_valid(self, path):
        p = Path(path)
        if not p.is_file():
            return False
        if self.has_draft and not Path(str(p) + ".df2").is_file():
            return False
        return True

    def _entry_bytes(self, path):
        total = 0
        p = Path(path)
        for cand in (p, Path(str(p) + ".df2")):
            try:
                total += cand.stat().st_size
            except OSError:
                pass
        return total

    def _remove_files(self, path):
        p = Path(path)
        for cand in (p, Path(str(p) + ".df2"), Path(str(p) + ".tmp"), Path(str(p) + ".df2.tmp")):
            try:
                cand.unlink()
            except OSError:
                pass

    def _load_index(self):
        # Clean up any leftover .tmp files from prior interrupted writes.
        for tmp in self.cache_dir.glob("*.tmp"):
            try:
                tmp.unlink()
            except OSError:
                pass
        idx_path = self._index_path()
        valid_paths = set()
        if idx_path.is_file():
            try:
                raw = json.loads(idx_path.read_text())
                if (
                    raw.get("checkpoint") == self.checkpoint_id
                    and raw.get("has_draft") == self.has_draft
                    and raw.get("dtype") == self.dtype
                ):
                    for key, item in raw.get("entries", {}).items():
                        toks = item.get("tokens")
                        path = self.cache_dir / f"{key}.nkv"
                        if (
                            isinstance(toks, list)
                            and len(toks) >= self.min_tokens
                            and len(toks) < self.context
                            and self._files_valid(path)
                        ):
                            sz = self._entry_bytes(path)
                            self.entries[key] = dict(
                                key=key,
                                tokens=toks,
                                path=path,
                                size=sz,
                                last_used=float(item.get("last_used", 0.0)),
                                pinned=bool(item.get("pinned", False)),
                            )
                            valid_paths.add(path.name)
                            valid_paths.add(path.name + ".df2")
            except Exception:
                self.entries.clear()
        # Remove orphaned .nkv / .df2 files not in valid index.
        for f in self.cache_dir.iterdir():
            if f.name == "index.json":
                continue
            if f.name not in valid_paths and (f.name.endswith(".nkv") or f.name.endswith(".nkv.df2")):
                try:
                    f.unlink()
                except OSError:
                    pass
        self._evict(keep=set())
        self._save_index()

    def _save_index(self):
        if not self.enabled:
            return
        payload = dict(
            checkpoint=self.checkpoint_id,
            has_draft=self.has_draft,
            dtype=self.dtype,
            entries={
                k: dict(tokens=v["tokens"], last_used=v["last_used"], size=v["size"], pinned=bool(v.get("pinned", False)))
                for k, v in self.entries.items()
            },
        )
        tmp = self.cache_dir / "index.json.tmp"
        tmp.write_text(json.dumps(payload, separators=(",", ":")))
        os.replace(tmp, self._index_path())

    def has_exact(self, tokens):
        if not self.enabled or len(tokens) < self.min_tokens:
            return False
        k = self.key_for(tokens)
        e = self.entries.get(k)
        return e is not None and e["tokens"] == tokens and self._files_valid(e["path"])

    def path_for(self, tokens):
        k = self.key_for(tokens)
        return k, self.cache_dir / f"{k}.nkv"

    def register(self, tokens, path, keep=None, pinned=False):
        if not self.enabled or not self._files_valid(path):
            return
        k = self.key_for(tokens)
        prev_pinned = bool(self.entries.get(k, {}).get("pinned", False))
        self.entries[k] = dict(
            key=k,
            tokens=list(tokens),
            path=Path(path),
            size=self._entry_bytes(path),
            last_used=time.time(),
            pinned=bool(pinned or prev_pinned),
        )
        keep_keys = {k}
        if keep:
            keep_keys.update(keep)
        self._evict(keep=keep_keys)
        self._save_index()

    def invalidate(self, key):
        e = self.entries.pop(key, None)
        if e is not None:
            self._remove_files(e["path"])
            self._save_index()

    def find_best_prefix(self, ids):
        """Return longest cached cartridge entry strictly shorter than `ids` that is an exact prefix."""
        if not self.enabled or len(ids) <= self.min_tokens:
            return None
        best = None
        best_len = 0
        for e in list(self.entries.values()):
            n = len(e["tokens"])
            if n <= best_len or n >= len(ids):
                continue
            if ids[:n] == e["tokens"]:
                if self._files_valid(e["path"]):
                    best = e
                    best_len = n
                else:
                    self.invalidate(e["key"])
        if best is not None:
            best["last_used"] = time.time()
        return best

    def _evict(self, keep):
        total = sum(e["size"] for e in self.entries.values())
        if total <= self.max_bytes:
            return
        victims = sorted(
            (e for k, e in self.entries.items() if k not in keep),
            key=lambda e: (1 if e.get("pinned") else 0, e["last_used"]),
        )
        for v in victims:
            if total <= self.max_bytes:
                break
            self.entries.pop(v["key"], None)
            self._remove_files(v["path"])
            total -= v["size"]


class StreamingQwen4Backend(qa.Qwen4Backend):
    def __init__(self, *args, cartridge_cache=None, **kwargs):
        kwargs.setdefault("worker_factory", StreamingNativeSession)
        super().__init__(*args, **kwargs)
        self.cartridge_cache = cartridge_cache

    def close(self):
        try:
            self._flush_live_cartridge()
        except Exception:
            pass
        super().close()

    def _find_system_prefix_len(self, plan):
        if self.cartridge_cache is None or not self.cartridge_cache.enabled:
            return 0
        msgs = plan["reordered_messages"]
        if len(msgs) < 2 or msgs[0].get("role") != "system":
            return 0
        im_start_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        im_end_id = self.tokenizer.convert_tokens_to_ids(IM_END)
        if not isinstance(im_start_id, int) or im_start_id < 0 or not isinstance(im_end_id, int) or im_end_id < 0:
            return 0
        ids = plan["ids"]
        sys_end = 0
        pos = 0
        # Qwen4's chat template emits a leading synthetic system block ("Reasoning effort is set to ...")
        # followed by the caller's system/tools block. Advance past all leading system blocks.
        while pos < len(ids):
            try:
                start = ids.index(im_start_id, pos)
            except ValueError:
                break
            role_head = self.tokenizer.decode(ids[start + 1:start + 4], skip_special_tokens=False)
            if not role_head.startswith("system"):
                break
            try:
                end = ids.index(im_end_id, start + 1)
            except ValueError:
                break
            sys_end = end + 1
            pos = sys_end
        if sys_end < max(512, self.cartridge_cache.min_tokens) or sys_end >= len(ids):
            return 0
        if self.cartridge_cache.has_exact(ids[:sys_end]):
            return 0
        return sys_end

    @staticmethod
    def _extract_sampling(payload, effort):
        extra = payload.get("extra_body") if isinstance(payload.get("extra_body"), dict) else {}
        def get_opt(name):
            if name in payload and payload[name] is not None:
                return payload[name]
            if name in extra and extra[name] is not None:
                return extra[name]
            return None

        # Qwen4 recommended defaults: Thinking vs Non-thinking mode
        if effort == "off":
            defaults = dict(temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0)
        else:
            defaults = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)

        out = {}
        for name in ("temperature", "top_p", "min_p", "presence_penalty", "repetition_penalty"):
            val = get_opt(name)
            if val is None:
                out[name] = defaults[name]
            else:
                if type(val) not in (int, float) or not math.isfinite(val):
                    raise AdapterError(f"invalid {name}")
                out[name] = float(val)
        tk = get_opt("top_k")
        if tk is None:
            out["top_k"] = defaults["top_k"]
        else:
            if type(tk) is not int or tk < 0:
                raise AdapterError("invalid top_k")
            out["top_k"] = tk
        sd = get_opt("seed")
        if sd is not None:
            if type(sd) is not int or sd < 0:
                raise AdapterError("invalid seed")
            out["seed"] = sd

        if out["temperature"] < 0:
            raise AdapterError("temperature must be >= 0")
        if not (0 < out["top_p"] <= 1.0):
            raise AdapterError("top_p must be in (0, 1]")
        if not (0 <= out["min_p"] <= 1.0):
            raise AdapterError("min_p must be in [0, 1]")
        if out["repetition_penalty"] <= 0:
            raise AdapterError("repetition_penalty must be > 0")
        return out

    def prepare(self, payload):
        if not isinstance(payload, dict):
            raise AdapterError("request body must be a JSON object")
        sanitized = dict(payload)
        req_model = payload.get("model")
        if req_model in ("qwen4-35b-a3b-nonthinking", "qwen4-nonthinking"):
            sanitized["model"] = "qwen4-35b-a3b"
            if sanitized.get("reasoning_effort") is None:
                sanitized["reasoning_effort"] = "off"
        # Neutralize sampling fields before upstream greedy-only validator runs
        sanitized["temperature"] = 0
        sanitized["top_p"] = 1
        sanitized["presence_penalty"] = 0
        sanitized["frequency_penalty"] = 0
        for k in ("top_k", "min_p", "repetition_penalty", "seed", "extra_body"):
            sanitized.pop(k, None)
        if self.closed:
            raise AdapterError("adapter is closed", 503)
        messages, tools, budget, effort = qa.validate_qwen4_options(sanitized, self.maximum, self.reasoning_effort)
        reordered = qa.reorder_tool_messages(messages)
        rendered = copy.deepcopy(reordered)
        splices = {}
        for record in self.records:
            index = record["index"]
            if index >= len(reordered) or base.fingerprint(reordered[:index]) != record["prefix"]:
                continue
            current = reordered[index]
            if base.assistant_signature(current) != record["signature"]:
                continue
            if "reasoning_content" in current and current["reasoning_content"] != record["reasoning"]:
                continue
            rendered[index] = dict(role="assistant", content=qa.SENTINEL.format(index))
            tok_ids = record.get("token_ids")
            if tok_ids is None:
                tok_ids = list(self.tokenizer.encode(record["raw"], add_special_tokens=False))
            splices[index] = (tok_ids, record["thinking_prefilled"])

        text = self.tokenizer.apply_chat_template(
            rendered, tokenize=False, tools=tools, add_generation_prompt=True, reasoning_effort=effort
        )
        # Splice exact generated token IDs directly around sentinels so non-canonical BPE splits
        # under stochastic sampling (temperature > 0) never break prefix cache hits.
        located = []
        for index, (tok_ids, thinking_prefilled) in splices.items():
            wrapper = qa.WRAPPER.format(qa.SENTINEL.format(index))
            if text.count(wrapper) != 1:
                raise AdapterError("recorded model turn did not render as expected", 500)
            located.append((text.index(wrapper), wrapper, tok_ids, thinking_prefilled))
        located.sort(key=lambda item: item[0])

        ids = []
        cursor = 0
        for pos, wrapper, tok_ids, thinking_prefilled in located:
            open_prefix = "<|im_start|>assistant\n<think>" if thinking_prefilled else "<|im_start|>assistant\n<think></think>"
            ids.extend(self.tokenizer.encode(text[cursor:pos] + open_prefix, add_special_tokens=False))
            ids.extend(tok_ids)
            # Keep the trailing "\n" of wrapper for the next turn boundary (matches upstream open_prefix + raw + "\n").
            cursor = pos + len(wrapper) - 1
        if cursor < len(text):
            ids.extend(self.tokenizer.encode(text[cursor:], add_special_tokens=False))

        if not ids or any(type(token) is not int or not 0 <= token < self.vocab_size for token in ids):
            raise AdapterError("invalid template token IDs", 500)
        if len(ids) + budget > self.context:
            raise AdapterError("prompt plus reserved committed output exceeds context")
        hit = (
            not self.needs_reset
            and len(ids) >= len(self.cached_ids)
            and ids[:len(self.cached_ids)] == self.cached_ids
        )
        reused = len(self.cached_ids) if hit else 0
        suffix = ids[reused:]
        if not suffix:
            raise AdapterError("request has no new template suffix")
        plan = dict(
            payload=payload,
            messages=messages,
            reordered_messages=reordered,
            tools=tools,
            budget=budget,
            ids=ids,
            suffix=suffix,
            reused=reused,
            reset=not hit,
            epoch=self.epoch,
            effort=effort,
            thinking_prefilled=(effort != "off"),
            sampling=self._extract_sampling(payload, effort),
        )
        plan["cache_source"] = "gpu" if not plan["reset"] else "cold"
        plan["kv_in"] = None
        plan["kv_in_key"] = None
        plan["flush_live"] = False
        plan["save_prefix_len"] = 0
        cc = self.cartridge_cache
        if cc is None or not cc.enabled:
            return plan
        if plan["reset"]:
            if (
                not self.needs_reset
                and len(self.cached_ids) >= cc.min_tokens
                and not cc.has_exact(self.cached_ids)
            ):
                plan["flush_live"] = True
            hit = cc.find_best_prefix(plan["ids"])
            if hit is not None:
                plan["kv_in"] = str(hit["path"])
                plan["kv_in_key"] = hit["key"]
                plan["reused"] = len(hit["tokens"])
                plan["suffix"] = plan["ids"][len(hit["tokens"]):]
                plan["reset"] = False
                plan["cache_source"] = "cartridge"
            else:
                plan["save_prefix_len"] = self._find_system_prefix_len(plan)
        return plan

    def _flush_live_cartridge(self, keep_key=None):
        cc = self.cartridge_cache
        if cc is None or not cc.enabled or self.worker is None or self.needs_reset:
            return 0.0
        if len(self.cached_ids) < cc.min_tokens or cc.has_exact(self.cached_ids):
            return 0.0
        t0 = time.perf_counter()
        key, path = cc.path_for(self.cached_ids)
        self.sequence += 1
        req = dict(
            id=self.sequence,
            tokens=[],
            max_tokens=0,
            reset=False,
            return_logits=False,
            kv_out=str(path),
            kv_dtype=cc.dtype,
        )
        resp = self.worker.request(req)
        if not isinstance(resp, dict) or resp.get("cache_after") != len(self.cached_ids):
            raise AdapterError("native cartridge flush failed", 502)
        cc.register(self.cached_ids, path, keep={keep_key} if keep_key else None)
        dt = time.perf_counter() - t0
        print(json.dumps(dict(
            event="kv_cache_flush",
            key=key,
            tokens=len(self.cached_ids),
            seconds=round(dt, 4),
            entries=len(cc.entries),
        )), flush=True)
        return dt

    def _run_native_chunks(self, plan, on_delta=None):
        """Execute optional live flush, optional system-prefix checkpoint, optional kv_in load, and suffix+decode."""
        cc = self.cartridge_cache
        flush_seconds = 0.0
        if plan.get("flush_live"):
            flush_seconds = self._flush_live_cartridge(keep_key=plan.get("kv_in_key"))

        prefill_seconds, decode_seconds = 0.0, 0.0
        before = plan["reused"]
        suffix = plan["suffix"]
        response = None
        generated = []

        # Build chunk plan: if save_prefix_len > 0 (cold system prompt), split suffix into
        # (sys_prefix with kv_out on its final chunk) followed by (tail with budget & stream).
        save_plen = int(plan.get("save_prefix_len") or 0)
        segments = []
        if save_plen > 0 and save_plen < len(suffix) and cc is not None and cc.enabled:
            sys_key, sys_path = cc.path_for(plan["ids"][:save_plen])
            segments.append((suffix[:save_plen], True, False, str(sys_path), sys_key))
            segments.append((suffix[save_plen:], False, True, None, None))
        else:
            segments.append((suffix, plan["reset"], True, None, None))

        kv_in_path = plan.get("kv_in")
        for seg_tokens, seg_reset, seg_decode, seg_kv_out, seg_key in segments:
            for start in range(0, len(seg_tokens), base.NATIVE_CHUNK):
                if plan["epoch"] != self.epoch or self.closed:
                    raise AdapterError("request cancelled", 499)
                chunk = seg_tokens[start:start + base.NATIVE_CHUNK]
                seg_final = start + len(chunk) == len(seg_tokens)
                do_decode = seg_decode and seg_final
                self.sequence += 1
                req = dict(
                    id=self.sequence,
                    tokens=chunk,
                    max_tokens=plan["budget"] if do_decode else 0,
                    reset=seg_reset and start == 0,
                    return_logits=False,
                    stream=do_decode and plan["budget"] > 0 and on_delta is not None,
                )
                if do_decode and plan["budget"] > 0 and plan.get("sampling"):
                    req.update(plan["sampling"])
                if kv_in_path is not None:
                    req["kv_in"] = kv_in_path
                    req["reset"] = False
                    kv_in_path = None
                if seg_final and seg_kv_out is not None:
                    req["kv_out"] = seg_kv_out
                    req["kv_dtype"] = cc.dtype
                if req["stream"]:
                    response = self.worker.request_stream(req, on_delta=on_delta)
                else:
                    response = self.worker.request(req)
                generated = self._check_native(response, req, before)
                before = response["cache_after"]
                prefill_seconds += response["prefill_seconds"]
                decode_seconds += response["decode_seconds"]
            if seg_kv_out is not None and cc is not None:
                cc.register(plan["ids"][:save_plen], seg_kv_out, pinned=True)
                print(json.dumps(dict(
                    event="kv_cache_sys_checkpoint",
                    key=seg_key,
                    tokens=save_plen,
                    entries=len(cc.entries),
                )), flush=True)

        if plan.get("cache_source") == "cartridge":
            print(json.dumps(dict(
                event="kv_cache_hit",
                key=plan.get("kv_in_key"),
                reused_tokens=plan["reused"],
                suffix_tokens=len(suffix),
                prefill_seconds=round(prefill_seconds, 4),
            )), flush=True)
        return response, generated, prefill_seconds, decode_seconds, flush_seconds

    def execute(self, plan):
        self.active = True
        try:
            if plan["epoch"] != self.epoch or self.closed:
                raise AdapterError("request cancelled", 499)
            if self.worker is None:
                self.worker = self.worker_factory(self.command, timeout=self.timeout).__enter__()
                self.worker_starts += 1
                self._warm()
            response, generated, prefill_seconds, decode_seconds, flush_seconds = self._run_native_chunks(plan, on_delta=None)
            if plan["epoch"] != self.epoch or self.closed:
                raise AdapterError("request cancelled", 499)
            self.cached_ids = plan["ids"] + generated
            self.needs_reset = False
            raw = self.tokenizer.decode(
                generated, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            visible_ids = generated[:-1] if generated and generated[-1] in self.eos else generated
            parsed = qwen4_tool_protocol.parse_completion(
                raw, plan["tools"], stopped=response["eos"], thinking_prefilled=plan["thinking_prefilled"]
            )
            if response["eos"] and plan["payload"].get("tool_choice") == "required" and not parsed["tool_calls"]:
                raise AdapterError("model did not produce the required function call", 502)
            if plan["payload"].get("parallel_tool_calls") is False and len(parsed["tool_calls"]) > 1:
                raise AdapterError("model produced multiple calls when disabled", 502)
            request_id = "chatcmpl-" + uuid.uuid4().hex
            for index, call in enumerate(parsed["tool_calls"]):
                call["id"] = "call_{}_{}".format(request_id[9:], index)
            message = dict(role="assistant", content=parsed["content"])
            if parsed["reasoning_content"]:
                message["reasoning_content"] = parsed["reasoning_content"]
            if parsed["tool_calls"]:
                message["tool_calls"] = parsed["tool_calls"]
            normalized = base.normalize_messages(
                plan["reordered_messages"] + [message, dict(role="user", content="")]
            )[-2]
            if response["eos"] and raw.endswith(IM_END):
                self.records.append(dict(
                    index=len(plan["reordered_messages"]),
                    prefix=base.fingerprint(plan["reordered_messages"]),
                    signature=base.assistant_signature(normalized),
                    raw=raw,
                    token_ids=list(generated),
                    reasoning=parsed["reasoning_content"],
                    effort=plan["effort"],
                    thinking_prefilled=plan["thinking_prefilled"],
                ))
                self.records = self.records[-1024:]
            return dict(
                id=request_id,
                object="chat.completion",
                created=int(time.time()),
                model=plan["payload"].get("model", base.MODEL_ID),
                choices=[dict(index=0, message=message, finish_reason=parsed["finish_reason"])],
                usage=dict(
                    prompt_tokens=len(plan["ids"]),
                    completion_tokens=len(visible_ids),
                    total_tokens=len(plan["ids"]) + len(visible_ids),
                    prompt_tokens_details=dict(cached_tokens=plan["reused"]),
                ),
                nanoattention=dict(
                    reused_prefix_tokens=plan["reused"],
                    prefill_tokens=len(plan["suffix"]),
                    generated_tokens=len(visible_ids),
                    committed_tokens=len(generated),
                    eos=response["eos"],
                    prefill_seconds=prefill_seconds,
                    decode_seconds=decode_seconds,
                    cache_source=plan.get("cache_source", "cold"),
                    cache_flush_seconds=flush_seconds,
                    kv_allocated_bytes=response["kv_allocated_bytes"],
                    kv_valid_bytes=response["kv_valid_bytes"],
                    kv_storage=response.get("kv_storage", "fp32"),
                    dispatches=response.get("dispatches", 0),
                    speculative_batches=response.get("speculative_batches", 0),
                    speculative_proposed=response.get("speculative_proposed", 0),
                    speculative_accepted=response.get("speculative_accepted", 0),
                    reasoning_effort=plan["effort"],
                    invalid_calls=parsed["invalid_calls"],
                    worker_starts=self.worker_starts,
                ),
            )
        except BaseException:
            self.failures += 1
            self.abort()
            raise
        finally:
            self.active = False

    def execute_stream(self, plan, on_event):
        """Run native session with live token streaming, emitting `(kind, payload)` to `on_event`."""
        self.active = True
        try:
            if plan["epoch"] != self.epoch or self.closed:
                raise AdapterError("request cancelled", 499)
            if self.worker is None:
                self.worker = self.worker_factory(self.command, timeout=self.timeout).__enter__()
                self.worker_starts += 1
                self._warm()

            request_id = "chatcmpl-" + uuid.uuid4().hex
            created = int(time.time())
            model_name = plan["payload"].get("model", base.MODEL_ID)
            chunk_base = dict(id=request_id, object="chat.completion.chunk", created=created, model=model_name)

            def emit_chunk(delta, finish=None):
                on_event(("chunk", dict(chunk_base, choices=[dict(index=0, delta=delta, finish_reason=finish)])))

            emit_chunk(dict(role="assistant"))
            splitter = IncrementalQwen4Splitter(self.tokenizer, plan["thinking_prefilled"])

            def on_delta(tok, is_eos):
                if plan["epoch"] != self.epoch or self.closed:
                    return
                for field, text in splitter.feed_token(tok, is_eos):
                    emit_chunk({field: text})

            response, generated, prefill_seconds, decode_seconds, flush_seconds = self._run_native_chunks(
                plan, on_delta=on_delta
            )

            if plan["epoch"] != self.epoch or self.closed:
                raise AdapterError("request cancelled", 499)
            self.cached_ids = plan["ids"] + generated
            self.needs_reset = False
            raw = self.tokenizer.decode(
                generated, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            visible_ids = generated[:-1] if generated and generated[-1] in self.eos else generated
            parsed = qwen4_tool_protocol.parse_completion(
                raw, plan["tools"], stopped=response["eos"], thinking_prefilled=plan["thinking_prefilled"]
            )
            message = dict(role="assistant", content=parsed["content"])
            if parsed["reasoning_content"]:
                message["reasoning_content"] = parsed["reasoning_content"]
            if parsed["tool_calls"]:
                message["tool_calls"] = parsed["tool_calls"]
            normalized = base.normalize_messages(
                plan["reordered_messages"] + [message, dict(role="user", content="")]
            )[-2]
            if response["eos"] and raw.endswith(IM_END):
                self.records.append(dict(
                    index=len(plan["reordered_messages"]),
                    prefix=base.fingerprint(plan["reordered_messages"]),
                    signature=base.assistant_signature(normalized),
                    raw=raw,
                    token_ids=list(generated),
                    reasoning=parsed["reasoning_content"],
                    effort=plan["effort"],
                    thinking_prefilled=plan["thinking_prefilled"],
                ))
                self.records = self.records[-1024:]

            # Flush any remaining tail not yet emitted during streaming (e.g. held-back tags or demoted tool_calls).
            full_r = parsed["reasoning_content"]
            sent_r = splitter.already_reasoning()
            if full_r.startswith(sent_r) and len(full_r) > len(sent_r):
                emit_chunk({"reasoning_content": full_r[len(sent_r):]})
            full_c = parsed["content"]
            sent_c = splitter.already_content()
            if full_c.startswith(sent_c) and len(full_c) > len(sent_c):
                emit_chunk({"content": full_c[len(sent_c):]})

            for index, call in enumerate(parsed["tool_calls"]):
                emit_chunk(dict(tool_calls=[dict(call, index=index)]))

            emit_chunk({}, parsed["finish_reason"])

            usage = dict(
                prompt_tokens=len(plan["ids"]),
                completion_tokens=len(visible_ids),
                total_tokens=len(plan["ids"]) + len(visible_ids),
                prompt_tokens_details=dict(cached_tokens=plan["reused"]),
            )
            na = dict(
                reused_prefix_tokens=plan["reused"],
                prefill_tokens=len(plan["suffix"]),
                generated_tokens=len(visible_ids),
                committed_tokens=len(generated),
                eos=response["eos"],
                prefill_seconds=prefill_seconds,
                decode_seconds=decode_seconds,
                cache_source=plan.get("cache_source", "cold"),
                cache_flush_seconds=flush_seconds,
                kv_allocated_bytes=response["kv_allocated_bytes"],
                kv_valid_bytes=response["kv_valid_bytes"],
                kv_storage=response.get("kv_storage", "fp32"),
                dispatches=response.get("dispatches", 0),
                speculative_batches=response.get("speculative_batches", 0),
                speculative_proposed=response.get("speculative_proposed", 0),
                speculative_accepted=response.get("speculative_accepted", 0),
                reasoning_effort=plan["effort"],
                invalid_calls=parsed["invalid_calls"],
                worker_starts=self.worker_starts,
            )
            include_usage = plan["payload"].get("stream_options", {}).get("include_usage", False)
            if include_usage:
                on_event(("chunk", dict(chunk_base, choices=[], usage=usage, nanoattention=na)))
            on_event(("done", None))
        except BaseException as error:
            self.failures += 1
            self.abort()
            on_event(("error", error))
        finally:
            self.active = False


class StreamingQwen4Handler(qa.Qwen4Handler):
    def setup(self):
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def do_POST(self):
        backend = self.server.backend
        acquired, started, worker = False, False, None
        try:
            if self.path != "/v1/chat/completions":
                raise AdapterError("unknown endpoint", 404)
            if not self.authenticated():
                raise AdapterError("unauthorized", 401)
            if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
                raise AdapterError("one Content-Length is required")
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise AdapterError("invalid Content-Length")
            if not 0 < length <= self.server.max_body:
                raise AdapterError("request body exceeds limit", 413)
            data = self.rfile.read(length)
            if len(data) != length:
                raise AdapterError("incomplete request body")
            try:
                def invalid_constant(unused):
                    raise ValueError("invalid JSON constant")
                payload = json.loads(data, parse_constant=invalid_constant)
            except (ValueError, UnicodeError):
                raise AdapterError("invalid JSON request")
            if not backend.gate.acquire(blocking=False):
                raise AdapterError("one native sequence is already running", 429)
            acquired = True
            plan = backend.prepare(payload)
            if not payload.get("stream", False):
                result = backend.execute(plan)
                self.json_response(200, result)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            started = True

            event_queue = queue.Queue()
            worker = threading.Thread(
                target=backend.execute_stream, args=(plan, event_queue.put), daemon=True
            )
            worker.start()

            while True:
                try:
                    kind, item = event_queue.get(timeout=qa.KEEPALIVE_SECONDS)
                except queue.Empty:
                    self.wfile.write(b": native inference in progress\n\n")
                    self.wfile.flush()
                    continue
                if kind == "chunk":
                    self.wfile.write(("data: " + json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n\n").encode())
                    self.wfile.flush()
                elif kind == "done":
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    break
                elif kind == "error":
                    message = str(item) if isinstance(item, AdapterError) else "native inference or tool protocol failed"
                    self.wfile.write(("data: " + json.dumps(dict(error=dict(message=message))) + "\n\n").encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    break
        except (BrokenPipeError, ConnectionError, TimeoutError, OSError):
            if acquired:
                backend.abort()
        except Exception as error:
            if started:
                backend.abort()
            else:
                status = error.status if isinstance(error, AdapterError) else 502
                message = str(error) if isinstance(error, AdapterError) else "native inference or tool protocol failed"
                self.json_response(status, dict(error=dict(message=message, type="invalid_request_error" if status < 500 else "server_error")))
        finally:
            if worker is not None and worker.is_alive():
                backend.abort()
                worker.join(timeout=10)
            if acquired:
                backend.gate.release()
            self.close_connection = True


class StreamingQwen4AdapterServer(AdapterServer):
    allow_reuse_address = True

    def __init__(self, address, backend, api_key, max_body=base.MAX_BODY):
        self.backend, self.api_key, self.max_body = backend, api_key, max_body
        super(AdapterServer, self).__init__(address, StreamingQwen4Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "zig-out/bin/nano")
    parser.add_argument("--knobs", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--no-draft", action="store_true")
    parser.add_argument("--reasoning-effort", choices=qa.EFFORTS, default=qa.DEFAULT_EFFORT)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory for LRU multi-session KV/GDN/DFlash2 cartridges")
    parser.add_argument("--cache-max-gb", type=float, default=12.0, help="Max disk/RAM budget (GiB) for cached cartridges")
    parser.add_argument("--cache-min-tokens", type=int, default=256, help="Minimum prompt tokens to save a cartridge")
    args = parser.parse_args()
    if args.draft is not None and args.no_draft:
        parser.error("--draft and --no-draft are mutually exclusive")

    config = json.loads((args.checkpoint / "config.json").read_text())
    text = config.get("text_config", config)
    max_ctx = text.get("max_position_embeddings", text.get("model_max_length", 1048576))
    vocab_size = text.get("vocab_size", config.get("vocab_size", 248320))
    eos = config.get("eos_token_id", text.get("eos_token_id", [248046, 248044]))
    eos = eos if isinstance(eos, list) else [eos]
    if not 0 < args.context <= max_ctx or not 0 < args.max_tokens < args.context:
        parser.error("invalid context or output cap")
    if not 0 <= args.port <= 65535 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("invalid port or timeout")

    draft_dir = None if args.no_draft else (args.draft.resolve() if args.draft else qa.detect_draft_dir(args.checkpoint))
    command = qa.native_command(
        args.binary.resolve(),
        args.checkpoint.resolve(),
        args.context,
        knobs=args.knobs.resolve() if args.knobs else None,
        draft=draft_dir,
    )
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.checkpoint), local_files_only=True, trust_remote_code=False, fix_mistral_regex=False
    )
    tokenizer.chat_template = (args.checkpoint / "chat_template.jinja").read_text()
    cartridge_cache = None
    if args.cache_dir is not None and args.cache_max_gb > 0:
        cartridge_cache = CartridgeCache(
            cache_dir=args.cache_dir,
            max_bytes=int(args.cache_max_gb * (1024 ** 3)),
            checkpoint_id=str(args.checkpoint.resolve()),
            context=args.context,
            has_draft=(draft_dir is not None),
            min_tokens=args.cache_min_tokens,
            dtype="f32",
        )
    backend = StreamingQwen4Backend(
        tokenizer, command, args.context, eos, vocab_size, args.max_tokens, args.timeout,
        reasoning_effort=args.reasoning_effort, record=args.record,
        cartridge_cache=cartridge_cache,
    )
    server = StreamingQwen4AdapterServer((args.host, args.port), backend, os.environ.get("NANOATTENTION_API_KEY", "local"))
    stopped = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *unused: stopped.set())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(json.dumps(dict(
        event="ready",
        streaming=True,
        host=args.host,
        port=server.server_port,
        model=base.MODEL_ID,
        context_length=args.context,
        draft=str(draft_dir) if draft_dir else None,
        reasoning_effort=args.reasoning_effort,
        cache_dir=str(args.cache_dir) if cartridge_cache and cartridge_cache.enabled else None,
        cache_max_gb=args.cache_max_gb if cartridge_cache and cartridge_cache.enabled else 0,
        cache_entries=len(cartridge_cache.entries) if cartridge_cache and cartridge_cache.enabled else 0,
    )), flush=True)
    try:
        stopped.wait()
    finally:
        backend.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


if __name__ == "__main__":
    main()
