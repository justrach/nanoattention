#!/usr/bin/env python3
"""OpenAI-compatible chat adapter for NemoChonk-Nano-95B-A7B (mistral_large5 / Tekken v15).

Subclasses `qwen4_adapter`'s FIFO queue, `StreamingNativeSession`, `CartridgeCache`, and SSE
transport to serve `/health`, `/v1/models`, and `/v1/chat/completions` over
`nano session MODEL --knobs nemo-oq4e --context N` (with optional `--mtp` pass-through).
"""
import argparse, copy, json, math, os, signal, subprocess, sys, threading, time, uuid
from pathlib import Path

_here = Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import codegraff_adapter as base
from codegraff_adapter import AdapterError, AdapterServer
import nemo_tool_protocol as proto
import qwen4_adapter as q4

MODEL_ID = "NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
MODEL_ALIASES = frozenset({
    "nemo", "nemochonk", "nemochonk-nano-95b-a7b-preview",
    "nemochonk-nano-95b-a7b-preview-oq4e-mtp", "mistral_large5",
})
DEFAULT_EFFORT = proto.DEFAULT_EFFORT
SENTINEL = "\x00nemo-recorded-{}\x00"
WRAPPER = SENTINEL + proto.EOS_TOKEN


def _unicode_to_byte():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = list(bs), 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_UNICODE_TO_BYTE = _unicode_to_byte()


def _extract_content(content, allow_img=False):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            "[IMG]" if (allow_img and c.get("type") in ("image", "image_url")) else (c.get("text", "") if c.get("type") == "text" else "")
            for c in content if isinstance(c, dict)
        )
    return ""


def render_tekken_v15_prompt(messages, tools=None, reasoning_effort=DEFAULT_EFFORT,
                             bos_token="<s>", eos_token=proto.EOS_TOKEN, continue_final_message=False):
    """Pure-Python fallback matching NemoChonk `chat_template.jinja` exactly."""
    effort = proto.normalize_effort(reasoning_effort, default=DEFAULT_EFFORT)
    out, first_user, last_idx = [bos_token], True, len(messages) - 1
    for i, msg in enumerate(messages):
        role = msg.get("role")
        if role in ("system", "developer"):
            out.extend(("[SYSTEM_PROMPT]", _extract_content(msg.get("content", "")), "[/SYSTEM_PROMPT]"))
        elif role == "user":
            if first_user:
                if tools:
                    out.append("[AVAILABLE_TOOLS]" + json.dumps(tools, ensure_ascii=False) + "[/AVAILABLE_TOOLS]")
                out.append('[MODEL_SETTINGS]{"reasoning_effort": "' + effort + '"}[/MODEL_SETTINGS]')
                first_user = False
            out.extend(("[INST]", _extract_content(msg.get("content", ""), allow_img=True), "[/INST]"))
        elif role == "assistant":
            if msg.get("reasoning_content"):
                out.append(proto.THINK_OPEN + msg["reasoning_content"] + proto.THINK_CLOSE)
            content = msg.get("content")
            if isinstance(content, str) and content:
                out.append(content)
            elif isinstance(content, list):
                for c in content:
                    if isinstance(c, dict) and c.get("type") == "thinking":
                        out.append(proto.THINK_OPEN + c.get("thinking", "") + proto.THINK_CLOSE)
                    elif isinstance(c, dict) and c.get("type") == "text":
                        out.append(c.get("text", ""))
            for tc in msg.get("tool_calls") or ():
                fn = tc["function"] if "function" in tc else tc
                args = fn.get("arguments", {})
                out.append(proto.TOOL_CALLS + fn["name"] + proto.ARGS_SEP + (args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)))
            if not (i == last_idx and continue_final_message):
                out.append(eos_token)
        elif role == "tool":
            out.extend(("[TOOL_RESULTS]", _extract_content(msg.get("content", ""), allow_img=True), "[/TOOL_RESULTS]"))
    return "".join(out)


class _TokenizerShim:
    """Zero-weight tokenizer backend: HF AutoTokenizer -> tokenizers -> nano CLI."""

    def __init__(self, checkpoint, binary=None, bos_token="<s>", eos_token=proto.EOS_TOKEN):
        self.checkpoint, self.binary = Path(checkpoint), (Path(binary) if binary else None)
        self.bos_token, self.eos_token = bos_token, eos_token
        self.special_map, self._special_ids, self._added_ids = {}, set(), set()
        self._hf, self._fast, self._id_to_piece, self.kind = None, None, None, None
        cfg_path, tok_json = self.checkpoint / "tokenizer_config.json", self.checkpoint / "tokenizer.json"
        if cfg_path.is_file():
            for tid, info in (json.loads(cfg_path.read_text()).get("added_tokens_decoder") or {}).items():
                if isinstance(info, dict) and isinstance(info.get("content"), str):
                    tid_int = int(tid)
                    self.special_map[info["content"]] = tid_int
                    self._added_ids.add(tid_int)
                    if info.get("special"): self._special_ids.add(tid_int)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        try:
            from transformers import AutoTokenizer
            self._hf = AutoTokenizer.from_pretrained(str(self.checkpoint), local_files_only=True, trust_remote_code=False, fix_mistral_regex=False)
            if (self.checkpoint / "chat_template.jinja").is_file():
                self._hf.chat_template = (self.checkpoint / "chat_template.jinja").read_text()
            self.kind = "transformers"; return
        except Exception:
            pass
        try:
            from tokenizers import Tokenizer
            if tok_json.is_file():
                self._fast, self.kind = Tokenizer.from_file(str(tok_json)), "tokenizers"; return
        except Exception:
            pass
        if self.binary is None or not self.binary.is_file():
            raise AdapterError("no tokenizer available: install transformers/tokenizers or pass valid --binary", 500)
        if tok_json.is_file():
            try:
                raw = json.loads(tok_json.read_text())
                if (raw.get("decoder") or {}).get("type") == "ByteLevel":
                    id_map = {int(v): k for k, v in (raw.get("model") or {}).get("vocab", {}).items()}
                    for at in raw.get("added_tokens") or ():
                        tid = int(at["id"])
                        id_map[tid] = at["content"]
                        self._added_ids.add(tid)
                        if at.get("special"): self._special_ids.add(tid)
                    self._id_to_piece = id_map
            except Exception:
                self._id_to_piece = None
        self.kind = "nano-cli"

    def apply_chat_template(self, messages, tokenize=False, tools=None, add_generation_prompt=True, reasoning_effort=DEFAULT_EFFORT):
        if tokenize: raise AdapterError("tokenize=True not supported on shim", 500)
        if self._hf is not None:
            norm = [dict(m, role="system") if m.get("role") == "developer" else m for m in messages]
            return self._hf.apply_chat_template(norm, tokenize=False, tools=tools or None,
                                                add_generation_prompt=add_generation_prompt, reasoning_effort=reasoning_effort)
        return render_tekken_v15_prompt(messages, tools=tools, reasoning_effort=reasoning_effort,
                                        bos_token=self.bos_token, eos_token=self.eos_token)

    def encode(self, text, add_special_tokens=False):
        if self._hf is not None: return list(self._hf.encode(text, add_special_tokens=add_special_tokens))
        if self._fast is not None: return list(self._fast.encode(text, add_special_tokens=add_special_tokens).ids)
        res = subprocess.run([str(self.binary), "tokenize", str(self.checkpoint)], input=text.encode("utf-8"), capture_output=True, check=True)
        return json.loads(res.stdout.decode("utf-8"))

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        if not ids: return ""
        if self._hf is not None:
            return self._hf.decode(ids, skip_special_tokens=skip_special_tokens, clean_up_tokenization_spaces=clean_up_tokenization_spaces)
        if self._fast is not None: return self._fast.decode(ids, skip_special_tokens=skip_special_tokens)
        if self._id_to_piece is not None:
            chunks, raw = [], bytearray()
            flush = lambda: (chunks.append(raw.decode("utf-8", errors="replace")), raw.clear()) if raw else None
            for tid in ids:
                if skip_special_tokens and tid in self._special_ids: continue
                piece = self._id_to_piece.get(tid)
                if piece is None: continue
                if tid in self._added_ids: flush(); chunks.append(piece); continue
                try: raw.extend(_UNICODE_TO_BYTE[ch] for ch in piece)
                except KeyError: flush(); chunks.append(piece)
            flush()
            return "".join(chunks)
        args = [str(self.binary), "detokenize", str(self.checkpoint)] + ([] if skip_special_tokens else ["--special"])
        res = subprocess.run(args, input=" ".join(str(i) for i in ids).encode("ascii"), capture_output=True, check=True)
        return res.stdout.decode("utf-8", errors="replace")

    def convert_tokens_to_ids(self, token):
        if self._hf is not None: return self._hf.convert_tokens_to_ids(token)
        if self._fast is not None: return self._fast.token_to_id(token)
        return self.special_map.get(token)


def default_preset_path():
    p = Path(__file__).resolve().parent.parent / "src" / "mega" / "presets" / "nemo-oq4e.json"
    return p if p.is_file() else "nemo-oq4e"


def native_command(binary, checkpoint, context, *, knobs=None, mtp=False):
    preset = str(knobs) if knobs is not None else str(default_preset_path())
    cmd = [str(binary), "session", str(checkpoint), "--knobs", preset, "--context", str(context)]
    return cmd + (["--mtp"] if mtp else [])


def validate_nemo_options(payload, maximum, default_effort=DEFAULT_EFFORT):
    if not isinstance(payload, dict):
        raise AdapterError("request payload must be a JSON object")
    model = payload.get("model", MODEL_ID)
    if not isinstance(model, str) or model.strip().lower() not in MODEL_ALIASES:
        raise AdapterError(f"unknown model; use {MODEL_ID} or nemo")
    extra = payload.get("extra_body") if isinstance(payload.get("extra_body"), dict) else {}
    raw_effort = payload.get("reasoning_effort", extra.get("reasoning_effort"))
    if raw_effort is None and payload.get("enable_thinking", extra.get("enable_thinking")) is False:
        raw_effort = "low"
    try:
        effort = proto.normalize_effort(raw_effort, default=default_effort)
    except proto.ProtocolError as err:
        raise AdapterError(str(err))
    fwd = dict(payload, model=base.MODEL_ID, temperature=0, top_p=1, presence_penalty=0, frequency_penalty=0)
    for k in ("reasoning_effort", "enable_thinking", "stop", "top_k", "min_p",
              "repetition_penalty", "seed", "extra_body") + q4.THINKING_BUDGET_FIELDS:
        fwd.pop(k, None)
    q4.extract_stop_sequences(payload)
    for nullable in ("stream_options", "max_tokens", "max_completion_tokens", "response_format", "tool_choice", "parallel_tool_calls", "n"):
        if fwd.get(nullable) is None: fwd.pop(nullable, None)
    if isinstance(fwd.get("messages"), list):
        fwd["messages"] = [{k: v for k, v in m.items() if not (k == "reasoning_content" and v is None)} if isinstance(m, dict) else m for m in fwd["messages"]]
    req_budget = fwd.get("max_completion_tokens", fwd.get("max_tokens"))
    effective_cap = maximum if type(req_budget) is not int or req_budget <= 0 else max(maximum, req_budget)
    messages, tools, budget = base.validate_options(fwd, effective_cap)
    return messages, tools, budget, effort, model


def _build_timings(reused, suffix_len, prefill_s, decode_s, completion_tokens, response):
    return {
        "cache_n": reused, "prompt_n": suffix_len, "prompt_ms": round(prefill_s * 1000.0, 3),
        "prompt_per_second": round(suffix_len / prefill_s, 2) if prefill_s > 0 else 0.0,
        "predicted_n": completion_tokens, "predicted_ms": round(decode_s * 1000.0, 3),
        "predicted_per_second": round(completion_tokens / decode_s, 2) if decode_s > 0 else 0.0,
        "draft_n": response.get("speculative_proposed", 0), "draft_n_accepted": response.get("speculative_accepted", 0),
    }


class NemoBackend(q4.Qwen4Backend):
    def __init__(self, tokenizer, command, context, eos, vocab_size, maximum=4096,
                 timeout=900, worker_factory=q4.StreamingNativeSession,
                 reasoning_effort=DEFAULT_EFFORT, cartridge_cache=None,
                 max_queue=q4.MAX_QUEUE, warm_tokens=q4.WARM_TOKENS, strict_cache=False):
        super().__init__(
            tokenizer, command, context, eos, vocab_size, maximum, timeout, worker_factory,
            reasoning_effort="high", warm_tokens=warm_tokens, cartridge_cache=cartridge_cache,
            max_queue=max_queue, strict_cache=strict_cache,
        )
        self.reasoning_effort = proto.normalize_effort(reasoning_effort)

    def _find_prefix_checkpoint_len(self, plan):
        cc = self.cartridge_cache
        if cc is None or not cc.enabled: return 0
        msgs = plan["reordered_messages"]
        if not plan["tools"] and (len(msgs) < 2 or msgs[0].get("role") not in ("system", "developer")): return 0
        inst_id = self.tokenizer.convert_tokens_to_ids("[INST]")
        if not isinstance(inst_id, int) or inst_id < 0 or inst_id not in plan["ids"]: return 0
        plen = plan["ids"].index(inst_id)
        return 0 if (plen < max(512, cc.min_tokens) or plen >= len(plan["ids"]) or cc.has_exact(plan["ids"][:plen])) else plen

    def prepare(self, payload):
        if self.closed: raise AdapterError("adapter is closed", 503)
        messages, tools, budget, effort, req_model = validate_nemo_options(payload, self.maximum, self.reasoning_effort)
        sampling, stop_seqs = q4.extract_sampling_options(payload, effort), q4.extract_stop_sequences(payload)
        reordered = q4.reorder_tool_messages(messages)
        rendered, splices = copy.deepcopy(reordered), {}
        for rec in self.records:
            idx = rec["index"]
            if idx >= len(reordered) or base.fingerprint(reordered[:idx]) != rec["prefix"]: continue
            cur = reordered[idx]
            if base.assistant_signature(cur) != rec["signature"]: continue
            if "reasoning_content" in cur and cur["reasoning_content"] != rec.get("reasoning", ""): continue
            rendered[idx] = dict(role="assistant", content=SENTINEL.format(idx))
            splices[idx] = (rec["token_ids"], rec.get("close_suffix", ""))
        text = self.tokenizer.apply_chat_template(rendered, tokenize=False, tools=tools, add_generation_prompt=True, reasoning_effort=effort)
        located = []
        for idx, (tok_ids, close_suffix) in splices.items():
            w = WRAPPER.format(idx)
            if text.count(w) != 1: raise AdapterError("recorded turn did not render uniquely", 500)
            located.append((text.index(w), w, tok_ids, close_suffix))
        located.sort(key=lambda x: x[0])
        ids, cursor = [], 0
        for pos, w, tok_ids, close_suffix in located:
            if pos > cursor: ids.extend(self.tokenizer.encode(text[cursor:pos], add_special_tokens=False))
            ids.extend(tok_ids)
            if close_suffix: ids.extend(self.tokenizer.encode(close_suffix, add_special_tokens=False))
            cursor = pos + len(w)
        if cursor < len(text): ids.extend(self.tokenizer.encode(text[cursor:], add_special_tokens=False))
        if not ids or any(type(t) is not int or not 0 <= t < self.vocab_size for t in ids):
            raise AdapterError("invalid template token IDs", 500)
        remaining = self.context - len(ids)
        if remaining <= 0:
            raise AdapterError(f"This model's maximum context length is {self.context} tokens. However, your messages resulted in {len(ids)} tokens (context_length_exceeded).", 400)
        hit = not self.needs_reset and len(ids) >= len(self.cached_ids) and ids[:len(self.cached_ids)] == self.cached_ids
        reused = len(self.cached_ids) if hit else 0
        plan = dict(
            payload=payload, model=req_model, messages=messages, reordered_messages=reordered,
            tools=tools, budget=min(budget, remaining), ids=ids, suffix=ids[reused:], reused=reused,
            reset=not hit, epoch=self.epoch, effort=effort, sampling=sampling, stop=stop_seqs,
            cache_source="gpu" if hit else "cold", kv_in=None, kv_in_key=None, save_prefix_len=0, flush_live=False,
        )
        cc = self.cartridge_cache
        if cc is not None and cc.enabled and plan["reset"]:
            if not self.needs_reset and len(self.cached_ids) >= cc.min_tokens and not cc.has_exact(self.cached_ids):
                plan["flush_live"] = True
            c_hit = cc.find_best_prefix(ids)
            if c_hit is not None:
                plan.update(kv_in=str(c_hit["path"]), kv_in_key=c_hit["key"], reused=len(c_hit["tokens"]),
                            suffix=ids[len(c_hit["tokens"]):], reset=False, cache_source="cartridge")
            else:
                plan["save_prefix_len"] = self._find_prefix_checkpoint_len(plan)
        if not plan["suffix"]: raise AdapterError("request has no new template suffix")
        return plan

    def _ensure_worker(self, plan):
        if plan["epoch"] != self.epoch or self.closed: raise AdapterError("request cancelled", 499)
        if self.worker is None:
            self.worker = self.worker_factory(self.command, timeout=self.timeout).__enter__()
            self.worker_starts += 1; self._warm()

    def _run_chunks(self, plan, on_delta=None):
        cc = self.cartridge_cache
        if plan.get("flush_live"):
            try: self._flush_live_cartridge(keep_key=plan.get("kv_in_key"))
            except Exception:
                if self.strict_cache: raise
                self._restart_worker()
        before, committed = plan["reused"], list(plan["ids"][:plan["reused"]])
        suffix, save_plen = plan["suffix"], int(plan.get("save_prefix_len") or 0)
        if 0 < save_plen < len(suffix) and cc is not None and cc.enabled:
            sk, sp = cc.path_for(plan["ids"][:save_plen])
            segments = [(suffix[:save_plen], True, False, str(sp), sk), (suffix[save_plen:], False, True, None, None)]
        else:
            segments = [(suffix, plan["reset"], True, None, None)]
        kv_in_path, prefill_s, decode_s, response, generated = plan.get("kv_in"), 0.0, 0.0, None, []
        can_stream = on_delta is not None and hasattr(self.worker, "request_stream")
        for seg_toks, seg_reset, seg_decode, seg_kv_out, seg_key in segments:
            for start in range(0, len(seg_toks), base.NATIVE_CHUNK):
                if plan["epoch"] != self.epoch or self.closed: raise AdapterError("request cancelled", 499)
                if plan.get("cancelled"): return response, generated, prefill_s, decode_s
                chunk = seg_toks[start : start + base.NATIVE_CHUNK]
                do_decode = seg_decode and (start + len(chunk) == len(seg_toks))
                self.sequence += 1
                req = dict(id=self.sequence, tokens=chunk, max_tokens=plan["budget"] if do_decode else 0,
                           reset=seg_reset and start == 0, return_logits=False)
                if do_decode and plan["budget"] > 0 and can_stream: req["stream"] = True
                if do_decode and plan["budget"] > 0 and plan.get("sampling"):
                    smp = plan["sampling"]
                    for k, dflt in (("temperature", 0), ("top_p", 1), ("top_k", 0), ("min_p", 0),
                                    ("presence_penalty", 0), ("frequency_penalty", 0), ("repetition_penalty", 1)):
                        if smp.get(k, dflt) != dflt: req[k] = smp[k]
                    if "seed" in smp: req["seed"] = smp["seed"]
                    mt, end_id = smp.get("max_thinking_tokens", 0), self.tokenizer.convert_tokens_to_ids(proto.THINK_CLOSE)
                    if mt and isinstance(end_id, int) and 0 < end_id < self.vocab_size:
                        req.update(max_thinking_tokens=mt, think_end_token=end_id)
                if kv_in_path is not None: req.update(kv_in=kv_in_path, reset=False); kv_in_path = None
                if (start + len(chunk) == len(seg_toks)) and seg_kv_out is not None:
                    req.update(kv_out=seg_kv_out, kv_dtype=cc.dtype, kv_async=True)
                response = self.worker.request_stream(req, on_delta=on_delta) if req.get("stream") else self.worker.request(req)
                generated = self._check_native(response, req, before)
                committed.extend(chunk); committed.extend(generated)
                plan["committed_ids"], before = committed, response["cache_after"]
                prefill_s += response["prefill_seconds"]; decode_s += response["decode_seconds"]
            if seg_kv_out is not None and cc is not None and not plan.get("cancelled"):
                cc.register(plan["ids"][:save_plen], seg_kv_out, pinned=True,
                            size_hint=int(response.get("kv_out_bytes") or 0), pending=True)
        return response, generated, prefill_s, decode_s

    def _finalize(self, plan, response, generated, prefill_s, decode_s, request_id):
        self.cached_ids, self.needs_reset = plan["ids"] + generated, False
        raw = self.tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        vis_ids = generated[:-1] if generated and generated[-1] in self.eos else generated
        text = self.tokenizer.decode(vis_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        parsed = proto.parse_completion(text, plan["tools"], stopped=response["eos"])
        stopped_by_seq = False
        for seq in plan.get("stop") or ():
            pos = parsed["content"].find(seq)
            if pos >= 0:
                parsed.update(content=parsed["content"][:pos], tool_calls=[], finish_reason="stop")
                stopped_by_seq = True
        if response["eos"] and not stopped_by_seq and plan["payload"].get("tool_choice") == "required" and not parsed["tool_calls"]:
            raise AdapterError("model did not produce the required function call", 502)
        if plan["payload"].get("parallel_tool_calls") is False and len(parsed["tool_calls"]) > 1:
            raise AdapterError("model produced multiple calls when disabled", 502)
        for i, call in enumerate(parsed["tool_calls"]): call["id"] = f"call_{request_id[9:]}_{i}"
        msg = dict(role="assistant", content=parsed["content"])
        if parsed["reasoning_content"]: msg["reasoning_content"] = parsed["reasoning_content"]
        if parsed["tool_calls"]: msg["tool_calls"] = parsed["tool_calls"]
        norm = base.normalize_messages(plan["reordered_messages"] + [msg, dict(role="user", content="")])[-2]
        close_suffix = "" if (response["eos"] and not stopped_by_seq and raw.endswith(proto.EOS_TOKEN)) else (
            None if parsed["tool_calls"] or not generated else (
                (proto.THINK_CLOSE + proto.EOS_TOKEN) if (proto.THINK_OPEN in raw and proto.THINK_CLOSE not in raw) else proto.EOS_TOKEN
            )
        )
        if close_suffix is not None:
            self.records = (self.records + [dict(
                index=len(plan["reordered_messages"]), prefix=base.fingerprint(plan["reordered_messages"]),
                signature=base.assistant_signature(norm), token_ids=list(generated),
                close_suffix=close_suffix, reasoning=parsed["reasoning_content"],
            )])[-1024:]
            self._save_records()
        timings = _build_timings(plan["reused"], len(plan["suffix"]), prefill_s, decode_s, len(vis_ids), response)
        usage = dict(prompt_tokens=len(plan["ids"]), completion_tokens=len(vis_ids),
                     total_tokens=len(plan["ids"]) + len(vis_ids), prompt_tokens_details=dict(cached_tokens=plan["reused"]))
        result = dict(
            id=request_id, object="chat.completion", created=int(time.time()), model=plan["model"],
            choices=[dict(index=0, message=msg, finish_reason=parsed["finish_reason"])], usage=usage, timings=timings,
            nanoattention=dict(cache_reset=plan["reset"], cache_source=plan["cache_source"],
                               reused_prefix_tokens=plan["reused"], new_prefill_tokens=len(plan["suffix"]),
                               prefill_seconds=prefill_s, decode_seconds=decode_s,
                               reasoning_effort=plan["effort"], effective_max_tokens=plan["budget"], sampling_params=plan["sampling"]),
        )
        self.metrics = (self.metrics + [dict(result["nanoattention"], prompt_tokens=len(plan["ids"]),
                                             completion_tokens=len(vis_ids), finish_reason=parsed["finish_reason"])])[-256:]
        return result, parsed

    def execute_stream(self, plan, on_event):
        self.active = True
        try:
            self._ensure_worker(plan)
            req_id = "chatcmpl-" + uuid.uuid4().hex
            cb = dict(id=req_id, object="chat.completion.chunk", created=int(time.time()), model=plan["model"])
            emit = lambda delta, finish=None, **kw: on_event(("chunk", dict(cb, choices=[dict(index=0, delta=delta, finish_reason=finish)], **kw)))
            emit(dict(role="assistant"))
            sp, pending, stop_hit = proto.StreamParser(stop_sequences=plan.get("stop", ())), [], [False]
            def on_delta(tok, is_eos):
                if is_eos or plan.get("cancelled") or plan["epoch"] != self.epoch or self.closed: return
                pending.append(tok)
                piece = self.tokenizer.decode(pending, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                if "\ufffd" in piece and len(pending) < 8: return
                pending.clear()
                dr, dc = sp.feed(piece)
                if dr: emit(dict(reasoning_content=dr))
                if dc: emit(dict(content=dc))
                if sp.stopped_by_sequence and not stop_hit[0]:
                    stop_hit[0] = True
                    if self.worker is not None and hasattr(self.worker, "cancel"): self.worker.cancel()
            response, generated, prefill_s, decode_s = self._run_chunks(plan, on_delta=on_delta)
            if plan.get("cancelled"):
                if "committed_ids" in plan: self.cached_ids, self.needs_reset = plan["committed_ids"], False
                return None
            if plan["epoch"] != self.epoch or self.closed: raise AdapterError("request cancelled", 499)
            dr, dc = sp.finalize()
            if dr: emit(dict(reasoning_content=dr))
            if dc: emit(dict(content=dc))
            result, parsed = self._finalize(plan, response, generated, prefill_s, decode_s, req_id)
            sent_r, sent_c = "".join(sp.emitted_reasoning), "".join(sp.emitted_content)
            if parsed["reasoning_content"].startswith(sent_r) and len(parsed["reasoning_content"]) > len(sent_r):
                emit(dict(reasoning_content=parsed["reasoning_content"][len(sent_r):]))
            if not parsed["tool_calls"] and parsed["content"].startswith(sent_c) and len(parsed["content"]) > len(sent_c):
                emit(dict(content=parsed["content"][len(sent_c):]))
            for i, call in enumerate(parsed["tool_calls"]): emit(dict(tool_calls=[dict(call, index=i)]))
            emit({}, finish=parsed["finish_reason"])
            on_event(("chunk", dict(cb, choices=[], usage=result["usage"], timings=result["timings"])))
            on_event(("done", result))
            self._maybe_periodic_checkpoint()
            return result
        except BaseException as err:
            self.failures += 1; self.abort(); on_event(("error", err)); raise
        finally:
            self.active = False

    def execute(self, plan):
        self.active = True
        try:
            self._ensure_worker(plan)
            resp, gen, prefill_s, decode_s = self._run_chunks(plan)
            if plan.get("cancelled"):
                if "committed_ids" in plan: self.cached_ids, self.needs_reset = plan["committed_ids"], False
                return None
            result, _ = self._finalize(plan, resp, gen, prefill_s, decode_s, "chatcmpl-" + uuid.uuid4().hex)
            self._maybe_periodic_checkpoint()
            return result
        except BaseException:
            self.failures += 1; self.abort(); raise
        finally:
            self.active = False


class NemoHandler(q4.Qwen4Handler):
    def authenticated(self):
        return True if not self.server.api_key else super().authenticated()

    def do_GET(self):
        if self.path == "/health":
            self.json_response(200, dict(status="listening", model=MODEL_ID, context_length=self.server.backend.context,
                                         default_effort=self.server.backend.reasoning_effort))
            return
        if self.path == "/v1/models" and self.authenticated():
            self.json_response(200, dict(object="list", data=[
                dict(id=m, object="model", owned_by="nanoattention", context_length=self.server.backend.context)
                for m in (MODEL_ID, "nemochonk", "nemo")
            ]))
            return
        super().do_GET()


class NemoAdapterServer(AdapterServer):
    allow_reuse_address = True

    def __init__(self, address, backend, api_key, max_body=q4.MAX_BODY):
        self.backend, self.api_key, self.max_body = backend, api_key, max_body
        super(AdapterServer, self).__init__(address, NemoHandler)


def self_test():
    import tempfile

    class _FakeTokenizer:
        def __init__(self):
            self._s2i = {}
            self._i2s = {}
            self.eos_id = 2
            self._s2i[proto.EOS_TOKEN] = self.eos_id
            self._i2s[self.eos_id] = proto.EOS_TOKEN
            self._next = 3

        def apply_chat_template(self, messages, tokenize=False, tools=None, add_generation_prompt=True, reasoning_effort=DEFAULT_EFFORT):
            return render_tekken_v15_prompt(messages, tools=tools, reasoning_effort=reasoning_effort)

        def encode(self, text, add_special_tokens=False):
            ids = []
            pos = 0
            while pos < len(text):
                if text.startswith(proto.EOS_TOKEN, pos):
                    ids.append(self.eos_id)
                    pos += len(proto.EOS_TOKEN)
                    continue
                ch = text[pos]
                tid = self._s2i.get(ch)
                if tid is None:
                    tid = self._next
                    self._next += 1
                    self._s2i[ch] = tid
                    self._i2s[tid] = ch
                ids.append(tid)
                pos += 1
            return ids

        def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
            out = []
            for tid in ids:
                if skip_special_tokens and tid == self.eos_id:
                    continue
                out.append(self._i2s.get(tid, ""))
            return "".join(out)

        def convert_tokens_to_ids(self, token):
            return self._s2i.get(token)

    class _FakeSession:
        def __init__(self, command, timeout=900):
            self.pos = 0
            self.replies = []
            self._idx = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def request(self, req):
            if req.get("reset"):
                self.pos = 0
            before = self.pos
            prefill = len(req["tokens"])
            self.pos += prefill
            if req.get("max_tokens") == 0:
                gen = []
            else:
                gen = list(self.replies[self._idx])
                self._idx += 1
            self.pos += len(gen)
            return dict(
                id=req["id"], tokens=gen, eos=bool(gen and gen[-1] == 2),
                cache_before=before, cache_after=self.pos,
                prefill_tokens=prefill, decode_forward_tokens=len(gen), reused_prefix_tokens=before,
                kv_allocated_bytes=1024, kv_valid_bytes=512,
                prefill_seconds=0.001, decode_seconds=0.001,
                speculative_proposed=0, speculative_accepted=0,
            )

        def close(self, graceful=True):
            pass

    tok = _FakeTokenizer()
    backend = NemoBackend(tok, ["fake"], 4096, [2], 65536, maximum=256, worker_factory=_FakeSession)
    fake_worker = _FakeSession(["fake"])
    fake_worker.replies = [
        tok.encode("alpha one") + [2],
        tok.encode("beta two") + [2],
        tok.encode("gamma three") + [2],
    ]
    backend.worker = fake_worker

    # 1. Multi-turn conversation (Turn 1 -> Turn 2 -> Turn 3) verifying splice + prefix reuse.
    msgs = [{"role": "user", "content": "hi"}]
    p1 = backend.prepare(dict(model=MODEL_ID, messages=msgs, max_tokens=32))
    assert p1["reset"] is True and p1["reused"] == 0
    r1 = backend.execute(p1)
    assert r1["choices"][0]["message"]["content"] == "alpha one"
    assert len(backend.records) == 1

    msgs.append({"role": "assistant", "content": "alpha one"})
    msgs.append({"role": "user", "content": "next"})
    p2 = backend.prepare(dict(model=MODEL_ID, messages=msgs, max_tokens=32))
    assert p2["reset"] is False and p2["reused"] > 0 and p2["cache_source"] == "gpu"
    r2 = backend.execute(p2)
    assert r2["choices"][0]["message"]["content"] == "beta two"
    assert len(backend.records) == 2

    msgs.append({"role": "assistant", "content": "beta two"})
    msgs.append({"role": "user", "content": "again"})
    p3 = backend.prepare(dict(model=MODEL_ID, messages=msgs, max_tokens=32))
    assert p3["reset"] is False and p3["reused"] > p2["reused"] and p3["cache_source"] == "gpu"
    r3 = backend.execute(p3)
    assert r3["choices"][0]["message"]["content"] == "gamma three"
    assert len(backend.records) == 3

    # Also verify SENTINEL/WRAPPER format roundtrip directly.
    assert WRAPPER.format(1) == SENTINEL.format(1) + proto.EOS_TOKEN
    assert SENTINEL.format(1) in WRAPPER.format(1)
    backend.close()

    # 2. CartridgeCache with sidecar_ext=".mtp": put, hit, reload, evict, non-collision vs no-draft and .df2.
    with tempfile.TemporaryDirectory(prefix="nemo-cc-test-") as td:
        d = Path(td)
        t1 = list(range(10, 42))
        t2 = list(range(10, 62))
        t3 = list(range(100, 132))
        cc_mtp = q4.CartridgeCache(d, 400, "ckpt", 256, has_draft=True, min_tokens=16, sidecar_ext=".mtp")
        _, p1 = cc_mtp.path_for(t1)
        p1.write_bytes(b"a" * 80)
        Path(str(p1) + ".mtp").write_bytes(b"m" * 40)
        cc_mtp.register(t1, p1)
        assert cc_mtp.has_exact(t1)
        hit = cc_mtp.find_best_prefix(t1 + [999])
        assert hit is not None and hit["tokens"] == t1

        idx_json = json.loads((d / "index.json").read_text())
        assert idx_json["sidecar_ext"] == ".mtp"
        for item in idx_json["entries"].values():
            assert item["sidecar_ext"] == ".mtp"

        # Reload with matching sidecar_ext=".mtp" hits cleanly.
        cc_mtp2 = q4.CartridgeCache(d, 400, "ckpt", 256, has_draft=True, min_tokens=16, sidecar_ext=".mtp")
        assert cc_mtp2.has_exact(t1)

        # Orphan .nkv.mtp and .nkv.mtp.tmp are swept cleanly while live entry survives.
        orphan = d / "deadbeef.nkv.mtp"
        orphan_tmp = d / "deadbeef.nkv.mtp.tmp"
        orphan.write_bytes(b"x")
        orphan_tmp.write_bytes(b"y")
        cc_mtp3 = q4.CartridgeCache(d, 400, "ckpt", 256, has_draft=True, min_tokens=16, sidecar_ext=".mtp")
        assert not orphan.exists() and not orphan_tmp.exists() and cc_mtp3.has_exact(t1)

        # Non-collision check directly inside an active .mtp cache when an entry carries .df2 / "".
        _, p2 = cc_mtp3.path_for(t2)
        p2.write_bytes(b"b" * 100)
        Path(str(p2) + ".mtp").write_bytes(b"n" * 60)
        cc_mtp3.register(t2, p2)
        k2 = cc_mtp3.key_for(t2)
        cc_mtp3.entries[k2]["sidecar_ext"] = ".df2"
        assert not cc_mtp3.has_exact(t2)
        hit_t1 = cc_mtp3.find_best_prefix(t2 + [1])
        assert hit_t1 is not None and hit_t1["tokens"] == t1
        cc_mtp3.entries[k2]["sidecar_ext"] = ""
        assert not cc_mtp3.has_exact(t2)
        cc_mtp3.entries[k2]["sidecar_ext"] = ".mtp"
        assert cc_mtp3.has_exact(t2)

        # Eviction removes both .nkv and .nkv.mtp (and .tmp variants).
        _, p3 = cc_mtp3.path_for(t3)
        p3.write_bytes(b"c" * 200)
        Path(str(p3) + ".mtp").write_bytes(b"p" * 100)
        Path(str(p1) + ".mtp.tmp").write_bytes(b"t")
        cc_mtp3.register(t3, p3)
        assert not p1.exists() and not Path(str(p1) + ".mtp").exists() and not Path(str(p1) + ".mtp.tmp").exists()
        assert cc_mtp3.has_exact(t3)

        # Reload with has_draft=False or sidecar_ext=".df2" must NOT collide with ".mtp" entries.
        d_none = d / "nodraftdir"
        cc_seed = q4.CartridgeCache(d_none, 400, "ckpt", 256, has_draft=True, min_tokens=16, sidecar_ext=".mtp")
        _, pn = cc_seed.path_for(t1)
        pn.write_bytes(b"a" * 80)
        Path(str(pn) + ".mtp").write_bytes(b"m" * 40)
        cc_seed.register(t1, pn)
        assert cc_seed.has_exact(t1)
        cc_none = q4.CartridgeCache(d_none, 400, "ckpt", 256, has_draft=False, min_tokens=16, sidecar_ext=".mtp")
        assert not cc_none.has_exact(t1)
        assert cc_none.find_best_prefix(t1 + [999]) is None

        # Test .df2 separate dir doesn't collide with .mtp index.
        d2 = d / "df2dir"
        cc_df2 = q4.CartridgeCache(d2, 400, "ckpt", 256, has_draft=True, min_tokens=16, sidecar_ext=".df2")
        _, pd = cc_df2.path_for(t1)
        pd.write_bytes(b"d" * 60)
        Path(str(pd) + ".df2").write_bytes(b"f" * 40)
        cc_df2.register(t1, pd)
        assert cc_df2.has_exact(t1)
        cc_mtp_on_df2 = q4.CartridgeCache(d2, 400, "ckpt", 256, has_draft=True, min_tokens=16, sidecar_ext=".mtp")
        assert not cc_mtp_on_df2.has_exact(t1)

    print("SELF-TEST PASS: multi-turn splice/prefix-reuse (turns 1-3) + CartridgeCache .mtp put/hit/sweep/non-collision/evict")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path, nargs="?")
    ap.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[1] / "zig-out/bin/nano")
    ap.add_argument("--knobs", type=Path, default=None, help="knobs JSON preset (default: src/mega/presets/nemo-oq4e.json)")
    ap.add_argument("--mtp", action="store_true", help="pass --mtp through to nano session")
    ap.add_argument("--default-effort", default=DEFAULT_EFFORT, help="default reasoning_effort (aliases allowed)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--cache-dir", type=Path, default=None, help="directory for NANOKV01 prefix cartridges")
    ap.add_argument("--cache-max-gb", type=float, default=12.0)
    ap.add_argument("--cache-min-tokens", type=int, default=256)
    ap.add_argument("--self-test", action="store_true", help="run offline multi-turn splice and .mtp cache tests")
    args = ap.parse_args()
    if args.self_test:
        raise SystemExit(self_test())
    if args.checkpoint is None:
        ap.error("checkpoint is required unless --self-test is passed")
    cfg = json.loads((args.checkpoint / "config.json").read_text())
    txt = cfg.get("text_config", cfg)
    max_ctx, vocab_size = txt.get("max_position_embeddings", 1048576), txt.get("vocab_size", 262144)
    eos = cfg.get("eos_token_id", txt.get("eos_token_id", 2))
    eos = eos if isinstance(eos, list) else [eos]
    if not 0 < args.context <= max_ctx or not 0 < args.max_tokens < args.context: ap.error("invalid context or max-tokens")
    if not 0 <= args.port <= 65535 or not math.isfinite(args.timeout) or args.timeout <= 0: ap.error("invalid port or timeout")
    effort = proto.normalize_effort(args.default_effort)
    tokenizer = _TokenizerShim(args.checkpoint.resolve(), args.binary.resolve())
    cmd = native_command(args.binary.resolve(), args.checkpoint.resolve(), args.context,
                         knobs=args.knobs.resolve() if args.knobs else None, mtp=args.mtp)
    cc = q4.CartridgeCache(args.cache_dir, int(args.cache_max_gb * (1024 ** 3)), str(args.checkpoint.resolve()),
                           args.context, has_draft=args.mtp, min_tokens=args.cache_min_tokens, dtype="f32",
                           sidecar_ext=".mtp") if (args.cache_dir and args.cache_max_gb > 0) else None
    backend = NemoBackend(tokenizer, cmd, args.context, eos, vocab_size, args.max_tokens, args.timeout,
                          reasoning_effort=effort, cartridge_cache=cc)
    server = NemoAdapterServer((args.host, args.port), backend, os.environ.get("NANOATTENTION_API_KEY", "local"))
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, lambda *_: stopped.set())
    t = threading.Thread(target=server.serve_forever, daemon=True); t.start()
    print(json.dumps(dict(event="ready", streaming=True, host=args.host, port=server.server_port, model=MODEL_ID,
                          tokenizer=tokenizer.kind, mtp=args.mtp, default_effort=effort, context_length=args.context)), flush=True)
    try: stopped.wait()
    finally: backend.close(); server.shutdown(); server.server_close(); t.join(timeout=5)


if __name__ == "__main__":
    main()
