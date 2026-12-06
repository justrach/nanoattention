#!/usr/bin/env python3
"""True token-by-token streaming OpenAI loopback adapter for Qwen4-35B-A3B (+ DFlash2) on `bin/nano-m1`.

Wraps upstream `source/tools/qwen4_adapter.py` without modifying `source/`:
- Streams `delta.reasoning_content` and `delta.content` live over SSE as `bin/nano-m1` emits
  `{"id":..., "delta":<tok>, "eos":...}` lines (both raw decode and DFlash2 speculative decode).
- Buffers only once `<tool_call>` starts so structured `tool_calls` are validated identically
  to upstream `qwen4_tool_protocol.parse_completion`.
- Preserves exact multi-turn raw-byte KV/GDN/DFlash2 prefix cache reuse (`self.records`).
- Enables `TCP_NODELAY` on client sockets for zero-Nagle SSE latency over SSH tunnels.
"""
import argparse
import json
import math
import os
from pathlib import Path
import queue
import signal
import socket
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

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


class StreamingQwen4Backend(qa.Qwen4Backend):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("worker_factory", StreamingNativeSession)
        super().__init__(*args, **kwargs)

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

            prefill_seconds, decode_seconds = 0.0, 0.0
            before = plan["reused"]
            suffix = plan["suffix"]
            response = None
            generated = []
            for start in range(0, len(suffix), base.NATIVE_CHUNK):
                if plan["epoch"] != self.epoch or self.closed:
                    raise AdapterError("request cancelled", 499)
                chunk = suffix[start:start + base.NATIVE_CHUNK]
                final = start + len(chunk) == len(suffix)
                self.sequence += 1
                req = dict(
                    id=self.sequence,
                    tokens=chunk,
                    max_tokens=plan["budget"] if final else 0,
                    reset=plan["reset"] and start == 0,
                    return_logits=False,
                    stream=final and plan["budget"] > 0,
                )
                if req["stream"]:
                    response = self.worker.request_stream(req, on_delta=on_delta)
                else:
                    response = self.worker.request(req)
                generated = self._check_native(response, req, before)
                before = response["cache_after"]
                prefill_seconds += response["prefill_seconds"]
                decode_seconds += response["decode_seconds"]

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
            if (
                response["eos"]
                and raw.endswith(IM_END)
                and list(self.tokenizer.encode(raw, add_special_tokens=False)) == generated
            ):
                self.records.append(dict(
                    index=len(plan["reordered_messages"]),
                    prefix=base.fingerprint(plan["reordered_messages"]),
                    signature=base.assistant_signature(normalized),
                    raw=raw,
                    reasoning=parsed["reasoning_content"],
                    effort=plan["effort"],
                    thinking_prefilled=plan["thinking_prefilled"],
                ))
                self.records = self.records[-256:]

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
                prefill_tokens=len(suffix),
                generated_tokens=len(visible_ids),
                committed_tokens=len(generated),
                eos=response["eos"],
                prefill_seconds=prefill_seconds,
                decode_seconds=decode_seconds,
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
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--record", type=Path)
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
    backend = StreamingQwen4Backend(
        tokenizer, command, args.context, eos, vocab_size, args.max_tokens, args.timeout,
        reasoning_effort=args.reasoning_effort, record=args.record,
    )
    server = StreamingQwen4AdapterServer(("127.0.0.1", args.port), backend, os.environ.get("NANOATTENTION_API_KEY", "local"))
    stopped = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *unused: stopped.set())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(json.dumps(dict(
        event="ready",
        streaming=True,
        host="127.0.0.1",
        port=server.server_port,
        model=base.MODEL_ID,
        context_length=args.context,
        draft=str(draft_dir) if draft_dir else None,
        reasoning_effort=args.reasoning_effort,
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
