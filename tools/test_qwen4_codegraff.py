"""CPU-only tests for Qwen4's tool protocol and Codegraff loopback adapter (stdlib only)."""
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codegraff_adapter as base  # noqa: E402
import qwen4_adapter  # noqa: E402
import qwen4_tool_protocol as protocol  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "include_meta": {"type": "boolean"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                },
                "required": ["path", "old", "new"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pwd",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
]


class Qwen4ProtocolTests(unittest.TestCase):
    def test_prefilled_thinking_and_xml_tool_call(self):
        text = (
            "Check clamp.py first.</think>\n"
            "<tool_call>\n<function=read_file>\n"
            "<parameter=path>\nclamp.py\n</parameter>\n"
            "<parameter=start_line>\n1\n</parameter>\n"
            "<parameter=include_meta>\ntrue\n</parameter>\n"
            "</function>\n</tool_call><|im_end|>"
        )
        out = protocol.parse_completion(text, TOOLS, stopped=True, thinking_prefilled=True)
        self.assertEqual(out["finish_reason"], "tool_calls")
        self.assertEqual(out["reasoning_content"], "Check clamp.py first.")
        self.assertEqual(out["invalid_calls"], [])
        self.assertEqual(len(out["tool_calls"]), 1)
        call = out["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "read_file")
        self.assertEqual(
            json.loads(call["function"]["arguments"]),
            {"path": "clamp.py", "start_line": 1, "include_meta": True},
        )

    def test_multiline_parameter_preserves_internal_newlines_and_trailing_blank(self):
        text = (
            "</think><tool_call>\n<function=edit_file>\n"
            "<parameter=path>\nclamp.py\n</parameter>\n"
            "<parameter=old>\nline1\nline2\n</parameter>\n"
            "<parameter=new>\nline1\n\nline3\n\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        out = protocol.parse_completion(text, TOOLS, stopped=True, thinking_prefilled=True)
        self.assertEqual(out["finish_reason"], "tool_calls")
        args = json.loads(out["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["old"], "line1\nline2")
        self.assertEqual(args["new"], "line1\n\nline3\n")

    def test_thinking_prefilled_false_and_zero_arg_function(self):
        text = "Done.<tool_call>\n<function=pwd>\n</function>\n</tool_call>"
        out = protocol.parse_completion(text, TOOLS, stopped=True, thinking_prefilled=False)
        self.assertEqual(out["finish_reason"], "tool_calls")
        self.assertEqual(out["content"], "Done.")
        self.assertEqual(out["reasoning_content"], "")
        self.assertEqual(out["tool_calls"][0]["function"]["name"], "pwd")
        self.assertEqual(json.loads(out["tool_calls"][0]["function"]["arguments"]), {})

    def test_multiple_calls_and_json_fallback(self):
        text = (
            "plan</think>"
            "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
            "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"b.py\",\"start_line\":3}}</tool_call>"
        )
        out = protocol.parse_completion(text, TOOLS, stopped=True, thinking_prefilled=True)
        self.assertEqual(out["finish_reason"], "tool_calls")
        self.assertEqual([c["id"] for c in out["tool_calls"]], ["call_0", "call_1"])
        self.assertEqual(
            [json.loads(c["function"]["arguments"])["path"] for c in out["tool_calls"]],
            ["a.py", "b.py"],
        )

    def test_length_cutoff_never_emits_calls(self):
        text = "step1</think><tool_call>\n<function=pwd>\n</function>\n</tool_call>"
        out = protocol.parse_completion(text, TOOLS, stopped=False, thinking_prefilled=True)
        self.assertEqual(out["finish_reason"], "length")
        self.assertEqual(out["tool_calls"], [])
        self.assertEqual(out["reasoning_content"], "step1")

        unclosed_think = protocol.parse_completion("partial thought", TOOLS, stopped=False, thinking_prefilled=True)
        self.assertEqual(unclosed_think["finish_reason"], "length")
        self.assertEqual(unclosed_think["tool_calls"], [])
        self.assertEqual(unclosed_think["reasoning_content"], "partial thought")

    def test_invalid_calls_fallback_to_stop_with_diagnostics(self):
        bad_cases = [
            "ok</think><tool_call>\n<function=unknown_fn>\n</function>\n</tool_call>",
            "ok</think><tool_call>\n<function=read_file>\n<parameter=start_line>\n0\n</parameter>\n</function>\n</tool_call>",
            "ok</think><tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=path>\nb.py\n</parameter>\n</function>\n</tool_call>",
            "ok</think><tool_call>\n<function=pwd>\n</function>",
            "unclosed thought only",
            "ok</think><tool_call>{\"name\":\"pwd\",\"arguments\":{\"name\":\"pwd\",\"x\":1}}</tool_call>",
        ]
        for raw in bad_cases:
            out = protocol.parse_completion(raw, TOOLS, stopped=True, thinking_prefilled=True)
            self.assertEqual(out["tool_calls"], [], raw)
            self.assertEqual(out["finish_reason"], "stop", raw)
            self.assertTrue(out["invalid_calls"], raw)


class Qwen4CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, tools, reasoning_effort="low"):
        assert tokenize is False
        parts = ["<|im_start|>system\neffort={}|tools={}<|im_end|>\n".format(reasoning_effort, len(tools or []))]
        for m in messages:
            role = m["role"]
            if role == "assistant":
                parts.append("<|im_start|>assistant\n<think></think>{}<|im_end|>\n".format(m.get("content", "")))
            elif role == "tool":
                parts.append("<|im_start|>tool\n{}\n<|im_end|>\n".format(m.get("content", "")))
            else:
                parts.append("<|im_start|>{}\n{}<|im_end|>\n".format(role, m.get("content", "")))
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>")
            if reasoning_effort == "off":
                parts.append("</think>")
        return "".join(parts)


class FakeQwen4Worker:
    instances = []
    replies = []

    def __init__(self, command, timeout=0):
        self.requests = []
        self.position = 0
        FakeQwen4Worker.instances.append(self)

    def __enter__(self):
        return self

    def request(self, payload):
        self.requests.append(payload)
        if payload["id"] == 0:
            return dict(tokens=[1], eos=False)
        reply = FakeQwen4Worker.replies.pop(0)
        before = 0 if payload["reset"] else self.position
        self.position = before + len(payload["tokens"]) + len(reply)
        return dict(
            id=payload["id"],
            tokens=reply,
            eos=reply[-1] == 3,
            cache_before=before,
            cache_after=self.position,
            prefill_tokens=len(payload["tokens"]),
            decode_forward_tokens=len(reply),
            reused_prefix_tokens=before,
            prefill_seconds=0.1,
            decode_seconds=0.2,
            kv_allocated_bytes=1024,
            kv_valid_bytes=512,
            kv_storage="fp32",
            speculative_batches=3,
            speculative_proposed=24,
            speculative_accepted=14,
        )

    def close(self, graceful=False):
        pass


class Qwen4AdapterTests(unittest.TestCase):
    def test_validate_aliases_and_effort(self):
        msg = [{"role": "user", "content": "hi"}]
        for alias in ("flint", "qwen4", "qwen4-35b-a3b"):
            _, _, _, effort = qwen4_adapter.validate_qwen4_options({"model": alias, "messages": msg}, 4096)
            self.assertEqual(effort, "low")
        _, _, _, effort = qwen4_adapter.validate_qwen4_options(
            {"model": "qwen4", "messages": msg, "reasoning_effort": "off"}, 4096
        )
        self.assertEqual(effort, "off")
        with self.assertRaises(base.AdapterError):
            qwen4_adapter.validate_qwen4_options({"model": "other", "messages": msg}, 4096)
        with self.assertRaises(base.AdapterError):
            qwen4_adapter.validate_qwen4_options(
                {"model": "flint", "messages": msg, "reasoning_effort": "invalid"}, 4096
            )

    def test_reorder_tool_messages(self):
        msgs = [
            {"role": "user", "content": "read both"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c0", "type": "function", "function": {"name": "read_file", "arguments": {"path": "a"}}},
                    {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "b"}}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "B"},
            {"role": "tool", "tool_call_id": "c0", "content": "A"},
        ]
        reordered = qwen4_adapter.reorder_tool_messages(msgs)
        self.assertEqual([m["tool_call_id"] for m in reordered[2:]], ["c0", "c1"])

        unresolved = [
            msgs[0],
            msgs[1],
            {"role": "tool", "tool_call_id": "missing", "content": "B"},
            {"role": "tool", "tool_call_id": "c0", "content": "A"},
        ]
        kept = qwen4_adapter.reorder_tool_messages(unresolved)
        self.assertEqual([m["tool_call_id"] for m in kept[2:]], ["missing", "c0"])

    def test_multiturn_splice_and_effort_modes(self):
        FakeQwen4Worker.instances = []
        raw_t1 = "thought</think>\n<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
        # Simulate token-level <|im_end|> EOS token (248046) across multiple turns:
        class TokWithEos(Qwen4CharTokenizer):
            def encode(self, text, add_special_tokens=False):
                out = []
                i = 0
                marker = "<|im_end|>"
                while i < len(text):
                    if text.startswith(marker, i):
                        out.append(248046)
                        i += len(marker)
                    else:
                        out.append(ord(text[i]))
                        i += 1
                return out

            def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
                return "".join("<|im_end|>" if t == 248046 else chr(t) for t in ids)

        class Worker248(FakeQwen4Worker):
            def request(self, payload):
                resp = super().request(payload)
                if payload["id"] != 0:
                    toks = resp["tokens"]
                    resp["eos"] = bool(toks and toks[-1] == 248046)
                return resp

        tok = TokWithEos()
        gen_turn1 = tok.encode(raw_t1 + "<|im_end|>")
        gen_turn2 = tok.encode("done</think>Fixed it.<|im_end|>")
        FakeQwen4Worker.replies = [gen_turn1, gen_turn2]
        backend = qwen4_adapter.Qwen4Backend(
            tok, ["nano"], 32768, [248046, 248044], 1 << 20, 4096, 10,
            worker_factory=Worker248, reasoning_effort="low", warm_tokens=16,
        )
        user = {"role": "user", "content": "fix a.py"}
        r1 = backend.complete({"model": "qwen4", "messages": [user], "tools": TOOLS})
        self.assertEqual(r1["nanoattention"]["speculative_batches"], 3)
        self.assertTrue(Worker248.instances[0].requests[1]["reset"])
        m1 = r1["choices"][0]["message"]
        history = [
            user,
            {"role": "assistant", "content": m1["content"], "tool_calls": m1["tool_calls"], "reasoning_content": m1["reasoning_content"]},
            {"role": "tool", "tool_call_id": m1["tool_calls"][0]["id"], "content": "ok"},
        ]
        r2 = backend.complete({"model": "flint", "messages": history, "tools": TOOLS})
        self.assertEqual(r2["choices"][0]["message"]["content"], "Fixed it.")
        req2 = Worker248.instances[0].requests[2]
        self.assertFalse(req2["reset"])
        self.assertGreater(r2["nanoattention"]["reused_prefix_tokens"], 0)
        self.assertEqual(r2["nanoattention"]["reused_prefix_tokens"], len(backend.records[-2 if len(backend.records) > 1 else 0]["raw"]) * 0 + len(tok.encode(tok.apply_chat_template([user], False, True, TOOLS, "low"))) + len(gen_turn1))
        self.assertEqual(tok.decode(req2["tokens"]), "\n<|im_start|>tool\nok\n<|im_end|>\n<|im_start|>assistant\n<think>")

        # Also check effort="off"
        FakeQwen4Worker.instances = []
        FakeQwen4Worker.replies = [tok.encode("Fast reply<|im_end|>"), tok.encode("Next<|im_end|>")]
        b_off = qwen4_adapter.Qwen4Backend(
            tok, ["nano"], 32768, [248046], 1 << 20, 4096, 10,
            worker_factory=Worker248, reasoning_effort="off", warm_tokens=0,
        )
        o1 = b_off.complete({"model": "qwen4-35b-a3b", "messages": [user]})
        self.assertEqual(o1["choices"][0]["message"]["content"], "Fast reply")
        o2 = b_off.complete({"model": "qwen4-35b-a3b", "messages": [user, o1["choices"][0]["message"], {"role": "user", "content": "again"}]})
        self.assertGreater(o2["nanoattention"]["reused_prefix_tokens"], 0)

    def test_detect_draft_and_native_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "qwen4-35b-a3b-mlx-4bit"
            draft = root / "qwen4-35b-a3b-dflash2"
            ckpt.mkdir()
            draft.mkdir()
            (draft / "config.json").write_text(json.dumps({"target_layer_ids": [19, 23, 27, 31, 35]}))
            self.assertEqual(qwen4_adapter.detect_draft_dir(ckpt), draft.resolve())
            cmd = qwen4_adapter.native_command(root / "nano", ckpt, 32768, draft=draft)
            self.assertIn("--draft", cmd)
            self.assertTrue(any(p.endswith("qwen4.json") for p in cmd))

    def test_remaining_context_clamping_and_overflow(self):
        tok = Qwen4CharTokenizer()
        backend = qwen4_adapter.Qwen4Backend(
            tok, ["nano"], 160, [3], 1 << 20, 64, 10,
            worker_factory=FakeQwen4Worker, reasoning_effort="off", warm_tokens=0,
        )
        # Prompt is 133 chars -> remaining is 27 (< requested 64): should clamp instead of 400.
        plan = backend.prepare({"model": "qwen4", "messages": [{"role": "user", "content": "a" * 20}], "max_tokens": 64})
        self.assertEqual(plan["budget"], 160 - len(plan["ids"]))
        self.assertGreater(plan["budget"], 0)
        # Prompt >= context (160) -> 400 context_length_exceeded.
        with self.assertRaises(base.AdapterError) as ctx:
            backend.prepare({"model": "qwen4", "messages": [{"role": "user", "content": "a" * 60}], "max_tokens": 16})
        self.assertEqual(ctx.exception.status, 400)
        self.assertIn("context_length_exceeded", str(ctx.exception))

    def test_openai_sampling_stop_and_nullable_fields(self):
        FakeQwen4Worker.instances = []
        tok = Qwen4CharTokenizer()
        reply = tok.encode("hello world END trailing") + [3]
        FakeQwen4Worker.replies = [reply, list(reply)]
        backend = qwen4_adapter.Qwen4Backend(
            tok, ["nano"], 4096, [3], 1 << 20, 256, 10,
            worker_factory=FakeQwen4Worker, reasoning_effort="off", warm_tokens=0,
        )
        payload = {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.7,
            "frequency_penalty": 0.5,
            "presence_penalty": 0.2,
            "stop": ["END", "STOP"],
            "stream_options": None,
            "response_format": None,
            "tool_choice": None,
            "parallel_tool_calls": None,
            "n": None,
            "max_completion_tokens": None,
        }
        res = backend.complete(payload)
        self.assertEqual(res["choices"][0]["message"]["content"], "hello world ")
        self.assertEqual(res["choices"][0]["finish_reason"], "stop")
        self.assertEqual(res["nanoattention"]["sampling"], "sampled")
        sent = FakeQwen4Worker.instances[0].requests[0]
        self.assertEqual(sent["frequency_penalty"], 0.5)
        self.assertEqual(sent["presence_penalty"], 0.2)
        # Stop-truncated turns must not poison splice records.
        self.assertEqual(backend.records, [])

        # Verify streaming splitter also holds back & trims at stop sequence.
        splitter = qwen4_adapter.IncrementalQwen4Splitter(tok, False, stop_sequences=("END",))
        emitted = []
        for t in reply[:-1]:
            for field, text in splitter.feed_token(t, False):
                emitted.append((field, text))
        self.assertEqual("".join(t for _, t in emitted), "hello world ")

    def test_persistent_records_across_restart(self):
        class TokWithEos(Qwen4CharTokenizer):
            def encode(self, text, add_special_tokens=False):
                out, i, marker = [], 0, "<|im_end|>"
                while i < len(text):
                    if text.startswith(marker, i):
                        out.append(248046)
                        i += len(marker)
                    else:
                        out.append(ord(text[i]))
                        i += 1
                return out

            def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
                return "".join("<|im_end|>" if t == 248046 else chr(t) for t in ids)

        class Worker248(FakeQwen4Worker):
            def request(self, payload):
                resp = super().request(payload)
                if payload["id"] != 0:
                    resp["eos"] = bool(resp["tokens"] and resp["tokens"][-1] == 248046)
                return resp

        tok = TokWithEos()
        with tempfile.TemporaryDirectory() as tmp:
            cc1 = qwen4_adapter.CartridgeCache(tmp, 1024 * 1024, "ckpt-1", 4096, False)
            FakeQwen4Worker.instances = []
            FakeQwen4Worker.replies = [tok.encode("reply<|im_end|>")]
            b1 = qwen4_adapter.Qwen4Backend(
                tok, ["nano"], 4096, [248046], 1 << 20, 256, 10,
                worker_factory=Worker248, reasoning_effort="off", warm_tokens=0, cartridge_cache=cc1,
            )
            b1.complete({"model": "qwen4", "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(len(b1.records), 1)
            self.assertTrue((Path(tmp) / "records.json").is_file())

            # Simulate restart with a brand new backend pointing at the same cache_dir.
            cc2 = qwen4_adapter.CartridgeCache(tmp, 1024 * 1024, "ckpt-1", 4096, False)
            b2 = qwen4_adapter.Qwen4Backend(
                tok, ["nano"], 4096, [248046], 1 << 20, 256, 10,
                worker_factory=Worker248, reasoning_effort="off", warm_tokens=0, cartridge_cache=cc2,
            )
            self.assertEqual(len(b2.records), 1)
            self.assertEqual(b2.records[0]["token_ids"], tok.encode("reply<|im_end|>"))

    def test_fifo_queue_order_and_disconnect(self):
        tok = Qwen4CharTokenizer()
        backend = qwen4_adapter.Qwen4Backend(
            tok, ["nano"], 4096, [3], 1 << 20, 256, 5,
            worker_factory=FakeQwen4Worker, reasoning_effort="off", warm_tokens=0,
        )
        t0 = backend.acquire_turn()
        order = []
        ready1 = threading.Event()
        ready2 = threading.Event()

        def waiter(name, ready_ev):
            ready_ev.set()
            t = backend.acquire_turn(timeout=5)
            order.append(name)
            backend.release_turn(t)

        th1 = threading.Thread(target=waiter, args=("first", ready1))
        th2 = threading.Thread(target=waiter, args=("second", ready2))
        th1.start()
        ready1.wait(timeout=2)
        time.sleep(0.05)
        th2.start()
        ready2.wait(timeout=2)
        time.sleep(0.05)

        # Disconnected waiter drops out without starving first/second.
        with self.assertRaises(ConnectionResetError):
            backend.acquire_turn(timeout=5, is_disconnected=lambda: True)

        backend.release_turn(t0)
        th1.join(timeout=3)
        th2.join(timeout=3)
        self.assertEqual(order, ["first", "second"])

    def test_soft_cancel_and_stop_early_cancel_keep_worker_alive(self):
        class StreamingCancelWorker(FakeQwen4Worker):
            def __init__(self, command, timeout=0):
                super().__init__(command, timeout)
                self.cancel_calls = 0

            def cancel(self):
                self.cancel_calls += 1
                return True

            def request_stream(self, payload, on_delta=None):
                self.requests.append(payload)
                full_reply = type(self).replies.pop(0)
                before = 0 if payload["reset"] else self.position
                emitted = []
                cancelled = False
                for tok in full_reply:
                    if self.cancel_calls > 0:
                        cancelled = True
                        break
                    emitted.append(tok)
                    if on_delta is not None:
                        on_delta(tok, tok == 3)
                self.position = before + len(payload["tokens"]) + len(emitted)
                return dict(
                    id=payload["id"],
                    tokens=emitted,
                    eos=bool(emitted and emitted[-1] == 3),
                    cancelled=cancelled,
                    cache_before=before,
                    cache_after=self.position,
                    prefill_tokens=len(payload["tokens"]),
                    decode_forward_tokens=len(emitted),
                    reused_prefix_tokens=before,
                    prefill_seconds=0.05,
                    decode_seconds=0.05,
                    kv_allocated_bytes=1024,
                    kv_valid_bytes=512,
                    kv_storage="fp32",
                )

        tok = Qwen4CharTokenizer()
        # 1) Non-streaming stop sequence triggers worker.cancel() early without restarting worker.
        FakeQwen4Worker.instances = []
        long_tail = tok.encode("hello END" + "x" * 200) + [3]
        StreamingCancelWorker.replies = [long_tail, tok.encode("abcdef") + [3]]
        backend = qwen4_adapter.Qwen4Backend(
            tok, ["nano"], 4096, [3], 1 << 20, 256, 10,
            worker_factory=StreamingCancelWorker, reasoning_effort="off", warm_tokens=0,
        )
        res = backend.complete({
            "model": "qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["END"],
        })
        w = FakeQwen4Worker.instances[0]
        self.assertEqual(res["choices"][0]["message"]["content"], "hello ")
        self.assertEqual(res["choices"][0]["finish_reason"], "stop")
        self.assertEqual(w.cancel_calls, 1)
        self.assertEqual(backend.worker_starts, 1)
        self.assertLess(len(backend.cached_ids), len(tok.encode(tok.apply_chat_template([{"role": "user", "content": "hi"}], False, True, [], "off"))) + 20)

        # 2) Client soft_cancel stops mid-stream and keeps the exact same worker alive.
        w.cancel_calls = 0
        plan = backend.prepare({"model": "qwen4", "messages": [{"role": "user", "content": "hi2"}]})
        seen_chunks = []

        def on_ev(ev):
            seen_chunks.append(ev)
            if len(seen_chunks) == 3:
                backend.soft_cancel(plan)

        out = backend.execute_stream(plan, on_ev)
        self.assertIsNone(out)
        self.assertEqual(w.cancel_calls, 1)
        self.assertIs(backend.worker, w)
        self.assertEqual(backend.worker_starts, 1)
        self.assertEqual(backend.failures, 0)
        self.assertFalse(backend.needs_reset)

    def test_length_truncated_reasoning_trailing_newline_reuses_prefix(self):
        class TrimmingTokenizer(Qwen4CharTokenizer):
            def apply_chat_template(self, messages, tokenize, add_generation_prompt, tools, reasoning_effort="low"):
                assert tokenize is False
                parts = ["<|im_start|>system\neffort={}|tools={}<|im_end|>\n".format(reasoning_effort, len(tools or []))]
                for m in messages:
                    role = m["role"]
                    if role == "assistant":
                        r = (m.get("reasoning_content") or "").strip()
                        c = (m.get("content") or "").strip()
                        parts.append("<|im_start|>assistant\n<think>{}</think>{}<|im_end|>\n".format(r, c))
                    elif role == "tool":
                        parts.append("<|im_start|>tool\n{}\n<|im_end|>\n".format(m.get("content", "")))
                    else:
                        parts.append("<|im_start|>{}\n{}<|im_end|>\n".format(role, m.get("content", "")))
                if add_generation_prompt:
                    parts.append("<|im_start|>assistant\n<think>")
                    if reasoning_effort == "off":
                        parts.append("</think>")
                return "".join(parts)

        tok = TrimmingTokenizer()
        FakeQwen4Worker.instances = []
        reply1 = tok.encode("plan step 1\n")  # no EOS -> length truncation inside <think> ending in '\n'
        reply2 = tok.encode("</think>done<|im_end|>") + [3]
        FakeQwen4Worker.replies = [reply1, reply2]
        backend = qwen4_adapter.Qwen4Backend(
            tok, ["nano"], 4096, [3], 1 << 20, 256, 10,
            worker_factory=FakeQwen4Worker, reasoning_effort="low", warm_tokens=0,
        )
        m1 = [{"role": "user", "content": "step1"}]
        res1 = backend.complete({"model": "qwen4", "messages": m1, "reasoning_effort": "low", "max_tokens": len(reply1)})
        self.assertEqual(res1["choices"][0]["finish_reason"], "length")
        msg1 = res1["choices"][0]["message"]
        self.assertEqual(msg1["reasoning_content"], "plan step 1\n")

        w = FakeQwen4Worker.instances[0]
        turn1_prompt_len = len(w.requests[0]["tokens"])

        m2 = m1 + [
            {"role": "assistant", "content": msg1.get("content") or "", "reasoning_content": msg1["reasoning_content"]},
            {"role": "user", "content": "step2"},
        ]
        res2 = backend.complete({"model": "qwen4", "messages": m2, "reasoning_effort": "low", "max_tokens": 64})
        self.assertEqual(res2["nanoattention"]["cache_reset"], False)
        self.assertEqual(res2["nanoattention"]["reused_prefix_tokens"], turn1_prompt_len + len(reply1))
        self.assertEqual(backend.worker_starts, 1)
        self.assertEqual(res2["choices"][0]["message"]["content"], "done")
        close_toks = tok.encode("</think><|im_end|>")
        self.assertEqual(w.requests[1]["tokens"][:len(close_toks)], close_toks)


    def test_incremental_tool_call_streaming_exact_parity_and_splice(self):
        class TokWithEos(Qwen4CharTokenizer):
            def encode(self, text, add_special_tokens=False):
                out, i, marker = [], 0, "<|im_end|>"
                while i < len(text):
                    if text.startswith(marker, i):
                        out.append(248046)
                        i += len(marker)
                    else:
                        out.append(ord(text[i]))
                        i += 1
                return out

            def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
                return "".join("<|im_end|>" if t == 248046 else chr(t) for t in ids)

        class StreamingWorker(FakeQwen4Worker):
            def request_stream(self, payload, on_delta=None):
                self.requests.append(payload)
                full_reply = type(self).replies.pop(0)
                before = 0 if payload["reset"] else self.position
                for tok in full_reply:
                    if on_delta is not None:
                        on_delta(tok, tok == 248046)
                self.position = before + len(payload["tokens"]) + len(full_reply)
                return dict(
                    id=payload["id"],
                    tokens=list(full_reply),
                    eos=bool(full_reply and full_reply[-1] == 248046),
                    cancelled=False,
                    cache_before=before,
                    cache_after=self.position,
                    prefill_tokens=len(payload["tokens"]),
                    decode_forward_tokens=len(full_reply),
                    reused_prefix_tokens=before,
                    prefill_seconds=0.05,
                    decode_seconds=0.05,
                    kv_allocated_bytes=1024,
                    kv_valid_bytes=512,
                    kv_storage="fp32",
                )

        def reassemble_stream(events):
            reasoning, content = [], []
            calls = {}
            finish = None
            tool_delta_chunks = 0
            for kind, item in events:
                if kind != "chunk":
                    continue
                choices = item.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                delta = choice.get("delta") or {}
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                if delta.get("content"):
                    content.append(delta["content"])
                for tc in delta.get("tool_calls") or []:
                    tool_delta_chunks += 1
                    idx = tc["index"]
                    cur = calls.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        cur["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        cur["function"]["name"] = fn["name"]
                    if fn.get("arguments"):
                        cur["function"]["arguments"] += fn["arguments"]
            ordered = [calls[i] for i in sorted(calls)]
            return "".join(reasoning), "".join(content), ordered, finish, tool_delta_chunks

        tok = TokWithEos()
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                            "start_line": {"type": "integer", "minimum": 1},
                            "dry_run": {"type": "boolean"},
                            "nullable_limit": {"type": ["integer", "null"]},
                            "tags": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "pwd",
                    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
                },
            },
        ]

        # 1) Pure tool-call turn (no thinking, no content): streams string params token-by-token
        #    and matches byte-for-byte with parse_completion + allows turn-2 prefix-cache splice!
        reply1 = (
            "<tool_call>\n<function=edit_file>\n"
            "<parameter=path>\nsrc/app.py\n</parameter>\n"
            "<parameter=content>\nline1 \"quoted\"\\path\n<tag>not_close\n\n</parameter>\n"
            "<parameter=start_line>\n42\n</parameter>\n"
            "<parameter=dry_run>\ntrue\n</parameter>\n"
            "<parameter=nullable_limit>\nnull\n</parameter>\n"
            "<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        reply2 = "All set."
        FakeQwen4Worker.instances = []
        StreamingWorker.replies = [
            tok.encode(reply1 + "<|im_end|>"),
            tok.encode(reply2 + "<|im_end|>"),
        ]
        backend = qwen4_adapter.Qwen4Backend(
            tok, ["nano"], 4096, [248046], 1 << 20, 1024, 10,
            worker_factory=StreamingWorker, reasoning_effort="off", warm_tokens=0,
        )
        req1 = {"model": "qwen4", "messages": [{"role": "user", "content": "edit"}], "tools": tools, "stream": True}
        plan1 = backend.prepare(req1)
        events1 = []
        res1 = backend.execute_stream(plan1, events1.append)
        r1, c1, calls1, fin1, n_deltas1 = reassemble_stream(events1)
        self.assertEqual(fin1, "tool_calls")
        self.assertEqual(r1, "")
        self.assertEqual(c1, "")
        # Multiple incremental deltas must have arrived (not one buffered blob).
        self.assertGreater(n_deltas1, 10)
        self.assertEqual(len(calls1), 1)
        expected_call1 = res1["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(calls1[0]["id"], expected_call1["id"])
        self.assertEqual(calls1[0]["function"]["name"], "edit_file")
        self.assertEqual(calls1[0]["function"]["arguments"], expected_call1["function"]["arguments"])
        self.assertEqual(
            json.loads(calls1[0]["function"]["arguments"]),
            {
                "path": "src/app.py",
                "content": 'line1 "quoted"\\path\n<tag>not_close\n',
                "start_line": 42,
                "dry_run": True,
                "nullable_limit": None,
                "tags": ["a", "b"],
            },
        )

        # Turn 2 replays the streamed tool call + tool result: must hit GPU prefix cache (reset=False)!
        req2 = {
            "model": "qwen4",
            "messages": [
                {"role": "user", "content": "edit"},
                {"role": "assistant", "content": "", "tool_calls": calls1},
                {"role": "tool", "tool_call_id": calls1[0]["id"], "content": "ok"},
            ],
            "tools": tools,
            "stream": True,
        }
        plan2 = backend.prepare(req2)
        self.assertFalse(plan2["reset"])
        self.assertGreater(plan2["reused"], 0)
        events2 = []
        backend.execute_stream(plan2, events2.append)
        _, c2, calls2, fin2, _ = reassemble_stream(events2)
        self.assertEqual(c2, "All set.")
        self.assertEqual(calls2, [])
        self.assertEqual(fin2, "stop")

        # 2) Parallel tool calls (0-arg XML + JSON fallback) + thinking + whitespace
        reply3 = (
            "plan</think>Running:"
            "<tool_call>\n<function=pwd>\n</function>\n</tool_call>\n"
            "<tool_call>{\"name\": \"edit_file\", \"arguments\": {\"path\": \"b.py\", \"content\": \"x\"}}</tool_call>"
        )
        StreamingWorker.replies = [tok.encode(reply3 + "<|im_end|>")]
        b_par = qwen4_adapter.Qwen4Backend(
            tok, ["nano"], 4096, [248046], 1 << 20, 1024, 10,
            worker_factory=StreamingWorker, reasoning_effort="low", warm_tokens=0,
        )
        ev3 = []
        res3 = b_par.execute_stream(
            b_par.prepare({"model": "qwen4", "messages": [{"role": "user", "content": "both"}], "tools": tools, "stream": True}),
            ev3.append,
        )
        r3, c3, calls3, fin3, _ = reassemble_stream(ev3)
        self.assertEqual(r3, "plan")
        self.assertEqual(c3, "Running:\n")
        self.assertEqual(fin3, "tool_calls")
        self.assertEqual(calls3, res3["choices"][0]["message"]["tool_calls"])
        self.assertEqual([c["function"]["name"] for c in calls3], ["pwd", "edit_file"])
        self.assertEqual(json.loads(calls3[0]["function"]["arguments"]), {})

        # 3) Unknown function name must NOT stream a tool_call and must demote cleanly to content
        reply4 = "ok<tool_call>\n<function=nope>\n</function>\n</tool_call>"
        StreamingWorker.replies = [tok.encode(reply4 + "<|im_end|>")]
        b_bad = qwen4_adapter.Qwen4Backend(
            tok, ["nano"], 4096, [248046], 1 << 20, 1024, 10,
            worker_factory=StreamingWorker, reasoning_effort="off", warm_tokens=0,
        )
        ev4 = []
        b_bad.execute_stream(
            b_bad.prepare({"model": "qwen4", "messages": [{"role": "user", "content": "bad"}], "tools": tools, "stream": True}),
            ev4.append,
        )
        _, c4, calls4, fin4, n_deltas4 = reassemble_stream(ev4)
        self.assertEqual(n_deltas4, 0)
        self.assertEqual(calls4, [])
        self.assertEqual(fin4, "stop")
        self.assertIn("<function=nope>", c4)

        # 4) Truncated tool call (eos=False -> finish_reason=length) does not duplicate raw XML into content
        reply5 = "Working<tool_call>\n<function=edit_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\npartial body"
        StreamingWorker.replies = [tok.encode(reply5)]  # no EOS token [3]
        b_trunc = qwen4_adapter.Qwen4Backend(
            tok, ["nano"], 4096, [248046], 1 << 20, 1024, 10,
            worker_factory=StreamingWorker, reasoning_effort="off", warm_tokens=0,
        )
        ev5 = []
        b_trunc.execute_stream(
            b_trunc.prepare({"model": "qwen4", "messages": [{"role": "user", "content": "trunc"}], "tools": tools, "stream": True}),
            ev5.append,
        )
        _, c5, calls5, fin5, n_deltas5 = reassemble_stream(ev5)
        self.assertEqual(fin5, "length")
        self.assertEqual(c5, "Working")
        self.assertGreater(n_deltas5, 3)
        self.assertEqual(calls5[0]["function"]["name"], "edit_file")

    def test_incremental_string_param_edge_newlines_exhaustive(self):
        tok = Qwen4CharTokenizer()
        tools = [{
            "type": "function",
            "function": {
                "name": "echo",
                "parameters": {"type": "object", "properties": {"s": {"type": "string"}}, "required": ["s"]},
            },
        }]
        edge_values = [
            "",
            "\n",
            "\n\n",
            "\r\n",
            "\r\n\r\n",
            "\r",
            "\ra",
            "\r\r\n",
            "\na\n",
            "\na\n\n",
            "\r\nabc\r\n",
            "a\r\n\r\n",
            "\n</para_not_close>\n",
            "quote\"slash\\tab\t",
        ]
        for raw in edge_values:
            text = "<tool_call>\n<function=echo>\n<parameter=s>" + raw + "</parameter>\n</function>\n</tool_call>"
            expected = protocol.parse_completion(text, tools, stopped=True, thinking_prefilled=False)
            self.assertEqual(len(expected["tool_calls"]), 1, repr(raw))
            expected_args = expected["tool_calls"][0]["function"]["arguments"]

            # Test both 1-char token streaming and whole-string streaming.
            for mode in ("char", "chunked"):
                splitter = qwen4_adapter.IncrementalQwen4Splitter(
                    tok, False, tools=tools, call_id_prefix="call_t_"
                )
                arg_parts = []
                if mode == "char":
                    for t in tok.encode(text):
                        for field, val in splitter.feed_token(t, False):
                            if field == "tool_calls":
                                for tc in val:
                                    arg_parts.append((tc.get("function") or {}).get("arguments", ""))
                else:
                    # Feed whole text via a custom chunk decoder
                    splitter.buf += text
                    for field, val in splitter._drain():
                        if field == "tool_calls":
                            for tc in val:
                                arg_parts.append((tc.get("function") or {}).get("arguments", ""))
                self.assertEqual("".join(arg_parts), expected_args, f"mode={mode} raw={raw!r}")

    def test_cartridge_load_failure_invalidates_and_retries_full_prefill(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "kv-cache"
            tok = Qwen4CharTokenizer()
            cc = qwen4_adapter.CartridgeCache(
                cache_dir=cache_dir,
                max_bytes=1024 * 1024 * 64,
                checkpoint_id="test-model",
                context=4096,
                has_draft=True,
                min_tokens=4,
            )

            # Build a fake prompt long enough to register a prefix cartridge
            payload = dict(
                model="flint",
                messages=[dict(role="user", content="hello world from cartridge recovery test")],
                reasoning_effort="off",
                max_tokens=64,
                stream=True,
            )
            created_workers = []

            class FlakyCartridgeWorker:
                def __init__(self, command, timeout=900):
                    self.reqs = []
                    self.pos = 0
                    self.idx = len(created_workers)
                    created_workers.append(self)

                def __enter__(self):
                    return self

                def close(self, graceful=False):
                    pass

                def __exit__(self, exc_type, exc, tb):
                    return False

                def _handle(self, req, on_delta=None):
                    self.reqs.append(dict(req))
                    if req.get("kv_in"):
                        raise qwen4_adapter.base.ProtocolError("Session failed: CartridgeStateMismatch")
                    before_pos = 0 if req.get("reset") else self.pos
                    gen = []
                    eos = False
                    if req["max_tokens"] > 0:
                        gen = tok.encode("recovered ok") + [eos_id]
                        for t in gen:
                            if on_delta is not None:
                                on_delta(t, t == eos_id)
                        eos = True
                    self.pos = before_pos + len(req["tokens"]) + len(gen)
                    return dict(
                        id=req["id"],
                        tokens=gen,
                        eos=eos,
                        cache_before=before_pos,
                        cache_after=self.pos,
                        prefill_tokens=len(req["tokens"]),
                        decode_forward_tokens=len(gen),
                        reused_prefix_tokens=before_pos,
                        prefill_seconds=0.01,
                        decode_seconds=0.01,
                        kv_allocated_bytes=1024,
                        kv_valid_bytes=512,
                        kv_storage="fp32",
                    )

                def request(self, req):
                    return self._handle(req)

                def request_stream(self, req, on_delta=None):
                    return self._handle(req, on_delta=on_delta)

            eos_id = 3
            backend = qwen4_adapter.Qwen4Backend(
                tok, ["fake"], 4096, {eos_id}, 2048,
                maximum=128, worker_factory=FlakyCartridgeWorker, warm_tokens=0,
                cartridge_cache=cc,
            )
            try:
                # Seed a corrupt cartridge for a real prefix of this prompt
                probe_plan = backend.prepare(payload)
                prefix_ids = probe_plan["ids"][:8]
                key, bad_path = cc.path_for(prefix_ids)
                bad_path.write_bytes(b"corrupt-nkv")
                Path(str(bad_path) + ".df2").write_bytes(b"corrupt-df2")
                cc.register(prefix_ids, bad_path)
                self.assertIn(key, cc.entries)
                self.assertTrue(bad_path.is_file())
                self.assertTrue(Path(str(bad_path) + ".df2").is_file())

                # Re-prepare now that cartridge is registered -> should plan a cartridge hit
                plan = backend.prepare(payload)
                self.assertEqual(plan["kv_in_key"], key)
                self.assertEqual(plan["reused"], len(prefix_ids))

                events = []
                backend.execute_stream(plan, events.append)

                # Verify cartridge was invalidated & deleted from disk
                self.assertNotIn(key, cc.entries)
                self.assertFalse(bad_path.exists())
                self.assertFalse(Path(str(bad_path) + ".df2").exists())

                # Verify worker restarted and retried with full cold prefill (reset=True, no kv_in)
                self.assertEqual(len(created_workers), 2)
                self.assertEqual(created_workers[0].reqs[0].get("kv_in"), str(bad_path))
                retry_req = created_workers[1].reqs[0]
                self.assertIsNone(retry_req.get("kv_in"))
                self.assertTrue(retry_req.get("reset"))
                self.assertEqual(retry_req["tokens"], plan["ids"])

                # Verify streamed content came through cleanly with zero error
                content = "".join(
                    ev[1]["choices"][0]["delta"].get("content", "")
                    for ev in events if ev[0] == "chunk"
                )
                self.assertEqual(content, "recovered ok")
            finally:
                backend.close()

            # strict_cache=True must raise a hard error and keep the failing cartridge intact
            created_workers.clear()
            strict_backend = qwen4_adapter.Qwen4Backend(
                tok, ["fake"], 4096, {eos_id}, 2048,
                maximum=128, worker_factory=FlakyCartridgeWorker, warm_tokens=0,
                cartridge_cache=cc, strict_cache=True,
            )
            try:
                probe_plan = strict_backend.prepare(payload)
                prefix_ids = probe_plan["ids"][:8]
                key, bad_path = cc.path_for(prefix_ids)
                bad_path.write_bytes(b"corrupt-nkv")
                Path(str(bad_path) + ".df2").write_bytes(b"corrupt-df2")
                cc.register(prefix_ids, bad_path)

                plan = strict_backend.prepare(payload)
                self.assertEqual(plan["kv_in_key"], key)
                with self.assertRaises(qwen4_adapter.base.ProtocolError):
                    strict_backend.execute_stream(plan, lambda ev: None)
                self.assertEqual(len(created_workers), 1)
                self.assertIn(key, cc.entries)
                self.assertTrue(bad_path.is_file())
            finally:
                strict_backend.close()


if __name__ == "__main__":
    unittest.main()
