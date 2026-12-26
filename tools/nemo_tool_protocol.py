#!/usr/bin/env python3
"""CPU-only Mistral Tekken v15 / NemoChonk reasoning & tool parser (stdlib only)."""
import argparse
import json
import random

THINK_OPEN = "[THINK]"
THINK_CLOSE = "[/THINK]"
TOOL_CALLS = "[TOOL_CALLS]"
ARGS_SEP = "[ARGS]"
EOS_TOKEN = "</s>"
DEFAULT_EFFORT = "high"
VALID_EFFORTS = ("low", "high", "max")

EFFORT_ALIASES = {
    "off": "low", "none": "low", "minimal": "low", "low": "low",
    "moderate": "high", "medium": "high", "high": "high",
    "xhigh": "max", "maximum": "max", "ultra": "max", "max": "max",
}


class ProtocolError(ValueError):
    pass


def normalize_effort(value, default=DEFAULT_EFFORT):
    """Map reasoning_effort alias to canonical Tekken v15 value (`low`/`high`/`max`)."""
    if value is None:
        return default
    if not isinstance(value, str):
        raise ProtocolError("reasoning_effort must be a string")
    mapped = EFFORT_ALIASES.get(value.strip().lower())
    if mapped is None:
        raise ProtocolError(f"unsupported reasoning_effort: {value!r}")
    return mapped


def _allowed_tool_names(tools):
    if tools is None:
        return None
    names = set()
    for tool in tools:
        if not isinstance(tool, dict):
            raise ProtocolError("tool entry must be an object")
        fn = tool.get("function") if tool.get("type") == "function" else tool
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ProtocolError("tool definition missing function name")
        names.add(fn["name"])
    return names


def _extract_balanced_json(text, start):
    """Extract one balanced JSON `{...}` or `[...]` starting at `start` (skipping whitespace)."""
    pos, n = start, len(text)
    while pos < n and text[pos].isspace(): pos += 1
    if pos >= n or text[pos] not in "{[": return None, start
    open_ch, close_ch = text[pos], ("}" if text[pos] == "{" else "]")
    depth, in_str, escaped = 0, False, False
    for i in range(pos, n):
        ch = text[i]
        if in_str:
            if escaped: escaped = False
            elif ch == "\\": escaped = True
            elif ch == '"': in_str = False
            continue
        if ch == '"': in_str = True
        elif ch == open_ch: depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0: return text[pos : i + 1], i + 1
    return None, pos


def _make_call(name, raw_args, index, allowed):
    if not isinstance(name, str) or not name:
        raise ProtocolError("empty or non-string tool name")
    if allowed is not None and name not in allowed:
        raise ProtocolError(f"unknown tool: {name}")
    args_obj = json.loads(raw_args) if isinstance(raw_args, str) else ({} if raw_args is None else raw_args)
    if not isinstance(args_obj, dict):
        raise ProtocolError(f"tool arguments must be an object for {name}")
    return {
        "id": f"call_{index}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(args_obj, ensure_ascii=False, allow_nan=False)},
    }

def _strip_eos(text):
    idx = text.find(EOS_TOKEN)
    return text[:idx] if idx >= 0 else text


def _split_thinking(text, stopped=True):
    """Extract `[THINK]...[/THINK]` blocks, handling unclosed `[THINK]` on truncation."""
    cleaned = _strip_eos(text)
    reasoning, rest, invalid, pos = [], [], [], 0
    while pos < len(cleaned):
        oi, ci = cleaned.find(THINK_OPEN, pos), cleaned.find(THINK_CLOSE, pos)
        if oi < 0 and ci < 0:
            rest.append(cleaned[pos:])
            break
        if ci >= 0 and (oi < 0 or ci < oi):
            rest.append(cleaned[pos:ci]); invalid.append("unmatched [/THINK]")
            pos = ci + len(THINK_CLOSE)
            continue
        rest.append(cleaned[pos:oi])
        ei = cleaned.find(THINK_CLOSE, oi + len(THINK_OPEN))
        if ei < 0:
            reasoning.append(cleaned[oi + len(THINK_OPEN) :])
            if stopped: invalid.append("unclosed [THINK]")
            return "".join(reasoning), "".join(rest), True, invalid
        thought = cleaned[oi + len(THINK_OPEN) : ei]
        if THINK_OPEN in thought: invalid.append("nested [THINK] inside reasoning")
        reasoning.append(thought); pos = ei + len(THINK_CLOSE)
    return "".join(reasoning), "".join(rest), False, invalid


def _parse_tool_segment(segment, allowed, start_index):
    s = segment.lstrip()
    if not s:
        raise ProtocolError("empty [TOOL_CALLS] segment")
    if s[0] in "[{":
        raw, end_pos = _extract_balanced_json(s, 0)
        if raw is None or s[end_pos:].strip():
            raise ProtocolError("invalid or unbalanced JSON after [TOOL_CALLS]")
        obj = json.loads(raw)
        items = obj if isinstance(obj, list) else [obj]
        calls = []
        for item in items:
            if not isinstance(item, dict):
                raise ProtocolError("tool call JSON item must be an object")
            fn = item.get("function") if isinstance(item.get("function"), dict) else item
            calls.append(_make_call(fn.get("name"), fn.get("arguments", fn.get("args", {})), start_index + len(calls), allowed))
        return calls, ""
    sep_idx = s.find(ARGS_SEP)
    if sep_idx < 0:
        raise ProtocolError("missing [ARGS] separator after [TOOL_CALLS]")
    name = s[:sep_idx].strip()
    raw, end_pos = _extract_balanced_json(s, sep_idx + len(ARGS_SEP))
    if raw is None:
        raise ProtocolError(f"missing or unbalanced JSON arguments for {name}")
    return [_make_call(name, json.loads(raw), start_index, allowed)], s[end_pos:]


def parse_completion(text, tools=None, stopped=True):
    """Parse NemoChonk Tekken v15 completion text into OpenAI chat completion fields."""
    if not isinstance(text, str):
        raise ProtocolError("completion text must be a string")
    reasoning, rest, incomplete, invalid = _split_thinking(text, stopped=stopped)
    if not stopped or incomplete:
        fr = "length" if (not stopped or not invalid) else "stop"
        inv = [] if fr == "length" else invalid
        return {"content": rest, "reasoning_content": reasoning, "tool_calls": [], "finish_reason": fr, "invalid_calls": inv}
    allowed = _allowed_tool_names(tools)
    parts = rest.split(TOOL_CALLS)
    visible, calls = [parts[0]], []
    for seg in parts[1:]:
        try:
            parsed, trailing = _parse_tool_segment(seg, allowed, len(calls))
            calls.extend(parsed)
            if trailing.strip():
                visible.append(trailing)
        except (ValueError, ProtocolError) as err:
            invalid.append(str(err))
    if invalid:
        return {"content": rest, "reasoning_content": reasoning, "tool_calls": [], "finish_reason": "stop", "invalid_calls": invalid}
    return {
        "content": "".join(visible), "reasoning_content": reasoning,
        "tool_calls": calls, "finish_reason": "tool_calls" if calls else "stop", "invalid_calls": [],
    }


def _holdback_len(buf, tags):
    best = 0
    for tag in tags:
        for k in range(min(len(buf), len(tag) - 1), best, -1):
            if buf.endswith(tag[:k]):
                best = k
                break
    return best


class StreamParser:
    """Incremental parser emitting `(delta_reasoning, delta_content)` without leaking partial tags."""

    def __init__(self, stop_sequences=()):
        self.stop_sequences = tuple(s for s in (stop_sequences or ()) if s)
        self.mode = "content"  # content | think | tool_calls | done
        self.buf = ""
        self.stopped_by_sequence = False
        self.emitted_reasoning, self.emitted_content = [], []

    def feed(self, chunk):
        if not chunk or self.mode in ("done", "tool_calls"):
            return "", ""
        self.buf += chunk
        return self._drain(final=False)

    def finalize(self):
        return self._drain(final=True)

    def _drain(self, final):
        r_out, c_out = [], []
        while self.buf and self.mode not in ("done", "tool_calls"):
            tags = (THINK_CLOSE, EOS_TOKEN) if self.mode == "think" else (THINK_OPEN, TOOL_CALLS, EOS_TOKEN) + self.stop_sequences
            idx, hit = -1, None
            for tag in tags:
                pos = self.buf.find(tag)
                if pos >= 0 and (idx < 0 or pos < idx):
                    idx, hit = pos, tag
            if idx >= 0:
                piece = self.buf[:idx]
                if piece: (r_out if self.mode == "think" else c_out).append(piece)
                self.buf = self.buf[idx + len(hit) :]
                if hit == THINK_OPEN: self.mode = "think"
                elif hit == THINK_CLOSE: self.mode = "content"
                elif hit == TOOL_CALLS: self.mode, self.buf = "tool_calls", ""
                else:
                    self.stopped_by_sequence = self.stopped_by_sequence or (hit in self.stop_sequences)
                    self.mode, self.buf = "done", ""
                continue
            emit_n = len(self.buf) - (0 if final else _holdback_len(self.buf, tags))
            if emit_n > 0:
                (r_out if self.mode == "think" else c_out).append(self.buf[:emit_n])
                self.buf = self.buf[emit_n:]
            break
        dr, dc = "".join(r_out), "".join(c_out)
        if dr: self.emitted_reasoning.append(dr)
        if dc: self.emitted_content.append(dc)
        return dr, dc


def _self_test():
    for k, expected in EFFORT_ALIASES.items():
        assert normalize_effort(k) == expected and normalize_effort(k.upper()) == expected
    assert normalize_effort(None) == "high"
    try:
        normalize_effort("bogus")
        raise AssertionError("expected ProtocolError")
    except ProtocolError:
        pass
    p = parse_completion("hello world</s>")
    assert p == {"content": "hello world", "reasoning_content": "", "tool_calls": [], "finish_reason": "stop", "invalid_calls": []}
    think = "[THINK]check [a] + [b][/THINK]answer is 42</s>"
    p = parse_completion(think)
    assert p["reasoning_content"] == "check [a] + [b]" and p["content"] == "answer is 42" and p["finish_reason"] == "stop"
    pt = parse_completion("[THINK]still reasoning", stopped=False)
    assert pt["finish_reason"] == "length" and pt["reasoning_content"] == "still reasoning" and pt["content"] == ""
    assert parse_completion("[THINK]never closed", stopped=True)["invalid_calls"] == ["unclosed [THINK]"]
    tools = [{"type": "function", "function": {"name": "search"}}, {"type": "function", "function": {"name": "edit"}}]
    single = '[THINK]need tool[/THINK]ok [TOOL_CALLS]search[ARGS]{"q": "a}b[c]\\"d\\\\", "opts": {"k": 1}}</s>'
    ps = parse_completion(single, tools=tools)
    assert ps["finish_reason"] == "tool_calls" and len(ps["tool_calls"]) == 1 and ps["content"] == "ok "
    assert json.loads(ps["tool_calls"][0]["function"]["arguments"]) == {"q": 'a}b[c]"d\\', "opts": {"k": 1}}
    multi = '[TOOL_CALLS]search[ARGS]{"q": "x"}[TOOL_CALLS]edit[ARGS]{"path": "a.py", "meta": {"lines": [1, 2]}}</s>'
    pm = parse_completion(multi, tools=tools)
    assert pm["finish_reason"] == "tool_calls" and [c["function"]["name"] for c in pm["tool_calls"]] == ["search", "edit"]
    arr = '[TOOL_CALLS][{"name": "search", "arguments": {"q": "z"}}, {"name": "edit", "arguments": {"p": "b"}}]</s>'
    pa = parse_completion(arr, tools=tools)
    assert pa["finish_reason"] == "tool_calls" and len(pa["tool_calls"]) == 2 and pa["content"] == ""
    assert parse_completion('[TOOL_CALLS]nope[ARGS]{"x": 1}', tools=tools)["invalid_calls"]
    rng = random.Random(42)
    for case in ("hello</s>", think, "[THINK]open tail", single, multi, arr, "a [b] c [THINK]x[/THINK]y[TOOL_CALLS]search[ARGS]{}</s>"):
        exp = parse_completion(case, stopped=("[THINK]open" not in case))
        for sizes in ([1] * len(case), [rng.randint(1, 5) for _ in range(len(case) + 1)]):
            sp, r, c, pos = StreamParser(), [], [], 0
            for sz in sizes:
                dr, dc = sp.feed(case[pos : pos + sz])
                r.append(dr); c.append(dc); pos += sz
            dr, dc = sp.finalize()
            assert "".join(r) + dr == exp["reasoning_content"] and "".join(c) + dc == exp["content"]
    print("nemo_tool_protocol self-test: PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    if ap.parse_args().self_test:
        _self_test()
