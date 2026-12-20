#!/usr/bin/env python3
"""Multi-position NIAH and cartridge parity verifier for NemoChonk (`nano`)."""
from __future__ import annotations

import argparse, array, hashlib, json, random, re, subprocess, sys, tempfile
from pathlib import Path
from typing import Any

DEFAULT_BINARY = str(Path(__file__).resolve().parents[1] / "zig-out" / "bin" / "nano")
DEFAULT_MODEL: str | None = None
CARTRIDGE_PATH = Path(tempfile.gettempdir()) / "nemo_v2_test.nkv"

_DOMAINS: tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    ("maritime history", ("Lisbon", "Bergen", "Genoa", "Nagasaki", "Halifax", "Valparaiso", "Oslo", "Riga"),
     ("astrolabe", "galleon", "chronometer", "sounding lead", "lateen sail", "magnetometer"),
     ("tidal drift", "coastal shoals", "trade winds", "harbor ballast", "monsoon squalls")),
    ("geology", ("basalt", "gneiss", "dolomite", "quartzite", "obsidian", "sandstone", "serpentine"),
     ("fault scarp", "rift valley", "alluvial fan", "moraine ridge", "karst basin", "caldera"),
     ("slow subduction", "glacial retreat", "hydrothermal flow", "aeolian erosion", "uplift")),
    ("botany", ("alpine lichen", "cedar", "mangrove", "bracken fern", "wild thyme", "ginkgo", "birch"),
     ("cambium ring", "mycorrhizal web", "stomatal pore", "taproot", "seed pod", "bract"),
     ("nitrogen fixation", "frost dormancy", "pollen dispersal", "shade tolerance", "sap flow")),
    ("astronomy", ("Cepheid", "red giant", "binary pulsar", "globular cluster", "comet", "nebula"),
     ("parsec grid", "transit curve", "spectrograph", "ephemeris", "photometer", "reticle"),
     ("parallax shift", "perihelion drift", "dust extinction", "limb darkening", "occultation")),
    ("architecture", ("limestone", "travertine", "timber", "brickwork", "cast iron", "terracotta", "slate"),
     ("ribbed vault", "flying buttress", "cantilever", "clerestory", "loggia", "cupola"),
     ("lateral wind load", "thermal mass", "acoustic focus", "daylight diffusion", "drainage")),
)

_STATS_PROMPT_RE = re.compile(r"prompt\s+(\d+)\s+tokens,\s+([0-9.]+)\s+s,\s+([0-9.]+)\s+tok/s")
_STATS_FIRST_RE = re.compile(r"first token\s+([0-9.]+)\s+s")
_STATS_REPLY_RE = re.compile(r"reply\s+(\d+)\s+tokens,\s+([0-9.]+)\s+tok/s")
_STATS_LOAD_RE = re.compile(r"load\s+([0-9.]+)\s+s")
_STATS_SPEC_RE = re.compile(r"spec\s+([0-9.]+)\s+tok/step\s+\((\d+)\s+batches\)")


def needle_spec(length: int, depth: float) -> tuple[str, str, str]:
    tag = f"{length}x{int(round(depth * 100)):02d}"
    digest = hashlib.sha256(f"nemo-niah:{length}:{depth:.6f}".encode("ascii")).digest()
    code = f"{100000 + (int.from_bytes(digest[:4], 'big') % 900000):06d}"
    return tag, code, f"The secret vault passkey for sector-{tag} is {code}."


def make_paragraph(rng: random.Random, idx: int) -> str:
    topic, nouns, tools, phenomena = _DOMAINS[idx % len(_DOMAINS)]
    a, b = rng.sample(nouns, 2)
    t1, t2 = rng.sample(tools, 2)
    p1, p2 = rng.sample(phenomena, 2)
    year, val, frac = rng.randint(1180, 2024), rng.randint(14, 987), rng.randint(1, 9)
    region = rng.choice(("northern", "southern", "eastern", "western", "central", "coastal", "inland"))
    lead = rng.choice(("Field records", "Archival logs", "Survey notes", "Monograph chapters", "Catalog entries"))
    verb = rng.choice(("documented", "contrasted", "correlated", "measured", "revisited", "mapped"))
    return (
        f"Note {idx + 1:04d} ({topic}): {lead} from {year} {verb} how {a} and {b} behave across "
        f"the {region} transect. Analysts paired a {t1} with a {t2} over {val}.{frac} kilometers "
        f"to separate {p1} from {p2}, noting that local variation outweighed seasonal averages "
        f"in nearly every recorded station while preserving consistent baseline readings."
    )


def build_haystack(target_chars: int, seed: int) -> list[str]:
    rng, paras, total = random.Random(seed), [], 0
    while total < target_chars:
        p = make_paragraph(rng, len(paras))
        paras.append(p)
        total += len(p) + 2
    return paras


def assemble_prompt(paras: list[str], depth: float, tag: str, sentence: str) -> tuple[str, float]:
    if not paras:
        raise ValueError("haystack must be non-empty")
    total_chars = sum(len(p) + 2 for p in paras)
    goal = max(0.0, min(1.0, depth)) * total_chars
    cursor, insert_idx, best_dist = 0, 0, abs(goal)
    for i, p in enumerate(paras):
        cursor += len(p) + 2
        if abs(cursor - goal) < best_dist:
            best_dist, insert_idx = abs(cursor - goal), i + 1
    actual_depth = sum(len(p) + 2 for p in paras[:insert_idx]) / total_chars
    body = "\n\n".join(paras[:insert_idx] + [sentence] + paras[insert_idx:])
    prompt = (
        '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
        f"[INST]{body}\n\n"
        f"Question: What is the secret vault passkey for sector-{tag}? Reply with only the 6-digit number.[/INST]"
    )
    return prompt, actual_depth


def parse_stats(stderr: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if m := _STATS_LOAD_RE.search(stderr):
        out["load_seconds"] = float(m.group(1))
    if m := _STATS_PROMPT_RE.search(stderr): out.update(prompt_tokens=int(m.group(1)), prefill_seconds=float(m.group(2)), prefill_tok_s=float(m.group(3)))
    if m := _STATS_FIRST_RE.search(stderr): out["first_token_seconds"] = float(m.group(1))
    if m := _STATS_REPLY_RE.search(stderr): out.update(reply_tokens=int(m.group(1)), decode_tok_s=float(m.group(2)))
    if m := _STATS_SPEC_RE.search(stderr): out.update(spec_mean_step=float(m.group(1)), spec_batches=int(m.group(2)))
    return out


def nano_tokenize(binary: str, model: str, text: str) -> list[int]:
    res = subprocess.run([binary, "tokenize", model], input=text.encode("utf-8"), capture_output=True, check=True)
    return json.loads(res.stdout.decode("utf-8"))


def size_prompt(binary: str, model: str, length: int, depth: float) -> tuple[str, int, float, str, str]:
    tag, code, sentence = needle_spec(length, depth)
    seed = int.from_bytes(hashlib.sha256(tag.encode("ascii")).digest()[:4], "big")
    target_chars, tol, tok_len = int(length * 4.0), max(1, int(length * 0.02)), 0
    for _ in range(6):
        paras = build_haystack(max(256, target_chars), seed)
        prompt, actual_depth = assemble_prompt(paras, depth, tag, sentence)
        tok_len = len(nano_tokenize(binary, model, prompt))
        if abs(tok_len - length) <= tol:
            return prompt, tok_len, actual_depth, tag, code
        ratio = tok_len / max(1, len(prompt))
        target_chars = max(256, int((length - 64) / max(ratio, 0.05)))
    raise RuntimeError(f"failed to size {tag} within +-2% of {length} tokens (last={tok_len})")


def compare_logits(a_bytes: bytes, b_bytes: bytes, top1_a: list[int], top1_b: list[int]) -> dict[str, Any]:
    if len(a_bytes) != len(b_bytes) or len(a_bytes) % 4 != 0:
        raise ValueError(f"logit buffer size mismatch: {len(a_bytes)} vs {len(b_bytes)}")
    arr_a, arr_b = array.array("f"), array.array("f")
    arr_a.frombytes(a_bytes)
    arr_b.frombytes(b_bytes)
    if sys.byteorder != "little":
        arr_a.byteswap()
        arr_b.byteswap()
    max_abs = max((abs(x - y) for x, y in zip(arr_a, arr_b)), default=0.0)
    top1_match = list(top1_a) == list(top1_b)
    return {"floats": len(arr_a), "max_abs": max_abs, "byte_exact": a_bytes == b_bytes,
            "top1_match": top1_match, "pass": max_abs == 0.0 and top1_match}


def run_cartridge_check(args: argparse.Namespace) -> dict[str, Any]:
    prefix_ids = nano_tokenize(args.binary, args.model, "\n\n".join(build_haystack(1100, 1337)))
    suffix_ids = nano_tokenize(args.binary, args.model, "\n\nIn summary, the survey confirms that")
    full_ids = prefix_ids + suffix_ids
    ctx, feed = max(1024, len(full_ids) + 64), len(prefix_ids)
    with tempfile.TemporaryDirectory(prefix="nemo-cart-") as td:
        tmp = Path(td)
        pf, sf, ff = tmp / "prefix.json", tmp / "suffix.json", tmp / "full.json"
        cl, fl = tmp / "cart.bin", tmp / "full.bin"
        pf.write_text(json.dumps(prefix_ids))
        sf.write_text(json.dumps(suffix_ids))
        ff.write_text(json.dumps(full_ids))
        subprocess.run(
            [args.binary, "encode", args.model, "--tokens-file", str(pf), "--kv-out", str(CARTRIDGE_PATH),
             "--knobs", args.knobs, "--context", str(ctx), "--feed", str(feed)],
            check=True, capture_output=True, text=True,
        )
        s_pos = ",".join(str(i) for i in range(len(suffix_ids)))
        f_pos = ",".join(str(len(prefix_ids) + i) for i in range(len(suffix_ids)))
        r_cart = subprocess.run(
            [args.binary, "eval", args.model, "--tokens-file", str(sf), "--kv-in", str(CARTRIDGE_PATH),
             "--knobs", args.knobs, "--context", str(ctx), "--feed", str(feed),
             "--positions", s_pos, "--logits-out", str(cl)],
            check=True, capture_output=True, text=True,
        )
        r_full = subprocess.run(
            [args.binary, "eval", args.model, "--tokens-file", str(ff),
             "--knobs", args.knobs, "--context", str(ctx), "--feed", str(feed),
             "--positions", f_pos, "--logits-out", str(fl)],
            check=True, capture_output=True, text=True,
        )
        res = compare_logits(cl.read_bytes(), fl.read_bytes(),
                             json.loads(r_cart.stdout)["top1"], json.loads(r_full.stdout)["top1"])
        res.update(prefix_tokens=len(prefix_ids), suffix_tokens=len(suffix_ids), cartridge=str(CARTRIDGE_PATH))
    print(f"{'PASS' if res['pass'] else 'FAIL'}: cartridge max_abs={res['max_abs']} "
          f"byte_exact={res['byte_exact']} top1_match={res['top1_match']}")
    return res


def run_niah_case(args: argparse.Namespace, length: int, depth: float) -> dict[str, Any]:
    prompt, tok_len, actual_depth, tag, code = size_prompt(args.binary, args.model, length, depth)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", prefix=f"nemo-niah-{tag}-", delete=False) as tf:
        tf.write(prompt)
        prompt_path = Path(tf.name)
    try:
        cmd = [args.binary, "run", args.model, "--file", str(prompt_path), "--raw",
               "--knobs", args.knobs, "--context", str(length + 512),
               "--max-tokens", str(args.max_tokens), "--temperature", "0", "--stats"]
        if args.mtp:
            cmd.append("--mtp")
        proc = subprocess.run(cmd, capture_output=True, text=True)
    finally:
        prompt_path.unlink(missing_ok=True)
    stats, reply = parse_stats(proc.stderr), proc.stdout.strip()
    ok = proc.returncode == 0 and code in reply
    rec = {"length": length, "depth": depth, "actual_depth": round(actual_depth, 4), "tag": tag,
           "expected": code, "prompt_tokens": tok_len, "returncode": proc.returncode,
           "pass": ok, "reply": reply[:240], "stats": stats}
    if ok:
        print(f"PASS: L={length} d={depth:.2f} (act={actual_depth:.3f}) tok={tok_len} code={code} "
              f"pf={stats.get('prefill_tok_s', '?')}t/s dec={stats.get('decode_tok_s', '?')}t/s")
    else:
        snip = reply[:160].replace("\n", "\\n")
        print(f"FAIL: L={length} d={depth:.2f} tok={tok_len} expected={code} rc={proc.returncode} reply='{snip}'")
    return rec


def self_test() -> int:
    seen: set[str] = set()
    cases = []
    for L in (8192, 32768, 131072):
        for d in (0.1, 0.5, 0.9):
            tag, code, sent = needle_spec(L, d)
            assert len(code) == 6 and code.isdigit() and code not in seen, (tag, code)
            seen.add(code)
            paras = build_haystack(4000, int(L + d * 100))
            assert len(set(paras)) == len(paras), "duplicate haystack paragraphs"
            prompt, act = assemble_prompt(paras, d, tag, sent)
            assert abs(act - d) <= 0.12, (d, act)
            assert prompt.startswith('<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]')
            assert f"sector-{tag}" in prompt and sent in prompt and prompt.endswith("[/INST]")
            cases.append({"length": L, "depth": d, "actual_depth": round(act, 4), "tag": tag, "expected": code, "pass": True})
    st = parse_stats("load 2.31 s | prompt 8192 tokens, 4.000 s, 2048.0 tok/s | first token 4.020 s | reply 7 tokens, 42.5 tok/s | spec 2.40 tok/step (3 batches) | stop: stop-token\n")
    assert st["prompt_tokens"] == 8192 and st["prefill_tok_s"] == 2048.0 and st["decode_tok_s"] == 42.5 and st["spec_batches"] == 3
    a, b = array.array("f", [1.0, -2.5, 0.25]).tobytes(), array.array("f", [1.0, -2.5, 0.5]).tobytes()
    assert compare_logits(a, a, [2], [2])["pass"] and not compare_logits(a, b, [2], [2])["pass"] and not compare_logits(a, a, [2], [1])["pass"]
    rt = json.loads(json.dumps({"ok": True, "cases": cases}))
    assert rt["ok"] and len(rt["cases"]) == 9
    print("SELF-TEST PASS: 9 cases, diverse haystack, depth placement, stats parser, logit comparator, JSON roundtrip")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default=DEFAULT_BINARY)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--knobs", default="nemo-oq4e")
    ap.add_argument("--lengths", default="8192,32768,131072")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--check-cartridge", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.model:
        ap.error("--model is required unless --self-test is passed")
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    depths = [float(x) for x in args.depths.split(",") if x.strip()]
    results = [run_niah_case(args, L, d) for L in lengths for d in depths]
    cartridge = run_cartridge_check(args) if args.check_cartridge else None
    all_ok = all(r["pass"] for r in results) and (cartridge is None or cartridge["pass"])
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"model": args.model, "knobs": args.knobs, "mtp": args.mtp, "ok": all_ok, "cases": results, "cartridge": cartridge}, indent=2) + "\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
