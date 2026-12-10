#!/usr/bin/env python3
"""Write src/cohere/align_tables.zig: the Unicode data src/cohere/align_text.zig needs to
reproduce CohereAsrV2Processor._alignment_targets (transformers, cohere_asr_v2) exactly.

The reference mixes three Unicode implementations, each with its own version, so each
table is taken from the implementation it must match rather than from one UCD release:

  * Python's unicodedata (CPython 3.12: Unicode 15.0.0): NFKC (decompositions, canonical
    combining classes, composition pairs), str.casefold, and the general category L*
    that `_is_chinese_or_japanese_script` counts. This script refuses to run under a
    Python whose unicodedata is another version.
  * The tokenizers library's regex engine (Oniguruma; Unicode 16.0.0 in tokenizers
    0.23.3) for the alignment tokenizer's Replace normalizers: \\s, [\\p{C}\\p{P}\\p{S}]
    and [\\p{Nd}\\p{No}], and Rust's char::is_whitespace for its Strip normalizer. These
    are read off the library itself: each class is the set of code points a Replace
    (or Strip) normalizer built with it keeps or removes, over every code point.
  * Extended grapheme clusters (the unicode-segmentation crate), which the Precompiled
    (SentencePiece charsmap) normalizer walks. Grapheme_Cluster_Break,
    Extended_Pictographic and Indic_Conjunct_Break come from the system ICU
    (macOS libicucore), then the classes that decide every grapheme the Precompiled
    normalizer can treat as a whole (under 6 bytes) are checked against the library:
    with synthetic charsmaps, which code points join a preceding letter
    (Extend/ZWJ/SpacingMark), which join a following letter (Prepend), and which BMP
    code points do not take a following combining mark (Control/CR/LF). Where ICU and
    the library disagree, the library wins.

Requirements: CPython 3.12 with the `tokenizers` package (the oracle's venv), macOS.

    python -I tools/cohere_align_tables.py --out src/cohere/align_tables.zig
"""
import argparse
import ctypes
import struct
import sys
import unicodedata

PY_UNICODE = "15.0.0"
MAX = 0x110000


def is_surrogate(c):
    return 0xD800 <= c <= 0xDFFF


CODEPOINTS = [c for c in range(MAX) if not is_surrogate(c)]


# ---------------------------------------------------------------- Python (NFKC, casefold, L)

def python_tables():
    ccc = [unicodedata.combining(chr(c)) for c in range(MAX)]
    decomp = {}
    for c in CODEPOINTS:
        if 0xAC00 <= c <= 0xD7A3:
            continue  # Hangul syllables: algorithmic
        d = unicodedata.normalize("NFKD", chr(c))
        if d != chr(c):
            decomp[c] = [ord(x) for x in d]
    compose = {}
    for c in CODEPOINTS:
        if 0xAC00 <= c <= 0xD7A3:
            continue
        m = unicodedata.decomposition(chr(c))
        if not m or m.startswith("<"):
            continue
        parts = [int(x, 16) for x in m.split()]
        if len(parts) != 2:
            continue
        if unicodedata.normalize("NFC", chr(parts[0]) + chr(parts[1])) == chr(c):
            compose[(parts[0], parts[1])] = c
    fold = {}
    for c in CODEPOINTS:
        f = chr(c).casefold()
        if f != chr(c):
            fold[c] = [ord(x) for x in f]
    letter = [c for c in CODEPOINTS if unicodedata.category(chr(c)).startswith("L")]
    return ccc, decomp, compose, fold, letter


# ---------------------------------------------------------------- tokenizers (Oniguruma, Rust)

def onig_tables():
    from tokenizers import Regex
    from tokenizers import normalizers as N

    everything = "".join(chr(c) for c in CODEPOINTS)

    def members(cls):
        kept = N.Replace(Regex("[^" + cls + "]"), "").normalize_str(everything)
        return sorted({ord(c) for c in kept})

    space = members(r"\s")
    cps = members(r"\p{C}\p{P}\p{S}")
    digit = members(r"\p{Nd}\p{No}")
    strip = N.Strip(left=False, right=True)
    rust_ws = [c for c in CODEPOINTS if strip.normalize_str("a" + chr(c)) == "a"]
    return space, cps, digit, rust_ws


# ---------------------------------------------------------------- grapheme clusters

GCB_NAMES = ["other", "control", "cr", "lf", "extend", "zwj", "spacing_mark", "prepend",
             "l", "v", "t", "lv", "lvt", "regional_indicator"]
# ICU UGraphemeClusterBreak -> ours
ICU_GCB = {0: "other", 1: "control", 2: "cr", 3: "extend", 4: "l", 5: "lf", 6: "lv", 7: "lvt",
           8: "t", 9: "v", 10: "spacing_mark", 11: "prepend", 12: "regional_indicator",
           13: "other", 14: "other", 15: "extend", 16: "other", 17: "zwj"}
INCB_NAMES = ["none", "consonant", "extend", "linker"]
UCHAR_EXTENDED_PICTOGRAPHIC = 64
UCHAR_GRAPHEME_CLUSTER_BREAK = 0x1012
UCHAR_INDIC_CONJUNCT_BREAK = 0x101A


def charsmap(mapping):
    """A SentencePiece precompiled charsmap (darts-clone XOR double array + strings)
    mapping each key (bytes) to its value (bytes), as spm_precompiled reads it."""
    norm = bytearray()
    root = {}
    for k, v in mapping.items():
        node = root
        for b in k:
            node = node.setdefault(b, {})
        node[None] = len(norm)
        norm += v + b"\0"
    units = {}
    used = {0}
    used_bases = set()
    free = 1
    stack = [(0, root)]
    while stack:
        pos, node = stack.pop()
        labels = [0 if l is None else l for l in node]
        base = free & ~0xFF
        while True:
            if base not in used_bases and all((base ^ l) not in used for l in labels):
                break
            base += 0x100 if len(labels) > 8 else 1
        assert (pos ^ base) < (1 << 21)
        used_bases.add(base)
        for l in labels:
            used.add(base ^ l)
        while free in used:
            free += 1
        units[pos] = units.get(pos, 0) | ((pos ^ base) << 10)
        for l, child in node.items():
            if l is None:
                units[base] = child | (1 << 31)
            else:
                units[base ^ l] = l | ((1 << 8) if None in child else 0)
                stack.append((base ^ l, child))
    size = max(units) + 1 + 256
    arr = [units.get(i, 0) for i in range(size)]
    return struct.pack("<I", 4 * size) + struct.pack("<%dI" % size, *arr) + bytes(norm)


def grapheme_tables():
    from tokenizers import normalizers as N

    icu = ctypes.CDLL("/usr/lib/libicucore.dylib")
    icu.u_getIntPropertyValue.restype = ctypes.c_int32
    icu.u_hasBinaryProperty.restype = ctypes.c_int8
    assert icu.u_getIntPropertyValue(0x0915, UCHAR_INDIC_CONJUNCT_BREAK) == 1  # Consonant
    assert icu.u_getIntPropertyValue(0x094D, UCHAR_INDIC_CONJUNCT_BREAK) == 3  # Linker
    gcb = {}
    incb = {}
    ep = set()
    for c in CODEPOINTS:
        gcb[c] = ICU_GCB[icu.u_getIntPropertyValue(c, UCHAR_GRAPHEME_CLUSTER_BREAK)]
        v = icu.u_getIntPropertyValue(c, UCHAR_INDIC_CONJUNCT_BREAK)
        incb[c] = INCB_NAMES[v]
        if icu.u_hasBinaryProperty(c, UCHAR_EXTENDED_PICTOGRAPHIC):
            ep.add(c)

    probe = [c for c in CODEPOINTS if c not in (0, 0x0A, 0x0D, 0x61, 0x62)]

    # Joins a preceding letter: "\na" + c is one grapheme (a 1-byte key "a" -> "#"
    # swallows c iff the grapheme is whole and under 6 bytes).
    p = N.Precompiled(charsmap({b"a": b"#"}))
    out = p.normalize_str("".join("\na" + chr(c) for c in probe)).split("\n")[1:]
    assert len(out) == len(probe)
    joins_prev = {c for c, o in zip(probe, out) if o == "#"}
    assert all(o in ("#", "#" + chr(c)) for c, o in zip(probe, out))

    def batch(follow, cps):
        res = set()
        cps = [c for c in cps if chr(c) != follow]  # its own probe would map the follower too
        step = 4096
        for i in range(0, len(cps), step):
            chunk = cps[i:i + step]
            p = N.Precompiled(charsmap({chr(k).encode(): b"#" for k in chunk}))
            out = p.normalize_str("".join("\n" + chr(c) + follow for c in chunk)).split("\n")[1:]
            assert len(out) == len(chunk)
            for c, o in zip(chunk, out):
                assert o in ("#", "#" + follow), (hex(c), o)
                if o == "#":
                    res.add(c)
        return res

    joins_next = batch("b", probe)  # Prepend
    bmp = [c for c in probe if c < 0x10000]
    takes_mark = batch("́", bmp)  # anything but Control/CR/LF

    fixes = []
    for c in probe:
        g = gcb[c]
        new = g
        if c in joins_prev and g not in ("extend", "zwj", "spacing_mark"):
            new = "extend"
        elif c not in joins_prev and g in ("extend", "zwj", "spacing_mark"):
            new = "other"
        if c in joins_next and new != "prepend":
            new = "prepend"
        elif c not in joins_next and new == "prepend":
            new = "other"
        if c < 0x10000 and c != 0x0301:
            if c not in takes_mark and new not in ("control", "cr", "lf"):
                new = "control"
            elif c in takes_mark and new in ("control", "cr", "lf"):
                new = "other"
        if new != g:
            fixes.append((c, g, new))
            gcb[c] = new
    return gcb, ep, incb, fixes


# ---------------------------------------------------------------- output

def ranges(cps):
    out = []
    for c in sorted(cps):
        if out and out[-1][1] == c - 1:
            out[-1][1] = c
        else:
            out.append([c, c])
    return out


def emit_ranges(w, name, cps, doc):
    rs = ranges(cps)
    w(f"/// {doc} ({len(rs)} ranges)\n")
    w(f"pub const {name} = [_]Range{{\n")
    for lo, hi in rs:
        w(f"    .{{ .lo = 0x{lo:X}, .hi = 0x{hi:X} }},\n")
    w("};\n\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if unicodedata.unidata_version != PY_UNICODE:
        sys.exit(f"needs Python's unicodedata {PY_UNICODE} (the oracle's CPython 3.12), "
                 f"this one has {unicodedata.unidata_version}")
    import tokenizers
    ccc, decomp, compose, fold, letter = python_tables()
    space, cps, digit, rust_ws = onig_tables()
    gcb, ep, incb, fixes = grapheme_tables()
    for c, a, b in fixes:
        print(f"grapheme class of U+{c:04X}: ICU {a}, tokenizers {b}", file=sys.stderr)

    parts = []
    w = parts.append
    w("//! Generated by tools/cohere_align_tables.py; do not edit.\n")
    w(f"//! Python unicodedata {unicodedata.unidata_version} (NFKC, casefold, letters);\n")
    w(f"//! tokenizers {tokenizers.__version__} (Oniguruma classes, Rust whitespace, grapheme checks);\n")
    w("//! system ICU (grapheme properties).\n\n")
    w("pub const Range = struct { lo: u21, hi: u21 };\n")
    w("pub const CccRange = struct { lo: u21, hi: u21, ccc: u8 };\n")
    w("/// `len` code points of `data` from `off`.\n")
    w("pub const Seq = struct { cp: u21, off: u16, len: u8 };\n")
    w("pub const Pair = struct { key: u42, cp: u21 };\n")
    w("pub const Gcb = enum(u4) { " + ", ".join(GCB_NAMES) + " };\n")
    w("pub const InCB = enum(u2) { " + ", ".join(INCB_NAMES) + " };\n")
    w("pub const GraphemeRange = struct { lo: u21, hi: u21, gcb: Gcb, ext_pict: bool, incb: InCB };\n\n")

    # ccc
    rs = []
    for c in range(MAX):
        v = ccc[c]
        if v == 0:
            continue
        if rs and rs[-1][1] == c - 1 and rs[-1][2] == v:
            rs[-1][1] = c
        else:
            rs.append([c, c, v])
    w(f"/// Canonical combining classes other than 0 ({len(rs)} ranges).\n")
    w("pub const ccc = [_]CccRange{\n")
    for lo, hi, v in rs:
        w(f"    .{{ .lo = 0x{lo:X}, .hi = 0x{hi:X}, .ccc = {v} }},\n")
    w("};\n\n")

    data = []

    def seqs(name, table, doc):
        w(f"/// {doc} ({len(table)} entries).\n")
        w(f"pub const {name} = [_]Seq{{\n")
        for c in sorted(table):
            v = table[c]
            off = len(data)
            data.extend(v)
            assert off < 65536 and len(v) < 256
            w(f"    .{{ .cp = 0x{c:X}, .off = {off}, .len = {len(v)} }},\n")
        w("};\n\n")

    seqs("decompositions", decomp, "Full compatibility decompositions (NFKD of one code point), Hangul syllables excluded")
    seqs("casefolds", fold, "str.casefold of one code point, where it changes")
    w(f"pub const seq_data = [_]u21{{\n")
    for i in range(0, len(data), 12):
        w("    " + " ".join(f"0x{x:X}," for x in data[i:i + 12]) + "\n")
    w("};\n\n")
    w(f"/// Canonical composition pairs, key = first << 21 | second ({len(compose)} entries).\n")
    w("pub const compositions = [_]Pair{\n")
    for (a, b) in sorted(compose):
        w(f"    .{{ .key = 0x{(a << 21) | b:X}, .cp = 0x{compose[(a, b)]:X} }},\n")
    w("};\n\n")
    emit_ranges(w, "letters", letter, "Python general category L*")
    emit_ranges(w, "onig_space", space, "Oniguruma \\s")
    emit_ranges(w, "onig_cps", cps, "Oniguruma [\\p{C}\\p{P}\\p{S}]")
    emit_ranges(w, "onig_digit", digit, "Oniguruma [\\p{Nd}\\p{No}]")
    emit_ranges(w, "rust_whitespace", rust_ws, "Rust char::is_whitespace")

    rs = []
    for c in range(MAX):
        if is_surrogate(c):
            key = ("control", False, "none")
        else:
            key = (gcb[c], c in ep, incb[c])
        if key == ("other", False, "none"):
            continue
        if rs and rs[-1][1] == c - 1 and rs[-1][2] == key:
            rs[-1][1] = c
        else:
            rs.append([c, c, key])
    w(f"/// Grapheme properties other than (other, not pictographic, no InCB) ({len(rs)} ranges).\n")
    w("pub const graphemes = [_]GraphemeRange{\n")
    for lo, hi, (g, e, i) in rs:
        w(f"    .{{ .lo = 0x{lo:X}, .hi = 0x{hi:X}, .gcb = .{g}, .ext_pict = {'true' if e else 'false'}, .incb = .{i} }},\n")
    w("};\n")
    with open(args.out, "w") as f:
        f.write("".join(parts))


if __name__ == "__main__":
    main()
