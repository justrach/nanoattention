#!/usr/bin/env python3
"""Pad safetensors JSON headers with trailing spaces so data starts aligned."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path


def collect_paths(raw: list[str], apply: bool, follow_symlinks: bool) -> list[Path]:
    out: list[Path] = []
    for item in raw:
        p = Path(item)
        if p.is_symlink() and apply and not follow_symlinks:
            raise ValueError(f"refusing to rewrite symlink without --follow-symlinks: {p}")
        if p.is_dir():
            out.extend(sorted(p.glob("*.safetensors")))
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(f"path not found: {p}")
    if not out:
        raise FileNotFoundError("no .safetensors files found")
    return out


def find_internal_misaligned(hdr_obj: dict[str, object], data_off: int, align: int) -> tuple[int, list[str]]:
    count = 0
    examples: list[str] = []
    for name, meta in hdr_obj.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict) or "data_offsets" not in meta:
            raise ValueError(f"invalid tensor header entry for {name!r}")
        offsets = meta["data_offsets"]
        if not isinstance(offsets, list) or len(offsets) != 2 or not isinstance(offsets[0], int):
            raise ValueError(f"invalid data_offsets for {name!r}: {offsets!r}")
        if (data_off + offsets[0]) % align != 0:
            count += 1
            if len(examples) < 3:
                examples.append(name)
    return count, examples


def pad_file(path: Path, align: int, apply: bool, follow_symlinks: bool = False) -> tuple[int, int]:
    if path.is_symlink():
        if apply and not follow_symlinks:
            raise ValueError(f"refusing to rewrite symlink without --follow-symlinks: {path}")
        if follow_symlinks:
            path = path.resolve()
    size = path.stat().st_size
    if size < 8:
        raise ValueError(f"{path}: truncated file ({size} bytes)")
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        if 8 + hlen > size:
            raise ValueError(f"{path}: invalid header length {hlen} > {size - 8}")
        header = f.read(hlen)
        hdr_obj = json.loads(header.decode("utf-8"))
        if not isinstance(hdr_obj, dict):
            raise ValueError(f"{path}: header JSON is not an object")
        data_off = 8 + hlen
        pad = (align - (data_off % align)) % align
        new_hlen = hlen + pad
        check_off = (8 + new_hlen) if apply else data_off
        internal_count, examples = find_internal_misaligned(hdr_obj, check_off, align)
        internal_suffix = f", internal_misaligned={internal_count}, examples={examples}" if internal_count > 0 else ""
        if pad == 0:
            if internal_count > 0:
                print(f"{'warn' if apply else 'misalign'} {path} (data_off={data_off}{internal_suffix})")
            else:
                print(f"ok      {path} (data_off={data_off})")
            return 0, internal_count
        print(f"{'pad' if apply else 'misalign'} {path} (data_off={data_off} -> {8 + new_hlen}, +{pad}B{internal_suffix})")
        if not apply:
            return pad, internal_count
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(struct.pack("<Q", new_hlen))
                out.write(header)
                out.write(b" " * pad)
                shutil.copyfileobj(f, out, length=16 * 1024 * 1024)
                out.flush()
                os.fsync(out.fileno())
            os.chmod(tmp, path.stat().st_mode & 0o7777)
            os.replace(tmp, path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    return pad, internal_count


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", help=".safetensors files or directories")
    ap.add_argument("--align", type=int, default=128, help="byte alignment (default: 128)")
    ap.add_argument("--follow-symlinks", action="store_true", help="resolve and modify symlink targets on --apply")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="dry-run check (default)")
    mode.add_argument("--apply", action="store_true", help="rewrite headers atomically")
    args = ap.parse_args()
    if args.align <= 0:
        ap.error("--align must be positive")
    try:
        paths = collect_paths(args.paths, args.apply, args.follow_symlinks)
        if args.apply and not args.follow_symlinks:
            for path in paths:
                if path.is_symlink():
                    raise ValueError(f"refusing to rewrite symlink without --follow-symlinks: {path}")
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    misaligned = 0
    for path in paths:
        try:
            pad, internal_count = pad_file(path, args.align, args.apply, args.follow_symlinks)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if pad != 0 or internal_count != 0:
            misaligned += 1
    return 1 if (not args.apply and misaligned > 0) else 0


if __name__ == "__main__":
    sys.exit(main())
