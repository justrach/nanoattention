#!/usr/bin/env python3
"""Build helper invoking Fire compilers (firec --system / fire zig-lib) into Zig cache outputs."""
import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("system")
    s.add_argument("--firec", required=True)
    s.add_argument("--symbol", required=True)
    s.add_argument("--src", required=True)
    s.add_argument("--out", required=True)

    z = sub.add_parser("zig-lib")
    z.add_argument("--fire", required=True)
    z.add_argument("--src", required=True)
    z.add_argument("--out-obj", required=True)
    z.add_argument("--out-zig", required=True)

    c = sub.add_parser("checked-lib")
    c.add_argument("--fire", required=True)
    c.add_argument("--firec", required=True)
    c.add_argument("--symbol", required=True)
    c.add_argument("--src", required=True)
    c.add_argument("--out-obj", required=True)
    c.add_argument("--out-zig", required=True)

    args = p.parse_args()
    if args.cmd == "system":
        src_bytes = Path(args.src).read_bytes()
        res = subprocess.run([args.firec, "--system", args.symbol], input=src_bytes, capture_output=True)
        if res.returncode != 0:
            raise SystemExit(res.stderr.decode("utf-8", "replace"))
        Path(args.out).write_bytes(res.stdout)
    elif args.cmd == "checked-lib":
        with tempfile.TemporaryDirectory(prefix="fire-checked-lib-") as td:
            prefix = Path(td) / "mod"
            env = os.environ.copy()
            env.setdefault("PKG_CONFIG_PATH", "/opt/nanobrew/prefix/Cellar/z3/4.15.4/lib/pkgconfig")
            res = subprocess.run(
                [args.fire, "zig-lib", "--compiler", args.firec, "--symbol", args.symbol, args.src, "-o", str(prefix)],
                capture_output=True, text=True, env=env,
            )
            if res.returncode != 0:
                raise SystemExit(res.stderr or res.stdout)
            shutil.copyfile(f"{prefix}.o", args.out_obj)
            shutil.copyfile(f"{prefix}.zig", args.out_zig)
    else:
        with tempfile.TemporaryDirectory(prefix="fire-zig-lib-") as td:
            prefix = Path(td) / "mod"
            env = os.environ.copy()
            env.setdefault("PKG_CONFIG_PATH", "/opt/nanobrew/prefix/Cellar/z3/4.15.4/lib/pkgconfig")
            res = subprocess.run([args.fire, "zig-lib", args.src, "-o", str(prefix)],
                                 capture_output=True, text=True, env=env)
            if res.returncode != 0:
                raise SystemExit(res.stderr or res.stdout)
            shutil.copyfile(f"{prefix}.o", args.out_obj)
            shutil.copyfile(f"{prefix}.zig", args.out_zig)


if __name__ == "__main__":
    main()
