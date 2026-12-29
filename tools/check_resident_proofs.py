#!/usr/bin/env python3
"""Build kernel-checked Lean proofs and compare the generated native bindings.

Default mode never rewrites an artifact. --generate intentionally writes the
emitter output directly; subsequent native builds should run the default mode.
Requires the pinned Lean toolchain and lake, with Std only (no dependencies).
"""
from __future__ import annotations

import argparse
import difflib
from pathlib import Path
import re
import subprocess
import sys

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
CLS_THEOREMS = (
    "Cls.cls_constants_valid",
    "Cls.budget_partition_exact",
    "Cls.hippo_token_cap_fits",
    "Cls.hippo_token_cap_u32_bounds",
    "Cls.bloom_probe_in_bounds",
    "Cls.bloom_probes_distinct_full",
    "Cls.bloom_probes_distinct",
    "Cls.bloom_probe_u64_exact",
    "Cls.bloom_saturation_monotone",
    "Cls.spill_fail_closed_iff",
    "Cls.spill_clean_disjoint",
    "Cls.span_geometry_bounded",
    "Cls.lora_pack_monotone_and_disjoint",
)


TREE_WY_THEOREMS = (
    "TreeWy.WyRing.euler_neumann_telescope",
    "TreeWy.WyRing.euler_neumann_exact",
    "TreeWy.WyRing.schur_merge_nilpotent2_exact",
    "TreeWy.WyRing.leaf4_wy_exact",
    "TreeWy.WyRing.tree_wy_depth7_exact",
    "TreeWy.WyRing.chunk_wy_m32_exact",
    "TreeWy.WyRing.chunk_wy_m64_exact",
    "TreeWy.WyRing.block2x2_schur_euler_exact",
    "TreeWy.WyRing.block3x3_schur_euler_exact",
    "TreeWy.strict_lower_pow_band",
    "TreeWy.strict_lower_tri_nilpotent",
    "TreeWy.strict_lower_euler_exact",
    "TreeWy.tree_ancestor_pow_depth",
    "TreeWy.tree_ancestor_nilpotent",
    "TreeWy.tree_ancestor_euler_exact",
    "TreeWy.nemochonk_euler_wy_bounds",
)


def audit_module_axioms(proofs: Path, module_name: str, theorems: tuple[str, ...]) -> None:
    script = f"import {module_name}\n" + "\n".join(f"#print axioms {t}" for t in theorems) + "\n"
    proc = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        cwd=proofs,
        input=script.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    output = (proc.stdout or b"").decode("utf-8", errors="replace")
    seen: set[str] = set()
    for line in output.splitlines():
        m_none = re.match(r"^'([^']+)' does not depend on any axioms$", line.strip())
        if m_none:
            seen.add(m_none.group(1))
            continue
        m_dep = re.match(r"^'([^']+)' depends on axioms: \[([^\]]*)\]$", line.strip())
        if m_dep:
            thm = m_dep.group(1)
            seen.add(thm)
            axioms = {a.strip() for a in m_dep.group(2).split(",") if a.strip()}
            disallowed = axioms - ALLOWED_AXIOMS
            if disallowed:
                raise RuntimeError(
                    f"Disallowed axioms in {thm}: {sorted(disallowed)}"
                )
    if proc.stdout is not None:
        missing = [t for t in theorems if t not in seen]
        if missing:
            raise RuntimeError(f"Missing axiom audit output for: {missing}")


def audit_tree_wy_axioms(proofs: Path) -> None:
    audit_module_axioms(proofs, "TreeWyProofs", TREE_WY_THEOREMS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="write generated bindings")
    args = parser.parse_args()
    zig = Path(__file__).resolve().parents[1]
    proofs = zig / "proofs"
    try:
        subprocess.run(["lake", "build"], cwd=proofs, check=True)
        subprocess.run(["lake", "env", "lean", "Speculative.lean"], cwd=proofs, check=True)
        subprocess.run(["lake", "env", "lean", "Prefetch.lean"], cwd=proofs, check=True)
        subprocess.run(["lake", "env", "lean", "Transpose.lean"], cwd=proofs, check=True)
        subprocess.run(["lake", "env", "lean", "Prepared.lean"], cwd=proofs, check=True)
        audit_tree_wy_axioms(proofs)
        audit_module_axioms(proofs, "ClsProofs", CLS_THEOREMS)
        emitter = proofs / ".lake" / "build" / "bin" / "resident_emit"
        # Obtain all results before touching any destination.
        generated = [
            (zig / "src" / filename, subprocess.run(
                [str(emitter), mode], cwd=proofs, check=True,
                stdout=subprocess.PIPE).stdout)
            for filename, mode in (("resident_plan.zig", "--zig"),
                                   ("resident_plan.metal", "--metal"),
                                   ("replay_limits.h", "--replay-c"),
                                   ("mega/inkling_plan.zig", "--inkling-zig"),
                                   ("mega/inkling_plan.metal", "--inkling-metal"),
                                   ("mega/cls/plan.zig", "--cls-zig"))
        ]
        failed = False
        for path, expected in generated:
            if args.generate:
                path.write_bytes(expected)
                print(f"Generated {path.relative_to(zig)}")
                continue
            actual = path.read_bytes() if path.exists() else b""
            if actual != expected:
                failed = True
                print(f"Binding drift: {path.relative_to(zig)}", file=sys.stderr)
                diff = difflib.unified_diff(
                    actual.decode("utf-8", errors="replace").splitlines(),
                    expected.decode("utf-8").splitlines(),
                    fromfile="checked-in artifact", tofile="Lean emitter", lineterm="")
                for line in diff:
                    print(line, file=sys.stderr)
        if failed:
            print("Run python3 tools/check_resident_proofs.py --generate to regenerate.",
                  file=sys.stderr)
            return 1
        print("Resident proofs and bindings verified." if not args.generate
              else "Resident proofs built; bindings generated.")
        return 0
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Resident proof check failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
