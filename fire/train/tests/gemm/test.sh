#!/bin/sh
# Uses only the bootstrapped Fire compiler, its native runtime and Metal 4.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to a bootstrapped Fire checkout}"
root=$(cd "$FIRELANG_ROOT" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
train=$(cd "$here/../.." && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/fire-gemm.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
{
    cat "$train/../nemochonk/base.fire" "$train/pso.fire"
    sed -n '/^def tileCount(/,/^:=/p' "$train/engine.fire"
    cat "$train/linear.fire" "$here/check.fire"
} > "$work/check.fire"
cat "$train/gemm.metal" "$train/altgemm.metal" > "$work/gemm.metal"
"$root/.fire-build/firec" < "$work/check.fire" > "$work/check.o"
sh "$root/bootstrap/link.sh" program "$work/check.o" "$work/check"
(cd "$work" && ./check)
