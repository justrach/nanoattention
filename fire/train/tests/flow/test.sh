#!/bin/sh
# Small standalone gradient and masking test. Python is the CPU oracle only.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to a bootstrapped Fire checkout}"
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/fire-flow.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
compiler="$FIRELANG_ROOT/.fire-build/firec"
cat "$here/../../../nemochonk/base.fire" "$here/../../pso.fire" "$here/check.fire" > "$work/check.fire"
"$compiler" --check < "$work/check.fire"
"$compiler" < "$work/check.fire" > "$work/check.o"
sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$work/check.o" "$work/runner"
cp "$here/../../flow.metal" "$work/"
cd "$work"
python3 -B "$here/oracle.py"
