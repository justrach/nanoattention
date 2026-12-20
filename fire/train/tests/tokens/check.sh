#!/bin/sh
# Run from any directory. PYTHON must point to a Python with NumPy installed.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to a bootstrapped Fire checkout}"
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/fire-tokens.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
src="$here/../.."
cat "$src/../nemochonk/base.fire" "$src/pso.fire" "$src/tokens.fire" "$here/check.fire" > "$work/check.fire"
"$FIRELANG_ROOT/.fire-build/firec" < "$work/check.fire" > "$work/check.o"
sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$work/check.o" "$work/check"
cp "$src/tokens.metal" "$work"
"${PYTHON:-python3}" -B "$here/oracle.py" "$work"
