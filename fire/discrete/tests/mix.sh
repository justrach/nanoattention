#!/bin/sh
# FIRELANG_ROOT points to a bootstrapped Fire checkout. PYTHON needs NumPy.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT}"
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/fire-d-mix.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cp "$here"/../mix.metal "$work"
xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c "$work/mix.metal" -o "$work/check.air"
cat "$here"/../../nemochonk/base.fire "$here"/mix.fire > "$work/check.fire"
compiler="$FIRELANG_ROOT/.fire-build/firec"
"$compiler" --check < "$work/check.fire"
"$compiler" < "$work/check.fire" > "$work/check.o"
sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$work/check.o" "$work/runner"
"${PYTHON:-python3}" -B "$here"/mix.py "$work"
