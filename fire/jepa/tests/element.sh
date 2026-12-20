#!/bin/sh
# FIRELANG_ROOT points to a bootstrapped Fire checkout. PYTHON needs NumPy.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT}"
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/fire-je-element.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cp "$here"/../element.metal "$work"
xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c "$work/element.metal" -o "$work/check.air"
cat "$here"/../../nemochonk/base.fire "$here"/element.fire > "$work/check.fire"
compiler="$FIRELANG_ROOT/.fire-build/firec"
"$compiler" --check < "$work/check.fire"
"$compiler" < "$work/check.fire" > "$work/check.o"
sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$work/check.o" "$work/runner"
"${PYTHON:-python3}" -B "$here"/element.py "$work"
