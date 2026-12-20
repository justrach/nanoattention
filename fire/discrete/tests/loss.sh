#!/bin/sh
# Fire and Metal run the three production kernels. Python checks their outputs.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to a bootstrapped Fire checkout}"
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/fire-d-loss.XXXXXXXX")
trap 'rm -r "$work"' EXIT
cp "$here/../loss.metal" "$work"
xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c "$work/loss.metal" -o "$work/check.air"
cat "$here/../../nemochonk/base.fire" "$here/loss.fire" > "$work/check.fire"
compiler="$FIRELANG_ROOT/.fire-build/firec"
"$compiler" --check < "$work/check.fire"
"$compiler" < "$work/check.fire" > "$work/check.o"
sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$work/check.o" "$work/runner"
"${PYTHON:-python3}" -B "$here/loss.py" "$work"
