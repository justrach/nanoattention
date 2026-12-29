#!/bin/sh
# Compare all three production kernels to an independent NumPy implementation.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to a bootstrapped Fire checkout}"
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/fire-mask.XXXXXXXX")
trap 'rm -r "$work"' EXIT
cat "$here/../../nemochonk/base.fire" "$here/../../train/pso.fire" "$here/mask.fire" > "$work/check.fire"
cp "$here/../mask.metal" "$work/"
"$FIRELANG_ROOT/.fire-build/firec" < "$work/check.fire" > "$work/check.o"
sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$work/check.o" "$work/check"
"${PYTHON:-python3}" -B "$here/mask.py" "$work"
