#!/bin/sh
# Compile the production Metal kernels and compare to a float64 CPU oracle.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to a bootstrapped Fire checkout}"
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/fire-diffusion.XXXXXXXX")
trap 'rm -r "$work"' EXIT
cat "$here/../../nemochonk/base.fire" "$here/diffusion.fire" > "$work/check.fire"
cp "$here/../diffusion.metal" "$work/"
"$FIRELANG_ROOT/.fire-build/firec" < "$work/check.fire" > "$work/check.o"
sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$work/check.o" "$work/check"
"${PYTHON:-python3}" -B "$here/diffusion.py" "$work"
