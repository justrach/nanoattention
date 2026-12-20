#!/bin/sh
# Fire and Metal execute every operation. Python/NumPy provide the CPU oracle.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to a bootstrapped Fire checkout}"
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
compiler="$FIRELANG_ROOT/.fire-build/firec"
work=$(mktemp -d "${TMPDIR:-/tmp}/fire-element.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cat "$here"/../../../nemochonk/base.fire "$here"/prelude.fire "$here"/../../element.fire "$here"/runner.fire > "$work"/run.fire
"$compiler" < "$work"/run.fire > "$work"/run.o
# Deliberately break the group coverage contract.
sed 's/^:= width$/:= width - 1/' "$work"/run.fire > "$work"/bad.fire
if "$compiler" --check < "$work"/bad.fire 2>"$work"/failure.txt; then
    echo "under-dispatch mutation escaped verification" >&2
    exit 1
fi
grep -q 'cannot prove postcondition' "$work"/failure.txt
sh "$FIRELANG_ROOT"/bootstrap/link.sh program "$work"/run.o "$work"/runner
cp "$here"/../../element.metal "$work"
cd "$work"
"${PYTHON:-python3}" "$here"/oracle.py
