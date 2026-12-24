#!/bin/sh
# Fire and Metal execute every operation. Python/NumPy provide the CPU oracle.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to a bootstrapped Fire checkout}"
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
compiler="$FIRELANG_ROOT/.fire-build/firec"
work=$(mktemp -d "${TMPDIR:-/tmp}/fire-element.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
for model in 20m 3b; do
    echo "Checking $model element kernels"
    if [ "$model" = 20m ]; then compact=true; else compact=false; fi
    {
        cat "$here"/../../../nemochonk/base.fire
        echo "def compactModel() : bool := $compact"
        cat "$here"/prelude.fire "$here"/../../element.fire "$here"/runner.fire
    } > "$work"/run.fire
    "$compiler" < "$work"/run.fire > "$work"/run.o
    # Deliberately break the group coverage contract.
    sed 's/^:= width$/:= width - 1/' "$work"/run.fire > "$work"/bad.fire
    if "$compiler" --check < "$work"/bad.fire 2>"$work"/failure.txt; then
        echo "under-dispatch mutation escaped verification" >&2
        exit 1
    fi
    grep -q 'cannot prove postcondition' "$work"/failure.txt
    sh "$FIRELANG_ROOT"/bootstrap/link.sh program "$work"/run.o "$work"/runner
    {
        if [ "$model" = 20m ]; then echo '#define FIRE_COMPACT 1'; fi
        cat "$here"/../../element.metal
    } > "$work"/element.metal
    (cd "$work" && "${PYTHON:-python3}" "$here"/oracle.py "$model")
done
