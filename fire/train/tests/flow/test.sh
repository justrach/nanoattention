#!/bin/sh
# Small standalone gradient and masking test. Python is the CPU oracle only.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to a bootstrapped Fire checkout}"
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/fire-flow.XXXXXXXX")
trap 'rm -r "$work"' EXIT
compiler="$FIRELANG_ROOT/.fire-build/firec"
src="$here/../.."
for model in ${FIRE_MODEL:-20m 3b}; do
  case "$model" in
    20m|20m-study) compact=true; width=512 ;;
    3b) compact=false; width=3072 ;;
    *) echo "Unknown FIRE_MODEL" >&2; exit 2 ;;
  esac
  echo "Checking $model flow gradients"
  {
    cat "$src/../nemochonk/base.fire"
    echo "def compactModel() : bool := $compact"
    cat "$src/pso.fire" "$src/optimizer.fire" \
        "$src/engine.fire" "$src/flow.fire" "$here/check.fire"
  } > "$work/check.fire"
  "$compiler" --check < "$work/check.fire"
  "$compiler" < "$work/check.fire" > "$work/check.o"
  sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$work/check.o" "$work/runner"
  {
    if [ "$compact" = true ]; then echo '#define FIRE_COMPACT 1'; fi
    cat "$src/optimizer.metal" "$src/flow.metal"
  } > "$work/flow.metal"
  "${PYTHON:-python3}" -B "$here/oracle.py" "$work" "$width"
done
