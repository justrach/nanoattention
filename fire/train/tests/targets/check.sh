#!/bin/sh
# Only the transformer blocks are bypassed. All other target operations
# use the real checked Fire host code and Metal kernels.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to a bootstrapped Fire checkout}"
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/fire-targets.XXXXXXXX")
trap 'rm -r "$work"' EXIT
src="$here/../.."
for model in ${FIRE_MODEL:-20m 3b}; do
  case "$model" in
    20m|20m-study) compact=true; width=512 ;;
    3b) compact=false; width=3072 ;;
    *) echo "Unknown FIRE_MODEL" >&2; exit 2 ;;
  esac
  echo "Checking $model target cache"
  {
    cat "$src/../nemochonk/base.fire"
    echo "def compactModel() : bool := $compact"
    cat "$src/pso.fire" "$src/tokens.fire" "$src/element.fire"
    echo 'partial def forwardLayers(e: u64, i: u64) : u64 uses [Console.Write, Metal, Store] := 0'
    cat "$src/targets.fire" "$here/check.fire"
  } > "$work/check.fire"
  "$FIRELANG_ROOT/.fire-build/firec" < "$work/check.fire" > "$work/check.o"
  sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$work/check.o" "$work/check"
  {
    if [ "$compact" = true ]; then echo '#define FIRE_COMPACT 1'; fi
    cat "$src/tokens.metal" "$src/element.metal" "$src/targets.metal"
  } > "$work/check.metal"
  "${PYTHON:-python3}" -B "$here/oracle.py" "$work" "$width"
done
