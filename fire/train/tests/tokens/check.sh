#!/bin/sh
# Run from any directory. PYTHON must point to a Python with NumPy installed.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to a bootstrapped Fire checkout}"
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/fire-tokens.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
src="$here/../.."
case "${FIRE_MODEL:-3b}" in
  3b) compact=false; width=3072 ;;
  20m) compact=true; width=512 ;;
  *) echo "FIRE_MODEL must be 3b or 20m" >&2; exit 1 ;;
esac
{
  cat "$src/../nemochonk/base.fire"
  echo "def compactModel() : bool := $compact"
  cat "$src/pso.fire" "$src/tokens.fire" "$here/check.fire"
} > "$work/check.fire"
"$FIRELANG_ROOT/.fire-build/firec" < "$work/check.fire" > "$work/check.o"
sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$work/check.o" "$work/check"
{
  if [ "$compact" = true ]; then echo '#define FIRE_COMPACT 1'; fi
  cat "$src/tokens.metal"
} > "$work/tokens.metal"
"${PYTHON:-python3}" -B "$here/oracle.py" "$work" "$width"
