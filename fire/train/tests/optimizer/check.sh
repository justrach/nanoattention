#!/bin/sh
# Compile the same checked optimizer as the trainer with a small test harness.
# Python only checks the recorded outputs using scalar math in the standard library.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to the bootstrapped Fire checkout}"
fire=$(cd "$FIRELANG_ROOT" && pwd)
root=$(CDPATH='' cd "$(dirname "$0")/../../../.." && pwd)
cd "$root"
work=$(mktemp -d "${TMPDIR:-/tmp}/fire-adam-check.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
src=fire/train
testdir="$src/tests/optimizer"
{
  sed '/^partial def mGemm(/,$d' fire/nemochonk/base.fire
  cat "$src/pso.fire" "$src/optimizer.fire" "$testdir/check.fire"
} > "$work/check.fire"
"$fire/.fire-build/firec" --check < "$work/check.fire"
"$fire/.fire-build/firec" < "$work/check.fire" > "$work/check.o"
sh "$fire/bootstrap/link.sh" program "$work/check.o" "$work/check"
"$work/check" > "$work/check.out"
python3 -B "$testdir/oracle.py" "$work/check.out"
