#!/bin/sh
# Compile only checked Fire. Metal shaders load through the Fire runtime.
set -eu
root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
: "${FIRELANG_ROOT:?Point FIRELANG_ROOT at a bootstrapped Fire checkout}"
compiler="$FIRELANG_ROOT/.fire-build/firec"
case ${FIRE_MODEL:-3b} in
  3b) compact=false; suffix='' ;;
  20m) compact=true; suffix=-20m ;;
  20m-study) compact=true; suffix=-20m-study ;;
  *) echo "FIRE_MODEL must be 3b, 20m, or 20m-study" >&2; exit 2 ;;
esac
out=${OUT_DIR:-"$root/build/train$suffix"}
mkdir -p "$out"
src="$root/fire/train"
# Use the common Store, printing and checked Metal primitives, not inference dispatch.
base="$root/fire/nemochonk/base.fire"
{
  sed '/^partial def mGemm(/,$d' "$base"
  sed -n '/^partial def mZeroBuf(/,/^partial def profAdd(/{ /^partial def profAdd(/!p; }' "$base"
  echo "def compactModel() : bool := $compact"
  if [ "$suffix" = -20m-study ]; then
    echo 'def studyMode() : bool := true'
  else
    echo 'def studyMode() : bool := false'
  fi
  for mod in schedule pso shape optimizer engine linear tokens element attention flow graph targets checkpoint log; do
    cat "$src/$mod.fire"
    echo
  done
} > "$out/common.fire"
cat "$out/common.fire" "$src/main.fire" > "$out/train.fire"
cat "$out/common.fire" "$src/decode/eval_setup.fire" "$src/fit.fire" > "$out/fit.fire"
{
  if [ "$compact" = true ]; then echo '#define FIRE_COMPACT 1'; fi
  if [ "$suffix" = -20m-study ]; then echo '#define FIRE_SEGMENT8 1'; fi
  for mod in shape gemm altgemm tokens element attention optimizer flow targets metric; do
    cat "$src/$mod.metal"
    echo
  done
} > "$out/train.metal"
xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c "$out/train.metal" -o "$out/train.air"
for name in train fit; do
  "$compiler" --check < "$out/$name.fire"
  "$compiler" < "$out/$name.fire" > "$out/$name.o"
  sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$out/$name.o" "$out/fire-$name"
  prefix=
  if [ "$name" = fit ]; then prefix=fit-; fi
  "$FIRELANG_ROOT/fire" axioms "$out/$name.fire" > "$out/${prefix}axioms.txt"
  nm -u "$out/fire-$name" > "$out/${prefix}imports.txt"
  otool -L "$out/fire-$name" > "$out/${prefix}links.txt"
  if grep -iE 'mlx|torch|python|zig' "$out/${prefix}links.txt" "$out/${prefix}imports.txt"; then exit 1; fi
  echo "Built $out/fire-$name"
done
