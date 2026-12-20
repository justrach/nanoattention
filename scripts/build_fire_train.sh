#!/bin/sh
# Compile only checked Fire. Metal shaders load through the Fire runtime.
set -eu
root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
: "${FIRELANG_ROOT:?Point FIRELANG_ROOT at a bootstrapped Fire checkout}"
compiler="$FIRELANG_ROOT/.fire-build/firec"
out=${OUT_DIR:-"$root/build/train"}
mkdir -p "$out"
src="$root/fire/train"
# Use the common Store, printing and checked Metal primitives, not inference dispatch.
base="$root/fire/nemochonk/base.fire"
{
  sed '/^partial def mGemm(/,$d' "$base"
  sed -n '/^partial def mZeroBuf(/,/^partial def profAdd(/{ /^partial def profAdd(/!p; }' "$base"
  for mod in schedule pso optimizer engine linear tokens element attention flow graph targets checkpoint main; do
    cat "$src/$mod.fire"
    echo
  done
} > "$out/train.fire"
for mod in gemm altgemm tokens element attention optimizer flow targets; do
  cat "$src/$mod.metal"
  echo
done > "$out/train.metal"
xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c "$out/train.metal" -o "$out/train.air"
"$compiler" --check < "$out/train.fire"
"$compiler" < "$out/train.fire" > "$out/train.o"
sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$out/train.o" "$out/fire-train"
"$FIRELANG_ROOT/fire" axioms "$out/train.fire" > "$out/axioms.txt"
nm -u "$out/fire-train" > "$out/imports.txt"
otool -L "$out/fire-train" > "$out/links.txt"
if grep -iE 'mlx|torch|python|zig' "$out/links.txt" "$out/imports.txt"; then exit 1; fi
echo "Built $out/fire-train"
