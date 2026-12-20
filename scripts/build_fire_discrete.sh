#!/bin/sh
# Only runtime helpers, matrix arithmetic and AdamW are shared with the LM.
set -eu
root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to a bootstrapped checkout}"
out=${OUT_DIR:-"$root/build/discrete"}
mkdir -p "$out"
base="$root/fire/nemochonk/base.fire"
t="$root/fire/train"
j="$root/fire/discrete"
{
  sed '/^partial def mGemm(/,$d' "$base" | sed 's/nano-nemochonk/fire-discrete/g'
  sed -n '/^partial def mZeroBuf(/,/^partial def profAdd(/{ /^partial def profAdd(/!p; }' "$base"
  cat "$t/pso.fire" "$t/optimizer.fire" "$t/schedule.fire"
  sed -n '/^def matrixSize(/,/^def blockIndex(/{ /^def blockIndex(/!p; }; /^def tileCount(/,/^partial def act(/{ /^partial def act(/!p; }; /^partial def param(/,/^partial def allocBlocks(/{ /^partial def allocBlocks(/!p; }' "$t/engine.fire"
  cat "$t/linear.fire"
  sed '/^-- Profile 2/,$d' "$t/log.fire"
  for name in model io graph main; do cat "$j/$name.fire"; echo; done
} > "$out/discrete.fire"
cat "$t/gemm.metal" "$t/altgemm.metal" "$t/optimizer.metal" "$root/fire/jepa/element.metal" "$j/mask.metal" "$j/mix.metal" "$j/loss.metal" > "$out/discrete.metal"
xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c "$out/discrete.metal" -o "$out/discrete.air"
compiler="$FIRELANG_ROOT/.fire-build/firec"
"$compiler" --check < "$out/discrete.fire"
"$compiler" < "$out/discrete.fire" > "$out/discrete.o"
sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$out/discrete.o" "$out/fire-discrete"
"$FIRELANG_ROOT/fire" axioms "$out/discrete.fire" > "$out/axioms.txt"
nm -u "$out/fire-discrete" > "$out/imports.txt"
otool -L "$out/fire-discrete" > "$out/links.txt"
if grep -iE 'mlx|torch|python|zig' "$out/links.txt" "$out/imports.txt"; then exit 1; fi
echo "Built $out/fire-discrete"
