#!/bin/sh
# Only runtime helpers, matrix arithmetic and AdamW are shared with the LM.
set -eu
root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to a bootstrapped checkout}"
case ${JEPA_VARIANT:-retrieval} in
  retrieval) mode=false; suffix='' ;;
  conditioner) mode=true; suffix=-condition ;;
  *) echo "Expected retrieval or conditioner" >&2; exit 2 ;;
esac
out=${OUT_DIR:-"$root/build/jepa$suffix"}
mkdir -p "$out"
base="$root/fire/nemochonk/base.fire"
t="$root/fire/train"
j="$root/fire/jepa"
{
  sed '/^partial def mGemm(/,$d' "$base" | sed 's/nano-nemochonk/fire-jepa/g'
  sed -n '/^partial def mZeroBuf(/,/^partial def profAdd(/{ /^partial def profAdd(/!p; }' "$base"
  cat "$t/pso.fire" "$t/optimizer.fire" "$t/schedule.fire"
  sed -n '/^def matrixSize(/,/^def blockIndex(/{ /^def blockIndex(/!p; }; /^def tileCount(/,/^partial def act(/{ /^partial def act(/!p; }; /^partial def param(/,/^partial def allocBlocks(/{ /^partial def allocBlocks(/!p; }' "$t/engine.fire"
  sed -e 's/mSetP3(ctx, 1024, n, k)/mSetP3(ctx, 128, n, k)/' -e 's/then tileCount(n) else 16;/then tileCount(n) else 2;/' "$t/linear.fire"
  sed '/^-- Profile 2/,$d' "$t/log.fire"
  echo "def jConditionMode() : bool := $mode"
  for name in model io graph main; do cat "$j/$name.fire"; echo; done
} > "$out/jepa.fire"
grep -q 'mSetP3(ctx, 128, n, k)' "$out/jepa.fire"
grep -q 'then tileCount(n) else 2;' "$out/jepa.fire"
cat "$t/gemm.metal" "$t/altgemm.metal" "$t/optimizer.metal" "$j/element.metal" "$j/diffusion.metal" "$j/reduce.metal" > "$out/jepa.metal"
xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c "$out/jepa.metal" -o "$out/jepa.air"
compiler="$FIRELANG_ROOT/.fire-build/firec"
"$compiler" --check < "$out/jepa.fire"
"$compiler" < "$out/jepa.fire" > "$out/jepa.o"
sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$out/jepa.o" "$out/fire-jepa"
"$FIRELANG_ROOT/fire" axioms "$out/jepa.fire" > "$out/axioms.txt"
nm -u "$out/fire-jepa" > "$out/imports.txt"
otool -L "$out/fire-jepa" > "$out/links.txt"
if grep -iE 'mlx|torch|python|zig' "$out/links.txt" "$out/imports.txt"; then exit 1; fi
echo "Built $out/fire-jepa"
