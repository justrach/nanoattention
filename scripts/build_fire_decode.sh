#!/bin/sh
set -eu
root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
: "${FIRELANG_ROOT:?Point FIRELANG_ROOT at a bootstrapped Fire checkout}"
compiler="$FIRELANG_ROOT/.fire-build/firec"
out=${OUT_DIR:-"$root/build/decode"}
mkdir -p "$out"
src="$root/fire/train"
base="$root/fire/nemochonk/base.fire"
{
  sed '/^partial def mGemm(/,$d' "$base"
  sed -n '/^partial def mZeroBuf(/,/^partial def profAdd(/{ /^partial def profAdd(/!p; }' "$base"
  cat "$src/pso.fire"
  sed '/^partial def ckWrite(/,$d' "$src/checkpoint.fire"
  cat "$src/decode/decode.fire"
} > "$out/decode.fire"
cat "$src/element.metal" "$src/decode/decode.metal" > "$out/decode.metal"
xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c "$out/decode.metal" -o "$out/decode.air"
"$compiler" --check < "$out/decode.fire"
"$compiler" < "$out/decode.fire" > "$out/decode.o"
sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$out/decode.o" "$out/fire-decode"
"$FIRELANG_ROOT/fire" axioms "$out/decode.fire" > "$out/axioms.txt"
nm -u "$out/fire-decode" > "$out/imports.txt"
otool -L "$out/fire-decode" > "$out/links.txt"
if grep -iE 'mlx|torch|python|zig' "$out/links.txt" "$out/imports.txt"; then exit 1; fi
echo "Built $out/fire-decode"
