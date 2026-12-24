#!/bin/sh
set -eu
root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
: "${FIRELANG_ROOT:?Point FIRELANG_ROOT at a bootstrapped Fire checkout}"
compiler="$FIRELANG_ROOT/.fire-build/firec"
case "${FIRE_MODEL:-3b}" in
  3b) compact=false; suffix= ;;
  20m) compact=true; suffix=-20m ;;
  *) echo 'FIRE_MODEL must be 20m or 3b' >&2; exit 2 ;;
esac
out=${OUT_DIR:-"$root/build/decode$suffix"}
mkdir -p "$out"
src="$root/fire/train"
base="$root/fire/nemochonk/base.fire"
{
  sed '/^partial def mGemm(/,$d' "$base"
  sed -n '/^partial def mZeroBuf(/,/^partial def profAdd(/{ /^partial def profAdd(/!p; }' "$base"
  echo "def compactModel() : bool := $compact"
  echo 'def studyMode() : bool := false'
  cat "$src/pso.fire" "$src/shape.fire"
  sed '/^partial def ckWrite(/,$d' "$src/checkpoint.fire"
  cat "$src/decode/decode.fire"
} > "$out/decode.fire"
{
  if [ "$compact" = true ]; then echo '#define FIRE_COMPACT 1'; fi
  cat "$src/shape.metal" "$src/element.metal" "$src/decode/decode.metal"
} > "$out/decode.metal"
xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c "$out/decode.metal" -o "$out/decode.air"
"$compiler" --check < "$out/decode.fire"
"$compiler" < "$out/decode.fire" > "$out/decode.o"
sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$out/decode.o" "$out/fire-decode"
"$FIRELANG_ROOT/fire" axioms "$out/decode.fire" > "$out/axioms.txt"
nm -u "$out/fire-decode" > "$out/imports.txt"
otool -L "$out/fire-decode" > "$out/links.txt"
if grep -iE 'mlx|torch|python|zig' "$out/links.txt" "$out/imports.txt"; then exit 1; fi
echo "Built $out/fire-decode"
