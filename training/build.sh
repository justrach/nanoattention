#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${FIRE:?Set FIRE to the absolute path of the Fire driver}"
mkdir -p build
if [ "$#" -eq 0 ]; then set -- graph schedule adam greedy; fi
for module do
  case "$module" in
    greedy) src=../fire/greedy.fire ;;
    graph|schedule|adam) src="$module.fire" ;;
    *) exit 2 ;;
  esac
  "$FIRE" check "$src"
  "$FIRE" axioms "$src" --lib "fire_$module" > "build/$module.axioms"
  "$FIRE" build "$src" --lib "fire_$module" -o "build/$module.o"
  cc -dynamiclib "build/$module.o" -o "build/$module.dylib"
  nm -u "build/$module.dylib" > "build/$module.imports"
  otool -L "build/$module.dylib" > "build/$module.links"
  shasum -a 256 "$src" > "build/$module.sha256"
done
