#!/bin/sh
set -eu

ROOT=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
FIRELANG_ROOT=${FIRELANG_ROOT:-$HOME/code/firelang}
FIREC=${FIREC:-$FIRELANG_ROOT/.fire-build/firec}
FIRE_CLI=${FIRE_CLI:-$FIRELANG_ROOT/fire}
LINK_SH=${LINK_SH:-$FIRELANG_ROOT/bootstrap/link.sh}
OUT_DIR=${OUT_DIR:-$ROOT/build/glimmer}

[ -x "$FIREC" ] || { echo "Missing firec at $FIREC" >&2; exit 1; }
[ -x "$FIRE_CLI" ] || { echo "Missing fire CLI at $FIRE_CLI" >&2; exit 1; }
[ -f "$LINK_SH" ] || { echo "Missing link.sh at $LINK_SH" >&2; exit 1; }
export PATH="$FIRELANG_ROOT/.fire-build:$PATH"
mkdir -p "$OUT_DIR"

check_axioms() {
    file="$1"
    label="$2"
    out=$("$FIRE_CLI" axioms "$file")
    echo "$out"
    printf '%s\n' "$out" | grep -q 'mode: checked' || { echo "ERROR: $label not in checked mode!" >&2; exit 1; }
    printf '%s\n' "$out" | grep -q 'proof: verified' || { echo "ERROR: $label proof not verified!" >&2; exit 1; }
    printf '%s\n' "$out" | grep -q 'non_standard_symbols: none' || { echo "ERROR: $label has non-standard symbols!" >&2; exit 1; }
}

echo "[build_glimmer_fire] 1/4 assembling checked FireLang sources (NO --system)..."
LC_ALL=C sed '/^[[:blank:]]*--/d' \
    "$ROOT/fire/glimmer/base.fire" \
    "$ROOT/fire/glimmer/json.fire" \
    "$ROOT/fire/glimmer/safetensors.fire" \
    "$ROOT/fire/glimmer/config.fire" \
    "$ROOT/fire/glimmer/o200k.fire" \
    "$ROOT/fire/glimmer/engine_load.fire" \
    "$ROOT/fire/glimmer/engine_step.fire" \
    "$ROOT/fire/glimmer/dflash2.fire" \
    "$ROOT/fire/glimmer/batch.fire" \
    "$ROOT/fire/glimmer/main.fire" > "$OUT_DIR/glimmer_runtime.fire"

LC_ALL=C sed '/^[[:blank:]]*--/d' \
    "$ROOT/fire/glimmer/base.fire" \
    "$ROOT/fire/glimmer/json.fire" \
    "$ROOT/fire/glimmer/safetensors.fire" \
    "$ROOT/fire/glimmer/vision_main.fire" > "$OUT_DIR/glimmer_vision.fire"

LM_BYTES=$(wc -c < "$OUT_DIR/glimmer_runtime.fire" | tr -d '[:space:]')
VIS_BYTES=$(wc -c < "$OUT_DIR/glimmer_vision.fire" | tr -d '[:space:]')
echo "  nano-glimmer source:        ${LM_BYTES} bytes (limit 262144)"
echo "  nano-glimmer-vision source: ${VIS_BYTES} bytes (limit 262144)"
if [ "$LM_BYTES" -gt 262144 ]; then
    echo "ERROR: glimmer_runtime.fire exceeds 262144 bytes!" >&2
    exit 1
fi
if [ "$VIS_BYTES" -gt 262144 ]; then
    echo "ERROR: glimmer_vision.fire exceeds 262144 bytes!" >&2
    exit 1
fi

echo "[build_glimmer_fire] 2/4 verifying proofs & compiling (default checked mode)..."
check_axioms "$OUT_DIR/glimmer_runtime.fire" "nano-glimmer"
check_axioms "$OUT_DIR/glimmer_vision.fire" "nano-glimmer-vision"
"$FIREC" < "$OUT_DIR/glimmer_runtime.fire" > "$OUT_DIR/glimmer_runtime.o"
"$FIREC" < "$OUT_DIR/glimmer_vision.fire" > "$OUT_DIR/glimmer_vision.o"

echo "[build_glimmer_fire] 3/4 Metal 3.2 + Metal 4.x shader check..."
if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
    xcrun -sdk macosx metal -std=metal3.2 -Wall -Werror -c "$ROOT/src/glimmer/gl_kernels_m3.metal" -o "$OUT_DIR/gl_kernels_m3.air"
    xcrun -sdk macosx metal -std=metal3.2 -Wall -Werror -c "$ROOT/src/glimmer/gl_vision.metal" -o "$OUT_DIR/gl_vision.air"
    xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c "$ROOT/src/glimmer/gl_kernels_m4.metal" -o "$OUT_DIR/gl_kernels_m4.air"
    xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c "$ROOT/src/glimmer/gl_vision_m4.metal" -o "$OUT_DIR/gl_vision_m4.air"
    if printf '' | xcrun -sdk macosx metal -std=metal4.1 -x metal - -c -o /dev/null >/dev/null 2>&1; then
        xcrun -sdk macosx metal -std=metal4.1 -Wall -Werror -c "$ROOT/src/glimmer/gl_kernels_m4.metal" -o "$OUT_DIR/gl_kernels_m41.air"
        xcrun -sdk macosx metal -std=metal4.1 -Wall -Werror -c "$ROOT/src/glimmer/gl_vision_m4.metal" -o "$OUT_DIR/gl_vision_m41.air"
    fi
elif [ "${GL_SKIP_AIR:-0}" = "1" ]; then
    echo "  skipping offline .air check (GL_SKIP_AIR=1 on CLT-only host; runtime Metal compile validates shaders)"
else
    echo "ERROR: xcrun metal compiler unavailable; set GL_SKIP_AIR=1 to skip offline .air check" >&2
    exit 1
fi

echo "[build_glimmer_fire] 4/4 linking checked binaries (0-Python, 0-Zig, 0-Torch)..."
/bin/sh "$LINK_SH" program "$OUT_DIR/glimmer_runtime.o" "$OUT_DIR/nano-glimmer"
/bin/sh "$LINK_SH" program "$OUT_DIR/glimmer_vision.o" "$OUT_DIR/nano-glimmer-vision"

for BIN in "$OUT_DIR/nano-glimmer" "$OUT_DIR/nano-glimmer-vision"; do
    if otool -L "$BIN" | grep -qiE 'python|torch|zig'; then
        echo "ERROR: forbidden runtime dependency in $BIN!" >&2
        otool -L "$BIN" >&2
        exit 1
    fi
done

echo "OK: $OUT_DIR/nano-glimmer (${LM_BYTES} B), $OUT_DIR/nano-glimmer-vision (${VIS_BYTES} B)"
ls -lh "$OUT_DIR/nano-glimmer" "$OUT_DIR/nano-glimmer-vision"
otool -L "$OUT_DIR/nano-glimmer" "$OUT_DIR/nano-glimmer-vision"
