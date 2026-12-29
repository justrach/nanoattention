#!/bin/sh
set -eu

ROOT=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
FIRELANG_ROOT=${FIRELANG_ROOT:-$HOME/firelang}
FIREC=${FIREC:-$FIRELANG_ROOT/.fire-build/firec}
FIRE_CLI=${FIRE_CLI:-$FIRELANG_ROOT/fire}
LINK_SH=${LINK_SH:-$FIRELANG_ROOT/bootstrap/link.sh}
OUT_DIR=${OUT_DIR:-$ROOT/build/ideogram}
CORE_ONLY=0

while [ $# -gt 0 ]; do
    case "$1" in
        --core-only) CORE_ONLY=1; shift ;;
        *) echo "usage: $0 [--core-only]" >&2; exit 1 ;;
    esac
done

[ -x "$FIREC" ] || { echo "Missing firec at $FIREC" >&2; exit 1; }
[ -x "$FIRE_CLI" ] || { echo "Missing fire CLI at $FIRE_CLI" >&2; exit 1; }
[ -f "$LINK_SH" ] || { echo "Missing link.sh at $LINK_SH" >&2; exit 1; }
export PATH="$FIRELANG_ROOT/.fire-build:$PATH"
mkdir -p "$OUT_DIR" "$ROOT/build"

check_axioms() {
    file="$1"
    label="$2"
    out=$("$FIRE_CLI" axioms "$file")
    echo "$out"
    printf '%s\n' "$out" | grep -q 'mode: checked' || { echo "ERROR: $label not in checked mode!" >&2; exit 1; }
    printf '%s\n' "$out" | grep -q 'proof: verified' || { echo "ERROR: $label proof not verified!" >&2; exit 1; }
    printf '%s\n' "$out" | grep -q 'non_standard_symbols: none' || { echo "ERROR: $label has non-standard symbols!" >&2; exit 1; }
}

echo "[build_ideogram_fire] 1/4 rewriting Metal shaders ([[buffer(8)]] -> [[buffer(11)]])..."
M3_SRC="$ROOT/src/ideogram/kernels_m3.metal"
M4_SRC="$ROOT/src/ideogram/kernels_m4.metal"
M3_OUT="$ROOT/build/ideogram_m3_fire.metal"
M4_OUT="$ROOT/build/ideogram_m4_fire.metal"
[ -f "$M3_SRC" ] || { echo "Missing $M3_SRC" >&2; exit 1; }
[ -f "$M4_SRC" ] || { echo "Missing $M4_SRC" >&2; exit 1; }

LC_ALL=C sed 's/\[\[buffer(8)\]\]/[[buffer(11)]]/g' "$M3_SRC" > "$M3_OUT"
{
    cat "$M3_OUT"
    printf '\n'
    LC_ALL=C sed 's/\[\[buffer(8)\]\]/[[buffer(11)]]/g' "$M4_SRC"
} > "$M4_OUT"

M3_BAD=$(grep -nE 'metal::mpp|tensor_ops|cooperative_tensor|matmul2d|convolution2d|metal_tensor|command_buffer|argument_table|MetalPerformancePrimitives|bfloat|mpp::|\[\[buffer\(8\)\]\]' "$M3_OUT" || true)
if [ -n "$M3_BAD" ]; then
    echo "ERROR: M3 shader purity check failed in $M3_OUT:" >&2
    printf '%s\n' "$M3_BAD" >&2
    exit 1
fi
M4_OLD=$(grep -nE '\[\[buffer\(8\)\]\]' "$M4_OUT" || true)
if [ -n "$M4_OLD" ]; then
    echo "ERROR: unrewritten [[buffer(8)]] in $M4_OUT:" >&2
    printf '%s\n' "$M4_OLD" >&2
    exit 1
fi
echo "  M3 purity check: 0 forbidden hits ($(wc -c < "$M3_OUT" | tr -d '[:space:]') B)"
echo "  M4 buffer(11) rewrite: 0 leftover buffer(8) ($(wc -c < "$M4_OUT" | tr -d '[:space:]') B)"

echo "[build_ideogram_fire] 2/4 assembling checked FireLang sources (NO --system)..."
if [ "$CORE_ONLY" -eq 1 ]; then
    ASSEMBLED="$OUT_DIR/ideogram_core.fire"
    {
        LC_ALL=C sed '/^[[:blank:]]*--/d;/^[[:blank:]]*$/d;s/^[[:blank:]]*//' \
            "$ROOT/fire/ideogram/base.fire" \
            "$ROOT/fire/ideogram/json.fire" \
            "$ROOT/fire/ideogram/safetensors.fire" \
            "$ROOT/fire/ideogram/config.fire" \
            "$ROOT/fire/ideogram/tokenizer.fire" \
            "$ROOT/fire/ideogram/png.fire"
        printf '\ndef main():u64:=0\n'
    } > "$ASSEMBLED"
    CORE_BYTES=$(wc -c < "$ASSEMBLED" | tr -d '[:space:]')
    echo "  core (T30 6 files + stub main): ${CORE_BYTES} bytes (budget <= 95000, combined limit 1048576)"
    if [ "$CORE_BYTES" -gt 95000 ]; then
        echo "ERROR: core Fire source exceeds 95000 bytes!" >&2
        exit 1
    fi
    echo "[build_ideogram_fire] 3/4 verifying proofs & compiling (--core-only)..."
    check_axioms "$ASSEMBLED" "nano-ideogram-core"
    "$FIREC" < "$ASSEMBLED" > "$OUT_DIR/ideogram_core.o"
    echo "[build_ideogram_fire] 4/4 skipped linking (--core-only)."
    echo "OK: core check passed (${CORE_BYTES} B)"
    exit 0
fi

ASSEMBLED="$OUT_DIR/ideogram_runtime.fire"
LC_ALL=C sed '/^[[:blank:]]*--/d;/^[[:blank:]]*$/d;s/^[[:blank:]]*//' \
    "$ROOT/fire/ideogram/base.fire" \
    "$ROOT/fire/ideogram/json.fire" \
    "$ROOT/fire/ideogram/safetensors.fire" \
    "$ROOT/fire/ideogram/config.fire" \
    "$ROOT/fire/ideogram/tokenizer.fire" \
    "$ROOT/fire/ideogram/png.fire" \
    "$ROOT/fire/ideogram/dit.fire" \
    "$ROOT/fire/ideogram/vae.fire" \
    "$ROOT/fire/ideogram/text_encoder.fire" \
    "$ROOT/fire/ideogram/pipeline.fire" \
    "$ROOT/fire/ideogram/main.fire" > "$ASSEMBLED"

SRC_BYTES=$(wc -c < "$ASSEMBLED" | tr -d '[:space:]')
echo "  nano-ideogram source: ${SRC_BYTES} bytes (limit 1048576)"
if [ "$SRC_BYTES" -gt 1048576 ]; then
    echo "ERROR: ideogram_runtime.fire exceeds 1048576 bytes!" >&2
    exit 1
fi

echo "[build_ideogram_fire] 3/4 verifying proofs & compiling (default checked mode)..."
check_axioms "$ASSEMBLED" "nano-ideogram"
"$FIREC" < "$ASSEMBLED" > "$OUT_DIR/ideogram_runtime.o"

if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
    xcrun -sdk macosx metal -std=metal3.2 -Wall -Werror -c "$M3_OUT" -o "$OUT_DIR/ideogram_m3_fire.air"
    xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c "$M4_OUT" -o "$OUT_DIR/ideogram_m4_fire.air"
    if printf '' | xcrun -sdk macosx metal -std=metal4.1 -x metal - -c -o /dev/null >/dev/null 2>&1; then
        xcrun -sdk macosx metal -std=metal4.1 -Wall -Werror -c "$M4_OUT" -o "$OUT_DIR/ideogram_m41_fire.air"
    fi
elif [ "${IDEO_SKIP_AIR:-0}" = "1" ]; then
    echo "  skipping offline .air check (IDEO_SKIP_AIR=1; runtime Metal compile validates shaders)"
else
    echo "ERROR: xcrun metal compiler unavailable; set IDEO_SKIP_AIR=1 to skip offline .air check" >&2
    exit 1
fi

echo "[build_ideogram_fire] 4/4 linking checked binary (0-Python, 0-Zig, 0-Torch)..."
/bin/sh "$LINK_SH" program "$OUT_DIR/ideogram_runtime.o" "$OUT_DIR/nano-ideogram"
if otool -L "$OUT_DIR/nano-ideogram" | grep -qiE 'python|torch|zig'; then
    echo "ERROR: forbidden runtime dependency in $OUT_DIR/nano-ideogram!" >&2
    otool -L "$OUT_DIR/nano-ideogram" >&2
    exit 1
fi

echo "OK: $OUT_DIR/nano-ideogram (${SRC_BYTES} B)"
ls -lh "$OUT_DIR/nano-ideogram"
otool -L "$OUT_DIR/nano-ideogram"
