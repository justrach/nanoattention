#!/bin/sh
# Native Fire program plus independent CPU reference. No model downloads.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to a bootstrapped Fire checkout}"
PYTHON=${PYTHON:-python3}
FIRELANG_ROOT=$(cd "$FIRELANG_ROOT" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/fire-attn.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
case "${FIRE_MODEL:-3b}" in
    3b) compact=false ;;
    20m|20m-study) compact=true ;;
    *) echo "FIRE_MODEL must be 3b, 20m, or 20m-study" >&2; exit 1 ;;
esac
{
    cat "$here/../../../nemochonk/base.fire"
    echo "def compactModel() : bool := $compact"
    cat "$here/../../pso.fire" "$here/../../attention.fire" "$here/check.fire"
} > "$work/test.fire"
{
    if [ "$compact" = true ]; then echo '#define FIRE_COMPACT 1'; fi
    if [ "${FIRE_MODEL:-3b}" = 20m-study ]; then echo '#define FIRE_SEGMENT8 1'; fi
    cat "$here/../../attention.metal"
} > "$work/attention.metal"
cp "$here/oracle.py" "$work/"
"$FIRELANG_ROOT/.fire-build/firec" < "$work/test.fire" > "$work/test.o"
sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$work/test.o" "$work/bench"
"$PYTHON" "$work/oracle.py" verify
"$PYTHON" "$work/oracle.py" generate
echo "Causal tiles"
(cd "$work" && ./bench)
"$PYTHON" "$work/oracle.py" check

# Optional control: compute every matrix tile, preserving causal masking in
# the softmax. The production kernels and all dispatch parameters are unchanged.
if [ "${DENSE_CONTROL:-0}" = 1 ]; then
    cd "$work"
    for n in out dq dk dv; do mv "$n.bin" "$n.causal"; done
    mv attention.metal causal.metal
    sed -e '/if (score && col > row) return;/d' \
        -e 's/const uint start = transposeLeft ? row : 0;/const uint start = 0;/' \
        -e 's/const uint end = score ? 128 : (transposeLeft ? 256 : row + 32);/const uint end = score ? 128 : 256;/' \
        causal.metal > attention.metal
    grep -q 'const uint start = 0;' attention.metal
    grep -q 'const uint end = score ? 128 : 256;' attention.metal
    echo "Dense tiles"
    ./bench
    for n in out dq dk dv; do cmp "$n.bin" "$n.causal"; done
    echo "Dense and causal outputs and gradients are bitwise identical"
fi
