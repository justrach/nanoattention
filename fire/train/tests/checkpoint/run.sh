#!/bin/sh
# macOS arm64, Metal 4. Paths may contain spaces. No model or dataset required.
set -eu
: "${FIRELANG_ROOT:?Set FIRELANG_ROOT to a bootstrapped Fire checkout}"
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
firec="$FIRELANG_ROOT/.fire-build/firec"
work=$(mktemp -d "${TMPDIR:-/tmp}/nano-checkpoint.XXXXXXXX")
trap 'rm -r "$work"' EXIT
cat "$here/../../../nemochonk/base.fire" "$here/../../checkpoint.fire" "$here/roundtrip.fire" > "$work/test.fire"
"$firec" < "$work/test.fire" > "$work/test.o"
sh "$FIRELANG_ROOT/bootstrap/link.sh" program "$work/test.o" "$work/ck-control"

# The checks on buffer bounds and state slots must reject broken bodies.
reject_mutation() {
    sed "$1" "$work/test.fire" > "$work/mutated.fire"
    if "$firec" --check < "$work/mutated.fire" > "$work/check.log" 2>&1; then
        echo "Unexpectedly accepted mutation $1" >&2
        exit 1
    fi
    grep -q 'cannot prove postcondition' "$work/check.log" || { cat "$work/check.log" >&2; exit 1; }
}
reject_mutation 's/if group = 0 then 0 else group + 1/if group = 0 then 0 else group/'
reject_mutation 's/if left > 8388608 then 8388608 else left/if left > 8388608 then 8388609 else left/'

cd "$work"
reject() {
    want=$1
    shift
    if ./ck-control "$@" > failure.log 2>&1; then
        echo "Unexpectedly accepted $*" >&2
        exit 1
    fi
    grep -q "$want" failure.log || { cat failure.log >&2; exit 1; }
}
./ck-control save init.ckpt
./ck-control bf16 small.ckpt
# Two 64-byte directories and 4194316 elements at 14 and 2 bytes each.
test "$(wc -c < init.ckpt)" -eq 58720552
test "$(wc -c < small.ckpt)" -eq 8388760
./ck-control load init.ckpt
cmp init.ckpt restored.ckpt
reject 'wrong checkpoint length' load small.ckpt
reject 'wrong checkpoint format' wrong init.ckpt
reject 'checkpoint already exists' save init.ckpt
cmp init.ckpt restored.ckpt

head -c 7864 init.ckpt > cut.ckpt
reject 'wrong checkpoint length' load cut.ckpt
printf X | dd of=init.ckpt conv=notrunc bs=1 seek=58720551 2>/dev/null
reject 'missing checkpoint footer' load init.ckpt
printf X | dd of=restored.ckpt conv=notrunc bs=1 seek=48 2>/dev/null
reject 'wrong checkpoint format' load restored.ckpt
echo 'Checkpoint round trip, BF16 export, metadata failures and mutation checks passed.'
