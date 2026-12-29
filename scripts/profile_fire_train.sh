#!/bin/sh
# Run serially on the same input. Keep raw logs, including the two warmups.
set -eu
if [ "$#" != 3 ]; then
    echo "usage: $0 TRAIN.bin VAL.bin NEW_RESULTS_DIR" >&2
    exit 2
fi
root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
build=${OUT_DIR:-"$root/build/train"}
test -x "$build/fire-train"
mkdir "$3"
trial() {
    "$build/fire-train" "$build/train.metal" "$1" "$2" 8 64 "$4" "$5" > "$3/$6.tsv"
    awk 'BEGIN { ok=0 }
      $1=="step" && $2>2 { n++; s+=$6; f+=$8; b+=$9; a+=$10 }
      $1=="complete" && $2==8192 { ok++ }
      $1=="validation" && $2==8 { ok++ }
      END { if(ok!=2 || n!=6 || !s) exit 1
            printf "%s %.2f %.3f %.3f %.3f\n", name, n*1024e9/s, f/n/1e6, b/n/1e6, a/n/1e6
      }' name="$6" "$3/$6.tsv"
}
echo "trial tokens/s forward_ms backward_ms optimizer_ms"
for round in a b; do
    order='1 2 0'
    if [ "$round" = b ]; then order='2 1 0'; fi
    for policy in $order; do
        trial "$1" "$2" "$3" "$policy" 0 "$policy-$round"
    done
done
# Compare pooled wall time after warmup, requiring matching loss and norm logs.
for file in "$3"/[012]-[ab].tsv; do
    awk '$1=="step" { print $2,$3,$4,$5 } $1=="validation" { print $2,$3 }' "$file" > "$file.values"
    cmp "$3/0-a.tsv.values" "$file.values"
done
winner=$(awk '$1=="model" { p=$4 }
  $1=="step" && $2>2 { t[p]+=$6 }
  END { best=0; for (i=1;i<3;i++) if(t[i]<t[best]) best=i; print best }' "$3"/[012]-[ab].tsv)
echo "Selected policy $winner"
trial "$1" "$2" "$3" "$winner" 2 split
trial "$1" "$2" "$3" "$winner" 1 markers
