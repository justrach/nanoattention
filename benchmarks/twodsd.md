# 2DSD CPU benchmark (tiny looped model)

The original [PR #1](https://github.com/justrach/nanoattention/pull/1) measurements used a Linux CPU host.

- Host: Linux x86_64, 4× Intel Xeon (hypervisor), no GPU
- Zig 0.17.0, `-Doptimize=ReleaseFast`
- Target: exact tiny looped CPU model in `src/twodsd.zig` (`R=4`, vocab 97)
- Drafts: oracle (exact continuation) when `k > 1`. Real drafters accept less.
- Output: every run checks greedy tokens against plain AR (`arGreedy`) and
  aborts on mismatch.

```sh
zig run -O ReleaseFast src/twodsd_bench.zig -- --tokens 64 --prompt 8 --k 4 --stage stage2b --repeats 7
```

## Results

Step speedup divides the autoregressive loop count (`R × (tokens−1)`) by the scheduler loop count. CPU timing includes the tiny model’s prefill and generation work. GPU throughput requires separate measurement.

| causal | tokens | k | stage | AR loop-steps | 2DSD mean steps | step speedup | 2DSD wall tok/s |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| yes | 64 | 4 | stage2b | 252 | 64.000 | 3.938× | 76 346 |
| yes | 64 | 1 | stage1 | 252 | 252.000 | 1.000× | 252 379 |
| yes | 128 | 16 | stage2b | 508 | 32.000 | 15.875× | 61 863 |
| no | 64 | 4 | stage2b | 252 | 19.000 | 13.263× | 252 810 |

The causal `k=1` run uses four steps per token after prefill. Increasing
`k` lets an oracle draft multiple tokens per step. This is an upper bound
for the toy drafts. Real model throughput depends on acceptance rates,
memory traffic and runtime dispatch overhead.

## KV estimates

`historyKvBytes` for 12 loop layers, FP32, 2048 elements/position:

| seq | R | policy | bytes | vs `full` |
| ---: | ---: | --- | ---: | ---: |
| 72 (bench `prompt 8 + tokens 64`) | 4 | `full` | 28 311 552 | 1.000 |
| 72 | 4 | `shared_last` W=64 | 32 243 712 | **1.139** (window ≈ seq; sharing does not save) |
| 144 (`prompt 16 + tokens 128`) | 4 | `full` | 56 623 104 | 1.000 |
| 144 | 4 | `shared_last` W=64 | 39 321 600 | 0.694 |
| 4096 (Inkling-shaped, R=3) | 3 | `full` | 1 207 959 552 | 1.000 |
| 4096 | 3 | `shared_last` W=64 | 421 527 552 | 0.349 |

Last-loop sharing helps when committed `seq` is large compared with `W`.
These formulas describe theoretical storage. Inkling still stores per-visit KV in the megakernel.

Raw JSON: [twodsd.json](twodsd.json).
