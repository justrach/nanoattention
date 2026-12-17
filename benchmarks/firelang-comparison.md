# Firelang vs Zig Inference Benchmark (full)

Model workload: synthetic 49-layer Flint-architecture INT4 (`group_size=64`, `U32` packed, `BF16` scales/biases) with `vocab_size=150,144`, `head_dim=128`, `num_attention_heads=32`, `num_key_value_heads=4` (GQA=8), `sliding_window=513`, `staged_row_tile=2`, `mlx_attention=true`.

## CPU Kernel Microbenchmarks (median ns/op across rotated paired rounds)

| Benchmark | Zig ReleaseSafe (ns) | Zig ReleaseFast (ns) | Fire Baseline (ns) | Fire Improved (ns) | Improved vs Baseline | Improved vs Zig Fast |
|---|---:|---:|---:|---:|---:|---:|
| `accept_24` | 5.1 | 5.3 | 49.0 | 3.7 | 13.22x | 1.43x |
| `greedy_150144_monotone_ties` | 19,347.5 | 19,212.5 | 111,907.5 | 7,397.5 | 15.13x | 2.60x |
| `greedy_150144_rand` | 19,325.0 | 19,352.5 | 111,587.5 | 7,070.0 | 15.78x | 2.74x |
| `propose_16384_hit` | 13,800.0 | 9,500.0 | 27,700.0 | 650.0 | 42.62x | 14.62x |
| `propose_16384_miss` | 13,760.0 | 9,610.0 | 27,660.0 | 620.0 | 44.61x | 15.50x |
| `propose_4096_hit` | 3,480.0 | 2,380.0 | 7,020.0 | 200.0 | 35.10x | 11.90x |

## End-to-End 49-Layer Metal Decode (`staged_row_tile=2`, `mlx_attention=true`)

| Variant | Bitwise Parity | Dispatches/tok | Wall (s/tok) | GPU (s/tok) | Host Overhead (s/tok) | tok/s (median) |
|---|---|---:|---:|---:|---:|---:|
| Zig ReleaseSafe | reference | 489 | 0.004937 | 0.003885 | 0.001031 | 202.56 |
| Zig ReleaseFast | reference | 489 | 0.004759 | 0.003865 | 0.000894 | 210.11 |
| Zig ReleaseFast (paired w/ Fire Base) | reference | 489 | 0.004818 | 0.003851 | 0.000950 | 207.57 |
| Fire Baseline (pre-PRs) | 0 mismatches (150,144 vocab) | 489 | 0.004838 | 0.003853 | 0.000990 | 206.70 |
| Zig ReleaseFast (paired w/ Fire Impr) | reference | 489 | 0.004597 | 0.003849 | 0.000746 | 217.54 |
| Fire Improved (post-PRs) | 0 mismatches (150,144 vocab) | 489 | 0.004647 | 0.003846 | 0.000783 | 215.20 |

## Host CPU Time on 49-Layer Metal Decode

Process CPU time (`cpu_seconds` / 16 decoded tokens) isolates host orchestration + greedy sampling from Metal GPU execution (~83% of wall time, `~3.85 ms/tok`):

| Variant | Paired Fire CPU (`µs/tok`) | Paired Zig Fast CPU (`µs/tok`) | Fire vs Paired Zig CPU | Fire vs Baseline CPU |
|---|---:|---:|---:|---:|
| Fire Baseline (pre-PRs) | 429.1 (`0.006865 s`) | 354.0 (`0.005664 s`) | 0.83x | 1.00x |
| Fire Improved (post-PRs) | **319.5** (`0.005112 s`) | 338.9 (`0.005422 s`) | **1.06x** | **1.34x** |

- Paired Metal wall throughput (`215.20 tok/s` Fire Improved vs `217.54 tok/s` paired Zig `ReleaseFast`, paired ratio median `0.992x`, range `0.963x–1.042x`, IQR `8.68–9.04 tok/s`) is dominated by GPU execution and Metal command-buffer scheduling variance.
- Against standalone builds in the same suite, Fire Improved (`215.20 tok/s`) outperformed standalone Zig `ReleaseFast` (`210.11 tok/s`, `1.024x`), Zig `ReleaseSafe` (`202.56 tok/s`, `1.062x`), and Fire Baseline (`206.70 tok/s`, `1.041x`).

## Round 1 vs Round 2 CPU Kernel Progression

| Kernel | Fire Baseline (ns) | Round 1 (PRs #11–#14, ns) | Round 2 (PRs #11–#16, ns) | Round 2 vs Paired Zig Fast | Round 2 vs Standalone Zig Fast | Round 2 vs Baseline |
|---|---:|---:|---:|---:|---:|---:|
| `greedy_150144_rand` | 111,587.5 | 20,930.0 | **7,070.0** | **2.71x** (18,995.0 ns) | 2.74x | 15.78x |
| `greedy_150144_monotone_ties` | 111,907.5 | 20,837.5 | **7,397.5** | **2.59x** (19,060.0 ns) | 2.60x | 15.13x |
| `propose_4096_hit` | 7,020.0 | 220.0 | **200.0** | **11.25x** (2,250.0 ns) | 11.90x | 35.10x |
| `propose_16384_hit` | 27,700.0 | 700.0 | **650.0** | **13.85x** (9,000.0 ns) | 14.62x | 42.62x |
| `propose_16384_miss` | 27,660.0 | 660.0 | **620.0** | **14.52x** (9,000.0 ns) | 15.50x | 44.61x |
| `accept_24` | 49.0 | 17.1 | **3.7** (3.71 ns) | **1.43x** (5.29 ns) | 1.43x | 13.22x |

## Upstream Firelang PRs (`justrach/firelang`)

- [PR #11](https://github.com/justrach/firelang/pull/11) (`feat/rt-word-intrinsics` -> `main`): 32-bit `rtWord`/`rtSetWord` intrinsics (ARM64 + x64 + C11 seed) + `bench/check_word_mem.py`.
- [PR #12](https://github.com/justrach/firelang/pull/12) (`perf/arm64-indexed-loop-memory` -> `main`): ARM64 indexed `[Xn, Xm, lsl #k]` loop memory + `bench/check_indexed_mem.py`.
- [PR #13](https://github.com/justrach/firelang/pull/13) (`perf/arm64-callee-saved-params` -> `main`): ARM64 callee-saved `x19..x26` frame params across call loops + `bench/check_call_loop.py`.
- [PR #14](https://github.com/justrach/firelang/pull/14) (`perf/arm64-neon-word-scan-argmax` -> `feat/rt-word-intrinsics`): ARM64 early-exit loop lowering + 16-lane NEON word search & FP32 argmax + `bench/check_neon_word.py`.
- [PR #15](https://github.com/justrach/firelang/pull/15) (`perf/arm64-frame-imm-mem-folding` -> `main`): ARM64 `cgBinary` immediate/power-of-two folding + `[xReg, #offset]` memory folding + `bench/check_frame_fold.py`.
- [PR #16](https://github.com/justrach/firelang/pull/16) (`perf/arm64-neon-wide-argmax-search-accept` -> `perf/arm64-neon-word-scan-argmax`): ARM64 32-float `fmax`/`umax` argmax, 32-word `shrn.8b`/`clz` search, and 4-lane `cmeq`/`bic`/`rbit`/`clz` word accept.

## Disassembly & Build Highlights

- `fire_greedy_f32` (`552 B` `__TEXT`): 32-float/iter NEON loop (`4 × ldp q`, 8× `fmax.4s`, 8× `umax.4s`, `add x9, x9, #0x80`, zero `fmin.4s`).
- `fire_propose` (`1,104 B` `__TEXT`): furthest-word necessary-condition skip + 32-word NEON `cmeq.4s`/`uzp1`/`shrn.8b`/`clz` movemask.
- `fire_accept` (`344 B` `__TEXT`): zero-frame 7-arg entry (`_fire_accept` directly at `0x0`), 4-lane NEON `cmeq.4s`/`bic.16b`/`rbit`/`clz`, packed-`u64` return in `x0`.
- `fire_forward_token` (`4,460 B` `__TEXT` / `4,968 B` raw Mach-O `.o`, down from `4,820 B` `__TEXT` / `5,304 B` raw Mach-O `.o` baseline): `0` `msub` (vs `3` in baseline), `6` `and ... #0xffffffff` masks, `112` folded `[xN, #imm]` memory instructions, and pointer-stepped layer/op loops.
- `build.zig`: tracks `--firec` and `--fire` via `b.graph.cwdRelativePath(...)` file inputs so Zig invalidates the build cache whenever the Fire compiler binary changes.

## Verification Summary

- Pure-Zig unit tests (`.zig-cache/o/0d1e99f27d875851a98fdc855ddf608e/test`): `121/121` passed (`All 121 tests passed.`).
- Improved-Fire unit tests (`.zig-cache/o/7b95e8fc85e71aaa27b46616ad8cb44e/test`, verified `umax.4s=8, fmin.4s=0`): `121/121` passed (`All 121 tests passed.`).
- Formal proofs & bindings: `zig build proofs` (`Resident proofs and bindings verified.`); `./fire verify fire/resident_plan.fire` (`Z3 + Lean=30, witnesses=8`) and `./fire verify fire/f32_order_proofs.fire` (`Z3 + Lean=13, witnesses=1`).
- Headless Metal parity: `FLINT_USE_FIRE=1 python3 tools/verify.py zig-out/bin/flint --staged-row-tile 2` passed all 7 checkpoints (worst abs error `1.4e-06`); `tools/bench_fire.py --phase full` verified `0` bitwise logit mismatches across 16 decoded tokens × 150,144 vocab (`489` dispatches/tok) for both `fire_baseline` and `fire_improved`.
- Firelang combined compiler (`.fire-build/firec-improved` on local `local/combined-improvements`): stripped bootstrap size `256,915` bytes (`< 262,144` limit), all `bench/check_*.py` checks (`check_word_mem.py`, `check_indexed_mem.py`, `check_call_loop.py`, `check_neon_word.py`, `check_frame_fold.py`, `check_inline.py`, `check_fire_profiles.py`, `check_edit_batches.py`, `check_grid_emitter.py`, `check_root.py`, `check_threshold.py`) passed, and `bench/scalar.py` matched `.fire-build/firec-baseline` across all 21 scalar cases.
