# Firelang vs Zig Inference Benchmark (full)

Model workload: synthetic 49-layer Flint-architecture INT4 (`group_size=64`, `U32` packed, `BF16` scales/biases) with `vocab_size=150,144`, `head_dim=128`, `num_attention_heads=32`, `num_key_value_heads=4` (GQA=8), `sliding_window=513`, `staged_row_tile=2`, `mlx_attention=true`.

## CPU Kernel Microbenchmarks (median ns/op across rotated paired rounds)

| Benchmark | Zig ReleaseSafe (ns) | Zig ReleaseFast (ns) | Fire Baseline (ns) | Fire Improved (ns) | Improved vs Baseline | Improved vs Zig Fast |
|---|---:|---:|---:|---:|---:|---:|
| `accept_24` | 5.3 | 5.2 | 48.5 | 3.9 | 12.36x | 1.34x |
| `greedy_150144_monotone_ties` | 19,197.5 | 19,082.5 | 123,877.5 | 7,315.0 | 16.93x | 2.61x |
| `greedy_150144_rand` | 19,155.0 | 19,842.5 | 125,667.5 | 7,050.0 | 17.83x | 2.81x |
| `propose_16384_hit` | 13,800.0 | 9,625.0 | 22,750.0 | 850.0 | 26.76x | 11.32x |
| `propose_16384_miss` | 13,760.0 | 9,630.0 | 22,910.0 | 680.0 | 33.69x | 14.16x |
| `propose_4096_hit` | 3,470.0 | 2,420.0 | 5,790.0 | 240.0 | 24.12x | 10.08x |

## End-to-End 49-Layer Metal Decode (`staged_row_tile=2`, `mlx_attention=true`)

| Variant | Bitwise Parity | Dispatches/tok | Wall (s/tok) | GPU (s/tok) | Host Overhead (s/tok) | tok/s (median) |
|---|---|---:|---:|---:|---:|---:|
| Zig ReleaseSafe | reference | 489 | 0.004760 | 0.003993 | 0.000758 | 210.09 |
| Zig ReleaseFast | reference | 489 | 0.004752 | 0.003980 | 0.000785 | 210.43 |
| Zig ReleaseFast (paired w/ Fire Base) | reference | 489 | 0.004739 | 0.003973 | 0.000774 | 211.00 |
| Fire Baseline (pre-PRs) | 0 mismatches (150,144 vocab) | 489 | 0.004933 | 0.003992 | 0.000942 | 202.71 |
| Zig ReleaseFast (paired w/ Fire Impr) | reference | 489 | 0.004830 | 0.003998 | 0.000818 | 207.06 |
| Fire Improved (post-PRs) | 0 mismatches (150,144 vocab) | 489 | 0.004750 | 0.003985 | 0.000767 | 210.52 |

## Real-Model `nano` Benchmarks & Sampled Parity (`v0.3.87`, Apple M3 Ultra)

Measured with the Firelang-enabled `ReleaseFast` `nano` binary built against `justrach/firelang` `main` (`39a2f261`). `src/fire_sampling.zig` + `src/mega/sample.zig` accelerate host FP32 greedy argmax + finiteness validation uniformly across every `nano` architecture (Nanbeige, Qwen4, Gemma 4, Inkling, LFM). Default greedy decoding (`decode_argmax=1`) runs on GPU, while penalty-greedy and sampled decoding run Fire's 32-float NEON `fire_greedy_f32` kernel on host with `NANO_USE_FIRE=0` as an opt-out Zig fallback.

| Model | Workload (`512/128` bench or `128`-tok `run`) | Fire (`NANO_USE_FIRE=1`) | Zig (`NANO_USE_FIRE=0`) | Output Parity |
|---|---|---:|---:|---|
| `Nanbeige4.3-3B-MLX-4bit` (`3.0G`) | `bench --knobs nanbeige` raw | 83.03 tok/s (prefill 1,032.92) | — | deterministic |
| `Nanbeige4.3-3B-MLX-4bit` | `run` real prompt raw / `+DFlash2` | 87.37 / **116.72 tok/s** (`step=2.67`) | — | exact `reply_ids` match |
| `Nanbeige4.3-3B-MLX-4bit` | `run` host-penalty greedy (`T=0, rep=1.1`) | **87.78 tok/s** | 86.66 tok/s | 128/128 exact match |
| `Nanbeige4.3-3B-MLX-4bit` | `run` sampled (`T=0.6, p=0.95, rep=1.1, seed=42`) | 86.26 tok/s | 86.54 tok/s | 128/128 exact match |
| `Nanbeige4.3-3B-oQ8e` (`4.1G`) | `bench --knobs nanbeige` raw / `+DFlash2` | 59.89 / **304.55 tok/s** (`step=8.00`) | — | deterministic |
| `Nanbeige4.3-3B-oQ8e` | `run` real prompt raw / `+DFlash2` | 63.12 / **101.48 tok/s** (`step=2.56`) | — | exact `reply_ids` match |
| `Nanbeige4.3-3B-oQ8e` | `run` host-penalty greedy (`T=0, rep=1.1`) | **61.95 tok/s** | 61.92 tok/s | 128/128 exact match |
| `Nanbeige4.3-3B-oQ8e` | `run` sampled (`T=0.6, p=0.95, rep=1.1, seed=42`) | **61.88 tok/s** | 61.41 tok/s | 128/128 exact match |
| `Nanbeige4.3-3B-BF16` (`7.8G`) | `bench --knobs nanbeige` raw / `+DFlash2` | 43.76 / **257.65 tok/s** (`step=8.00`) | — | deterministic |
| `Nanbeige4.3-3B-BF16` | `run` real prompt raw / `+DFlash2` | 45.36 / **71.69 tok/s** (`step=2.17`) | — | exact `reply_ids` match |
| `Nanbeige4.3-3B-BF16` | `run` host-penalty greedy (`T=0, rep=1.1`) | **44.95 tok/s** | 44.76 tok/s | 128/128 exact match |
| `Nanbeige4.3-3B-BF16` | `run` sampled (`T=0.6, p=0.95, rep=1.1, seed=42`) | **44.76 tok/s** | 44.51 tok/s | 128/128 exact match |

*(Note: Qwen4, `flint-v1.1-int4`, and Gemma-4-12B HF cache directories contain only stub refs without downloaded snapshot weights; `Inkling-2-Mini-EXL3` uses an `inkling2-mini-exl3-v1` config format not yet supported on `main`.)*

## Host CPU Time on 49-Layer Metal Decode

Process CPU time (`cpu_seconds` / 16 decoded tokens) isolates host orchestration + greedy sampling from Metal GPU execution (~84% of wall time, `~3.99 ms/tok`):

| Variant | Paired Fire CPU (`µs/tok`) | Paired Zig Fast CPU (`µs/tok`) | Fire vs Paired Zig CPU | Fire vs Baseline CPU | Paired Wall / Host Ratio |
|---|---:|---:|---:|---:|---|
| Fire Baseline (pre-PRs) | 370.8 (`0.005932 s`) | 273.2 (`0.004371 s`) | 0.74x | 1.00x | `0.964x` wall / `0.824x` host |
| Fire Improved (post-PRs) | **288.6** (`0.004618 s`) | 317.4 (`0.005078 s`) | **1.10x** | **1.28x** | **`1.020x`** wall (mean `1.044x`) / **`1.134x`** host (mean `1.256x`) |

## Round 1 vs Round 2 CPU Kernel Progression (`flint-fire-bench`)

| Kernel | Fire Baseline (ns) | Round 1 (PRs #11–#14, ns) | Round 2 (`firelang` `main`, ns) | vs Paired Zig Fast | vs Baseline |
|---|---:|---:|---:|---:|---:|
| `greedy_150144_rand` | 125,667.5 | 20,930.0 | **7,050.0** | **2.76x** paired (`2.81x` standalone) | **17.83x** |
| `greedy_150144_monotone_ties` | 123,877.5 | 20,837.5 | **7,315.0** | **2.57x** paired (`2.61x` standalone) | **16.93x** |
| `propose_4096_hit` | 5,790.0 | 220.0 | **240.0** | **10.17x** paired (`10.08x` standalone) | **24.12x** |
| `propose_16384_hit` | 22,750.0 | 700.0 | **850.0** | **11.06x** paired (`11.32x` standalone) | **26.76x** |
| `propose_16384_miss` | 22,910.0 | 660.0 | **680.0** | **13.87x** paired (`14.16x` standalone) | **33.69x** |
| `accept_24` | 48.5 | 17.1 | **3.92** | **1.42x** paired (`1.34x` standalone) | **12.36x** |

## Merged Upstream Firelang PRs (`justrach/firelang` `main` @ `39a2f261`)

All 6 upstream PRs are now **merged** into `justrach/firelang` `main` (`39a2f2618e53ea9a5c880f7410ab0d2a2b6f2a25`):

- [PR #11](https://github.com/justrach/firelang/pull/11) (`feat/rt-word-intrinsics`): 32-bit `rtWord`/`rtSetWord` intrinsics (ARM64 + x64 + C11 seed) + `bench/check_word_mem.py`.
- [PR #12](https://github.com/justrach/firelang/pull/12) (`perf/arm64-indexed-loop-memory`): ARM64 indexed `[Xn, Xm, lsl #k]` loop memory + `bench/check_indexed_mem.py`.
- [PR #13](https://github.com/justrach/firelang/pull/13) (`perf/arm64-callee-saved-params`): ARM64 callee-saved `x19..x26` frame params across call loops + `bench/check_call_loop.py`.
- [PR #14](https://github.com/justrach/firelang/pull/14) (`perf/arm64-neon-word-scan-argmax`): ARM64 early-exit loop lowering + 16-lane NEON word search & FP32 argmax + `bench/check_neon_word.py`.
- [PR #15](https://github.com/justrach/firelang/pull/15) (`perf/arm64-frame-imm-mem-folding`): ARM64 `cgBinary` immediate/power-of-two folding + `[xReg, #offset]` memory folding + `bench/check_frame_fold.py`.
- [PR #16](https://github.com/justrach/firelang/pull/16) (`perf/arm64-neon-wide-argmax-search-accept`): ARM64 32-float `fmax.4s`/`umax.4s` argmax, 32-word `shrn.8b`/`clz` search, and zero-frame 4-lane `cmeq`/`bic`/`rbit`/`clz` word accept.

## Disassembly & Build Highlights

- `src/fire_sampling.zig`: lightweight shared Fire module imported across `flint` and `nano` (`libnano.a`, `nano` CLI, `nano` API); enabled by default on Apple Silicon `-Dfirec` builds with `NANO_USE_FIRE=0` / `FLINT_USE_FIRE=0` pure-Zig fallback.
- `fire_greedy_f32` (`552 B` `__TEXT`): 32-float/iter NEON loop (`4 × ldp q`, 8× `fmax.4s`, 8× `umax.4s`, `add x9, x9, #0x80`, zero `fmin.4s`), verified linked into both `zig-out/bin/nano` and `zig-out/bin/flint`.
- `fire_propose` (`1,104 B` `__TEXT`): furthest-word necessary-condition skip + 32-word NEON `cmeq.4s`/`uzp1`/`shrn.8b`/`clz` movemask.
- `fire_accept` (`344 B` `__TEXT`): zero-frame 7-arg entry (`_fire_accept` at `0x0`), 4-lane NEON `cmeq.4s`/`bic.16b`/`rbit`/`clz`, packed-`u64` return in `x0`.
- `fire_forward_token` (`4,460 B` `__TEXT` / `4,968 B` raw Mach-O `.o` vs `4,820 B` / `5,304 B` baseline): `0` `msub`, folded `[xN, #imm]` loads, pointer-stepped layer/op dispatch loops.
- `build.zig`: tracks `--firec` and `--fire` via `b.graph.cwdRelativePath(...)` file inputs; non-macOS/non-arm64 targets keep pure-Zig defaults unless `-Dfirec` is explicitly passed on Apple Silicon.

## Verification Summary (`v0.3.87`)

- **Proofs & contracts**: `python3 tools/check_resident_proofs.py` (`Resident proofs and bindings verified.`); `/Users/rachpradhan/firelang/fire verify fire/resident_plan.fire` (`Z3 + Lean=30, witnesses=8`) and `fire/f32_order_proofs.fire` (`Z3 + Lean=13, witnesses=1`).
- **Cross-target & pure-Zig builds**: `aarch64-ios`, `aarch64-ios-simulator`, native pure-Zig `ReleaseFast` (`nano 0.3.87`, zero CUDA refs), `c-smoke`, and `cohere-c-smoke` all built cleanly.
- **Fire-enabled builds**: `zig build -Doptimize=ReleaseFast`, `c-smoke`, and `cohere-c-smoke` with `firelang` `main` (`39a2f261`) linked `_fire_greedy_f32` (`umax.4s=8, fmin.4s=0`) into `nano`, `libnano.a`, and `flint`.
- **Unit & Python suites (with Fire ON)**: `test-mega` (`202/202`), `test-cohere` (`48/48`), `test-parakeet` (`24/24`), `test-api` with `Nanbeige4.3-3B-MLX-4bit` (`1 passed; 1 skipped; 0 failed`), `zig build test` (`130/130 tests passed`), and `python3 -m unittest discover -s tools -p 'test_*.py'` (`183/183` OK).
- **Metal & model parity**: `tools/bench_fire.py --phase full` passed `0` bitwise mismatches on 16×150,144 logits; `tools/verify.py` passed all 5 valid `group_size in (None, 32, 64)` synthetic Metal checkpoints identically with Fire default ON and `FLINT_USE_FIRE=0` (`worst abs 1.03e-05`; `origin/main` `src/weights.zig:280` rejects legacy `group=2/4` under both engines).
- **Firelang `main` compiler**: `stripped_bytes=257,060 / 262,144`, `/bin/sh bootstrap/build.sh --seed` byte-identical stage-2/stage-3, all 11 `bench/check_*.py` scripts passed, and `bench/scalar.py` matched across all 21 cases.
