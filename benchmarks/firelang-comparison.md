# Firelang vs Zig Inference Benchmark (full)

Model workload: synthetic 49-layer Flint-architecture INT4 (`group_size=64`, `U32` packed, `BF16` scales/biases) with `vocab_size=150,144`, `head_dim=128`, `num_attention_heads=32`, `num_key_value_heads=4` (GQA=8), `sliding_window=513`, `staged_row_tile=2`, `mlx_attention=true`.

## CPU Kernel Microbenchmarks (median ns/op across rotated paired rounds)

| Benchmark | Zig ReleaseSafe (ns) | Zig ReleaseFast (ns) | Fire Baseline (ns) | Fire Improved (ns) | Improved vs Baseline | Improved vs Zig Fast |
|---|---:|---:|---:|---:|---:|---:|
| `accept_24` | 5.3 | 5.2 | 48.6 | 4.0 | 12.31x | 1.32x |
| `greedy_150144_monotone_ties` | 19,100.0 | 18,785.0 | 124,465.0 | 7,442.5 | 16.72x | 2.52x |
| `greedy_150144_rand` | 19,082.5 | 23,520.0 | 121,850.0 | 7,167.5 | 17.00x | 3.28x |
| `propose_16384_hit` | 13,850.0 | 9,275.0 | 22,875.0 | 700.0 | 32.68x | 13.25x |
| `propose_16384_miss` | 13,760.0 | 9,160.0 | 22,660.0 | 640.0 | 35.41x | 14.31x |
| `propose_4096_hit` | 3,510.0 | 2,350.0 | 5,750.0 | 210.0 | 27.38x | 11.19x |

## End-to-End 49-Layer Metal Decode (`staged_row_tile=2`, `mlx_attention=true`)

| Variant | Bitwise Parity | Dispatches/tok | Wall (s/tok) | GPU (s/tok) | Host Overhead (s/tok) | tok/s (median) |
|---|---|---:|---:|---:|---:|---:|
| Zig ReleaseSafe | reference | 489 | 0.004759 | 0.003985 | 0.000787 | 210.15 |
| Zig ReleaseFast | reference | 489 | 0.004781 | 0.003998 | 0.000790 | 209.14 |
| Zig ReleaseFast (paired w/ Fire Base) | reference | 489 | 0.004658 | 0.003970 | 0.000689 | 214.67 |
| Fire Baseline (pre-PRs) | 0 mismatches (150,144 vocab) | 489 | 0.004870 | 0.003984 | 0.000886 | 205.32 |
| Zig ReleaseFast (paired w/ Fire Impr) | reference | 489 | 0.004688 | 0.003961 | 0.000732 | 213.30 |
| Fire Improved (post-PRs) | 0 mismatches (150,144 vocab) | 489 | 0.004587 | 0.003971 | 0.000586 | 217.99 |

## CPU Hot-Path Benchmarks (`v0.3.88`, `cpu-bench`)

Measured on Apple M3 Ultra (`ReleaseFast`, Firelang `v0.0.2.2` `firec` + Zig SIMD).

### Fire NEON Threshold Kernels & `Sampler.sample` (Fire ON vs `NANO_USE_FIRE=0`)

Rotated A/B rounds on `150,144` vocab logits; exact hash parity verified across all sampler runs.

| Benchmark | Fire NEON | Scalar Fallback (`NANO_USE_FIRE=0` / Scalar) | Speedup | Parity |
|---|---:|---:|---:|---|
| `next_ge_late_hit` (`V - 17`) | 6,015.0–6,030.0 ns | 41,860.0–42,070.0 ns | 6.96x–6.98x | exact index match |
| `filter_ge_64_hits` (65 hits) | 6,885.0–6,940.0 ns | 42,800.0–43,035.0 ns | 6.20x–6.22x | exact index slice |
| `filter_ge_512_hits` (513 hits) | 10,430.0–10,530.0 ns | 48,010.0–48,050.0 ns | 4.56x–4.61x | exact index slice |
| `sample_150k_top_p_dense` | 394.30 µs | 447.75 µs | 1.14x | `0x709c993073458b78` |
| `sample_150k_top_p_peaked` | 14.60 µs | 107.65 µs | 7.37x | `0x6a85ca3fa37cef90` |
| `sample_150k_top_p_rep` | 29.75 µs | 138.50 µs | 4.66x | `0x17c3750f54b2daed` |
| `sample_150k_top_k50_p` | 28.10 µs | 158.70 µs | 5.65x | `0x709c993073458b78` |
| `sample_150k_min_p` | 12.90 µs | 105.75 µs | 8.20x | `0x5664a7cd057d1061` |

### ASR & Tokenizer Kernels (`Fire` / Zig `@Vector` SIMD vs Scalar)

| Benchmark | Accelerated (Fire / SIMD) | Scalar Reference | Speedup |
|---|---:|---:|---:|
| `parakeet_argmax_1025` (Fire `greedyRaw`) | 131.0–132.5 ns | 2,188.0–2,222.0 ns | 16.70x–16.77x |
| `parakeet_argmax_8193` (Fire `greedyRaw`) | 443.0–452.0 ns | 4,889.0–4,922.0 ns | 10.89x–11.04x |
| `parakeet_mel_10s` (SIMD mel norm) | 1.915–1.922 ms | — | — |
| `cohere_decode_pcm_30s` (`s16le` SIMD) | 0.078–0.081 ms | 0.161–0.164 ms | 2.02x–2.06x |
| `cohere_split_60s` (SIMD energy RMS) | 0.010 ms | 0.054–0.057 ms | 5.40x–5.70x |
| `cohere_groupnorm_3000x256` (SIMD GroupNorm) | 0.223–0.245 ms | 1.284–1.427 ms | 5.76x–5.82x |
| `tokenizer_utf8_16kb` (16B ASCII scan) | 770.0 ns | 18,325.0–18,345.0 ns | 23.80x–23.82x |

## Real Cached Model End-to-End Benchmarks (`v0.3.88`, Apple M3 Ultra)

### `Nanbeige4.3-3B` (`nano run`, 128 generated tokens, `--no-think --seed 42`, rotated paired rounds)

| Variant | Config | Fire ON (tok/s) | `NANO_USE_FIRE=0` (tok/s) | Ratio | Parity |
|---|---|---:|---:|---:|---|
| `Nanbeige4.3-3B-MLX-4bit` (`3.0G`) | `T=0.6, top_p=0.95` | 87.48 | 86.72 | 1.009x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B-MLX-4bit` (`3.0G`) | `T=0.6, top_k=50, top_p=0.95` | 87.50 | 86.72 | 1.009x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B-MLX-4bit` (`3.0G`) | `T=0.6, top_p=0.95, rep=1.1` | 86.98 | 86.40 | 1.007x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B-MLX-4bit` (`3.0G`) | `T=0, rep=1.1` | 87.26 | 86.90 | 1.004x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B-MLX-4bit` (`3.0G`) | `+DFlash2` (`mean_step=2.84`) | 122.59 | 124.19 | 0.987x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B-oQ8e` (`4.1G`) | `T=0.6, top_p=0.95` | 62.49 | 61.92 | 1.009x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B-oQ8e` (`4.1G`) | `T=0.6, top_k=50, top_p=0.95` | 62.25 | 61.64 | 1.010x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B-oQ8e` (`4.1G`) | `T=0.6, top_p=0.95, rep=1.1` | 62.31 | 61.58 | 1.012x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B` (`BF16`, `7.8G`) | `T=0.6, top_p=0.95` | 45.09 | 44.89 | 1.004x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B` (`BF16`, `7.8G`) | `T=0.6, top_k=50, top_p=0.95` | 45.08 | 44.90 | 1.004x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B` (`BF16`, `7.8G`) | `T=0.6, top_p=0.95, rep=1.1` | 44.99 | 43.45 | 1.036x | 128/128 (`reply_ids`) |

### `CohereLabs/cohere-transcribe-2.0-nano` (`cohere convert --group-size=64`, `--sync-encode --repeats=5`)

| Clip | Mode | Fire ON | `NANO_USE_FIRE=0` | Parity |
|---|---|---:|---:|---|
| `fleurs-en.wav` (`10.56s`) | `plain` | 0.01978s (`533.87x` RT) | 0.01982s (`532.88x` RT) | exact text & 26 tokens |
| `fleurs-en.wav` (`10.56s`) | `--timestamps` (19 words) | 0.02092s (`align_s=0.000139s`) | 0.01961s (`align_s=0.000142s`) | exact text, tokens & words |
| `fleurs-en.wav` (`10.56s`) | `--stdin --stream --pcm-format=s16le` | 0.147s CLI median | 0.144s CLI median | exact 3 finalized segments |
| `jfk.wav` (`11.00s`) | `plain` | 0.01978s (`556.00x` RT) | 0.01983s (`554.77x` RT) | exact text & 25 tokens |
| `jfk.wav` (`11.00s`) | `--timestamps` (22 words) | 0.02106s (`align_s=0.000136s`) | 0.02032s (`align_s=0.000152s`) | exact text, tokens & words |
| `jfk.wav` (`11.00s`) | `--stdin --stream --pcm-format=s16le` | 0.139s CLI median | 0.142s CLI median | exact 2 finalized segments |

## Upstream Firelang `v0.0.2.2` Safety & Compiler Verification

- Upstream `justrach/firelang` `v0.0.2.2` (`main` @ `deba619`) includes PRs #11–#18:
  - PR #11–#16: 32-bit word intrinsics, indexed `[Xn, Xm, lsl #k]` loops, callee-saved frame params, early-exit 16/32-lane NEON word scan + FP32 argmax (`fmax.4s`/`umax.4s`), immediate/offset folding, zero-frame 4-lane `accept`.
  - PR #17 (`bench/check_neon_safety.py`): ARM64 AAPCS64 register canary trampoline (`x19..x28`, `d8..d15`, `x29`, `sp`), dual `mmap`/`mprotect(PROT_NONE)` guard-page pinning, and `--system` NEON vs `--system-scalar` vs C11 oracle fuzzing.
  - PR #18 (`bootstrap/neon.fire`): 32-float/iter NEON `fcmgt.4s` + `and.16b` + `shrn.8b`/`rbit`/`clz` FP32 threshold scan (`fire_next_ge_f32` / `fire_filter_ge_f32`), verified with `4,060` guard-page + `8,112` fuzz checks and `260,939` / `262,144` stripped bootstrap bytes.
- Z3 + Lean4 contracts (`fire verify`):
  - `fire/resident_plan.fire`: `Z3 + Lean=48, Lean only=0, witnesses=11`
  - `fire/f32_order_proofs.fire`: `Z3 + Lean=27, Lean only=0, witnesses=1`
