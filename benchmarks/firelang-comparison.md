# Firelang vs Zig Inference Benchmark (full)

Model workload: synthetic 49-layer Flint-architecture INT4 (`group_size=64`, `U32` packed, `BF16` scales/biases) with `vocab_size=150,144`, `head_dim=128`, `num_attention_heads=32`, `num_key_value_heads=4` (GQA=8), `sliding_window=513`, `staged_row_tile=2`, `mlx_attention=true`.

## CPU Kernel Microbenchmarks (median ns/op across rotated paired rounds)

Measured on `v0.3.89` using default checked Fire (`Words`/`MutWords`, `--lib` ABI, Z3 bounds/aliasing proofs, checked ARM64 NEON lowering via `justrach/firelang` `v0.0.3`):

| Benchmark | Zig ReleaseSafe (ns) | Zig ReleaseFast (ns) | Fire Baseline (ns) | Fire Checked `v0.3.89` (ns) | Checked vs Baseline | Checked vs Zig Fast |
|---|---:|---:|---:|---:|---:|---:|
| `accept_24` | 5.3 | 5.1 | 48.4 | 8.0 | 6.08x | 0.64x |
| `greedy_150144_monotone_ties` | 19,225.0 | 18,557.5 | 123,195.0 | 7,360.0 | 16.74x | 2.52x |
| `greedy_150144_rand` | 22,897.5 | 23,162.5 | 124,127.5 | 6,997.5 | 17.74x | 3.31x |
| `propose_16384_hit` | 13,725.0 | 9,300.0 | 21,775.0 | 725.0 | 30.03x | 12.83x |
| `propose_16384_miss` | 13,770.0 | 9,120.0 | 22,810.0 | 650.0 | 35.09x | 14.03x |
| `propose_4096_hit` | 3,480.0 | 2,450.0 | 5,820.0 | 260.0 | 22.38x | 9.42x |

Note: `accept_24` (`8.0 ns` vs `5.1 ns` Zig `ReleaseFast`, still `6.08x` faster than Fire Baseline `48.4 ns`) reflects ~3 ns of default checked `--lib` runtime ABI enforcement (descriptor non-null/length/non-wraparound/disjointness + `requires` validation + `FireResult` return) on a 24-word scan, whereas all vocab-scale and search kernels (`greedy_150144_*`, `propose_*`) retain full NEON throughput parity with zero `rtWord`/`--system` bypasses.

## End-to-End 49-Layer Metal Decode (`staged_row_tile=2`, `mlx_attention=true`)

| Variant | Bitwise Parity | Dispatches/tok | Wall (s/tok) | GPU (s/tok) | Host Overhead (s/tok) | tok/s (median) |
|---|---|---:|---:|---:|---:|---:|
| Zig ReleaseSafe | reference | 489 | 0.004803 | 0.004006 | 0.000803 | 208.21 |
| Zig ReleaseFast | reference | 489 | 0.004817 | 0.004028 | 0.000848 | 207.61 |
| Zig ReleaseFast (paired w/ Fire Base) | reference | 489 | 0.004718 | 0.003960 | 0.000751 | 211.96 |
| Fire Baseline (pre-PRs) | 0 mismatches (150,144 vocab) | 489 | 0.004845 | 0.003994 | 0.000879 | 206.42 |
| Zig ReleaseFast (paired w/ Checked Fire) | reference | 489 | 0.004754 | 0.003981 | 0.000767 | 210.35 |
| Fire Checked `v0.3.89` (post-PRs) | 0 mismatches (150,144 vocab) | 489 | 0.004772 | 0.003978 | 0.000799 | 209.56 |

## CPU Hot-Path Benchmarks (`v0.3.89`, `cpu-bench`)

Measured on Apple M3 Ultra (`ReleaseFast`, Firelang `v0.0.3` default checked `Words`/`MutWords` + Zig SIMD).

### Checked Fire NEON Threshold Kernels & `Sampler.sample` (`NANO_USE_FIRE=1` vs `0`)

Rotated A/B rounds on `150,144` vocab logits; exact hash parity verified across all sampler runs.

| Benchmark | Fire Checked NEON | Scalar Fallback (`NANO_USE_FIRE=0` / Scalar) | Speedup | Parity |
|---|---:|---:|---:|---|
| `next_ge_late_hit` (`V - 17`) | 6,010.0 ns | 42,145.0 ns | 7.01x | exact index match |
| `filter_ge_late_hit` (`1` hit) | 6,080.0 ns | 42,135.0 ns | 6.93x | exact index slice |
| `filter_ge_64_hits` (`65` hits) | 6,910.0 ns | 43,100.0 ns | 6.24x | exact index slice |
| `filter_ge_512_hits` (`513` hits) | 10,635.0 ns | 48,230.0 ns | 4.54x | exact index slice |
| `sample_150k_top_p_dense` | 368.15 µs | 436.45 µs | 1.19x | `0x709c993073458b78` |
| `sample_150k_top_p_peaked` | 14.20 µs | 106.50 µs | 7.50x | `0x6a85ca3fa37cef90` |
| `sample_150k_top_p_rep` | 30.55 µs | 139.10 µs | 4.55x | `0x17c3750f54b2daed` |
| `sample_150k_top_k50_p` | 27.55 µs | 157.10 µs | 5.70x | `0x709c993073458b78` |
| `sample_150k_min_p` | 12.80 µs | 102.60 µs | 8.02x | `0x5664a7cd057d1061` |

### ASR & Tokenizer Kernels (Checked Fire / Zig `@Vector` SIMD vs Scalar)

| Benchmark | Accelerated (Fire / SIMD) | Scalar Reference | Speedup |
|---|---:|---:|---:|
| `parakeet_argmax_1025` (Fire `greedyRaw`) | 133.5 ns | 2,192.0 ns | 16.42x |
| `parakeet_argmax_8193` (Fire `greedyRaw`) | 446.0 ns | 4,905.0 ns | 11.00x |
| `parakeet_mel_10s` (SIMD mel norm) | 1.933 ms | — | — |
| `cohere_decode_pcm_30s` (`s16le` SIMD) | 0.082 ms | 0.151 ms | 1.84x |
| `cohere_split_60s` (SIMD energy RMS) | 0.010 ms | 0.058 ms | 5.80x |
| `cohere_groupnorm_3000x256` (SIMD GroupNorm) | 0.244 ms | 1.330 ms | 5.45x |
| `tokenizer_utf8_16kb` (16B ASCII scan) | 770.0 ns | 18,360.0 ns | 23.84x |

## Real Cached Model End-to-End Benchmarks (`v0.3.89`, Apple M3 Ultra)

### `Nanbeige4.3-3B` (`nano run`, 128 generated tokens, `--no-think --seed 42`, 3 rotated paired rounds)

| Variant | Config | Fire ON (tok/s) | `NANO_USE_FIRE=0` (tok/s) | Ratio | Parity |
|---|---|---:|---:|---:|---|
| `Nanbeige4.3-3B-MLX-4bit` (`3.0G`) | `T=0.6, top_p=0.95` | 87.18 | 86.48 | 1.008x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B-MLX-4bit` (`3.0G`) | `T=0.6, top_k=50, top_p=0.95` | 87.12 | 85.89 | 1.014x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B-MLX-4bit` (`3.0G`) | `T=0.6, top_p=0.95, rep=1.1` | 87.04 | 85.93 | 1.013x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B-MLX-4bit` (`3.0G`) | `T=0, rep=1.1` | 86.95 | 86.35 | 1.007x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B-MLX-4bit` (`3.0G`) | `+DFlash2` (`mean_step=2.72`) | 119.95 | 119.67 | 1.002x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B-oQ8e` (`4.1G`) | `T=0.6, top_p=0.95` | 62.26 | 61.60 | 1.011x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B-oQ8e` (`4.1G`) | `T=0.6, top_k=50, top_p=0.95` | 61.95 | 61.50 | 1.007x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B-oQ8e` (`4.1G`) | `T=0.6, top_p=0.95, rep=1.1` | 61.97 | 61.29 | 1.011x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B` (`BF16`, `7.8G`) | `T=0.6, top_p=0.95` | 44.18 | 41.30 | 1.070x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B` (`BF16`, `7.8G`) | `T=0.6, top_k=50, top_p=0.95` | 44.91 | 44.69 | 1.005x | 128/128 (`reply_ids`) |
| `Nanbeige4.3-3B` (`BF16`, `7.8G`) | `T=0.6, top_p=0.95, rep=1.1` | 44.77 | 44.69 | 1.002x | 128/128 (`reply_ids`) |

### `CohereLabs/cohere-transcribe-2.0-nano` (`cohere convert --group-size=64`, `--sync-encode --repeats=5`)

Measured with two 16 kHz mono PCM WAV clips (`clip1.wav` `8.80s` / `34` tokens, `clip2.wav` `9.74s` / `43` tokens, `23` words):

| Clip | Mode | Fire ON | `NANO_USE_FIRE=0` | Parity |
|---|---|---:|---:|---|
| `clip1.wav` (`8.80s`) | `plain` | 0.01904s (`462.37x` RT) | 0.01916s (`459.42x` RT) | exact text & 34 tokens |
| `clip1.wav` (`8.80s`) | `--timestamps` (21 words) | 0.02083s (`align_s=0.000155s`) | 0.02092s (`align_s=0.000148s`) | exact text, tokens & words |
| `clip2.wav` (`9.74s`) | `plain` | 0.02274s (`428.23x` RT) | 0.02428s (`401.08x` RT) | exact text & 43 tokens |
| `clip2.wav` (`9.74s`) | `--timestamps` (23 words) | 0.02360s (`align_s=0.000160s`) | 0.02355s (`align_s=0.000163s`) | exact text, tokens & words |

## Default Checked Firelang `v0.0.3` Safety & Compiler Verification

- Upstream `justrach/firelang` `v0.0.3` (`main` @ `12d1aae`, PRs #19–#20) promotes all CPU add-ons into default checked Fire:
  - **Default checked slices**: zero-copy `Words` (read-only) and `MutWords` (exclusive writable) slice types with Z3 SMT bounds (`wordLen`/`wordGet`/`wordSet`) and `MutWords` non-aliasing proofs (`ownCheckNoMutDup`).
  - **Checked `--lib` C ABI & `fire zig-lib --symbol`**: `firec build --lib` and `fire zig-lib --symbol` emit `FireResult { value, ok }` entry points enforcing non-null descriptors/buffers, length limits, non-wraparound, pairwise `(MutWords, slice)` disjointness, and runtime `requires` contracts, with generated Zig wrappers (`Words.fromSlice`/`Words.fromF32`/`MutWords.fromSlice`, `call`, `callRaw`).
  - **Checked ARM64 NEON lowering**: enables NEON search, argmax, word accept, and NaN-safe FP32 threshold scanning directly in checked `Words` loops (`--reference` and `--lib-reference` stay scalar); verified across `bench/check_checked_slices.py` and `bench/check_neon_safety.py` (`4,612` guard-page checks, `15,612` differential/fuzz checks, AAPCS64 canaries clean).
- All 5 CPU kernels (`fire/greedy.fire`, `fire/next_ge.fire`, `fire/filter_ge.fire`, `fire/speculative_propose.fire`, `fire/speculative_accept.fire`) run in default checked Fire with zero `rtWord`/`rtSetWord` or Zig edge-case/bounds shims; only Metal ObjC FFI (`fire/forward.fire`) and legacy opt-in `-Dfire-baseline=true` kernels (`fire/baseline/*`) use `--system`.
- Z3 + Lean4 contracts (`fire verify`):
  - `fire/resident_plan.fire`: `Z3 + Lean=48, Lean only=0, witnesses=11`
  - `fire/f32_order_proofs.fire`: `Z3 + Lean=27, Lean only=0, witnesses=1`
