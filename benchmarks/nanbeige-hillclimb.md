# Nanbeige4.3-3B Hill Climb (`nanoattention`)

This note records the `Nanbeige/Nanbeige4.3-3B` implementation and throughput hill climb (`#12`) across BF16, MLX Q8 (`oQ8e`), and mixed 4-bit (`MLX4`: `Q4 g=32` + `Q8 g=64/128`), with and without `Nanbeige/Nanbeige4.3-3B-Dflash2` speculative decoding.

## Hardware & Checkpoints

- **Host**: Apple M3 Ultra, 28 CPU cores (20 Performance + 8 Efficiency), 60 GPU cores, 256 GB unified memory (`274877906944` bytes)
- **Checkpoints**:
  - **BF16**: `Nanbeige/Nanbeige4.3-3B`
  - **oQ8e**: `mlx-community/Nanbeige4.3-3B-oQ8e`
  - **MLX4**: `barozp/Nanbeige4.3-3B-MLX-4bit`
  - **Draft**: `Nanbeige/Nanbeige4.3-3B-Dflash2`
- **Preset**: [`src/mega/presets/nanbeige.json`](../src/mega/presets/nanbeige.json) (`fuse_bf16_projections: true`, `dflash_quant: 3`, `d2_gate: true`)

## Benchmark Methodology

- **Command**: `./zig-out/bin/nano bench <model> [--draft <dflash2>] --knobs nanbeige --prompt-len 512 --gen-len 128 --bench-greedy 1 --repeats 2` (final numbers with `--repeats 2`; earlier climbs captured at `512/128` `--bench-greedy 1`)
- All throughput figures below are reported in **tok/s** (`prefill` / `raw decode` / `+DFlash2 decode`). Unrecorded cells are marked `—`.

## Hill-Climb Results (`512/128`)

| Stage | Key Changes | BF16 Prefill | BF16 Raw | BF16 +DFlash2 | oQ8e Prefill | oQ8e Raw | oQ8e +DFlash2 | MLX4 Prefill | MLX4 Raw | MLX4 +DFlash2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | Initial Nanbeige4.3-3B + DFlash2 bring-up | 97.10 | 30.90 | 87.71 | — | 1.96 | 1.83 | 26.14 | 9.46 | 7.21 |
| Climb 1 | GQA-6 attention + `attn_prep_nonorm` | — | 42.94 | 90.34 | — | — | — | — | 10.40 | — |
| Climb 2 | SwiGLU scratch fix + Q8 Metal kernels/fusions | — | — | — | 370.58 | 37.77 | 100.24 | 1022.53 | 76.36 | 102.19 |
| Climb 3 | 2B RMSNorm/AddNorm, Q8 GLU64, BF16 `_al8`/`dspark_fp32`/GLU/prefill, DFlash2 `% 8 == 0`, Q4 `g=32` `r4`/`verify_r2` | 599.96 | 41.75 | 165.92 | 483.26 | 59.52 | 109.21 | 1031.16 | 80.14 | 104.51 |
| Climb 4 (kernels) | GQA-6 FP32 `simdgroup_float8x8` verify attention (`mk_verify_attn_gqa6_fp32_{keys,merge}`), Q8 & Q4 `g=32` `dspark` verify kernels, cross-shard BF16 GLU | — | 43.50 | 250.85 | — | 57.27 | 294.63 | — | 84.09 | 319.79 |
| **Climb 4 (final preset)** | Preset tuning (`fuse_bf16_projections: true`, `dflash_quant: 3`, `d2_gate: true`), `--repeats 2` | **495.67** | **44.43** | **261.78** | **502.70** | **60.83** | **311.12** | **1042.69** | **84.15** | **343.88** |

Notes on Climb 3 & Climb 4 measurements:
- Climb 3 draft prefill throughput (`--draft`): BF16 `602.30 tok/s`, oQ8e `486.00 tok/s`, MLX4 `1021.23 tok/s` (`acc=8`).
- Climb 4 kernel pass reduced 64-token `--draft` total GPU time from `392.2ms -> 269.6ms` (BF16), `566.5ms -> 224.4ms` (oQ8e), and `607.9ms -> 204.6ms` (MLX4), bringing `mk_attention` down from `147.4ms` to `26.2ms` via GQA-6 verify attention and eliminating `verify_r2`.
- Climb 4 final (`--repeats 2`): draft prefill throughput was `564.39 tok/s` (BF16), `501.56 tok/s` (oQ8e), and `1031.15 tok/s` (MLX4), with `mean_accepted_per_step=8` across all three checkpoints.

### Speedup Summary (Baseline -> Climb 4 Final)

- **BF16**: raw decode `30.90 -> 44.43 tok/s` (`1.44x`), +DFlash2 `87.71 -> 261.78 tok/s` (`2.98x`)
- **oQ8e**: raw decode `1.96 -> 60.83 tok/s` (`31.04x`), +DFlash2 `1.83 -> 311.12 tok/s` (`170.01x`)
- **MLX4**: raw decode `9.46 -> 84.15 tok/s` (`8.90x`), +DFlash2 `7.21 -> 343.88 tok/s` (`47.69x`)

## Correctness & Parity Verification

All verification checks below ran against the final build (`nanbeige` preset):

- **Logit & single-step parity** (`verify_nanbeige.py --knobs nanbeige --greedy 32`):
  - BF16: `cos=1.0000000` (`max_abs_diff=0.00009`, `8/8`)
  - oQ8e: `cos=0.9999921` (`max_abs_diff=0.10146`, `8/8`)
  - MLX4: `cos=0.9999904` (`max_abs_diff=0.10333`, `8/8`)
- **Chunked prefill equivalence** (`nano eval --feed 8` vs `--feed 1`):
  - BF16: `cos=1.0000000` (`max_diff=0.000090`, `8/8`)
  - oQ8e: `cos=1.0000000` (`max_diff=0.000104`, `8/8`)
  - MLX4: `cos=1.0000000` (`max_diff=0.000108`, `8/8`)
- **96-token DFlash2 exact greedy parity** (prime prompt, `96/96`, `ids_eq=True`, `text_eq=True`):
  - BF16: `45.93 -> 209.37 tok/s` (`step=6.4`)
  - oQ8e: `64.13 -> 251.33 tok/s` (`step=6.4`)
  - MLX4: `90.48 -> 278.18 tok/s` (`step=6.4`)
- **Tokenizer & chat template checks** (`tools/nano_tokenizer_check.py` on `Nanbeige/Nanbeige4.3-3B`):
  - `corpus`: `0` token-ID differences across `49089` strings; `0` decoded-text differences across `162267` checks
  - `template`: `72` conversations, `864` comparisons, `0` differences
- **Test suites & proofs**:
  - `python3 tools/check_resident_proofs.py` -> `Resident proofs and bindings verified.`
  - `zig build test-mega -Doptimize=ReleaseSafe` -> `All 201 tests passed.`
  - `zig build test-cohere -Doptimize=ReleaseSafe` -> `All 48 tests passed.`
  - `NANO_TEST_MODEL=<MLX4> test-api` -> `1 passed; 1 skipped; 0 failed.` (`api.test.2` skipped without `NANO_TEST_TURNS`)
  - `zig build nano cohere -Doptimize=ReleaseFast` & `zig build -Dtarget=aarch64-ios -Doptimize=ReleaseFast` -> exit `0`
