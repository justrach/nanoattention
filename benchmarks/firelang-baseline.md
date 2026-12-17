# Firelang vs Zig Inference Benchmark (baseline)

Model workload: synthetic 49-layer Flint-architecture INT4 (`group_size=64`, `U32` packed, `BF16` scales/biases) with `vocab_size=150,144`, `head_dim=128`, `num_attention_heads=32`, `num_key_value_heads=4` (GQA=8), `sliding_window=513`, `staged_row_tile=2`, `mlx_attention=true`.

## CPU Kernel Microbenchmarks (median ns/op across rotated paired rounds)

| Benchmark | Zig ReleaseSafe (ns) | Zig ReleaseFast (ns) | Fire Baseline (ns) | Fire Improved (ns) | Improved vs Baseline | Improved vs Zig Fast |
|---|---:|---:|---:|---:|---:|---:|
| `accept_24` | 5.3 | 5.1 | 48.8 | - | - | - |
| `greedy_150144_monotone_ties` | 19,180.0 | 18,600.0 | 111,665.0 | - | - | - |
| `greedy_150144_rand` | 19,205.0 | 18,917.5 | 111,340.0 | - | - | - |
| `propose_16384_hit` | 13,775.0 | 9,500.0 | 27,550.0 | - | - | - |
| `propose_16384_miss` | 13,610.0 | 9,160.0 | 27,530.0 | - | - | - |
| `propose_4096_hit` | 3,470.0 | 2,290.0 | 6,960.0 | - | - | - |

## End-to-End 49-Layer Metal Decode (`staged_row_tile=2`, `mlx_attention=true`)

| Variant | Bitwise Parity | Dispatches/tok | Wall (s/tok) | GPU (s/tok) | Host Overhead (s/tok) | tok/s (median) |
|---|---|---:|---:|---:|---:|---:|
| Zig ReleaseSafe | reference | 489 | 0.004577 | 0.003811 | 0.000751 | 218.48 |
| Zig ReleaseFast | reference | 489 | 0.004779 | 0.003850 | 0.000926 | 209.27 |
| Zig ReleaseFast (paired w/ Fire Base) | reference | 489 | 0.004535 | 0.003816 | 0.000730 | 220.49 |
| Fire Baseline (pre-PRs) | 0 mismatches (150,144 vocab) | 489 | 0.004676 | 0.003816 | 0.000862 | 213.84 |
