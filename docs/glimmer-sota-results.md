# Muse-Glimmer-1.5-30B SOTA Experiments (`exp/glimmer-sota`)

Systematic evaluation and implementation of late-2026 dense unified-memory optimizations for **Muse-Glimmer-1.5-30B-MLX-4bit** (+ **DFlash2-MLX-4bit**) in pure checked FireLang + Metal 4.1 on Apple M5 Ultra (`exp/glimmer-sota` off `feat/muse-glimmer` `17895b9`, `T1`–`T14` through `26ab22e`).

## Hardware & Setup

| Field | Value |
|---|---|
| Host | Apple M5 Ultra (`applegpu_g17d`, 80 GPU cores, 30 CPU cores, 256 GiB unified memory) |
| Memory / Cache | `1,164 GB/s` bus (`12.81 ms` DRAM floor for 52L verify), `96 MiB` SLC |
| OS | macOS `27.2.1` (`26B131`), CLT-only (`GL_SKIP_AIR=1 scripts/build_glimmer_fire.sh`) |
| Runtime | Metal `4.1` (`MTLLanguageVersion4_1`) with MSL `3.2` fallbacks (`--force-m3`) |
| Models | `/Users/voiys/models/Muse-Glimmer-1.5-30B-MLX-4bit` + `Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit` |
| Baseline | `17895b9` (`feat/muse-glimmer`), rebuilt fresh in a detached worktree for side-by-side runs |
| Build Gate | `nano-glimmer` `244,569 B / 262,144 B` source (`17.6 KB` headroom), `nano-glimmer-vision` `66,474 B / 262,144 B` (`mode: checked`, `proof: verified`, `non_standard_symbols: none`, zero `python`/`torch`/`zig` links) |

## Final Side-by-Side Matrix (`17895b9` vs `exp/glimmer-sota`, `gen=64`, `m4=1`)

All 12 baseline-matched LLM runs were measured sequentially on M5 Ultra with identical prompts (`code`, `json`, `prose`, `p_2048` `2,101` tokens) against a fresh detached build of `17895b9` (`296986b` for Section A/B; W4A8 re-verified on `26ab22e`). Every single lossless comparison passed exact **`64/64`** token parity (**26/26** checks: `HEAD AR == base AR`, `HEAD DF == HEAD AR`, `HEAD DF == base AR`, batched AR & DFlash2 `B=2..16`, and W4A8 `df`/`b128` vs `ar_w4a8`).

### 1. Matched Baseline Comparison (`17895b9` vs `HEAD`)

| Config | `17895b9` PF (`ms`) | `HEAD` PF (`ms`) | PF Speedup | `17895b9` Dec (`tok/s`) | `HEAD` Dec (`tok/s`) | Dec Delta | `17895b9` VRAM (`MiB`) | `HEAD` VRAM (`MiB`) | VRAM Delta | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ar_code` | `323` | `329` | `0.98×` | `47.5` | **`54.9`** | **`+15.6%`** | `18,819` | `18,810` | `-9` | `64/64` |
| `ar_json` | `322` | `329` | `0.98×` | `47.0` | **`54.8`** | **`+16.6%`** | `18,825` | `18,815` | `-10` | `64/64` |
| `ar_prose` | `323` | `327` | `0.99×` | `47.5` | **`54.9`** | **`+15.6%`** | `18,819` | `18,809` | `-10` | `64/64` |
| `ar_2048` | `1,561` | `1,544` | `1.01×` | `49.0` | `49.2` | `+0.4%` | `19,632` | **`18,963`** | **`-669`** | `64/64` |
| `df_code` (`acc=2.93`) | `336` | `341` | `0.99×` | `98.6` | **`133.1`** | **`+35.0%`** (`2.80×` vs AR) | `20,837` | **`20,532`** | `-305` | `64/64` |
| `df_json` (`acc=5.40`) | `336` | `344` | `0.98×` | `184.5` | **`213.3`** | **`+15.6%`** (`4.54×` vs AR) | `20,842` | **`20,539`** | `-303` | `64/64` |
| `df_prose` (`acc=2.55`) | `332` | `343` | `0.97×` | `73.2` | **`118.6`** | **`+62.0%`** (`2.50×` vs AR) | `20,836` | **`20,531`** | `-305` | `64/64` |
| `df_2048` (`acc=2.93`) | `1,571` | `1,600` | `0.98×` | `58.7` | **`128.6`** | **`+119.1%`** (`2.62×` vs AR) | `21,650` | **`20,742`** | **`-908`** | `64/64` |
| `ar_b4_code` | `836` | **`328`** | **`2.55×`** | `164.2` | **`172.1`** (`43.0/ag`) | `+4.8%` | `19,227` | **`18,818`** | `-409` | `64/64` |
| `ar_b64_2048` (Cas) | `91,240` | **`1,538`** | **`59.32×`** | `585.5` | **`976.5`** (`15.2/ag`) | **`+66.8%`** | `28,428` | **`19,393`** | **`-9,035`** | `64/64` |
| `ar_b128_code` (Cas) | `21,987` | **`332`** | **`66.23×`** | `1,120.2` | **`1,195.1`** (`9.3/ag`) | `+6.7%` | `36,170` | **`19,639`** | **`-16,531`** | `64/64` |
| `ar_b128_2048` (Cas) | `182,432` | **`1,540`** | **`118.46×`** | `779.2` | **`1,138.0`** (`8.8/ag`) | **`+46.0%`** | `38,045` | **`19,817`** | **`-18,228`** | `64/64` |

*(Additional Wave 1 lossless prompts recorded on `8ba2b33`: `json --draft-vocab 131072` `218.2 tok/s`, `agent` `187.3 -> 263.8 tok/s` `+40.8%`, `sam --graft` `238.5 -> 268.4 tok/s` `+12.5%`, `2048r` `134.2 -> 172.8 tok/s` `+28.8%`.)*

### 2. Wave 2 SOTA Feature Matrix (`296986b` / W4A8 on `26ab22e`, `gen=64`, `m4=1`)

| Config | Flags | PF (`ms`, `tok/s`) | Dec (`tok/s`) | `/agent` | `mean_acc` | VRAM (`MiB`) | Parity / Note |
|---|---|---:|---:|---:|---:|---:|---|
| `ar_2048_w4a8` | `--w4a8` (`T>=256`) | **`1,512`** (`1,388.7`) | `49.2` | `49.2` | — | `18,963` | `-2.1%` PF vs BF16 `1,545 ms` (`0` extra VRAM) |
| `df_2048_w4a8` | DF + `--w4a8` | `1,568` (`1,339.0`) | `128.4` | `128.4` | `3.00` | `20,742` | `64/64` vs `ar_2048_w4a8` |
| `ar_b128_2048_w4a8` | Cas `B=128` + `--w4a8` | **`1,505`** (`178,625.2`) | `1,137.2` | `8.8` | — | `19,817` | `64/64` slot0 vs `ar_2048_w4a8` |
| `q3_ar_code` | AR + `--ffn-bits 3` | **`195`** (`796.3`) | **`59.7`** | `59.7` | — | `26,130` | Opt-in Q3 (`skip=4`) |
| `q3_df_code` | DF + `--ffn-bits 3` | `207` (`752.2`) | `126.7` | `126.7` | `2.76` | `27,852` | Opt-in Q3 (`skip=4`) |
| `q3_df_json` | DF + `--ffn-bits 3` | `209` (`803.1`) | **`307.9`** | `307.9` | `8.14` | `27,859` | **`6.55×`** vs `17895b9` AR `47.0` |
| `ar_t07` | AR `T=0.7, p=0.9, s=42` | `333` (`468.4`) | `47.4` | `47.4` | — | `18,810` | Deterministic (`a == b`) |
| `df_t07` | DF `T=0.7, p=0.9, s=42` | `344` (`452.9`) | **`80.2`** | `80.2` | `2.20` | `20,544` | `1.69×` vs `ar_t07`; deterministic |
| `df_t10` | DF `T=1.0, p=1.0, s=42` | `344` (`453.0`) | **`139.8`** | `139.8` | `3.57` | `20,544` | Exact Leviathan/Chen (`T=0.001` `64/64` vs AR, `105.1/s`) |
| `ar_2048_q4kv` | AR + `--kv-bits 4` | `2,339` (`897.9`) | `50.3` | `50.3` | — | **`18,860`** | `-103 MiB` vs BF16 KV (`3.20×` smaller KV) |
| `df_2048_q4kv` | DF + `--kv-bits 4` | `2,396` (`876.7`) | `127.5` | `127.5` | `2.93` | **`20,640`** | `-102 MiB` vs BF16 KV |
| `bdf_b2_json_cas` | DF `B=2` (Cas, lossless) | `344` (`974.7`) | **`261.4`** | `130.7` | `5.40` | `20,646` | `64/64` vs `ar_json` |
| `bdf_b4_json_cas` | DF `B=4` (Cas, lossless) | `345` (`1,943.2`) | **`352.5`** | `88.1` | `5.40` | `20,776` | `64/64` vs `ar_json` |
| `bdf_b4_code_cas` | DF `B=4` (Cas, lossless) | `344` (`1,813.7`) | **`245.4`** | `61.3` | `2.50` | `20,768` | `64/64` vs `ar_code` |
| `bdf_b4_2048_cas` | DF `B=4` (Cas, lossless) | `1,592` (`5,277.7`) | **`274.2`** | `68.5` | `2.76` | `21,003` | `64/64` vs `ar_2048` |
| `bdf_b8_json_cas` | DF `B=8` (Cas, lossless) | `348` (`3,852.3`) | **`516.3`** | `64.5` | `3.84` | `21,035` | `64/64` vs `ar_json` |
| `bdf_b16_json_cas` | DF `B=16` (Cas, lossless) | `353` (`7,607.0`) | **`569.9`** | `35.6` | `2.31` | `21,606` | `64/64` vs `ar_json` |
| `bdf_b16_code_cas` | DF `B=16` (Cas, lossless) | `347` (`7,172.9`) | **`434.6`** | `27.1` | `1.52` | `21,605` | `64/64` vs `ar_code` |
| `bdf_b16_2048_cas` | DF `B=16` (Cas, lossless) | `1,597` (`21,041.2`) | **`435.8`** | `27.2` | `1.66` | `21,781` | `64/64` vs `ar_2048` |
| `bdf_b4_het4` | DF `B=4` heterogeneous | `884` (`722.3`) | **`218.5`** | `54.6` | `3.11` | `21,209` | 4 distinct prompts (`4/4` `64/64` in `T13`) |
| `bdf_b4_q3_q4kv_cas` | DF `B=4` + Q3 + Q4KV | **`214`** (`3,133.1`) | **`509.0`** | `127.2` | `8.14` | `28,018` | `6.17×` vs `17895b9` AR `B=4` |

### 3. Vision Side-by-Side (`nano-glimmer-vision`, 50L BF16 ViT-G/14, `26ab22e` vs `17895b9`)

| Image (`n_vis`) | `17895b9` Wall (`ms`) | `HEAD` Wall (`ms`) | Speedup | `init` / `gpu` / `total` (`ms`) | `cos` vs `17895b9` | `l2r` | `mean` / `p99` / `p999` / `mad` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `test_448` (`256`) | `1,174.5` | **`425.8`** | **`2.76×`** | `174 / 148 / 323` | `0.9983531` | `0.05739` | `0.022 / 0.212 / 0.615 / 11.20` |
| `test_640x480` (`391`) | `1,713.9` | **`745.5`** | **`2.30×`** | `170 / 182 / 354` | `0.9989879` | `0.04499` | `0.020 / 0.168 / 0.438 / 7.12` |
| `test_896` (`1,024`) | `3,827.4` | **`730.4`** | **`5.24×`** | `180 / 394 / 577` | `0.9974679` | `0.07116` | `0.028 / 0.263 / 0.786 / 13.30` |

- `nano-glimmer-vision --force-m3` on `test_448` matches `17895b9` bit-for-bit (`cos=1.0000000`, `mad=0.00000`).
- Default M4 (`26ab22e`) matches `T8`'s `5207a4a` BF16 NAX output bit-for-bit (`cos=1.0000000`, `mad=0.00000`); the `0.99747–0.99899` residual vs `17895b9` FP32 is cumulative 50-layer BF16 rounding (1-layer vs MSL 3.2 is `cos=0.9999975–0.9999994`). Outliers `> 1.0` are rare: `345 / 1,703,936` (`448`), `262 / 2,602,496` (`640×480`), `3,903 / 6,815,744` (`896`).
- Wall time includes ~100–390 ms process/Metal setup overhead outside `init_ms + gpu_ms + write_ms`; GPU-only speedup vs `T8` MSL 3.2 is `4.05×` (`448`), `4.47×` (`640×480`), and `7.95×` (`896`).

### 4. Wave 1 Compound, Cascade Scaling & ANE/SME Overlap (`T1`–`T7`, `8ba2b33`)

Single-stream opt-in compound (`--ffn-bits 3`, `--kv-bits 4`, `--draft-vocab 131072`, `--sparse-mlp 0.70`) and large-`B` Cascade sweeps from Wave 1 remain representative:

| Run | Mode / Flags | PF (`ms`, `tok/s`) | Dec (`tok/s`) | `mean_acc` | VRAM (`MiB`) | KV (`MiB`) |
|---|---|---:|---:|---:|---:|---:|
| `cmp_ar_code_sp070` | AR + `--sparse-mlp 0.70` | `218` (`712.9`) | `51.7` | — | `22,597` | `135` |
| `cmp_df_code_q3s0` | DF + Q3 `skip=0` | `207` (`750.9`) | `162.2` | `3.92` | `29,557` | `135` |
| `cmp_df_json_q3vt131` | DF + Q3 `s4` + `--draft-vocab 131072` | `205` (`816.2`) | `298.3` | `8.14` | `28,232` | `136` |
| `cmp_df_2048r_q3s0_q4kv` | DF + Q3 `s0` + `--kv-bits 4` | `1,245` (`1,445.7`) | `198.8` | `6.11` | `30,127` | `62` |
| `sota_cas_b256_2048r` | Cascade `B=256` | `1,406` (`327,729.1`) | `1,332.7` | — | `20,659` | `1,784` |
| `sota_cas_b512_2048r` | Cascade `B=512` | `1,416` (`650,603.0`) | **`1,471.1`** | — | `22,355` | `3,448` |
| `sota_cas_b1024_q4kv` | Cascade `B=1024` + Q4KV | `1,412` (**`1,304,845.5`**) | `1,435.4` | — | `21,295` | `2,123` |
| `sota_nc_b256_q4kv` | Non-cascade `B=256` Q4KV | `43,632` (`915.2`) | `1,347.7` | — | `29,955` | `11,180` (`3.20×` smaller) |

- **Accelerate CPU/SME overlap (`T7`):** `FFN` `0.64 TF/s` (`6.68 ms`), `lm_head` `0.86 TF/s` (`50.10 ms`) — `37–55×` slower than GPU while adding `+7.5–8.5%` GPU contention latency on shared memory bus; rejected.
- **CoreML ANE (`T7`):** hand-serialized protobuf `.mlmodel` hit `com.apple.mlassetio Code=1` on layer 1 (`ActivationReLU`) on this CLT-only host (no `coremltools`, no private frameworks); ANE throughput remains unmeasured.

## VRAM Audit & `maxChunk` A/B (`T13` `78850be`)

- **Scratch & streaming DFlash2 capture shrink:**
  - Sized `eng[42]` logits via `calcLogitsElems` (`V` for `B=1` AR and `B=1` DFlash2 `m4=1, T=0, treeK<=16`; `max(16, treeK)*V` otherwise).
  - Sized split-K buffers `eng[84..85]` via `partMaxT` (`eng[173]`: `1` for `B=1` AR, `max(16, treeK)` for `B=1` DF, `64` for `B>1`) with `T <= partMaxT` guards.
  - Streamed `dfCommitContextAt` inside `glPrefillSlotLoop`, shrinking `loadDflash2` `capRows` from `max(2048, mb)` to `max(128, mb)`.
  - Measured drops: `ar_code` `18,890→18,810` (`-80 MiB`), `ar_2048` `19,703→18,963` (`-740 MiB`), `df_code` `20,908→20,532` (`-376 MiB`), `df_2048` `21,721→20,742` (`-979 MiB`), `bdf_b4_2048_cas` `21,249→21,003` (`-246 MiB`), `bdf_b16_2048_cas` `22,027→21,781` (`-246 MiB`), `bdf_b4_het4` `21,510→21,209` (`-301 MiB`), `q3_df_code` `28,228→27,852` (`-376 MiB`), `sparse_ar_code` `22,599→22,518` (`-81 MiB`), `df_t07` `20,908→20,544` (`-364 MiB`).
- **`maxChunk` A/B (`B=1` `p_2048`):**
  - `2048`: `19,623 / 21,648 MiB`, `1,375.8 / 1,328.6 tok/s` (`w4a8 1,534/s`)
  - `1024`: `19,183 / 21,044 MiB`, `1,335.4 / 1,288.7 tok/s`
  - **`512` (kept):** `18,963 / 20,742 MiB`, `1,360.1 / 1,314.7 tok/s` (`-1.0%` vs `2048`, `w4a8 1,404.3/s`) — best `96 MiB` SLC locality and `-740` to `-979 MiB` VRAM savings vs `2048`.
- **Q3 mmap residency note:** `--ffn-bits 3` keeps the original `Q4` safetensors `mmap` resident alongside the `7,319 MiB` (`skip=4`) repacked `Q3` Metal buffers (`q3_df_code = 27,852 MiB`), because `mMap` backs the full safetensors shard pages.

## Per-Task Breakdown (`T1`–`T14`) & Honest Negatives / Reversions

### Wave 1 (`T1`–`T7`)
- **`T1` (Probes):** `applegpu_g17d` `4096^3`: `i8×i8→i32` `175.5 TOPS`, `i8×int2b→i32` `158.6 TOPS`, `u8×uint4b→i32` `126.1 TOPS`, `e4m3` `102.6 TF/s`, `bf16` `98.5 TF/s`, `fp4` `85.0 TF/s`. Target verify (`29.1–29.9 ms`) was `83%` of round time vs `12.81 ms` DRAM floor.
- **`T2` (`1e7824b`):** direct-CT `M=16..64` NAX, GQA-4 split-K attn, chunked `lm_head` (`b32 +30.8%`, `b64 +14.6%`).
- **`T3` (`4dcb719`):** GPU Pairwise-DDTree (`K=16`: `383→75 µs`), opt-in Graft/SAM, draft NAX attn, VocabTrim (`df_prose +43.8%`).
- **`T4` (`cb5b7fd`):** `80 B/head/tok` Q4 `g=32` WHT-128 KV (`64/64` vs `26/64` without WHT), Cascade shared-prefix, batched DFlash2 `B=2..8`.
- **`T5` (`f6efbe0`):** `128 B` split-slab `W_down_T` AXPY (`740 GB/s`). Negatives: no neuron flocking at `K=8/16`; `gate_topk`/`gate_rms` collapsed (`52–73%`); `Q2 g=64` proxy recall `50.5%`; naive `144 B` stride `89 GB/s`.
- **`T6` (`2928c81`):** opt-in `Q3 g=64 affine` (`95.1%` top-1, `1.86×` `M=1`, `1.19×` `M=16`). Negatives: `MINE-dtANS` `13.6×` slower @ `M=16`; `CurveTQ-3` `-29.9%` @ `M=16` (LUT bank conflicts); `CurveTQ-2` (`71.5%`) & `TQIR-2.5` (`80.6%`) rejected on quality.
- **`T7` (`8ba2b33`):** Q3 direct-FP32 `sk4` verify (`dir_16x64_f32` gated to `M>=19968 && T>=9` for 80-core occupancy), ANE/SME overlap study.

### Wave 2 (`T8`–`T14`)
- **`T8` (`5207a4a`):** Vision Metal 4.1 BF16 NAX (`128×64`/`64×64` fused bias/GELU/residual), segmented `BQ=64×BK=32` FlashAttention (`18.4–19.8×`), `glv_m4_layernorm_bf16`, `skipVision=2` shard filter.
- **`T9` (`bdd8f1a`):** fused 4-way QKVG (52/52 same-shard), Q4 `gate+up+SwiGLU` `sk4_f32`, fused Q4 `lm_head+softcap+argmax`, 64-TG parallel argmax, tighter AR attn splits (`AR 47.5→54.9`, `df_code 122.3→132.5`, `q3_df_json 301.1`).
  - **Reversions:** dropped fused Q3 `gate+up+SwiGLU` (unfused `dir_16x64_f32 + swiglu` beat it: `397→386 ms` code, `216→211 ms` json) and reverted unconditional `uint3` Q3 load (`gl_m4_ld_q3_24`, `+71 µs/L` regression).
- **`T10` (`cbf90e1`):** replaced all three `B×` serial loops in batched DFlash2 with `T_df=B*16` batched 5L draft forward, 7-dispatch batched tree builder, and batched `fc+5L` KV commit; raised `--draft-model --batch` cap `8→16`; wired Cascade shared-prefix into batched DFlash2 (fixed BF16 `ushort*` offset in `gl_attention_tree_batched_m3`).
- **`T11` (`c220da1`):** exact GPU softcap+temperature+top-p AR and `B=1` DFlash2 Leviathan/Chen sampling (`--temperature`/`--top-p`/`--seed`).
  - **Negatives / Reversions:** reverted fused draft `lm_head+top16` (`gl_m4_q4_df_lmhead_top16_dir_16x64_f32`) after `-1.4% to -2.0%` regression across all 4 prompts (112/128 threads idle during serial insertion sort); `K=24/32` regressed and `DV=32K` dropped acceptance, keeping `K=16` default and `--draft-vocab` opt-in.
- **`T12` (`3d5ff65`):** lossless 8SG `128×64` BF16 NAX kernel (`T=128..192`) + opt-in `--w4a8` (`T>=256`, out-of-loop TG-padded `BK=32` BF16 bias GEMM, sub-slicing `eng[32]`, zero extra VRAM). Cold-SLC microbench: `cos=0.999970–0.999971`, `98–101T`.
  - **Negatives:** `uint4b_format × int8_t -> int` rejected by Apple MPP Metal 4.0 headers (`static_assert "Unsupported type"`); dynamic `K=0` `matmul2d_descriptor` hung GPU (replaced with fixed `BK=32`); `--w4a8` at `T=128` regressed `cas_b128` `-12%` from `+2` launches/linear -> raised gate to `T>=256`.
- **`T13` (`78850be`):** VRAM scratch shrink + streaming DFlash2 capture + `maxChunk=512` (see VRAM Audit above).
- **`T14` (`296986b`, `26ab22e`):** dual-model Gemini-4 hostile audit + fixes + delta sign-off + final side-by-side matrix (see Audit Summary below).
  - **Regression caught & fixed:** adding `if (!ci.is_valid_element(i)) continue;` inside the unrolled W4A8 K-loop caused a `5.3×` prefill regression (`1,493 → 8,199 ms` on `p_2048`). Replaced with branchless TG index masking (`bm + (idx[1] & 127u)`, `bs + (idx[0] & 63u)`), retaining `is_valid_element` at the final store -> recovered to **`1,512 ms`** (`1,505 ms` / `178.6k tok/s` at `B=128`).

## CLI Flag Reference (`nano-glimmer`)

| Flag | Default | Effect / Bounds |
|---|---|---|
| `--no-dflash` | DF on if `--draft-model` | Disable DFlash2 speculative decoding |
| `--tree-k <0\|2..64>` | `16` | Speculative tree size (`0` chain mode or `2..64`) |
| `--tree-temp <f32>` | `1.4` | Tree scoring temperature (finite `> 0`) |
| `--temperature <f32>` | `0` (greedy) | Lossless softcap+temp sampling (`0` or finite `>= 1e-6`; `-0.0` canonicalized to `0`) |
| `--top-p <f32>` | `1.0` | Nucleus sampling threshold (finite in `(0, 1]`) |
| `--seed <u64>` | `42` | Deterministic RNG seed for `T>0` sampling |
| `--w4a8` | off | Opt-in W4A8 `i32` NAX prefill (`T>=256`, zero extra VRAM) |
| `--graft` / `--no-graft` | off | Enable/disable 3-gram SAM suffix grafting |
| `--draft-vocab <N>` | `0` (full) | VocabTrim draft LM head (`<= 200000`) |
| `--kv-bits <4\|16>` | `16` (BF16) | 4-bit `g=32` WHT-128 KV cache (`80 B/head/tok`, `3.20×` smaller) |
| `--no-kv-wht` | WHT on | Disable WHT-128 rotation on 4-bit KV (for A/B only) |
| `--shared-prefix` / `--no-shared-prefix` | auto | Force or disable Cascade shared-prefix attention |
| `--sparse-mlp <tau>` | `0` (dense) | Opt-in Prox `down_rms` threshold (finite `>= 0`; `--sparse-skip-layers <N>`) |
| `--ffn-bits <3\|4>` | `4` (Q4) | Opt-in `Q3 g=64 affine` FFN (`--ffn-skip-layers <N>`, default `4`) |
| `--batch <1..2048>` | `1` | Multi-agent batch size (`--draft-model` supports `1..16`) |
| `--prompts-file <path>` | — | Distinct prompt per batch slot (works for `B=1` and `B>1`) |
| `--dump-logits <path>` | — | Download and write `V * 4` FP32 prefill logits to disk |
| `--force-m3` | off | Force MSL `3.2` fallback path |
| `--image-feats <path>` | — | `GLVF0001` embeddings from `nano-glimmer-vision` (`--batch 1` only) |

**Fail-loud validation rules:**
- `--ffn-bits 3` + `--sparse-mlp > 0` -> exits `1`.
- `--temperature > 0` requires `--batch 1`, `--draft-vocab 0`, and (with `--draft-model`) `--tree-k >= 2`.
- `--dump-logits` requires `--batch 1` and `--temperature 0`.
- `--draft-model` + `--batch > 16` -> exits `1`; `--batch > 1` + `--draft-vocab` or `--image-feats` -> exits `1`.
- Non-finite / negative / out-of-range `--temperature`, `--top-p`, `--tree-temp`, `--sparse-mlp`, missing `--prompt-file`, and empty prompts (incl. `--raw`) -> exit `1`.

## Gemini-4 Dual-Model Hostile Audit & Delta Sign-Off (`T14`)

- **Audit A (`gemini-4-neon-xhigh`, `src/glimmer/*.metal`, `17895b9..78850be`):** caught 4 Blocking + 5 Medium + 7 Low issues (all fixed in `296986b` / `26ab22e`): uniform `tn * 64u >= N` return + inactive SG init in `gl_m4_q4_lmhead_argmax_dir_16x64_f32`; 8B `uint2*` alignment in `gl_q4_repack_down_t`; `-FLT_MAX` softmax guards in `gl_m4_nax_attention_bf16_{gated,gqa4_sk}`; deterministic race-free `gl_row_sample_cdf`; strict `<` Leviathan accept; `p.u[9]` `P` bound in `gl_df_spec_verify_sample`; uniform `Hkv/Hq` guards across 7 M4 attention kernels; `gl_vision.metal` `float4` alignment & `S/H/hd` guard ordering; `gl_kv_clone_slot0` `len` clamp; `ddtree`, `B<=16`, `w4a8 alignas(16)`, `multi4 ptr_al8`, `T==0`, and `glv_m4_attention_nax` alignment guards.
- **Audit B (`gemini-helium-xhigh`, `fire/glimmer/*.fire` & `scripts/build_glimmer_fire.sh`, `17895b9..78850be`):** caught 2 Blocking + 6 Medium + Lows (all fixed in `296986b`): `--draft-model --tree-k 0 --temperature > 0` rejection + fail-loud `glForwardHead` (exempting `dfTreeDecodeLoop` via `ld(eng, 94) != 0`); `--prompts-file --batch 1` binding; removed speculative `eng[19]` pre-init in `checkProvision`; `dfBytes` sizing; `q3 skip >= nL/2` zero-safe check; working `--dump-logits` `Disk.Write` output; IEEE-754 CLI validation via `validateOpts`; `maxK` `qDim`; `argBytes` `V<4033`; `gl_copy_bytes` 256× overdispatch fix; `vision_main.fire` `ppmReadInt` overflow + `visLoadCfg` checks.
- **Delta Sign-Off #1 (`gemini-4-neon-high`, `78850be..296986b`):** passed every Audit A, Audit B, Low, and MSL 3.2 purity check except 1 Medium (`glv_attention` dividing by `H` before `H == 0u` check).
- **Delta Sign-Off #2 (`gemini-4-neon-high`, `296986b..26ab22e`):** **`VERDICT: PASS`** — verified `glv_attention` `S/H/hd` guard precedes `tgid / H` with pure MSL 3.2, and W4A8 branchless TG index masking is unconditionally in-bounds (`[0, 255]` / `[0, 127]`) with `is_valid_element` retained on final store and `alignas(16)` / `w_al8` safety preserved.

## Binary & Security Audit

Built with `GL_SKIP_AIR=1 scripts/build_glimmer_fire.sh` (checked FireLang, zero `--system`):
- `build/glimmer/nano-glimmer`: `244,569 B / 262,144 B` source (`mode: checked`, `proof: verified`, `non_standard_symbols: none`).
- `build/glimmer/nano-glimmer-vision`: `66,474 B / 262,144 B` source (`mode: checked`, `proof: verified`, `non_standard_symbols: none`).
- `otool -L` on both binaries links **only** `libSystem.B.dylib`, `Foundation.framework`, `Metal.framework`, `libobjc.A.dylib`, `CoreFoundation.framework` (zero `python`, `torch`, `zig`, `CoreML`, or private frameworks).
- MSL `3.2` purity verified clean on `gl_kernels_m3.metal` and `gl_vision.metal`; all 4 shader files compile clean (`m3`/`vision`: MSL 3.2, `m4`/`vision_m4`: MSL 4.1).
