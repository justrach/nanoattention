# Muse-Glimmer-1.5-30B SOTA Experiments (`exp/glimmer-sota`)

Systematic evaluation and implementation of late-2026 dense unified-memory optimizations for **Muse-Glimmer-1.5-30B-MLX-4bit** (+ **DFlash2-MLX-4bit**) in pure checked FireLang + Metal 4.1 on Apple M5 Ultra (`exp/glimmer-sota` off `feat/muse-glimmer` `17895b9`).

## Hardware & Setup

| Field | Value |
|---|---|
| Host | Apple M5 Ultra (`applegpu_g17d`, 80 GPU cores, 30 CPU cores, 256 GiB unified memory) |
| Memory / Cache | `1,164 GB/s` bus (`12.81 ms` DRAM floor for 52L verify), `96 MiB` SLC |
| OS | macOS `27.2.1` (`26B131`), CLT-only (`GL_SKIP_AIR=1 scripts/build_glimmer_fire.sh`) |
| Runtime | Metal `4.1` (`MTLLanguageVersion4_1`) with MSL `3.2` fallbacks (`--force-m3`) |
| Models | `/Users/voiys/models/Muse-Glimmer-1.5-30B-MLX-4bit` + `Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit` |
| Baseline | `17895b9` (`feat/muse-glimmer`), rebuilt fresh in a detached worktree for side-by-side runs |
| Build Gate | `nano-glimmer` `216,355 B / 262,144 B` source, `nano-glimmer-vision` `60,281 B / 262,144 B` (`mode: checked`, `proof: verified`, `non_standard_symbols: none`, zero `python`/`torch`/`zig` links) |

## Headline Side-by-Side (`17895b9` vs `exp/glimmer-sota`, `gen=64`)

### 1. Single-Stream Lossless (`12/12` runs **`64/64` exact parity** vs `17895b9` AR / base DF)

| Workload | `17895b9` AR | `17895b9` DF | `sota` DF (lossless) | Gain vs `17895b9` DF | Gain vs AR | `mean_acc` | Prefill (`ms`) | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `code` | `47.5` | `98.7` | **`122.3 tok/s`** | `+23.9%` | **`2.57×`** | `2.93` | `334` | `64/64` |
| `json` | `47.0` | `184.6` | **`194.7 tok/s`** | `+5.5%` | **`4.14×`** | `5.40` | `333` | `64/64` |
| `json` (`--draft-vocab 131072`) | `47.0` | `184.6` | **`218.2 tok/s`** | `+18.2%` | **`4.64×`** | `6.11` | `336` | `64/64` |
| `prose` | `47.6` | `73.2` | **`108.9 tok/s`** | **`+48.8%`** | **`2.29×`** | `2.55` | `335` | `64/64` |
| `agent` | — | `187.3` | **`263.8 tok/s`** | **`+40.8%`** | — | `8.00` | `588` | `64/64` |
| `sam` (`--graft`) | — | `238.5` | **`268.4 tok/s`** | `+12.5%` | — | `8.14` | `490` | `64/64` |
| `2048r` (`T≈1800`) | `49.8` | `134.2` | **`172.8 tok/s`** | **`+28.8%`** | **`3.47×`** | `5.40` | `1,369` | `64/64` |

`sota_ar_{code,json,prose,2048r,2048}` matched `17895b9` AR identically (`47.5 / 47.0 / 47.6 / 49.8 / 49.1 tok/s`, all **`64/64`**).

### 2. Single-Stream Opt-In Compound (`--ffn-bits 3`, `--kv-bits 4`, `--draft-vocab 131072`, `--sparse-mlp 0.70`)

| Run | Mode / Flags | Prefill (`ms`, `tok/s`) | Decode (`tok/s`) | `mean_acc` | VRAM (`MiB`) | KV (`MiB`) | vs `17895b9` AR |
|---|---|---:|---:|---:|---:|---:|---:|
| `cmp_ar_code_sp070` | AR + `--sparse-mlp 0.70` | `218` (`712.9`) | `51.7` | — | `22,597` | `135` | `+8.8%` |
| `cmp_ar_code_q3s4` | AR + `--ffn-bits 3` (`skip=4`) | `195` (`798.7`) | `51.3` | — | `26,209` | `135` | `+8.0%` |
| `cmp_ar_code_q3s0` | AR + `--ffn-bits 3 --ffn-skip-layers 0` | `197` (`788.8`) | `52.2` | — | `27,540` | `135` | `+9.9%` |
| `cmp_df_code_q3s4` | DF + Q3 `s4` | `204` (`763.3`) | `130.5` | `3.00` | `28,227` | `135` | `2.75×` |
| `cmp_df_code_q3s0` | DF + Q3 `s0` | `207` (`750.9`) | **`162.2`** | `3.92` | `29,557` | `135` | **`3.41×`** |
| `cmp_df_json_q3s4` | DF + Q3 `s4` | `205` (`817.6`) | **`295.4`** | `8.14` | `28,232` | `136` | **`6.29×`** |
| `cmp_df_json_q3vt131` | DF + Q3 `s4` + `--draft-vocab 131072` | `205` (`816.2`) | **`298.3`** | `8.14` | `28,232` | `136` | **`6.35×`** |
| `cmp_df_prose_q3s4` | DF + Q3 `s4` | `204` (`751.6`) | **`116.0`** | `2.55` | `28,226` | `135` | **`2.44×`** |
| `cmp_df_agent_q3s4` | DF + Q3 `s4` | `456` (`1,378.2`) | `220.5` | `6.11` | `28,430` | `153` | — |
| `cmp_df_2048r_q4kv` | DF + `--kv-bits 4` | `1,377` (`1,307.0`) | **`188.2`** | `6.00` | `21,477` | `62` | **`3.78×`** |
| `cmp_df_2048r_q3s4` | DF + Q3 `s4` | `1,233` (`1,458.7`) | `119.3` | `3.00` | `28,933` | `198` | `2.40×` |
| `cmp_df_2048r_q3s0` | DF + Q3 `s0` | `1,235` (`1,456.4`) | `183.6` | `5.40` | `30,264` | `198` | `3.69×` |
| `cmp_df_2048r_q3s0_q4kv` | DF + Q3 `s0` + `--kv-bits 4` | `1,245` (`1,445.7`) | **`198.8`** | `6.11` | `30,127` | `62` | **`3.99×`** |

*Note on Q3 variance:* draft acceptance is sensitive to target distribution shifts, so `cmp_df_agent_q3s4` (`220.5`, `acc=6.11`) and `cmp_df_2048r_q3s4` (`119.3`, `acc=3.00`) dipped below lossless `sota_df_agent` (`263.8`, `acc=8.00`) and `sota_df_2048r` (`172.8`, `acc=5.40`), whereas `s0` recovered `2048r` to `183.6` (`198.8` with Q4 KV) and `code` to `162.2`. Keep `--ffn-bits 3` opt-in.

### 3. Multi-Agent Batched DFlash2 & Cascade Shared-Prefix

| Run | Mode / Flags | Prefill (`ms`, `tok/s`) | Decode (`tok/s`, `/agent`) | `mean_acc` | VRAM (`MiB`) | KV (`MiB`) | `same` |
|---|---|---:|---:|---:|---:|---:|---:|
| `base_b2_code` | `17895b9` AR `B=2` | `494` (`630.9`) | `84.9` (`42.4/ag`) | — | `18,955` | `271` | `1` |
| `sota_bdf_b2_code` | DF `B=2` (lossless) | `346` (`901.2`) | **`177.9`** (`88.9/ag`, `2.10×`) | `2.50` | `21,108` | `271` | `1` |
| `sota_bdf_b2_code_q3kv` | DF `B=2` + Q3 + Q4KV | `204` (`1,522.9`) | **`241.9`** (`120.9/ag`, `2.85×`) | `4.25` | `28,241` | `84` | `1` |
| `base_b4_json` | `17895b9` AR `B=4` | `840` (`799.5`) | `163.2` (`40.8/ag`) | — | `19,234` | `545` | `1` |
| `sota_bdf_b4_code` | DF `B=4` (lossless) | `341` (`1,824.6`) | `224.1` (`56.0/ag`) | `2.50` | `21,486` | `543` | `1` |
| `sota_bdf_b4_json` | DF `B=4` (lossless) | `343` (`1,954.8`) | **`326.5`** (`81.6/ag`, `2.00×`) | `5.40` | `21,493` | `545` | `1` |
| `sota_bdf_b4_json_q3kv` | DF `B=4` + Q3 + Q4KV | `207` (`3,238.1`) | **`466.1`** (`116.5/ag`, `2.86×`) | `8.14` | `28,437` | `170` | `1` |
| `sota_bdf_b4_prose` | DF `B=4` (lossless) | `344` (`1,789.2`) | `209.8` (`52.4/ag`) | `2.36` | `21,485` | `543` | `1` |
| `sota_bdf_b4_2048r` | DF `B=4` (lossless) | `1,409` (`5,109.8`) | `316.4` (`79.1/ag`) | `4.81` | `21,680` | `598` | `1` |
| `sota_bdf_b4_2048r_q3kv` | DF `B=4` + Q3 + Q4KV | `1,284` (`5,607.3`) | **`331.9`** (`82.9/ag`) | `5.40` | `28,589` | `186` | `1` |
| `sota_bdf_b4_het4` | DF `B=4` heterogeneous | `862` (`740.0`) | **`207.2`** (`51.8/ag`) | `3.39` | `21,493` | `545` | `0` (`[64,64,64,64]`) |
| `sota_bdf_b8_json` | DF `B=8` (lossless) | `346` (`3,874.3`) | **`395.2`** (`49.4/ag`) | `3.57` | `22,251` | `1,091` | `1` |
| `base_b16_2048r` | `17895b9` AR `B=16` | `19,960` (`1,442.8`) | `268.9` (`16.8/ag`) | — | `21,215` | `2,392` | `1` |
| `sota_cas_b16_2048r` | Cascade `B=16` | `1,395` (`20,643.1`, **`14.3×`**) | **`546.5`** (`34.1/ag`, **`2.03×`**) | — | `19,069` | `224` | `1` |
| `base_b64_2048r` | `17895b9` AR `B=64` | `79,403` (`1,450.8`) | `611.4` (`9.5/ag`) | — | `28,428` | `9,568` | `1` |
| `sota_cas_b64_2048r` | Cascade `B=64` | `1,400` (`82,230.8`, **`56.7×`**) | **`981.5`** (`15.3/ag`, **`1.61×`**) | — | `19,387` | `536` | `1` |
| `sota_cas_b256_2048r` | Cascade `B=256` | `1,406` (`327,729.1`) | `1,332.7` (`5.2/ag`) | — | `20,659` | `1,784` | `1` |
| `sota_cas_b256_q3q4` | Cascade `B=256` + Q3 + Q4KV | `1,273` (`361,909.0`) | `1,321.6` (`5.1/ag`) | — | `26,752` | `557` | `1` |
| `sota_cas_b512_2048r` | Cascade `B=512` | `1,416` (`650,603.0`) | **`1,471.1`** (`2.8/ag`) | — | `22,355` | `3,448` | `1` |
| `sota_cas_b1024_q4kv` | Cascade `B=1024` + Q4KV | `1,412` (**`1,304,845.5`**) | **`1,435.4`** (`1.4/ag`) | — | **`21,295`** | **`2,123`** | `1` |
| `sota_nc_b64_bf16` | Non-cascade `B=64` BF16 | `11,061` (`902.6`) | `996.6` (`15.5/ag`) | — | `27,412` | `8,700` | `1` |
| `sota_nc_b64_q4kv` | Non-cascade `B=64` Q4KV | `11,035` (`904.6`) | `1,003.8` (`15.6/ag`) | — | `21,430` | `2,718` | `1` |
| `sota_nc_b256_bf16` | Non-cascade `B=256` BF16 | `43,887` (`909.9`) | `1,354.1` (`5.2/ag`) | — | `54,551` | `35,776` | `1` |
| `sota_nc_b256_q4kv` | Non-cascade `B=256` Q4KV | `43,632` (`915.2`) | `1,347.7` (`5.2/ag`) | — | `29,955` | **`11,180`** (`3.20×` smaller) | `1` |

### 4. Vision, CoreML ANE & Accelerate CPU/SME Overlap (`T7` Step 2)

- **GPU Vision (`nano-glimmer-vision`, 50L BF16 ViT-G/14, `448×448` -> `256` merged tokens):** `1,157.0 / 1,153.7 / 1,152.0 ms`; end-to-end `nano-glimmer --image-feats` verified (`404` prompt tok, `prefill_ms=474`, `53.8 tok/s`).
- **Isolated Metal 4.1 GPU (6L cold = `449 MB`):** verify `T=16` (`200×6L`) = **`141.10 ms`** (`0.1176 ms/L`), prefill `T=512` (`20×6L`) = **`197.40 ms`** (`1.6450 ms/L`).
- **`Accelerate` CPU/SME `cblas_sgemm` (public `Accelerate.framework`):**
  - Isolated: `FFN(16×19968×6656) = 6.68 ms (0.64 TF/s)`, `lm_head(16×202048×6656) = 50.10 ms (0.86 TF/s)` (`37–55×` slower than GPU).
  - Concurrent `[SME_FFN + GPU_verify]`: iso(`gpu=141.1, sme=140.2`), conc(`gpu=151.6 [+7.5%], sme=200.8 [+43.2%]`), `wall=200.8 ms`, `overlap_eff=57.4%` (`1.40×` vs serial).
  - Concurrent `[SME_LM + GPU_verify]`: iso(`gpu=141.1, sme=150.3`), conc(`gpu=153.1 [+8.5%], sme=201.2 [+33.8%]`), `wall=201.2 ms`, `overlap_eff=63.9%` (`1.45×` vs serial).
  - Takeaway: CPU/SME shares memory bandwidth with the GPU, costing `+7.5–8.5%` GPU latency while running `37–55×` slower per FLOP; not worth offloading draft/FFN math off the GPU.
- **CoreML ANE (`CPUAndNeuralEngine` vs `CPUOnly`, public `CoreML.framework`):** hand-serialized protobuf `.mlmodel` (`glimmer_vit_ane.mlmodel` `275.25 MB`, `glimmer_draft_ane.mlmodel` `531.63 MB`) passed layer `0` (`Conv2D 1×1`) and failed layer `1` (`ActivationReLU`) on compile with:
  `Failed to parse layer: 1 due to error: Error Domain=com.apple.mlassetio Code=1 "Failed to parse the Layer specification. Error: The field handler for the field number path is not compatible with the protobuf message type."`
  No private frameworks were used, and ANE throughput remains unmeasured on this CLT-only host (no `coremltools`).

## Per-Task Breakdown (`T1`–`T7`) & Negative Results

- **`T1` (Probes & Oracles, no repo edits):**
  - `applegpu_g17d` `matmul2d` `4096^3` peaks: `i8×i8→i32` **`175.5 TOPS`** (`1.78×` BF16), `i8×int2b→i32` **`158.6 TOPS`**, `u8×uint4b→i32` `126.1 TOPS`, `e4m3` `102.6 TF/s` (no `2×` FP8), `bf16×bf16→f32` `98.5 TF/s`, `fp4×fp4→f32` `85.0 TF/s` (slower than BF16).
  - Round profiler (`17895b9`, `35.3–35.9 ms/round`): draft subtotal `5.9–6.0 ms` (`17%`), target `tgt_fwd(T=16, 52L)` `29.14–29.86 ms` (**`83%`** vs `12.81 ms` DRAM floor).
  - Offline Pairwise-DDTree replay: `K=32` beats `3×` larger marginal `K=96` on `code` (`5.74 > 5.10`) and `json` (`9.67 > 7.53`); `o200k` IDs are not frequency-sorted (`<65K` recalls only `79.5%` prose vs `<131K` `89.8–98.4%`).
- **`T2` (`1e7824b` — Direct-CT `M=16..64` NAX, GQA-4 split-K attn, chunked `lm_head`):**
  - Shape-dispatched cold-SLC winners (`sk8`/`sk4` direct-F32 for `T<=16, M<=19968`, `dir_16x64` for `T<=16, M>19968` and `T=17..64, M<=19968`, `tg_32x64` for `T=17..32, M>19968`).
  - Bit-identical vs `17895b9`: `df_code` `98.8→102.0`, `df_json` `184.7→190.7`, `df_prose` `73.2→75.5`, `b32` `580.5→759.4` (`+30.8%`), `b64` `890.5→1020.3` (`+14.6%`), `b256` `1,387.3`, `b512` `1,941.4 tok/s`.
- **`T3` (`4dcb719` — GPU Pairwise-DDTree, Graft/SAM, draft NAX attn, VocabTrim):**
  - Zero mid-round CPU sync tree verify + KV/cap compaction, TG max-heap DDTree builder (`K=16`: `383→75 µs`), GQA-4 split-K draft NAX attention, opt-in `--graft` 3-gram SAM and `--draft-vocab`.
  - Bit-exact (`18/18` incl. `--force-m3`): `df_code` `102.0→122.3`, `df_prose` `75.5→108.6` (`+43.8%`), `df_agent` `134.8→160.0`, `df_sam` `347.8` (`acc=10.63`), `df_2048ctx` `132.9→143.8`.
  - Kept `--draft-vocab` opt-in (`o200k` ID order hurts prose/code) and `--graft` opt-in (DFlash2 already copies verbatim spans well).
- **`T4` (`cb5b7fd` — 4-bit WHT-128 KV, Cascade shared-prefix, batched adaptive DFlash2):**
  - `80 B/head/tok` Q4 `g=32` WHT-128 KV (`3.20×` smaller than BF16): `df_2048r` **`64/64`** with WHT vs `26/64` plain `g=32`.
  - Cascade shared-prefix (auto-on for identical batch AR): `B=64` 1800t `56.9×` prefill / `1.47×` decode / `17.9×` KV drop; `B=1024` Q4KV `1.31M` prompt `tok/s` at `21.3 GiB`.
  - Batched adaptive DFlash2 (`B=2..8`): `B=2` code `83.7→178.3`, json `83.0→256.9` (`3.10×`), `B=4` json `325.9`, `het4` `207.3` (`4/4` slots `64/64`). MSL 3.2 `32/32`.
- **`T5` (`f6efbe0` — Prox `down_rms` sparsity & 128 B `W_down_T` coalesced AXPY):**
  - **Negative results:** no neuron flocking at `K=8/16` (`70%` sparse union hits `84–89%` @ `K=8`, `95–98%` @ `K=16`); `gate_topk`/`gate_rms` collapses (`30%` = `52–73%` top-1, `KL=0.59–1.29`); `Q2 g=64` proxy recall `50.5%` (< `80%` gate, skipped); naive `144 B` stride `W_down_T` hit only `89 GB/s` (`10×` slower than dense).
  - **Winner:** `128 B`-aligned split-slab `W_down_T` AXPY (`8.3×` faster, `740 GB/s` @ `100%`, `max_abs_diff=0.000000`). Live opt-in `--sparse-mlp`: `+6.1–6.6%` @ `tau=0.50`, `+8.5–9.2%` @ `tau=0.70`, `+10.1–10.6%` @ `tau=0.85`, `+11.2%` @ `tau=1.00` (coherent text; `B=1` AR only, +`3.71 GiB` VRAM).
- **`T6` (`2928c81` — Sub-4-bit FFN eval & opt-in `Q3 g=64 affine`):**
  - **Negative results:**
    - `MINE-dtANS` (`3.164 b/w` real 32-lane rANS): `M=1` `2.4×` slower (`145 GB/s`), `M=16` **`13.6×` slower (`34 GB/s`)** -> rejected.
    - `CurveTQ-3` (`3.125 b/w`, `51.9 MB/L`): hits Gaussian 3-bit Lloyd-Max ceiling (`0.98281` vs `0.98258`), `92.4%` top-1 (`s4`), `1.41×` at `M=1`, **but `0.70×` (`-29.9%`) at `M=16`** due to scalar `select` / `4 KB` TG `kMag4[256]` LUT bank conflicts -> rejected.
    - `CurveTQ-2` (`2.125 b/w`, `71.5%` top-1) & `TQIR-2.5` (`2.663 b/w`, `80.6%` top-1) -> rejected on quality.
    - `W4A8_row` (`BM=128, BN=64, BK=128`, pure `i32` MAC): **`148.9–165.1 TOPS` UP / `139.8–145.8 TOPS` DN** (`1.71–1.86×` Q4 @ `M=512/2048`), but `w4a8_row_wht` only scored `91.0%` top-1 (`cos=0.99330`) and per-group `W4A8_g256_64` dropped to `41.5–47.6 TOPS`; logged as a future prefill kernel lead, not wired.
  - **Winner:** uniform `Q3 g=64 affine` (`58.1 MB/L`, `1.29×` smaller, zero WHT/LUT/TG/barriers). `q3_g64_aff_s4` (`3.654 b/w`): **`95.1%` top-1** (`code 97.9%`, `json 93.8%`, `prose 93.8%`), `cos=0.99421`, `KL=0.0565`, `1.86×` `M=1` / `1.19×` `M=16` cold-SLC FFN, `32/32` MSL `3.2` parity.
- **`T7` (This commit — Q3 direct-FP32 `sk4` verify, ANE/SME overlap & compound bench):**
  - **80-core occupancy rule at `T=2..16`:** `dir_16x64_f32` underfills `applegpu_g17d` for `N <= 6656` (`64` TGs for Q/G/O, `104` TGs = `30%` 2nd wave for O/MLP_DN), losing to `16x16_sk4_f32` (`256–416` TGs). Reverted Q4 `dir_16x64_f32`, kept Q4 on `sk8`/`sk4`, and added `gl_m4_q3_bf16_nax_16x16_sk4_f32` (`eng[151]`) + `gl_m4_q3_bf16_nax_dir_16x64_f32` (`eng[152]`, dispatched only for `M >= 19968 && T >= 9`).
  - Eliminates `88` `gl_f32_to_bf16` + barrier launches per Q3 `T<=16` verify round, lifting `cmp_df_code_q3s0` `151.4→162.2`, `cmp_df_json_q3s4` `278.0→295.4`, `cmp_df_2048r_q3s0` `172.4→183.6 tok/s` (`198.8` with Q4 KV).

## CLI Flag Reference (`nano-glimmer`)

| Flag | Default | Effect / Bounds |
|---|---|---|
| `--no-dflash` | DF on if `--draft-model` | Disable DFlash2 speculative decoding |
| `--tree-k <0\|2..64>` | `0` (auto) | Speculative tree size (`0` or `2..64`) |
| `--tree-temp <f32>` | auto | Tree scoring temperature |
| `--graft` / `--no-graft` | off | Enable/disable 3-gram SAM suffix grafting |
| `--draft-vocab <N>` | `0` (full) | VocabTrim draft LM head (`<= 200000`; unsupported with `--batch > 1`) |
| `--kv-bits <4\|16>` | `16` (BF16) | 4-bit `g=32` WHT-128 KV cache (`80 B/head/tok`, `3.20×` smaller) |
| `--no-kv-wht` | WHT on | Disable WHT-128 rotation on 4-bit KV (for A/B only) |
| `--shared-prefix` / `--no-shared-prefix` | auto | Force or disable Cascade shared-prefix attention |
| `--sparse-mlp <tau>` | `0` (dense) | Opt-in Prox `down_rms` threshold (`--sparse-skip-layers <N>`) |
| `--ffn-bits <3\|4>` | `4` (Q4) | Opt-in `Q3 g=64 affine` FFN (`--ffn-skip-layers <N>`, default `4`) |
| `--batch <1..2048>` | `1` | Multi-agent batch size (`--draft-model` supports `1..8`) |
| `--prompts-file <path>` | — | Distinct prompt per batch slot (`het4`, etc.) |
| `--force-m3` | off | Force MSL `3.2` fallback path |
| `--image-feats <path>` | — | `GLVF0001` embeddings from `nano-glimmer-vision` (`--batch 1` only) |

**Fail-loud incompatibilities:**
- `--ffn-bits 3` + `--sparse-mlp` -> exits `1` (`--ffn-bits 3 cannot be combined with --sparse-mlp`).
- `--draft-model` + `--batch > 8` -> exits `1`.
- `--draft-model` + `--batch > 1` + `--draft-vocab` -> exits `1`.
- `--batch > 1` + `--image-feats` -> exits `1`.
- Out-of-range `--ffn-bits` (not `3|4`), `--kv-bits` (not `4|16`), `--tree-k` (not `0|2..64`), `--draft-vocab` (`> 200000`), `--batch` (not `1..2048`) -> exit `1`.

## Binary & Security Audit

Built with `GL_SKIP_AIR=1 scripts/build_glimmer_fire.sh` (checked FireLang, zero `--system`):
- `build/glimmer/nano-glimmer`: `216,355 B / 262,144 B` source (`271,792 B` Mach-O), `mode: checked`, `proof: verified`, `non_standard_symbols: none`.
- `build/glimmer/nano-glimmer-vision`: `60,281 B / 262,144 B` source (`156,208 B` Mach-O), `mode: checked`, `proof: verified`, `non_standard_symbols: none`.
- `otool -L` on both binaries links **only** `libSystem.B.dylib`, `Foundation.framework`, `Metal.framework`, `libobjc.A.dylib`, `CoreFoundation.framework` (zero `python`, `torch`, `zig`, `CoreML`, or private frameworks).
