# Apple M1 Max (`Apple7`) Engineering & Optimization Log

This document records the complete investigation, measurement methodology, successful optimizations, failed experiments, dead ends, and pitfalls encountered while optimizing `nanoattention` (`Qwen4-35B-A3B` `Q4_g64` + `DFlash2` `q3`) on a **24-core Apple M1 Max Mac Studio (64 GiB unified memory, `Apple7` GPU family)** from stock `v0.3.7` through Wave 21 (`feat/m1-max-apple7-opt`, rebased onto `v0.3.71`).

---

## 1. Hardware Profile & Theoretical Ceilings (`Apple7` 24-Core M1 Max)

Before writing kernels, we anchored every workload to measured hardware roofs:

- **Memory bandwidth:** ~`400 GB/s` peak unified LPDDR5 (~`340–360 GB/s` sustained GPU streaming).
  - For Qwen4-35B-A3B active weights per token (`~3.0–3.5B` active params at `Q4_g64` ≈ `~1.9–2.1 GB` + KV/GDN state R/W), the hard memory-bandwidth ceiling for raw `M=1` decode is ~`80–85 tok/s` once dispatch overhead and non-weight state traffic are included. We reached **`78.2 tok/s`** short-context / **`70.9–72.2 tok/s`** at 2K–4K (`89%` of R/W DRAM ceiling on GDN decode alone).
- **Compute (`simdgroup_matrix` MMA):** Measured via standalone microbench (`mma_roof.py`) at **`6.56 TFLOP/s`** register-resident MMA peak on the 24-core M1 Max.
  - Our final **100% pure-FP32** `BK=32` Q4 prefill GEMM microbenched at **`5.36 TFLOP/s`** (~`82%` of hardware MMA peak *including* live 4-bit dequantization and threadgroup staging).
- **Threadgroup memory & occupancy cliff:** Apple7 allocates `32 KB` TG memory per core (practical budget ~`28 KB`).
  - `> 16 KB` TG memory → **1 TG/core** (latency-exposed, poor hiding of memory & barrier stalls).
  - `10–14 KB` TG memory → **2 TGs/core**.
  - **`<= 9.2 KB` TG memory → 3 TGs/core** — this single threshold unlocked our largest pure-FP32 prefill and dense-attention speedups.
- **Register file & stack spill cliff:** Apple7 spills aggressively to thread-local device memory whenever a kernel carries large accumulator arrays (e.g., `16` `simdgroup_float8x8` tiles per SIMD) or dynamically indexed local arrays (`float rl[R]`, `const device uchar *ptrs[NT]`, `v_reg[R_MAX]`). Eliminating register spills produced `1.2×` to `5.4×` single-kernel speedups.

---

## 2. Measurement Methodology & Verification Discipline

Every optimization wave had to clear **four gates** before being committed:

1. **Isolated Metal Microbench Labs (`*_lab.py`):**
   - Standalone `ctypes` + Metal harnesses (`mma_roof.py`, `magic_q4_lab.py`, `prefill_moe_lab.py`, `prefill_lab3.py`, `qsa_attn_lab.py`, `glu_v8_lab.py`, `verify_lab*.py`, `m1_decode_lab*.py`) running candidate kernels directly on representative Qwen4 shapes with GPU timestamps and float64/FP32 reference accuracy checks.
   - Crucial lesson: Microbenchmarks catch occupancy/spill regressions in 5 seconds, *but* final acceptance always required full end-to-end `nano` profiling because L2 cache residency and inter-kernel barrier scheduling differ inside the full 40-layer graph.
2. **End-to-End GPU Kernel Profiling:**
   - Per-kernel timing inside `nano` across all three regimes: `2K/4K/8K` prefill, raw `M=1` decode, and `M=2..8` DFlash2 verify, targeting the top-12 wall-time kernels each wave.
3. **Strict Determinism (`DET_64`, `DET_2048`, `DET_4096`):**
   - Verified `max_abs = 0.00e+00` across repeated runs (both `concurrent_scratch=true` and `concurrent_scratch=false`) and `conc_vs_ser = 0.00e+00`.
4. **Precision & Real-Workload Parity Audit:**
   - Compared every candidate against the **clean conservative FP32 reference** (`stock bin/nano` + `lowmem-knobs.json`):
     - Logit fidelity: `min_cos`, `mean_cos`, `pos0_abs`, `max_abs`, `mean_KL`, `max_KL`, `argmax` agreement, `top-5` agreement on `slice100_64+16`, `t1k_0_512+16`, `coding_0_512+16`, and `coding_1024+16`.
     - Exact greedy token parity: `256/256` exact tokens on `coding_2k` (raw and DFlash2 `v4`/`v6`/`v8`), exact checksum match on `bench 64+128`.
     - Real-world multi-turn coding harness: 3 real Pi coding sessions (`pi_game`, `pi_edit`, `pi_dungeon`, ~3.5K–4K prompts, 384–512 generated tokens) + hard prose + `coding_2k`.

---

## 3. End-to-End Progression (Stock `v0.3.7` → Wave 21)

| Metric / Workload | Stock `v0.3.7` | Wave 16 (`df6789b`) | Wave 17 (`26d8b93`) | Wave 18 (`82542fa`) | Wave 19 (`96d0632`) | Wave 20 (`57dc550`) | Wave 21 (`7957de5` / `068052b`) | Total Gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **2K Prefill (raw)** | `173.6` (FP32 ref) | ~`630` (f16) | ~`630` (f16) | `700.2` (f16) | `700.3` (f16) | **`684.1` (100% FP32)** | **`684.1` (100% FP32)** | **3.94×** |
| **4K Prefill (raw)** | `169.5` | — | — | `678.7` (f16) | `678.5` (f16) | **`661.1` (100% FP32)** | **`661.1` (100% FP32)** | **3.90×** |
| **4K Prefill (w/ DFlash2)** | Crashed (`rc=1`) | ~`555` | ~`555` | ~`588` (2K) | ~`588` | **`591–601`** | **`591–601`** | **~3.5× vs stock raw** |
| **Raw `M=1` Decode (64+128)** | `35.2` (`763` disp) | `76.7` (`583` disp) | `76.7` | `76.7` | **`78.2`** | **`78.2`** | **`78.2`** | **2.22×** |
| **Raw `M=1` Decode (2K–4K)** | `34.1` | `70.0` | `70.1` | `71.0` | `71.9` | **`70.9–72.2`** | **`70.9–72.2`** | **2.1×** |
| **DFlash2 `coding_2k` (`v8`)** | Crashed (`rc=1`) | `139.4` | `152.5` | `154.8` | `163.9` (f16 pf) | **`161.0` (256/256)** | **`161.0` (256/256)** | **4.72× vs stock raw** |
| **DFlash2 Real Pi Coding (3-turn gm)** | Crashed (`rc=1`) | — | — | — | — | **`89.8` (`79.9–99.2`)** | **`89.8` (`79.9–99.2`)** | **2.63× vs stock raw** |
| **Prefill `coding_0_512` `mean_KL`** | `1.2726` (`orig_q4`) | — | — | — | `0.8806` (`f16f32`) | **`0.0160` (FP32)** | **`0.0160` (FP32)** | **80× lower KL** |
| **Multi-Session 4K Swap TTFT** | `~24.2 s` cold | `~6.8 s` cold | `~6.8 s` cold | `~6.3 s` cold | `~6.3 s` cold | `~6.3 s` cold | **`0.30–0.34 s` (`0.00e+00`)** | **~75× vs stock** |

---

## 4. What Worked (Wave-by-Wave Key Wins)

### Wave 16 — Fixing Apple7 Correctness & Replacing Spilling Kernels (`df6789b`)
- **Fixed Apple7 nondeterminism:** Replaced invalid `simdgroup_barrier(mem_threadgroup)` usage in QSA/MMA kernels with full `threadgroup_barrier(mem_flags::mem_threadgroup)` where cross-simdgroup TG visibility was required (`DET = 0.00e+00`).
- **Fixed M1/M2 Metal compiler phi-bfloat abort:** Replaced ternary `row_ok ? bfloat(ptr[...]) : bfloat(0.0f)` with `bfloat(select(0.0f, safe_ptr[...], row_ok))` so DFlash2 compiled and ran on Apple7 (matching upstream's later `096d678` fix).
- **Raw `M=1` decode overhaul (`35.2 → 76.7 tok/s`):** Branchless `al16` loads, fused `sh_scalar+route`, fused `moe_down+shared`, and 3-way fused GDN `conv+delta+norm_gate` cutting dispatches/token from `763 → 583`.
- **DFlash2 `M=2..8` verify overhaul:** Zero-array `hyper_down_gate` (**5.4× / 3.3×** faster), zero-splitK half-MMA `multi_q4`, `NT=4` `lm_head`, 8 KB TG-mem half-MMA `linear_k4096`, and zero-barrier MoE `gate_up` `b1..b4` with FP32 accumulators.
- **Live SSE streaming:** Added incremental `{"id", "delta", "eos"}` emission in `session.zig` and `tools/qwen4_adapter_stream.py` with `TCP_NODELAY` (upstream previously buffered the entire response before streaming).

### Wave 17 — Eliminating Register Spills in Verify & Draft (`26d8b93`)
- **MoE `gate_up` & `down` verify (`b2/b3/b4`):** Replaced spilling `rl[]` local arrays with `simdgroup_half8x8` regmma (4 KB half `As`, FP32 accumulators): `b4` dropped `127.0 → 56.6 µs` (**2.25×**), `b2` `105.5 → 88.8 µs`, `b3` `76.1 → 57.3 µs`; MoE `down` dropped out of the top-12 entirely (`~-2.3 ms/step` at `M=8`).
- **Router & `shared_down` verify:** Weight-stationary zero-array FP32 BF16 router (`39.2 → ~13 µs`), zero-barrier zero-K-loop FP32 `K=512` `shared_down` (`17.6 → ~7 µs`).
- **GDN verify (`mk_gdn_conv_verify_tape_impl`):** Moved `v_reg[R_MAX]` out of spilling registers into `threadgroup tg_v[R_MAX][16]` (`88.6 → 86.5 µs`).
- **Draft SwiGLU:** Dual `b_tg_g`/`b_tg_u` halved barriers (`4 → 2`) and halved `simdgroup_load(af)`.
- Result: Profiled `M=8` verify dropped **`-14.0%`** (`-8.50 ms/step`), pushing `coding_2k` `df_v8` from `139.4 → 152.5 tok/s` (`+9.3%`).

### Wave 18 — Unlocking `sorted64` MoE Prefill, 8-SIMD GDN, & `BK=16` FP32 Attention (`82542fa`)
- **Zero-branch unaligned packed loads (`NANO_ALIGN_MOE=0`):** Replaced byte-by-byte `mk_load_u32_any` / `mk_load_bf16_u` with `packed_uchar4`/`packed_uchar2` loads and removed the `%16`/`%2` offset gates in `exec.zig` that had silently blocked `sorted64` MoE prefill!
- **Zero-spill `sorted64` MoE prefill:** `BM=64, BN=16` (`gate_up`, `8` accs) and `BN=32` (`down`, `8` accs) with `8.5 KB` double-buffered `Ws` and 1 barrier per K-step:
  - `gate_up`: `22.33 → 18.02 ms/call` (**-19.3%**)
  - `down`: `11.33 → 8.77 ms/call` (**-22.6%**)
- **8-SIMD GDN prefill (`mk_m1_gdn_prefill_c8_8s_4dv`):** 256 threads/TG, `DV_TILE=32`, pipelined `s0..s3 + simd_sum + fma`: `7.58 → 6.13 ms/call` (**-19.1%**, `0.00e+00` bit-exact).
- **Zero-spill `BK=16` 100% FP32 dense attention (`mk_qsa_attn_dense_prefill_mma`):** `9.1 KB` TG mem (`3 TGs/core`), L1 Q reload, `1.79e-7` FP32 exact: `13.71 → 11.80 ms/call` (**-14.0%**).

### Wave 19 — Bandwidth Saturation for Verify & Raw `M=1` Decode (`96d0632`)
- **Verify `linear_k4096` & `multi_q4`:** New `8-SIMD NT=1 K=256` double-buffered `half2`-packed regmma (`88.8 → 68.6 µs`, **-22.7%**; `131.7 → 119.2 µs`, **-9.5%**).
- **Target + draft `lm_head` (`M=248,320`):** Eliminated pointer-array register bloat + switched to `half2` packed dequant (`2073 → 1853 µs`, **-10.6%**, saving `0.43 ms/step`).
- **Raw `M=1` GDN decode:** Upgraded to `16 SIMDs (512 th/TG)` with 2-row `dv` pipelining and parallel Q/K/V `conv4+SiLU` (`39.0 → 32.3 µs`, **-17.2%**, hitting **89% of R/W DRAM ceiling**, bit-exact `0.00e+00`).
- **Raw `M=1` BF16 router:** Zero-barrier 1-SIMD/row (`11.0 → 9.5 µs`, **-13.6%**).

### Wave 20 — 100% Pure-FP32 `BK=32` `3-TG/core` Prefill (`57dc550`)
- Replaced all 7 Q4 prefill GEMM kernels (`NEW_LIN_CORE`, `NEW_LIN_4S`, `NEW_PREFILL_GLU`, `NEW_MOE_GU_SORTED64`, `NEW_MOE_DN_SORTED64`, `NEW_MOE_GU`, `NEW_MOE_DN`) with **100% pure-FP32** `simdgroup_float8x8` kernels using `BK=32` double-buffered FP32 `Ws` (**`<= 9.2 KB` → `3 TGs/core`**), 1 scale/bias load per `64 K`, and hardware `simdgroup_load(B)`:
  - Microbench: **`5.36 TFLOP/s`** (**+76%** over naive `17.4 KB` FP32 `1-TG/core`).
  - End-to-end 2K prefill: **`684.13 tok/s`** (**97.7%** of Wave 19 `f16f32` `700.32`, **3.94×** vs clean FP32 ref `173.61`).
  - Precision on `coding_0_512+16`: `pos0_abs` dropped **`1036×`** (`6.63 → 0.0064`), `mean_KL` dropped **`55×`** vs Wave 19 `f16f32` (`0.8806 → 0.0160`) and **`80×`** vs upstream `orig_q4` (`1.2726 → 0.0160`).

### Wave 21 — Bit-Exact Multi-Session KV + GDN + DFlash2 Cartridge Cache (`7957de5`, `068052b`)
- Added `.recurrent` state serialization in `kv_cartridge.zig` (30 GDN layers = 60 MiB), atomic `NANODF01` `.df2` sidecar in `dflash2.zig` (5 draft layers = 10.04 MiB), and zero-token save-only flush in `session.zig`.
- Verified **`max_abs = 0.00e+00`** bit-exact logits, **`64/64`** exact tokens, and identical DFlash2 trajectory (`55/56`, `8` batches) after clobbering GPU state and reloading (`30.2 ms` flush, `~174 ms` reload at 1,800 tokens).
- Wired LRU disk/RAM cartridge caching + lazy session-swap flushing + automatic shared system-prompt checkpointing into `tools/qwen4_adapter_stream.py`:
  - Interleaved 4K sessions switched in **`0.30–0.34 s` TTFT** (`41–51 ms` flush, `0.14 s` reload) vs `~6.8 s` cold Wave 20 / `~24.2 s` stock.
  - Brand-new sessions sharing a 2.5K system prompt got an immediate Turn-1 cartridge hit (`reused=2,484`, cutting prefill time in half).

### Wave 22 — 100% Pure-FP32 `M=1..8` Decode/Verify & Eliminating `1024.0f` Cancellation (`dcf9e6c`)
- **Root-caused M4 Pro `NondeterministicBenchmark` & M1 Max DFlash2 parity drift:**
  1. 11 target `M=2..8` verify kernels + 3 `M=1`/`M=4` kernels (`mk_m1_moe_gate_up_2p_r8_hx`, `mk_m1_moe_gate_up_shared_2p_r8_hx`, `mk_m1_glu_q4_k2048_v4_al16`) still cast activations/weights to `half`.
  2. `m1_dot8_f32_raw` accumulated `(1024.0 + nibble) * x` and subtracted `1024.0f * sum(x)` afterward — **catastrophically canceling 10 bits of FP32 mantissa** across all 40 layers (`0.001–0.004` logit drift between `M=1` and `M=2..8`, flipping ~1% of near-tie MoE router boundaries into `0.22–0.52` logit spikes!).
- **Fix:** Converted all 14 kernels to 100% pure-FP32 (`simdgroup_float8x8`, all `<= 8.0 KB` TG mem / `3 TGs/core`) and subtracted `1024.0h` / `64.0h` *inside* `m1_dot8_f32_raw` before multiplying by `float2 x` (eliminating all 19 post-accumulation `bias_corr` subtractions with zero extra DRAM traffic).
- **Verified on M1 Max:**
  - `M=2/4/6/8` vs `M=1` logit error dropped up to **20,894×** (`0.52236 → 0.000025`, `0.22103 → 0.000039`), matching stock FP32 machine epsilon.
  - **100.0% exact token parity across all 20/20 runs (`2,048/2,048` tokens)** on `pi_game` (`384/384`), `pi_edit` (`512/512`), `pi_dungeon` (`512/512`), `prose` (`384/384`), and `coding_2k` (`256/256`) across `v4`, `v6`, `v8`, and `v8` repeat (`84.5–85.0 tok/s` 5-task geomean, `141.9 tok/s` `coding_2k`, `70.4 tok/s` raw `M=1`).

---

## 5. Dead Ends, Failed Experiments & Pitfalls

Documented here so nobody repeats these traps on Apple7:

### 5.1 Precision Trap: FP16 (`half`) Activation Prefill Compounds Through GDN + MoE Routing
- **What happened:** Both upstream `bin/nano` (`q4_verify_mma` / `orig_q4`) and our Wave 18–19 `f16f32` prefill (`700.3 tok/s`) cast prefill activations `X` to `half` before MMA (even with FP32 accumulators!). Short prompts (`64` tokens) looked fine (`cos > 0.9999`), hiding the bug.
- **The hidden failure:** On 512–1024 token prompts, `half` activation mantissa truncation (`10` bits) compounded across Qwen4's **30 GDN recurrent layers** and flipped **256-expert MoE top-k routing** boundaries, exploding `coding_0_512` `pos0_abs` to **`6.63`** and `mean_KL` to **`0.88–1.27`**!
- **Dead end #1:** Simply changing `half` → `float` in the `BK=64` prefill kernels doubled `Ws` to `17.4 KB` (`1 TG/core`), collapsing throughput by ~`43%`.
- **Fix (Wave 20):** Halving `BK` to `32` with double-buffered FP32 `Ws` (`<= 9.2 KB` → `3 TGs/core`) and amortizing 1 scale/bias load across two `BK=32` sub-steps recovered **97.7%** of FP16 speed (`684.1 tok/s`) with **55×–80× lower KL**.

### 5.2 Dead End: WY Chunked FP32 MMA GDN Prefill (`prefill_lab3.py`)
- **Hypothesis:** Rewrite GDN prefill using WY-representation chunked matrix multiplications (`gdn_wy8_fp32`) to leverage Apple7's MMA units.
- **Outcome:** Lost to our scalar-pipelined 8-SIMD kernel (`gdn_c8_8s_4dv`). The WY formulation required extra intra-chunk state materialization and TG memory, destroying Apple7 occupancy, whereas `8-SIMD (256th, DV_TILE=32)` with pipelined `s0..s3 + simd_sum + fma` ran `-19.1%` faster (`6.13 ms/call`) and stayed `0.00e+00` bit-exact.

### 5.3 Dead End: `BN=32` Gate+Up MoE Prefill & `8-SIMD` MoE Prefill (`prefill_moe_lab.py`)
- **Hypothesis:** Use wider `BN=32` tiles or 8 SIMDs for fused MoE `gate_up` prefill (`gu2_s64_4s_bn32_bk32_db`, `gu3_s64_8s_bn32_bk32_db`).
- **Outcome:** Fused `gate` + `up` at `BN=32` requires `16` `simdgroup_float8x8` accumulators per SIMD, crossing Apple7's register file limit and spilling to thread-local memory. Dropping to `BN=16` (`Cg[2][2] + Cu[2][2] = 8` accumulators) eliminated all spills and won decisively.

### 5.4 Dead End: `splitK` & Pointer Arrays in `lm_head` / Verify (`verify_lab*.py`)
- **Hypothesis:** Split-K (`k_4s_nt4_split2`) or per-tile pointer arrays (`const device uchar *ptrs[NT]`) in `M=2..8` verify and `lm_head`.
- **Outcome:** Pointer arrays prevented register allocation and caused stack spills; removing them + `half2` packed dequant cut `lm_head` from `2073 → 1853 µs` (`-10.6%`). Split-K added atomic/reduction overhead that lost to `8-SIMD NT=1 K=256` zero-splitK (`88.8 → 68.6 µs`).

### 5.5 Dead End: `r8` (8 Rows/SIMD) in `M=1` GEMV (`magic_q4_lab2.py`)
- **Hypothesis:** Amortize input activation loads across 8 output rows per SIMD (`m1_r8_h2_f32`) instead of 4 (`m1_r4_h2_f32`) on `lm_head` (286 MB).
- **Outcome:** `r8` increased register pressure and hurt occupancy without increasing effective DRAM bandwidth beyond `r4`, which already saturated M1 Max memory bandwidth.

### 5.6 Pitfall: `NANO_ALIGN_MOE=0` Silently Disabling Fast MoE Paths
- **What happened:** Passing `NANO_ALIGN_MOE=0` saves memory by not padding MoE expert buffers, which caused weight offsets to miss `%16`/`%2` alignment checks in `exec.zig`. Those checks silently fell back from `sorted64` MoE prefill to slow unaligned byte-by-byte loads (`mk_load_u32_any`).
- **Fix:** Replaced byte-by-byte loads with hardware `packed_uchar4`/`packed_uchar2` loads and removed the alignment gates in `exec.zig`.

### 5.7 Pitfall: DFlash2 `NANO_DFLASH_VERIFY_MAX=8` Without `dcut` (`v8_dcut0` vs `v8_dcut1`)
- **What happened:** Sweeping `verify_max` from `4 → 6 → 8` with `dflash_dcut=false` boosted `coding_2k` (`159.0 tok/s`) but **regressed** real Pi coding (`pi_game` dropped from `87.8` at `v6` to `74.5 tok/s` at `v8_dcut0`, `pi_dungeon` to `68.0`, prose to `42.7 tok/s`) because verifying 8 speculative tokens on low-confidence steps wasted GPU time.
- **Fix:** Enabling dynamic cutoff (`dflash_dcut=true`, `v8_dcut1`) kept `coding_2k` at **`161.0 tok/s`** while jumping `pi_game` to **`91.4`**, `pi_edit` to **`99.2`**, `pi_dungeon` to **`79.9`**, and prose from `42.7 → 65.7 tok/s` (**`94.83 tok/s`** 5-task geomean).
- **Remaining DFlash2 trade-off:** DFlash2 still adds a fixed **`~0.5–0.65 s`** prefill cap on the final `2,047` tokens (`sliding_window - 1`) to capture target hidden states and populate the draft KV ring (earlier tokens incur `0%` overhead; cached turns add `~15–20 ms`).

### 5.8 Pitfall: Qwen4 KV Cartridge Traps (Wave 21)
1. **`.recurrent` state crash:** Upstream `kv_cartridge.zig` had `unreachable` on `.recurrent` states, immediately crashing on Qwen4's 30 GDN layers.
2. **`bf16` cartridge corruption:** Qwen4 stores raw `u32` token IDs bit-cast into `ple_tok_hist` (a `.sequence` FP32 state). Saving cartridges in `bf16` truncates the low 16 bits of token IDs and corrupts GDN recurrent precision — cartridges **must** use `f32`.
3. **Zero-token flush rejected:** `session.zig:parse()` rejected `tokens: []` with `EmptyPrompt` even when `kv_out != null`; relaxing that guard only when `kv_out != null` enabled `30–50 ms` save-only flushes.
4. **Qwen4 synthetic leading system block:** Qwen4's `chat_template.jinja` prepends a 12-token synthetic `<|im_start|>system\nReasoning effort is set to ...<|im_end|>\n` block *before* the caller's system/tools prompt. Splitting at the *first* `<|im_end|>` produced `n=12` (`< 512`), silently skipping shared system-prompt checkpointing! Advancing past *all* consecutive leading `system` blocks fixed Turn-1 shared hits (`reused=2,484`).
5. **Restart bind race (`Errno 48`):** Graceful `SIGTERM` flushing of a 250 MiB cartridge takes ~50 ms–2 s; without `allow_reuse_address = True` on the HTTP server (and waiting for the old PID to exit), rapid restarts hit `Address already in use`.

### 5.9 Pitfall: `zig build` vs `zig build nano` Without Lean (`lake`)
- Upstream `build.zig` attaches `tools/check_resident_proofs.py` (which invokes Lean's `lake`) to `flint` and `nano_lib`. Even with `-Dskip-proofs=true`, a bare `zig build` fails on machines without Lean installed; building the standalone target **`zig build nano -Doptimize=ReleaseFast -Dskip-proofs=true`** builds `zig-out/bin/nano` cleanly without Lean.
