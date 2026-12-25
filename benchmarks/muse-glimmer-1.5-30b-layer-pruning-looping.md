# Muse-Glimmer-1.5-30B-INT4: Runtime Layer Activations, Pruning Frontier & Inkling-Style Looping (Climb 14)

- **Hardware**: Apple M3 Ultra (60-core GPU, 256 GiB, macOS 27.0); serialized under `/tmp/nano_glimmer_gpu.lockdir`, **`IOAccelerator recoveryCount: 4 -> 4` (`delta == 0`)**.
- **Build**: Pure checked Firelang (`366,330 B <= 524,288 B`, `0` `--system`, `<= 8` params/fn), Metal 3.2/4.0 (`-O2 -Wall -Werror`, `0` warnings), `0` private `_ANEClient` SPIs, `0` Python/PyTorch/Zig runtime linkage.
- **Harness**: [`tools/eval_glimmer_layers_loops.py`](../tools/eval_glimmer_layers_loops.py) wrapping the 6 deterministic `core` tasks from [`tools/nano_eval.py`](../tools/nano_eval.py) (`coding_merge_intervals`, `coding_binary_search`, `math_mod7`, `math_batches`, `json_extract`, `code_4k`) with Muse-Glimmer's exact `chat_template.jinja` at `reasoning_effort="low"` (`strength=8`, `Temp=0` greedy).
- **Raw Data**: [`benchmarks/muse-glimmer-1.5-30b-layer-pruning-looping.json`](muse-glimmer-1.5-30b-layer-pruning-looping.json).

> [!NOTE]
> **Apples-to-Apples Telemetry Baseline Note**: Profiling with `--dump-layer-stats` allocates `~104 MiB` of snapshot scratch (`16,316` vs `16,212 MiB` clean) and runs `mg_layer_act_stats` every step (`125.67` vs **`142.57 tok/s`** clean median). All speed and VRAM deltas below compare strictly against clean non-telemetry baselines (**`16,212 MiB`, `142.57 tok/s`** for INT4 draft; **`16,326 MiB`, `152.76 tok/s`** for BF16->`gs64` draft).

## Executive Summary

1. **Runtime activations reveal a sharp redundancy valley (`L26–L34`) and a subtle cancellation trap (`L13`/`L14`)**: `L33` (`0.0716`), `L28` (`0.0777`), `L34` (`0.0787`), `L32` (`0.0795`), and `L26` (`0.0797`) are genuinely quiet in both decode attention (`0.028–0.039`) and decode FFN (`0.054–0.067`). `L13` (`TAP`, `comb_bi=0.0692`) looks lowest by combined cosine only because opposing decode sublayer transforms (`bi_attn=0.0982`, `bi_ffn=0.1102`, decode ratio **`2.90×`**) partially cancel. Among the 5 DFlash2 draft layers, `D1` is by far the quietest (`dec_bi=0.0953` vs `D0=0.9940`, `D4=0.5886`).
2. **Lossless Draft Layer Pruning (`--skip-draft-layers 1`, `DFlash2 4L`)**: Saves **`-250 MiB`** (`INT4`) / **`-270 MiB`** (`gs64`) with **`6/6` bit-for-bit exact** target tokens. At **`B=1`**, keeping all `5L` is faster (`142.57` vs `136.19 tok/s` `INT4`; `152.76` vs `140.94` `gs64`). At **`B=8` (`K=2`)**, `4L` **wins by `+7.4%` (`212.35 -> 227.96 tok/s`, `-306 MiB`, `acc=1.89` vs `1.92`)** because `K=2` only drafts 1 token ahead.
3. **Target 30B Pruning Frontier (`K=4 -> K=6` cliff)**:
   - **`K=2` (`28,33`, `50L`, `-484 MiB`)**: **`6/6` pass, `6/6` clean, `147.14 tok/s` (`+3.2%` faster)**.
   - **`K=4` (`26,28,32,33`, `48L`, `-968 MiB`)**: **`6/6` pass, `6/6` clean**, `129.81 tok/s` `B=1` (`-8.9%` due to lower `acc=4.773`), and **`249.45 tok/s` (`+8.1%`, `-1,080 MiB`) at `B=8` `AR`!**
   - **`combo_k4_draft4l` (`48L + 4L`, `-1,218 MiB`)**: **`6/6` pass, `6/6` clean**, `125.15 tok/s`.
   - **`ctrl_full_skip31` (`FULL L31` removed, `-246 MiB`)**: **`4/4` pass** on `code_4k`, `coding_merge_intervals`, `math_mod7`, `json_extract` (`137.38 tok/s`); long-context `>16K` needle testing is still required before removing any global-attention layer.
   - **`K=6` (`46L`) drops sharply to `1/6`**, `K=8` collapses to `1/6` (`2/6` coherent), and `K=12` collapses to `0/6` (`0/6` coherent).
4. **Is Inkling-Style Looping Viable on Off-the-Shelf `Muse-Glimmer-1.5-30B`?**
   - **Zero-shot Prune-and-Loop (`4A`): NO.** Replacing pruned layers with repeated surviving neighbors (`44` or `40` unique weights executed `52` times with isolated per-pass KV slots) scored **`0/6` pass (`0/6`–`2/6` coherent)** at both `--loop-scale 100` and `50` — **worse** than simply deleting the 8 layers (`1/6` pass, `2/6` coherent).
   - **Zero-shot Extra Recurrence (`4B`, `52 -> 56` repeating `L28–L31 × 2`): STABLE (`6/6` pass, `6/6` clean)** at both `1.0×` (`92.09 tok/s`) and `0.5×` (`101.47 tok/s`, `+20 MiB` KV), proving the `L28–L31` flat valley behaves like a gentle near-identity block — viable as a **fine-tuning starting point**, not a zero-shot speedup.
   - **Training-Free Depth `LoopCD` (`4C`, `52L` vs `46L`, `ω=0.35`, `32` steps)**: `1/32` token flips with positive margin delta (`+1.0717` `math_mod7`, `+0.6919` `coding_merge_intervals`), but costs an extra `46L` forward pass (`~88%` extra compute) unlike `Inkling`, which reuses its free earlier loop pass.

## 1. Pruning & Inkling-Style Looping Pareto Table (`B=1`, 6 `core` Tasks)

| Config | Args | Pass | Coherent | Exact vs Base | Med Decode (`tok/s`) | Δ vs Clean Base | `mean_acc` | `metal_alloc_mib` | ΔRAM vs Clean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_52l_5d_clean` | `(default)` | **6/6** | 6/6 | 6/6 | `142.57` | `+0.0%` | `5.895` | `16,212` | `+0 MiB` |
| `draft_4l_skip1` | `--skip-draft-layers 1` | **6/6** | 6/6 | 6/6 | `136.19` | `-4.5%` | `5.328` | `15,962` | `-250 MiB` |
| `draft_3l_skip12` | `--skip-draft-layers 1,2` | **6/6** | 6/6 | 5/6 | `108.12` | `-24.2%` | `4.263` | `15,713` | `-499 MiB` |
| `target_k2_skip28_33` | `--skip-layers 28,33` | **6/6** | 6/6 | 0/6 | `147.14` | `+3.2%` | `5.367` | `15,728` | `-484 MiB` |
| `target_k4_skip26_28_32_33` | `--skip-layers 26,28,32,33` | **6/6** | 6/6 | 0/6 | `129.81` | `-8.9%` | `4.773` | `15,244` | `-968 MiB` |
| `target_k6` | `--skip-layers 26,28,30,32,33,40` | **1/6** | 5/6 | 0/6 | `136.23` | `-4.4%` | `5.188` | `14,760` | `-1452 MiB` |
| `target_k8` | `--skip-layers 26,28,30,32,33,38,40,42` | **1/6** | 2/6 | 0/6 | `189.01` | `+32.6%` | `6.103` | `14,276` | `-1936 MiB` |
| `target_k12` | `--skip-layers 16,18,26,28,30,32,33,36,38,40,42,44` | **0/6** | 0/6 | 0/6 | `199.56` | `+40.0%` | `6.600` | `13,308` | `-2904 MiB` |
| `combo_k4_draft4l` | `--skip-layers 26,28,32,33 --skip-draft-layers 1` | **6/6** | 6/6 | 0/6 | `125.15` | `-12.2%` | `4.337` | `14,994` | `-1218 MiB` |
| `ctrl_full_skip31` | `--skip-layers 31` | **4/4** | 4/4 | 0/4 | `137.38` | `-3.6%` | `5.450` | `15,966` | `-246 MiB` |
| `loop4a_k8_s100` | `--layer-schedule 0-25,24,27,29x3,31,34x3,35,36,37,36,39,41x3,43-51 --loop-scale 100` | **0/6** | 0/6 | 0/6 | `133.85` | `-6.1%` | `5.647` | `14,308` | `-1904 MiB` |
| `loop4a_k8_s50` | `--layer-schedule 0-25,24,27,29x3,31,34x3,35,36,37,36,39,41x3,43-51 --loop-scale 50` | **0/6** | 0/6 | 0/6 | `161.41` | `+13.2%` | `6.610` | `14,308` | `-1904 MiB` |
| `loop4a_k12_s100` | `--layer-schedule 0-15,17x3,19-25,24,27,29x3,31,34x3,35,34,37,41,39,41x3,43,45x2,46-51 --loop-scale 100` | **0/6** | 2/6 | 0/6 | `33.05` | `-76.8%` | `1.777` | `13,356` | `-2856 MiB` |
| `loop4a_k12_s50` | `--layer-schedule 0-15,17x3,19-25,24,27,29x3,31,34x3,35,34,37,41,39,41x3,43,45x2,46-51 --loop-scale 50` | **0/6** | 0/6 | 0/6 | `110.18` | `-22.7%` | `6.418` | `13,356` | `-2856 MiB` |
| `loop4b_56l_s100` | `--layer-schedule 0-27,28-31x2,32-51 --loop-scale 100` | **6/6** | 6/6 | 0/6 | `92.09` | `-35.4%` | `5.837` | `16,232` | `+20 MiB` |
| `loop4b_56l_s50` | `--layer-schedule 0-27,28-31x2,32-51 --loop-scale 50` | **6/6** | 6/6 | 0/6 | `101.47` | `-28.8%` | `5.712` | `16,232` | `+20 MiB` |
| `gs64_5l` | `(default)` | **6/6** | 6/6 | 6/6 | `152.76` | `+0.0%` | `6.192` | `16,326` | `+0 MiB` |
| `gs64_4l_skip1` | `--skip-draft-layers 1` | **6/6** | 6/6 | 6/6 | `140.94` | `-7.7%` | `5.417` | `16,056` | `-270 MiB` |

*(Note: High `tok/s` on collapsed `target_k8` [`189.01`] and `target_k12` [`199.56`] is an artifact of degenerate repetition loops [`repeated_6gram_x158`, `low_tail_diversity: 0.020`] that DFlash2 predicts effortlessly.)*

## 2. Clean `B=1` & `B=8` Throughput & VRAM Checks (`math_batches`, `128t`, `--warmup --repeats 2`)

| Label | `B` | Mode | Decode (`tok/s`) | `mean_acc` | `metal_alloc_mib` | `recoveryCount` |
|---|---:|---|---:|---:|---:|---:|
| `b1_52l_5d` | `1` | DFlash2 INT4 | **`148.03`** | `5.77` | `16,212` | `4 -> 4` |
| `b1_52l_4d_skip1` | `1` | DFlash2 INT4 | **`127.77`** | `4.88` | `15,962` | `4 -> 4` |
| `b1_48l_5d_k4` | `1` | DFlash2 INT4 | **`124.21`** | `4.53` | `15,244` | `4 -> 4` |
| `b1_48l_4d_k4_skip1` | `1` | DFlash2 INT4 | **`104.23`** | `3.73` | `14,994` | `4 -> 4` |
| `b8_ar_52l` | `8` | AR | **`230.67`** | `—` | `16,316` | `4 -> 4` |
| `b8_ar_48l_k4` | `8` | AR | **`249.45`** | `—` | `15,236` | `4 -> 4` |
| `b8_dflash_52l_5d` | `8` | DFlash2 INT4 | **`212.35`** | `1.92` | `18,303` | `4 -> 4` |
| `b8_dflash_52l_4d_skip1` | `8` | DFlash2 INT4 | **`227.96`** | `1.89` | `17,997` | `4 -> 4` |

## 3. Training-Free Depth `LoopCD` Probe (`4C`, `52L` Strong vs `46L` Weak `K=6`, `ω=0.35`, `32` Steps)

| Task | Steps | Flips vs Strong `52L` | Mean Top1–Top2 Margin Delta |
|---|---:|---:|---:|
| `math_mod7` | `32` | `1` | `+1.0717` |
| `coding_merge_intervals` | `32` | `1` | `+0.6919` |

## 4. Full Runtime Activation Heatmap (52 Target Layers + 5 DFlash2 Draft Layers)

Pooled across all 6 `core` tasks (`--dump-layer-stats`, `nonfinite_rows == 0` everywhere).

| Layer | Type | Tap | Prefill `bi_tot` | Prefill `bi_attn` | Prefill `bi_ffn` | Decode `bi_tot` | Decode `bi_attn` | Decode `bi_ffn` | `comb_bi` | Decode `rel_tot` | Decode `ang_dist` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L00` | SLID |  | `0.336202` | `0.282078` | `0.073884` | `0.351941` | `0.297764` | `0.070297` | `0.344071` | `0.76660` | `0.27114` |
| `L01` | SLID | TAP | `0.260669` | `0.206442` | `0.062070` | `0.268103` | `0.215474` | `0.059198` | `0.264386` | `0.71392` | `0.23552` |
| `L02` | SLID |  | `0.220371` | `0.142712` | `0.070918` | `0.213310` | `0.137878` | `0.061897` | `0.216840` | `0.60479` | `0.20791` |
| `L03` | FULL |  | `0.196023` | `0.159077` | `0.050373` | `0.203924` | `0.176722` | `0.041188` | `0.199973` | `0.63475` | `0.20353` |
| `L04` | SLID |  | `0.185299` | `0.132695` | `0.074348` | `0.209564` | `0.151093` | `0.084043` | `0.197431` | `0.60914` | `0.20576` |
| `L05` | SLID |  | `0.222383` | `0.149990` | `0.061379` | `0.235871` | `0.160039` | `0.066663` | `0.229127` | `0.67951` | `0.22007` |
| `L06` | SLID |  | `0.214055` | `0.117785` | `0.168360` | `0.234895` | `0.126841` | `0.191825` | `0.224475` | `0.69425` | `0.21955` |
| `L07` | FULL |  | `0.328327` | `0.161729` | `0.190529` | `0.364729` | `0.184112` | `0.206154` | `0.346528` | `0.88395` | `0.27708` |
| `L08` | SLID |  | `0.331388` | `0.235121` | `0.204598` | `0.349505` | `0.254292` | `0.222150` | `0.340446` | `0.83182` | `0.27094` |
| `L09` | SLID |  | `0.252631` | `0.170787` | `0.100171` | `0.269752` | `0.181908` | `0.106804` | `0.261192` | `0.72429` | `0.23600` |
| `L10` | SLID |  | `0.242820` | `0.118193` | `0.095644` | `0.254519` | `0.121184` | `0.102071` | `0.248669` | `0.69203` | `0.22862` |
| `L11` | FULL |  | `0.151539` | `0.133272` | `0.123661` | `0.154219` | `0.139765` | `0.131232` | `0.152879` | `0.55441` | `0.17698` |
| `L12` | SLID |  | `0.113308` | `0.118744` | `0.086417` | `0.119468` | `0.124250` | `0.091734` | `0.116388` | `0.48996` | `0.15541` |
| `L13` | SLID | TAP | `0.066550` | `0.095520` | `0.108448` | `0.071757` | `0.098208` | `0.110245` | `0.069154` | `0.39242` | `0.12042` |
| `L14` | SLID |  | `0.084212` | `0.094830` | `0.080008` | `0.084353` | `0.092687` | `0.080249` | `0.084282` | `0.42958` | `0.13067` |
| `L15` | FULL |  | `0.110676` | `0.086129` | `0.098645` | `0.107059` | `0.083733` | `0.094367` | `0.108868` | `0.49923` | `0.14755` |
| `L16` | SLID |  | `0.117059` | `0.066301` | `0.055016` | `0.109701` | `0.062282` | `0.052088` | `0.113380` | `0.49929` | `0.14929` |
| `L17` | SLID |  | `0.122331` | `0.062747` | `0.051676` | `0.115500` | `0.057883` | `0.050681` | `0.118916` | `0.48841` | `0.15324` |
| `L18` | SLID |  | `0.114494` | `0.055037` | `0.058737` | `0.105982` | `0.048719` | `0.056471` | `0.110238` | `0.46559` | `0.14703` |
| `L19` | FULL |  | `0.134831` | `0.059595` | `0.084007` | `0.125518` | `0.055847` | `0.075035` | `0.130174` | `0.49251` | `0.16042` |
| `L20` | SLID |  | `0.149399` | `0.058252` | `0.101485` | `0.139359` | `0.052514` | `0.093236` | `0.144379` | `0.50867` | `0.16925` |
| `L21` | SLID |  | `0.146728` | `0.065439` | `0.114717` | `0.133018` | `0.062089` | `0.101333` | `0.139873` | `0.49539` | `0.16509` |
| `L22` | SLID |  | `0.131274` | `0.048251` | `0.112705` | `0.118992` | `0.045585` | `0.098859` | `0.125133` | `0.48759` | `0.15580` |
| `L23` | FULL |  | `0.157781` | `0.063271` | `0.100653` | `0.149357` | `0.056935` | `0.094019` | `0.153569` | `0.56719` | `0.17557` |
| `L24` | SLID |  | `0.127137` | `0.050905` | `0.072004` | `0.129873` | `0.050246` | `0.068703` | `0.128505` | `0.54703` | `0.16353` |
| `L25` | SLID | TAP | `0.101036` | `0.036309` | `0.065100` | `0.110173` | `0.037451` | `0.067744` | `0.105604` | `0.47097` | `0.15023` |
| `L26` | SLID |  | `0.078687` | `0.036550` | `0.056235` | `0.080741` | `0.039030` | `0.058730` | `0.079714` | `0.41126` | `0.12824` |
| `L27` | FULL |  | `0.086630` | `0.041513` | `0.056602` | `0.092772` | `0.045467` | `0.059850` | `0.089701` | `0.43450` | `0.13769` |
| `L28` | SLID |  | `0.074707` | `0.030202` | `0.051818` | `0.080717` | `0.032045` | `0.054374` | `0.077712` | `0.40044` | `0.12826` |
| `L29` | SLID |  | `0.083309` | `0.033030` | `0.058504` | `0.094321` | `0.035530` | `0.063899` | `0.088815` | `0.43499` | `0.13872` |
| `L30` | SLID |  | `0.081921` | `0.029532` | `0.054433` | `0.093822` | `0.033588` | `0.060086` | `0.087871` | `0.43436` | `0.13834` |
| `L31` | FULL |  | `0.074519` | `0.034160` | `0.054702` | `0.084961` | `0.039981` | `0.060284` | `0.079740` | `0.42814` | `0.13157` |
| `L32` | SLID |  | `0.075922` | `0.025761` | `0.053154` | `0.083027` | `0.028375` | `0.056813` | `0.079475` | `0.40094` | `0.12991` |
| `L33` | SLID |  | `0.068683` | `0.028871` | `0.054015` | `0.074610` | `0.031126` | `0.058375` | `0.071647` | `0.37690` | `0.12299` |
| `L34` | SLID |  | `0.076848` | `0.032957` | `0.065275` | `0.080564` | `0.033997` | `0.066985` | `0.078706` | `0.38808` | `0.12766` |
| `L35` | FULL |  | `0.105815` | `0.038251` | `0.064947` | `0.104504` | `0.039393` | `0.065234` | `0.105160` | `0.46375` | `0.14580` |
| `L36` | SLID |  | `0.115292` | `0.038432` | `0.075625` | `0.114808` | `0.039173` | `0.073291` | `0.115050` | `0.46032` | `0.15281` |
| `L37` | SLID | TAP | `0.142244` | `0.041980` | `0.088451` | `0.128215` | `0.039682` | `0.081796` | `0.135230` | `0.48632` | `0.16155` |
| `L38` | SLID |  | `0.100763` | `0.047811` | `0.074508` | `0.100954` | `0.046370` | `0.069652` | `0.100859` | `0.44292` | `0.14294` |
| `L39` | FULL |  | `0.130132` | `0.046660` | `0.076122` | `0.123225` | `0.044611` | `0.074339` | `0.126678` | `0.48745` | `0.15829` |
| `L40` | SLID |  | `0.104633` | `0.034386` | `0.072210` | `0.095958` | `0.031945` | `0.067575` | `0.100296` | `0.43633` | `0.13934` |
| `L41` | SLID |  | `0.118702` | `0.033977` | `0.074382` | `0.111220` | `0.033372` | `0.067048` | `0.114961` | `0.46161` | `0.15017` |
| `L42` | SLID |  | `0.113102` | `0.033456` | `0.080284` | `0.101432` | `0.032862` | `0.070828` | `0.107267` | `0.43868` | `0.14309` |
| `L43` | FULL |  | `0.125785` | `0.038830` | `0.082471` | `0.113651` | `0.037352` | `0.071037` | `0.119718` | `0.46852` | `0.15183` |
| `L44` | SLID |  | `0.126646` | `0.030520` | `0.096362` | `0.114368` | `0.031984` | `0.079616` | `0.120507` | `0.47011` | `0.15239` |
| `L45` | SLID |  | `0.129726` | `0.034174` | `0.090321` | `0.123860` | `0.038305` | `0.076896` | `0.126793` | `0.49795` | `0.15897` |
| `L46` | SLID |  | `0.136177` | `0.041042` | `0.100952` | `0.118448` | `0.035211` | `0.086252` | `0.127312` | `0.48877` | `0.15501` |
| `L47` | FULL |  | `0.145470` | `0.059254` | `0.107049` | `0.125856` | `0.049908` | `0.093295` | `0.135663` | `0.51777` | `0.16003` |
| `L48` | SLID |  | `0.178059` | `0.066834` | `0.100428` | `0.148705` | `0.051541` | `0.086364` | `0.163382` | `0.56740` | `0.17439` |
| `L49` | SLID | TAP | `0.156531` | `0.042609` | `0.100015` | `0.144000` | `0.043996` | `0.092635` | `0.150265` | `0.56603` | `0.17153` |
| `L50` | SLID |  | `0.147669` | `0.048961` | `0.107707` | `0.129560` | `0.045016` | `0.093985` | `0.138615` | `0.54113` | `0.16303` |
| `L51` | FULL |  | `0.284859` | `0.069096` | `0.227839` | `0.197037` | `0.047482` | `0.149099` | `0.240948` | `0.76455` | `0.20203` |

### DFlash2 Draft Layers (`0..4`)

| Layer | Decode `bi_tot` | Decode `bi_attn` | Decode `bi_ffn` | Decode `rel_tot` | Decode `ang_dist` |
|---|---:|---:|---:|---:|---:|
| `D0` | `0.993994` | `0.991232` | `0.169595` | `153.01092` | `0.49809` |
| `D1` | `0.095280` | `0.073322` | `0.074877` | `1.31791` | `0.13767` |
| `D2` | `0.193008` | `0.081203` | `0.158104` | `1.37569` | `0.19643` |
| `D3` | `0.285459` | `0.132019` | `0.221141` | `2.13973` | `0.24009` |
| `D4` | `0.588641` | `0.170188` | `0.513154` | `4.37165` | `0.36116` |

## 5. Why `Inkling-2-Mini` Loops Cleanly vs Stock `Muse-Glimmer-1.5-30B`

| Property | `Inkling-2-Mini` (`inkling2_loop`) | Stock `Muse-Glimmer-1.5-30B` |
|---|---|---|
| Weight / execution structure | `24` unique (`6` prelude + `12` core × 3 + `6` coda = `48` execs) | `52` unique dense layers (`39` sliding + `13` full) |
| KV & conv state per pass | `48` independent KV + 4-tap conv states | Shared per schedule step via Climb 14 `kvSlot = s` |
| Pass conditioning | Cross-pass **message gates** modulate `Q, K, V, FFN` per pass | None (layer weights cannot distinguish pass `p=1` vs `p=2`) |
| Cross-depth residual | **Block-residual depth-attention stack** mixes `[0, 6, 12, 18]` | Plain post-norm additive residual `x += post_norm(f(x))` |
| Built-in LoopCD weak pass | Free (`pass 1` vs `pass 3` logits inside one model) | Costs a second forward pass (`~88%` extra compute) |

**Path to a true `Muse-Glimmer-Loop`**: Our `loop4b_56l` experiment proves the **`L28–L31` `(SLID, SLID, SLID, FULL)`** cycle stays **`6/6` stable** under `2×` weight-tied recurrence. Turning it into a genuine accuracy-boosting looped model (or rescuing `K=8`) requires lightweight post-training: **per-pass LoRA adapters + scalar/rank-16 cross-pass message gates** on `L28–L31` with a tiny depth-mixing residual over `[L27, pass1, pass2]`, while keeping all 52KV/56KV slots isolated in `nano-glimmer`.
