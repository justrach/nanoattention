# Cohere Transcribe 2.0 Nano (`cohere`, `nano transcribe`)

`cohere` and `nano transcribe` run Cohere Labs' 2.0 Nano FastConformer-Transformer speech recognition model natively on Apple Silicon (macOS and iOS) using Zig and Metal. It supports 14 languages (`ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`), automatic language identification (`--lang=auto`), `clean` and `verbatim` formatting, punctuation toggling, and automatic energy-based chunking for long audio.

- Upstream model: [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (revision `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`)
- Self-hosted pre-converted Q8_0 download: [`codegraff.com/cohere-transcribe`](https://codegraff.com/cohere-transcribe) (473 MB total with `model.safetensors`, `config.json`, `LICENSE`, and `NOTICE`)
- License: Apache License, Version 2.0 ([`licenses/cohere-APACHE-2.0.txt`](../licenses/cohere-APACHE-2.0.txt), [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md))

| File | Role |
| --- | --- |
| [`src/cohere/asr.zig`](../src/cohere/asr.zig) | Public Zig API (`cohere` module): `Model.load`, `Model.transcribe`, `convert` |
| [`src/cohere/config.zig`](../src/cohere/config.zig) | `config.json` parser & validator for `cohere_asr_v2` |
| [`src/cohere/mel.zig`](../src/cohere/mel.zig) | 16 kHz log-mel frontend (FP64 FFT + Slaney filterbank) and energy-based chunk splitter |
| [`src/cohere/encoder.zig`](../src/cohere/encoder.zig) | 24-layer FastConformer-RoPE encoder schedule on Metal |
| [`src/cohere/decoder.zig`](../src/cohere/decoder.zig) | 4-layer GQA Transformer decoder with bridged cross-KV cache and batched GPU decoding |
| [`src/cohere/kernels.metal`](../src/cohere/kernels.metal) | Apple7+ iOS-safe Metal compute kernels (`<= 16 KB` threadgroup SRAM) |
| [`src/cohere/gpu.zig`](../src/cohere/gpu.zig) | Parameter block (`CK` / `Params`) and Q8 weight binder |
| [`src/cohere/convert.zig`](../src/cohere/convert.zig) | HuggingFace `model.safetensors` -> affine Q8 (`g=64` or `g=32`) converter with BN folding |
| [`src/cohere/tokenizer.zig`](../src/cohere/tokenizer.zig) | SentencePiece prompt construction (`clean`/`verbatim`, language, punctuation) & detokenizer |
| [`src/cohere/reference.zig`](../src/cohere/reference.zig) | Float32 host reference encoder/decoder (`--reference`, `--compare`) |
| [`src/cohere/c_api.zig`](../src/cohere/c_api.zig), [`include/cohere_asr.h`](../include/cohere_asr.h) | C ABI (`libcohere.a`) for macOS and iOS apps |
| [`src/cohere/kernel_tests.zig`](../src/cohere/kernel_tests.zig) | Headless Metal kernel tests vs CPU `float32` |
| [`examples/cohere-ios/`](../examples/cohere-ios/README.md) | Standalone XcodeGen iOS SwiftUI + Metal sample (`CohereDemo`) |

## Usage

### Build and CLI

```sh
# Option A: Download pre-converted Q8_0 (g=64) checkpoint from CodeGraff
curl -fLO https://codegraff.com/cohere-transcribe/download.sh && sh download.sh

# Option B: Build standalone CLI or unified nano CLI and convert upstream HuggingFace snapshot
zig build cohere -Doptimize=ReleaseFast
zig build -Doptimize=ReleaseFast
./zig-out/bin/cohere convert /path/to/cohere-transcribe-2.0-nano-hf ./cohere-transcribe-2.0-nano-q8 --group-size=64

# Transcribe via cohere or unified nano (auto-detects cohere_asr_v2 checkpoints)
./zig-out/bin/cohere transcribe ./cohere-transcribe-2.0-nano-q8 clip.wav --lang=auto --mode=clean
./zig-out/bin/nano transcribe ./cohere-transcribe-2.0-nano-q8 clip.wav

# Compare Metal encoder output against FP32 CPU reference or emit warm JSON timings
./zig-out/bin/cohere transcribe /path/to/cohere-q8-g64 clip.wav --lang=en --mode=verbatim --compare
./zig-out/bin/cohere transcribe /path/to/cohere-q8-g64 clip.wav --repeats=8 --sync-encode --json
```

### iOS Static Library & Demo App

Every kernel in `src/cohere/kernels.metal` is Apple7+ iOS safe (threadgroup SRAM strictly `<= 16 KB`: `co_flash_attn` `9,344 B`, `co_dec_attn_split` / `co_dec_attn_4sg` `2,080 B`, `co_rmsnorm_1d` `32 B`, `co_linear_q8_16x32*` `0 B`, unconditional barriers, FP32 accumulation):

```sh
zig build -Dtarget=aarch64-ios -Doptimize=ReleaseFast
zig build -Dtarget=aarch64-ios-simulator -Doptimize=ReleaseFast

# Generate and build the standalone iOS SwiftUI demo
examples/cohere-ios/prepare.sh /path/to/cohere-q8-g64 clip.wav /tmp/CohereDemo
xcodebuild -project /tmp/CohereDemo/CohereDemo.xcodeproj -scheme CohereDemo -sdk iphonesimulator -arch arm64 CODE_SIGNING_ALLOWED=NO build
```

## Architecture & Checkpoint Conversion

- **Frontend:** 16 kHz mono PCM, `preemphasis = 0.97`, 512-point FFT, 400-sample Hann window, 160-sample hop, 128 Slaney mel bins, per-feature normalization, energy-based chunk splitting (`35 s` max clip, `5 s` search overlap, `1600` sample minimum energy window).
- **Encoder (`24 x 768`):** 3-stage stride-2 subsampling (`256` channels, SiLU, `conv0_silu` separated from `dwconv2d`), followed by 24 FastConformer-RoPE blocks with two `0.5`-scaled SwiGLU FFNs (`2304`), bidirectional self-attention (`8` heads x `96`, per-head QK RMSNorm + half-split RoPE `theta=10000`, O(T) FlashAttention), and GLU + depthwise conv-9 module with BatchNorm folded into float32 depthwise weights.
- **Decoder (`4 x 1024`):** `768 -> 1024` encoder bridge, cached cross-attention KV projections, 4 GQA decoder blocks (`8` Q heads / `4` KV heads x `128`, SwiGLU FFN `3072`, `rms_norm_eps = 2^-32`), and tied 16,384-token Q8 `token_embedding` / LM head.
- **Quantization:** `cohere convert` folds Conformer BatchNorm (`eps = 1e-5`), drops unused `num_batches_tracked`, `preprocessor.*`, and `aux_ctc.*` weights, keeps norms/convs in F32, and packs 2D linear projections + `token_embedding` into affine unsigned 8-bit (`u8` codes, `f16` scales/biases, default `group_size=64` ~450 MB mapped).

## Verification & Parity

- **Unit tests (`zig build test-cohere -Doptimize=ReleaseFast`):** `15/15` tests pass (Metal kernels vs CPU FP32 reference across unaligned dimensions, Split-K decoder attention, `co_rmsnorm_1d`, `co_dec_qkv_q8`, `co_conv0_silu`, frontend, config, tokenizer, converter).
- **Encoder Metal vs CPU FP32 (`--compare`):**
  - `en_us-1671__row_000110.wav` (10.02s): max abs error `6.85e-6` (`encoder_peak = 0.54299`), exact tokens and transcript.
  - `en_us-1852__row_000300.wav` (25.68s): max abs error `2.61e-5` (`encoder_peak = 0.67479`), exact tokens and transcript.
- **Full 14-Language FLEURS Suite (28 WAVs x `clean` & `verbatim` = 56 CLI runs against upstream `tests/samples.json`):**
  - `cohere-q8-g64`: `56/56` exact match with NeMo (`55/56` exact match with PyTorch `transformers`), `976.8 s` total audio processed in `6.940 s` subprocess wall time (**`140.76x` aggregate end-to-end process RTFx**, including 56 process launches and weight loads).
  - `cohere-q8-g32` (`477 MB`): identical `56/56` NeMo exact match.

## M3 Ultra Metal Hill-Climb

All benchmarks below were measured on Apple M3 Ultra (`cohere-q8-g64`) with `--repeats=6` (A/B) and `--repeats=8` at `0%` median background `IOAccelerator` GPU utilization (`ioreg`):

### Warm Inference Latency (Idle GPU Median of 3 Trials, `--repeats=8`)

| Clip | Tokens | Baseline (`8x32 + 1r + nosplit + b=1`) | Hill-Climbed (`16x32 + Split-K + rmsnorm_1d + fused QKV + b=8`) | Speedup | Idle RTFx |
| --- | --- | --- | --- | --- | --- |
| `5.0 s` | 15 | `39.88 ms` (`125.4x`) | `22.82 ms` | `1.75x` | **`219.1x`** |
| `10.02 s` (`en_us-1671`) | 35 | `92.94 ms` (`107.8x`) | `40.74 ms` | `2.28x` | **`245.9x`** |
| `25.68 s` (`en_us-1852`) | 65 | `210.75 ms` (`121.8x`) | `78.03 ms` | `2.70x` | **`329.1x`** |
| `30.0 s` | 105 | `346.28 ms` (`86.6x`) | `109.76 ms` | `3.15x` | **`273.3x`** |

### `FLINT_PROFILE=1` GPU Kernel Breakdown

| Kernel Stage | `10.02 s` Before | `10.02 s` After | `25.68 s` Before | `25.68 s` After |
| --- | --- | --- | --- | --- |
| Decoder Attention (`co_dec_attn*`) | `28.80 ms` | **`6.38 ms`** | `113.48 ms` | **`13.74 ms`** |
| RMSNorm (`co_rmsnorm` + `1d`) | `18.32 ms` | **`4.19 ms`** | `30.12 ms` | **`6.47 ms`** |
| Decoder GEMV + QKV + SwiGLU | `20.16 ms` | **`12.82 ms`** | `34.82 ms` | **`21.90 ms`** |
| **Total Profiled GPU Kernels** | **`93.25 ms`** | **`42.59 ms`** | **`222.07 ms`** | **`81.47 ms`** |

Key optimizations that won on M3 Ultra while remaining iOS Apple7+ safe:
1. **8-way Split-K FlashDecoding + 4-simdgroup decoder attention** (`co_dec_attn_split` + `co_dec_attn_reduce` for `nkeys >= 48`, `co_dec_attn_4sg` below): replaced serial 8-simdgroup key scans (`113.5 ms -> 13.7 ms`, **8.26x faster**).
2. **256-thread 1-row `co_rmsnorm_1d` + FP4-cached `co_rmsnorm`**: replaced 32-thread two-pass scalar loops (`30.1 ms -> 6.5 ms`).
3. **8-elem/lane bitshift GEMVs + fused decoder QKV** (`co_gemv_q8_2r`/`4r`, `co_dec_qkv_q8`, `co_gemv_q8_swiglu_2r`): halved scale/bias loads, eliminated integer division, fused 3 decoder QKV launches per layer, and tuned `2r` (4-sg TG) for `m <= 1024` vs `4r` for `lm_head` (`16384`).
4. **Register-lean `16x32` encoder kernels & `conv0` split** (`co_linear_q8_16x32`, `co_linear_q8_swiglu_16x32`, `co_linear_q8_glu_16x32`, `co_conv0_silu`): doubled threadgroup occupancy over `32x32` and quadrupled over `32x64` without threadgroup-SRAM barriers or register spilling.
5. **Batched indirect GPU decode (`--batch=8`)**: amortizes `ctx.finish()` sync latency to once every 8 generated tokens.
