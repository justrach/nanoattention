# Cohere Transcribe 2.0 Nano & 2.0 (2B) (`cohere`, `nano transcribe`)

`cohere` and `nano transcribe` run Cohere Labs' 2.0 Nano (450M) and 2.0 (2B) FastConformer-Transformer speech recognition models natively on Apple Silicon (macOS and iOS) using Zig and Metal. Both models support 14 languages (`ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`), automatic language identification (`--lang=auto`), `clean` and `verbatim` formatting, punctuation toggling, and automatic energy-based chunking for long audio.

- Upstream Nano (450M): [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (revision `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`)
- Upstream 2B: [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (revision `48365bd792a8542f8a833ee468c261106a9dc80d`)
- Self-hosted pre-converted Q8_0 downloads: [`codegraff.com/cohere-transcribe`](https://codegraff.com/cohere-transcribe) (Nano `g=64` ~473 MB; 2B `g=32` ~2.40 GB with `model.safetensors`, `config.json`, `LICENSE`, `NOTICE`, and `README.md`)
- Benchmarks & interactive report: [`standardharness.com/research/apple-silicon-speech`](https://standardharness.com/research/apple-silicon-speech)
- License: Apache License, Version 2.0 ([`licenses/cohere-APACHE-2.0.txt`](../licenses/cohere-APACHE-2.0.txt), [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md))

| File | Role |
| --- | --- |
| [`src/cohere/asr.zig`](../src/cohere/asr.zig) | Public Zig API (`cohere` module): `Model.load`, `Model.transcribe`, `convert` |
| [`src/cohere/config.zig`](../src/cohere/config.zig) | `config.json` parser & validator for `cohere_asr_v2` |
| [`src/cohere/mel.zig`](../src/cohere/mel.zig) | 16 kHz log-mel frontend (FP64 FFT + Slaney filterbank) and energy-based chunk splitter |
| [`src/cohere/encoder.zig`](../src/cohere/encoder.zig) | FastConformer-RoPE encoder (`24 x 768` Nano `D=96`, `48 x 1280` 2B `D=160`) on Metal |
| [`src/cohere/decoder.zig`](../src/cohere/decoder.zig) | GQA Transformer decoder (`4 x 1024` Q5-g32 Nano; `8 x 1024` private Q8 2B) with bridged cross-KV cache |
| [`src/cohere/kernels.metal`](../src/cohere/kernels.metal) | Apple7+ iOS-safe Metal compute kernels (`<= 13,952 B` threadgroup SRAM) |
| [`src/cohere/gpu.zig`](../src/cohere/gpu.zig) | Parameter block (`CK` / `Params`) and Q8 weight binder |
| [`src/cohere/convert.zig`](../src/cohere/convert.zig) | HuggingFace `model.safetensors` -> affine Q8 (`g=64` or `g=32`) converter with BN folding |
| [`src/cohere/tokenizer.zig`](../src/cohere/tokenizer.zig) | SentencePiece prompt construction (`clean`/`verbatim`, language, punctuation) & detokenizer |
| [`src/cohere/reference.zig`](../src/cohere/reference.zig) | Float32 host reference encoder/decoder (`--reference`, `--compare`) |
| [`src/cohere/heads.zig`](../src/cohere/heads.zig) | Word-timestamp heads on the host (f32, Accelerate): CTC head on encoder block 8, word-boundary head on block 18 + log-mel |
| [`src/cohere/align.zig`](../src/cohere/align.zig) | Forced alignment (torchaudio `forced_align` port), word spans, boundary placement and chunk handling (`align_word_timestamps`) |
| [`src/cohere/align_text.zig`](../src/cohere/align_text.zig) | Transcript -> words and CTC labels (the alignment tokenizer) |
| [`src/cohere/align_fixtures.zig`](../src/cohere/align_fixtures.zig) | Generated test cases from torchaudio / `transformers` for `align.zig` |
| [`src/cohere/c_api.zig`](../src/cohere/c_api.zig), [`include/cohere_asr.h`](../include/cohere_asr.h) | C ABI (`libcohere.a` / `CohereASR.xcframework`) for macOS and iOS apps (including word timestamps) |
| [`src/cohere/kernel_tests.zig`](../src/cohere/kernel_tests.zig) | Headless Metal kernel tests vs CPU `float32` (`D=96` & `D=160`) |
| [`examples/cohere-ios/`](../examples/cohere-ios/README.md) | Standalone XcodeGen iOS SwiftUI + Metal sample (`CohereDemo`) |

## Usage

### Build and CLI

```sh
# Option A: Download pre-converted Q8_0 checkpoints from CodeGraff
curl -fLO https://codegraff.com/cohere-transcribe/download.sh && sh download.sh       # Nano (g=64)
curl -fLO https://codegraff.com/cohere-transcribe/download-2b.sh && sh download-2b.sh # 2B (g=32)

# Option B: Build standalone CLI or unified nano CLI and convert upstream HuggingFace snapshots
zig build cohere -Doptimize=ReleaseFast
zig build -Doptimize=ReleaseFast
./zig-out/bin/cohere convert /path/to/cohere-transcribe-2.0-nano-hf ./cohere-transcribe-2.0-nano-q8 --group-size=64
./zig-out/bin/cohere convert /path/to/cohere-transcribe-2.0-hf ./cohere-transcribe-2.0-q8 --group-size=32

# Transcribe via cohere or unified nano (auto-detects cohere_asr_v2 checkpoints)
./zig-out/bin/cohere transcribe ./cohere-transcribe-2.0-nano-q8 clip.wav --lang=auto --mode=clean
./zig-out/bin/nano transcribe ./cohere-transcribe-2.0-q8 clip.wav

# Word timestamps: "words":[{"text","start","end"},...] in seconds (or "start end word" lines without --json)
./zig-out/bin/cohere transcribe ./cohere-transcribe-2.0-nano-q8 clip.wav --timestamps --json

# Live microphone / raw 16 kHz mono PCM streaming (s16le default, or --pcm-format=f32le)
mic-stream | ./zig-out/bin/nano transcribe ./cohere-transcribe-2.0-nano-q8 --stdin --stream --lang=en
mic-stream | ./zig-out/bin/cohere transcribe ./cohere-transcribe-2.0-nano-q8 --stdin --stream --json --timestamps

# Batch stdin (WAV or raw 16 kHz mono PCM)
cat audio.s16 | ./zig-out/bin/cohere transcribe ./cohere-transcribe-2.0-nano-q8 - --pcm-format=s16le
```

### Live PCM Streaming (`--stdin`, `--stream`)

For live microphone pipes (Issue `#14`), `--stdin` (or `-` as the audio argument) reads incremental raw 16 kHz mono PCM (`--pcm-format=s16le` default or `f32le`) and `--stream` segments speech with an adaptive energy VAD (`480`-sample / 30 ms frames, 510 ms pre-roll, `--end-silence=1.0`, `--min-speech=0.25`, `--max-segment=20.0`, `--commit-holdback=2.0`):
- Plain text `--stream` emits each finalized utterance on stdout as it finishes (add `--partials` to show live in-progress partial text on stderr without polluting stdout).
- `--stream --json` emits newline-delimited JSON (`NDJSON`) flushed immediately per event (`--finals-only` suppresses `partial` events and skips partial inference):
  ```json
  {"type":"partial","text":"...","start_s":0.0,"end_s":1.23,"elapsed_s":0.015}
  {"type":"final","text":"...","start_s":0.0,"end_s":2.46,"elapsed_s":0.021,"words":[{"text":"...","start":0.12,"end":0.48}]}
  ```
- `SIGINT` (`Ctrl-C`) and `SIGTERM` interrupt blocking `read()` cleanly and flush any in-progress speech segment before exiting.


# Compare Metal encoder output against FP32 CPU reference or emit warm JSON timings
./zig-out/bin/cohere transcribe /path/to/cohere-q8-g64 clip.wav --lang=en --mode=verbatim --compare
./zig-out/bin/cohere transcribe /path/to/cohere-q8-g64 clip.wav --repeats=8 --sync-encode --json
```

### iOS Plug-and-Play (Swift Package Manager)

Any iOS 18+ Swift app can add `https://github.com/justrach/nanoattention` via Xcode **Package Dependencies** (or `Package.swift`) and select **`CohereASRKit`** (high-level async Swift SDK + model downloader + 16 kHz mic capture) or **`CCohereASR`** (raw C bindings). Both pull the prebuilt universal `CohereASR.xcframework` (device + Simulator) automatically with zero Zig toolchain needed:

```swift
import CohereASRKit

// 1. Download & SHA-256 verify the Apache-2.0 Nano checkpoint once (resumable):
let checkpointDir = try await CohereModelStore.shared.ensureInstalled(.nano)

// 2. Transcribe 16 kHz mono PCM (or WAV URL) on Metal 4 + MPP / Metal 3:
let transcriber = CohereTranscriber(checkpointDirectory: checkpointDir)
let result = try await transcriber.transcribe(
    samples: samples,
    options: .init(language: .auto, mode: .clean, timestamps: false)
)
print(result.text, result.backendName)
```

For mic capture, `CohereAudioCapture` handles `AVAudioSession` + `AVAudioEngine` resampling to 16 kHz mono float32. Word-level `result.words` require checkpoints converted with alignment heads & tokenizers (`cohere convert ...`; check `try await transcriber.supportsTimestamps()`).

### iOS Static Library & Demo App

Every kernel in `src/cohere/kernels.metal` is Apple7+ iOS safe (threadgroup SRAM strictly `<= 16 KB`: Nano `D=96` `co_flash_attn_half_8k` `8,192 B` / `<= 11,904 B` max; 2B `D=160` `co_flash_attn160_half_8k` `12,288 B`, `co_flash_attn160` `13,952 B`, `co_qknorm_rope160_half` `0 B`; decoder `co_dec_self_attn_split4_h` / `co_dec_cross_attn_split4_h` `<= 2,080 B`, `co_rmsnorm_1d` `32 B`, `co_linear_q8_hx_16x32` `0 B`, unconditional barriers, FP32 accumulation):

```sh
zig build -Dtarget=aarch64-ios -Doptimize=ReleaseFast
zig build -Dtarget=aarch64-ios-simulator -Doptimize=ReleaseFast

# Generate and build the standalone iOS SwiftUI demo
examples/cohere-ios/prepare.sh /path/to/cohere-q8-g64 clip.wav /tmp/CohereDemo
xcodebuild -project /tmp/CohereDemo/CohereDemo.xcodeproj -scheme CohereDemo -sdk iphonesimulator -arch arm64 CODE_SIGNING_ALLOWED=NO build
```

## Architecture & Checkpoint Conversion

- **Frontend:** 16 kHz mono PCM, `preemphasis = 0.97`, 512-point FFT, 400-sample Hann window, 160-sample hop, 128 Slaney mel bins, per-feature normalization, energy-based chunk splitting (`35 s` max clip, `5 s` search overlap, `1600` sample minimum energy window).
- **Encoder (`24 x 768` Nano / `48 x 1280` 2B):** 3-stage stride-2 subsampling (`256` channels, SiLU, `conv0_silu` separated from `dwconv2d`), followed by FastConformer-RoPE blocks with two `0.5`-scaled SwiGLU FFNs (`2304` Nano / `3840` 2B), bidirectional self-attention (`8` heads x `96` Nano / `8` heads x `160` 2B, per-head QK RMSNorm + half-split RoPE `theta=10000`, O(T) FlashAttention), and GLU + depthwise conv-9 module with BatchNorm folded into float32 depthwise weights.
- **Decoder (`4 x 1024` Nano / `8 x 1024` 2B):** Encoder bridge (`768 -> 1024` Nano / `1280 -> 1024` 2B), cached cross-attention KV projections, GQA decoder blocks (`8` Q heads / `4` KV heads x `128`, SwiGLU FFN `3072`, `rms_norm_eps = 2^-32`; Q5-g32 repack for 4-layer Nano and lossless private Q8 weights for 8-layer 2B), and tied 16,384-token Q8 `token_embedding` / LM head. A working-set memory guard skips eager FP16 MPP staging (`~3.84 GiB` on 2B) when `recommendedWorkingSetSize()` is below budget unless `NANO_COHERE_MPP=1` is set.
- **Quantization:** `cohere convert` reads encoder dims dynamically from `config.json`, folds Conformer BatchNorm (`eps = 1e-5`), drops unused `num_batches_tracked` and `preprocessor.*` weights, keeps norms/convs in F32, and packs 2D linear projections + `token_embedding` into affine unsigned 8-bit (`u8` codes, `f16` scales/biases; `--group-size=64` ~473 MB base / ~526 MB with F32 alignment heads for Nano, `--group-size=32` ~2.40 GB for 2B). When present in the HuggingFace snapshot, `aux_ctc.*` alignment heads (`f32`, 53.8 MB) stay F32 with their upstream shapes, `tokenizer.json` and `alignment_tokenizer/tokenizer.json` (`alignment_tokenizer.json`) are copied, and `alignment_head_config` + `alignment` are written into `config.json`. Checkpoints converted without them still transcribe normally (`--timestamps` fails cleanly with a prompt to re-convert).

## Word Timestamps (`--timestamps`, `Options.timestamps`, On-Device C ABI)

Contributed by Simon Willison (`@simonw`, [#13](https://github.com/justrach/nanoattention/issues/13)) and ported from `CohereAsrV2Processor.align_word_timestamps` in `transformers`:

- **Taps:** With timestamps enabled, the encoder copies the outputs of the configured CTC and boundary encoder blocks (`8` and `18` before the final norm) plus the log-mel and normalization stats into a host-visible buffer via `co_copy_bytes` across all encoder paths (`metal3`, `metal4`, `metal4+mpp`).
- **Heads (host, f32, Accelerate `cblas_sgemm` + `vvexpf`):** The CTC head (`768 -> 14,965`) and word-boundary head run on a host worker thread while the GPU decodes each chunk.
- **Alignment (`align.zig`, `align_text.zig`):** Ports torchaudio `forced_align` and `merge_tokens`, boundary placement DP, and multi-chunk alignment across audio chunks using nanoattention's chunk offsets.
- **Zig, CLI & C ABI:** `Options.timestamps` populates `Result.words` (`text`, `start`, `end`), `unaligned_words`, `alignment_error`, `heads_s`, `heads_wait_s`, `align_s`. The C ABI exposes `cohere_asr_supports_timestamps`, `cohere_asr_transcribe_detailed`, `cohere_asr_transcribe_wav_detailed`, and `cohere_asr_free_transcript` alongside backwards-compatible `cohere_asr_transcribe*`.
- **Debug:** `NANO_COHERE_DUMP_ALIGN=DIR` dumps raw `float32` taps, normalized mel, and head logits per chunk.

## Verification & Parity

- **Unit tests (`zig build test-cohere -Doptimize=ReleaseFast`):** `32/32` tests pass across all 7 backend modes (`auto`, `NANO_METAL4=0`, `msl4`, `1`, `spin`, `spin+MPP=1`, `spin+MPP=auto`), covering both `D=96` Nano kernels and `D=160 / d=1280` 2B kernels (`co_rmsnorm_half_64`, `co_qknorm_rope160_half`, `co_flash_attn160_half_8k`, `co_flash_attn160`, Q5-g32 & Q8 decoder paths, GPU log-mel FFT frontend, config, tokenizer, and converter).
- **Nano Encoder Metal vs CPU FP32 (`--compare`, `cohere-q8-g64`):**
  - `en_us-1671__row_000110.wav` (10.02s): max abs error `6.85e-6` (`encoder_peak = 0.54299`), exact tokens and transcript.
  - `en_us-1852__row_000300.wav` (25.68s): max abs error `2.61e-5` (`encoder_peak = 0.67479`), exact tokens and transcript.
- **2B Encoder Metal vs CPU FP32 (`--compare`, `cohere-2b-q8-g32`):**
  - `en_us-1671__row_000110.wav` (10.02s, 35 tokens): max abs error `7.25e-3` (`encoder_peak = 1.15920`).
  - `en_us-1852__row_000300.wav` (25.68s, 63 tokens): max abs error `6.14e-3` (`encoder_peak = 1.13166`).
- **Full 14-Language FLEURS Suite (28 WAVs x `clean` & `verbatim` = 56 runs against upstream `tests/samples.json`, `976.8 s` audio):**
  - **Nano (`cohere-q8-g64`, `v0.3.77` Stage 6F):** `56/56` exact match with NeMo (`55/56` exact match with PyTorch `transformers`) at **`497.0x`** aggregate idle-GPU RTFx (up from `234.7x` in `v0.3.76`), with `38.2–39.7 ms` warm mmap load + `0.37 ms` private Q5 repack.
  - **Nano (`cohere-q8-g32`):** identical `56/56` NeMo exact match.
  - **2B (`cohere-2b-q8-g32`, `v0.3.78`):** **`55/56` exact match with NeMo** (`28/28` clean, `27/28` verbatim; sole difference is one trailing period on `en_us-1852` verbatim matching CPU FP32 `--reference` exact) across `m3_base` (`145.3x–145.7x`), `m4_spin` (`145.3x`), and `m4_hybrid` (`148.8x–149.1x`).

## M3 Ultra Metal Hill-Climb (`v0.3.76` -> `v0.3.77`)

All benchmarks below were measured on Apple M3 Ultra (`cohere-q8-g64`) with `--repeats=6` at `0%` background `IOAccelerator` GPU utilization (`ioreg`). Full multi-engine interactive comparison (including `cohere-metal` INT4/INT8 modes) is published at [`standardharness.com/research/apple-silicon-speech`](https://standardharness.com/research/apple-silicon-speech).

### Warm Inference Latency (Idle GPU Median, `--repeats=6`)

| Clip | Tokens | `v0.3.76` (Baseline Hill-Climb) | `v0.3.77` (Stages 1–6F) | Speedup | Idle RTFx |
| --- | --- | --- | --- | --- | --- |
| `5.0 s` | 15 | `23.10 ms` (`216.5x`) | **`11.83 ms`** (min `11.29 ms`) | `1.95x` | **`422.8x`** |
| `10.02 s` (`en_us-1671`) | 35 | `40.63 ms` (`246.6x`) | **`19.79 ms`** (min `19.62 ms`) | `2.05x` | **`506.3x`** |
| `25.68 s` (`en_us-1852`) | 65 | `77.78 ms` (`330.2x`) | **`38.88 ms`** (min `38.70 ms`) | `2.00x` | **`660.5x`** |
| `30.0 s` | 105 | `104.14 ms` (`288.1x`) | **`52.36 ms`** (min `52.11 ms`) | `1.99x` | **`573.0x`** |

Key optimizations (`v0.3.76` -> `v0.3.77`, Stages 1–6F) while remaining 100% Metal 3 + Apple7+ iOS safe (`<= 11,904 B` max TG SRAM):
1. **GPU Log-Mel FFT Frontend & Private Arena (`Stages 1, 5C`):** Replaced host FP64 mel computation (`4.99 ms -> 0.35 ms` on `25.68 s`) and moved clip scratch/KV buffers to `MTLResourceStorageModePrivate` with zero CPU-side padding fills.
2. **Native-Half Conformer Pipeline (`Stages 3, 4A–4B, 5F`):** Direct `half` inputs/intermediates, `8,192 B` `co_flash_attn_half_8k`, coalesced `co_dwconv_silu_half_t`, fused QKV / SwiGLU / GLU, and explicit-scalar `16x32` / `8x32` kernels (`30.78 ms -> 20.75 ms` encoder on `25.68 s`).
3. **Load-Time Private Q5-g32 Decoder + Folded Cross-KV + Split-K Attention (`Stages 2, 5D–6F`):** Repacked inner decoder matrices to `Q5_0` `g=32` in private GPU memory at load (`~0.37 ms`) while keeping `qkv` and `lm_head` at Q8 (`56/56` exact NeMo parity), folded cross-KV projections with `encoder_bridge` at load, enabled Split-K self/cross attention + fused `reduce4`/`reduce8` output GEMVs, and overlapped GPU command buffers asynchronously (`41.51 ms -> 18.42 ms` decoder on `25.68 s`).

### Cohere Transcribe 2.0 (2B, `Q8_0 g=32`) Warm Latency on M3 Ultra (`--repeats=6`, Idle GPU)

| Clip | Tokens | `m3_base` (`NANO_METAL4=0`) | `m4_spin` (`NANO_METAL4=spin`) | `m4_hybrid` (`NANO_COHERE_MPP=auto`) |
| --- | --- | --- | --- | --- |
| `5.0 s` | 15 | `42.82 ms` (`116.8x`) | `42.63 ms` (`117.3x`) | **`41.85 ms`** (min `41.78 ms`, **`119.5x`**) |
| `10.02 s` (`en_us-1671`) | 35 | **`69.29 ms`** (min `68.08 ms`, **`144.6x`**) | `73.12 ms` (`137.0x`) | `69.87 ms` (`143.4x`) |
| `25.68 s` (`en_us-1852`) | 63 | `155.14 ms` (`165.5x`) | `149.56 ms` (`171.7x`) | **`143.48 ms`** (min `142.15 ms`, **`179.0x`**, enc `102.82 ms`, dec `40.34 ms`) |
| `30.0 s` | 105 | `190.66 ms` (`157.3x`) | `193.44 ms` (`155.1x`) | **`180.14 ms`** (min `180.06 ms`, **`166.5x`**, enc `117.00 ms`, dec `63.86 ms`) |

## Hybrid Metal 3 / Metal 4 Backend (M1–M4 vs M5)

`cohere` automatically picks the best Metal runtime and encoder kernel family for the host GPU, OS version, and memory budget:

- **Apple7–Apple9 (`M1–M4`, `A14–A18`), OS `< 26.0`, or below working-set budget (`metal3`):** Uses `MTLLanguageVersion3_2`, `MTLCommandQueue`, Q8 `16x32` / `8x32` Conformer encoder (`<= 11,904 B` threadgroup SRAM), and private Q5-g32 / Q8 decoder for fast `~38–40 ms` warm load and minimum GPU memory (`450.8 MiB` model mapping).
- **Apple10+ (`M5`, `A19 Pro`+, macOS/iOS `26.0+`, working set `>= 6 GiB` on macOS or `>= 2 GiB` on iOS, `metal4+mpp`):** Automatically enables the Metal 4 runtime (`MTL4CommandQueue`, `MTL4ArgumentTable`, `MTLResidencySet`, `MTLSharedEvent` spin wait) and the MSL 4.0 MPP FP16 NAX tensor encoder (`mpp::tensor_ops::matmul2d` with `16x64_2` / `32x64_4` tiles) paired with the Q5-g32 / Q8 decoder. When `fp16_buf` is skipped due to working-set budget (e.g. 2B on 8 GB iPhones), the active queue remains `metal4` paired with the Q8 encoder (`cohere_asr_backend_name` reports `"metal4"`).

Environment overrides for benchmarking or tuning:
- `NANO_METAL4=auto|0|msl4|msl41|1|spin`: Force Metal 3 (`0`), MSL 4.0/4.1 on Metal 3 queues (`msl4` / `msl41`), or Metal 4 runtime (`1` event wait, `spin` busy-wait). Default is `auto` (Metal 4 `spin` on Apple10+, Metal 3 on older chips).
- `NANO_COHERE_MPP=0|1|auto`: Disable (`0`), enable MPP encoder for `rows >= 9` (`1`), or use architecture-aware hybrid dispatch (`auto`: full MPP on Apple10+, long-clip `rows >= 200` `8x32_2`/`16x32` MPP on Apple9).
- `NANO_COHERE_MPP_TILE=8x32_1|8x32_2|16x32_1|16x32|16x64|32x64|64x64`: Override the MPP matmul2d tile variant.
