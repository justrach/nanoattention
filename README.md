# nanoattention

nanoattention runs language, vision, and speech models locally on Apple Silicon through one Mac executable, `nano`. [Download the macOS CLI](https://github.com/justrach/nanoattention/releases/latest/download/nano-aarch64-macos.tar.gz), extract it into its own directory, and run `./nano --help`. The prebuilt CLI requires macOS 15 or later.

| Command | What you can run |
| --- | --- |
| `./nano run`, `./nano chat` | Chat with Nanbeige4.3-3B (`--draft` with DFlash2), Qwen4-35B-A3B (`--draft` with DFlash2), Liquid AI LFM3, or Thinking Machines Inkling 2 Mini. Qwen4 and Inkling also accept image prompts. LFM2.5 and supported Qwen checkpoints have token-level inference. |
| `./nano flint` | Generate tokens with Recursive Flint (1.0 and 1.1) or reuse its KV cache in a persistent session. |
| `./nano transcribe` | Transcribe an English WAV file with NVIDIA Parakeet Unified English 0.6B, or transcribe 14 languages (WAV or live `--stdin --stream` raw PCM) with Cohere Transcribe 2.0 Nano. |
| `./build/glimmer/nano-glimmer` | Run Muse-Glimmer-1.5-30B-INT4 (with optional DFlash2 speculative decoding) using a pure checked Firelang (`v0.0.3.10`) + Metal 3.2/4.0 runtime. |

## Transcribe a WAV file

For English with punctuated, cased output, download the self-hosted [Parakeet Q8_0 GGUF](https://codegraff.com/parakeet) (mirrored from [`handy-computer/parakeet-unified-en-0.6b-gguf`](https://huggingface.co/handy-computer/parakeet-unified-en-0.6b-gguf) under the NVIDIA Open Model License) into the directory containing `nano`. Convert the weights once, then transcribe a clip.

```sh
curl -fLO https://codegraff.com/parakeet/download.sh && sh download.sh
./nano convert parakeet-unified-en-0.6b-gguf/parakeet-unified-en-0.6b-Q8_0.gguf checkpoint/
./nano transcribe checkpoint/ clip.wav
```

For 14-language ASR (`ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`) with automatic language detection, download the pre-converted [Cohere Transcribe 2.0 Nano Q8_0 checkpoint](https://codegraff.com/cohere-transcribe) (Apache-2.0, derived from [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)) and transcribe directly with no conversion step:

```sh
curl -fLO https://codegraff.com/cohere-transcribe/download.sh && sh download.sh
./nano transcribe cohere-transcribe-2.0-nano-q8/ clip.wav

# Stream live raw 16 kHz mono PCM from stdin (--pcm-format=s16le default or f32le)
mic-stream | ./nano transcribe cohere-transcribe-2.0-nano-q8/ --stdin --stream --pcm-format=s16le
```

To keep either checkpoint elsewhere, pass its path before the WAV or set `NANO_PARAKEET_MODEL`. Parakeet processes one clip at a time, up to about two minutes; Cohere Transcribe chunks longer audio automatically, supports live `--stdin --stream` PCM transcription, and compiles to a standalone iOS Metal static library (`libcohere.a`). [Parakeet guide and benchmarks](docs/PARAKEET.md) · [Cohere Transcribe guide and benchmarks](docs/COHERE_TRANSCRIBE.md)

## Generate text

Download the [LFM3 4-bit checkpoint](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) and point `nano` at the directory containing its weights and tokenizer.

```sh
./nano run /path/to/LFM3-1.7B-MLX-4bit "Why is the sky blue?"
```

Use `./nano chat` with the same directory for an interactive session. For [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (BF16, `oQ8e`, or MLX 4-bit) or Qwen4-35B-A3B with DFlash2 speculative decoding:

```sh
./nano run /path/to/Nanbeige4.3-3B-MLX-4bit --draft /path/to/Nanbeige4.3-3B-Dflash2 --knobs nanbeige "Write an LRU cache in Python"
./nano run /path/to/Qwen4-35B-A3B-MLX-4bit --draft /path/to/Qwen4-35B-A3B-Dflash2 "Write an LRU cache in Python"
```

For image prompts or MLX 4-bit Inkling checkpoints, use Qwen4-35B-A3B or the [Inkling 2 Mini checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (or an `mlx-lm` export such as `mlx-community/Inkling-2-Mini-4bit`) and pass `--image photo.jpg` to `./nano run`. For Recursive Flint, provide a JSON array of input token IDs with either [Flint 1.1](https://huggingface.co/RecursiveSI/flint-v1.1-int4) (`group_size=32` INT4) or the [tested Flint 1.0 INT4 checkpoint](https://codegraff.com/flint) (`group_size=64` INT4).

```sh
./nano flint generate /path/to/flint-v1.1-int4 --tokens-file prompt.json --max-tokens 32
```

For [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) with [DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) speculative decoding, build the standalone pure checked Firelang (`v0.0.3.10+`, NO `--system`) + 100% public Metal 3.2/4.0 + CoreML/IOSurface binary (`nano-glimmer`, zero private `_ANEClient` SPIs). On Apple M3 Ultra (Climb 8, all runs `contended: false`), `nano-glimmer` beats live back-to-back Official Splash `1.9.0` (`5ec5eb7`) **9/9 on default decode for both `BF16→gs=64` (9/9) and `INT4` (9/9) individually** — reaching **`155.02 tok/s`** (`39.01 ms/step`) on `math_128t` (vs Splash `119.11`), **`123.58 tok/s`** on `bst_coding_512t` (vs `115.39`), **`100.53 tok/s`** on `code_gen` (vs `93.65`), **`130.97 tok/s`** on `math_reasoning` (vs `101.25`), **`116.55 tok/s`** on `json_tool` (vs `99.94`), **`63.77 tok/s`** (`INT4`) on `tech_prose` (vs `55.47`), and **`98.41 / 82.25 / 86.88 tok/s`** at `1K / 4K / 8K` (vs `86.52 / 73.33 / 71.44`). Hybrid public-CoreML ANE prefill (`F_ane=6144, S=1024` default with 2-half `H0/H1` cross-layer pipelining, lazily skipped for `<1024t` prompts and warm `--prefix-cache` hits) reaches **`447.93 tok/s`** at `3,919t`, **`459.10 tok/s`** at `4K`, and **`452.26 tok/s`** at `8K` (`cos=0.999944–0.999996`, `top1` & `top5` exact; pure-GPU `--disable-ane` reaches **`360.72 / 352.14 / 353.29 / 348.85 tok/s`** at `1K–8K`; warm `3,919t` `--prefix-cache` restore hits **`49.21 ms`** vs Splash `90.18 ms`; parallel 8-worker `PRELOAD_BATCH` cuts warm 52-layer `.mlmodelc` load from `787.7 ms` to **`327.96 ms`** at `F=5120` / **`385.73 ms`** at `F=6144`) using **`~2.4–3.9 GiB` less process footprint than Splash `1.9.0`** (`14.09–15.92 GiB` Metal alloc, **`26–48 MiB`** steady-state RSS via `allocPrivate`).

```sh
FIRELANG_ROOT=/path/to/firelang bash scripts/build_glimmer_fire.sh
./build/glimmer/nano-glimmer --model /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --draft /path/to/Muse-Glimmer-1.5-30B-INT4-assistant \
  --ane-cache /tmp/nano-glimmer-ane \
  --prefix-cache /tmp/glimmer-kv-cache \
  --prompt "Write an LRU cache in Python" --max-tokens 128
```

Configure hybrid ANE prefill with `--ane-f <N>` (default `6144`), `--ane-s <N>` (default `1024`), `--ane-cache <dir>`, or disable it with `--disable-ane` (pure-GPU `chunk=1024`); pass `--prefix-cache <dir>` for opt-in on-disk KV/draft prefix reuse; DFlash2 tree scoring auto-calibrates by draft group size (`gs=256` -> `92/20`, `BF16→gs=64` -> `100/0`, `inv_temp=0.70`) and can be overridden with `--tree-cal`, `--no-tree-cal`, `--tree-gamma <x100>`, and `--tree-tail <x10>`. See the [hill-climb log](benchmarks/muse-glimmer-1.5-30b-hillclimb.md) and [benchmark JSON](benchmarks/muse-glimmer-1.5-30b-vs-splash-mlx.json).

For a text prompt, the repository includes `tools/chat.py --nano /path/to/nano CHECKPOINT "prompt"`. This adapter uses the checkpoint's chat template and requires Python's `transformers` and `tokenizers` packages.

## NVIDIA CUDA (Linux)

Starting in `v0.3.85`, nanoattention also builds a zero-Python native CUDA executable (`sm_120a` Blackwell default) on Linux while keeping CUDA completely disabled on non-CUDA targets (macOS, iOS, and Linux builds without `nvcc` or with `-Dcuda=false`).

```sh
zig build -Dcuda=true -Dcuda-arch=sm_120a -Doptimize=ReleaseFast
./zig-out/bin/nano run /path/to/Qwen4-35B-A3B-NVFP4 --draft /path/to/Qwen4-35B-A3B-Dflash2 "Write an LRU cache in Python"
```

See the [Qwen4-35B-A3B RTX PRO 6000 benchmark report](https://standardharness.com/research/qwen4-rtx-pro-6000) for throughput, concurrency, and 1M-context QSA results.

## Documentation

- To build the Mac CLI from source, run `zig build nano -Doptimize=ReleaseFast` with Zig 0.17.0, the macOS SDK, Lean/Lake 4.35.0 and Python 3.9+. The executable is `zig-out/bin/nano`.
- [LFM3 command-line guide](docs/CLI.md) and [CodeGraff local provider setup](docs/CODEGRAFF.md)
- [Engine design](docs/MEGAKERNEL.md) and [C API for embedding the engine](include/nano.h)
- [Nanbeige4.3-3B benchmarks](benchmarks/nanbeige-hillclimb.md), [Muse-Glimmer-1.5-30B hill-climb log](benchmarks/muse-glimmer-1.5-30b-hillclimb.md) ([raw JSON vs Splash & MLX](benchmarks/muse-glimmer-1.5-30b-vs-splash-mlx.json)), [Inkling evaluation results](benchmarks/inkling-eval-v034.md), [Liquid AI benchmarks](benchmarks/liquid-attention.md), and [Flint benchmarks](benchmarks/README.md)
- [Lean proofs](proofs/README.md) for scheduling, indexing, and kernel launch geometry

To link the engines into a Zig app, the package exports four modules: `parakeet` ([guide](docs/PARAKEET.md)), `cohere` ([guide](docs/COHERE_TRANSCRIBE.md)), `nano` ([guide](docs/API.md)) and `voice`, which tells speakers apart ([guide](docs/VOICE.md)).

To drop on-device Cohere Transcribe 2.0 (Nano & 2B) directly into any iOS 18+ app via Swift Package Manager, add `https://github.com/justrach/nanoattention` and import `CohereASRKit` (`Package.swift` — see [the iOS quickstart](docs/COHERE_TRANSCRIBE.md#ios-plug-and-play-swift-package-manager)).

Original code is [MIT licensed](LICENSE). Adapted components and model weights retain their upstream licenses. See the [third-party notices](THIRD_PARTY_NOTICES.md) and [source provenance](PROVENANCE.md).
