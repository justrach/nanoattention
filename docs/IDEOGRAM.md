# Ideogram 4.6 dev (`nano-ideogram`)

`nano-ideogram` runs Ideogram 4.6 dev (34-layer DiT, Qwen3-VL text encoder, Flux2 VAE) natively on Apple Silicon using Zig and Metal 3.2 / Metal 4.0 (NAX). It supports text-to-image, single- and multi-reference editing with `diffSnapback`, img2img / 2-stage high-res generation up to 4096×4096, TeaCache step reuse, batched generation, and a persistent `serve` mode.

| File | Role |
| --- | --- |
| [`src/ideogram/main.zig`](../src/ideogram/main.zig) | Standalone CLI (`generate`, `serve`, `inspect`, `bench-dit`, `bench-vae`, `tokenize`, `snapback`) |
| [`src/ideogram/pipeline.zig`](../src/ideogram/pipeline.zig) | End-to-end text encode, reference VAE encode, DiT sampling, VAE decode, and snapback pipeline |
| [`src/ideogram/config.zig`](../src/ideogram/config.zig) | Model config parsing, size validation/snapping, and latent shift/scale tables |
| [`src/ideogram/dit.zig`](../src/ideogram/dit.zig) | Ideogram 4.6 transformer, FP8/BF16 weight handling, and TeaCache state |
| [`src/ideogram/text_encoder.zig`](../src/ideogram/text_encoder.zig) | Qwen3-VL text encoder extracting the 13 activation layers |
| [`src/ideogram/tokenizer.zig`](../src/ideogram/tokenizer.zig) | Tokenizer with NFC normalization via `src/image.m` |
| [`src/ideogram/vae.zig`](../src/ideogram/vae.zig) | NHWC-native Flux2 VAE encoder and decoder |
| [`src/ideogram/scheduler.zig`](../src/ideogram/scheduler.zig) | `ndtri` and `V4_6_TURBO_12` flow-matching step schedule |
| [`src/ideogram/image.zig`](../src/ideogram/image.zig) | ImageIO file/memory decode & PNG encode, bicubic/Lanczos resize, and pure-Zig `diffSnapback` |
| [`src/ideogram/kernels_m3.metal`](../src/ideogram/kernels_m3.metal), [`kernels_m4.metal`](../src/ideogram/kernels_m4.metal) | Metal 3.2 and Metal 4.0 (NAX) compute kernels |
| [`tools/ideogram_adapter.py`](../tools/ideogram_adapter.py) | Python adapter client for `nano-ideogram serve` |

## Build and test

```sh
zig build ideogram -Doptimize=ReleaseFast
zig build test-ideogram
```

The executable is written to `zig-out/bin/nano-ideogram`.

### Checked FireLang worker

The FireLang build produces a separate worker in `build/ideogram` and writes its runtime shaders to `build/`. Set `FIRELANG_ROOT` if your FireLang checkout is outside `~/firelang`.

```sh
./scripts/build_ideogram_fire.sh
python3 tools/ideogram_adapter.py --self-test
python3 tools/ideogram_adapter.py --binary build/ideogram/nano-ideogram --model /path/to/ideogram-4.6
```

The adapter defaults to the Zig worker. The FireLang options `--int8` (Apple10 W8A8) and `--shaders DIR` select the FireLang worker automatically unless you supply `--binary`. Keep the two generated `ideogram_m*_fire.metal` files together when using a custom shader directory.

## Text-to-image (T2I)

Point `--model` at a checkpoint directory containing `transformer/`, `vae/`, `text_encoder/`, and `tokenizer/tokenizer.json`.

```sh
./zig-out/bin/nano-ideogram generate \
  --model /path/to/ideogram-4.6 \
  --prompt "A brass espresso machine on a wet slate counter, morning light" \
  --width 1024 --height 1024 \
  --steps 12 --seed 42 \
  --output out.png
```

Default turbo schedule parameters are `--steps 12 --mu 1.25 --std 2.25 --alpha 0.25`.

## Editing and `--snapback`

Pass `--reference-image` to edit an input image. If `--width` and `--height` are omitted, the output size snaps from the first reference image (aligned to multiples of 32). `--snapback` composites unchanged background regions back from the reference with feathered EDT masking and Lab shade matching (enabled by default; disable with `--no-snapback`).

```sh
./zig-out/bin/nano-ideogram generate \
  --model /path/to/ideogram-4.6 \
  --reference-image input.png \
  --mask mask.png \
  --prompt "Replace the ceramic mug with a green glass tumbler" \
  --snapback \
  --output edited.png
```

Run snapback standalone on two images:

```sh
./zig-out/bin/nano-ideogram snapback \
  --output-img edited_raw.png --ref-img input.png --out edited.png
```

## Multi-reference

Repeat `--reference-image` to condition on multiple input images in one call:

```sh
./zig-out/bin/nano-ideogram generate \
  --model /path/to/ideogram-4.6 \
  --reference-image subject.png \
  --reference-image style.png \
  --prompt "Place the subject in the lighting and palette of the second image" \
  --width 1024 --height 1024 \
  --output composite.png
```

Reference images are snapped to multiples of 32 (`ae_scale_factor * reference_patch_size`), and total reference tokens must fit within `max_reference_tokens = 20480`.

## High resolution (up to 4096×4096)

Output dimensions must satisfy:

- multiples of 16 (`ae_scale_factor * patch_size`)
- `min_image_side >= 256` (override with `--min-image-side`), `max_image_side <= 8192`
- total pixels `<= 4096 * 4096` (16.78 MP)
- aspect ratio `<= 6.0`

```sh
./zig-out/bin/nano-ideogram generate \
  --model /path/to/ideogram-4.6 \
  --prompt "Aerial view of coastal basalt cliffs at dusk" \
  --width 1536 --height 1536 \
  --output cliffs_1536.png
```

## TeaCache (`--teacache`)

Enable `--teacache <threshold>` to skip redundant DiT residual evaluations on denoising steps where hidden-state change stays below the reuse threshold, trading a small output drift for lower sampling latency.

```sh
./zig-out/bin/nano-ideogram generate \
  --model /path/to/ideogram-4.6 \
  --prompt "Minimalist architectural courtyard at noon" \
  --width 1024 --height 1024 --teacache 0.15 \
  --output courtyard.png
```

## Img2img and 2-stage hires (`--strength`, `--hires-size`)

Use `--init-image` with `--strength` (in `(0, 1]`) to start denoising partway along the schedule instead of from pure noise, or `--hires-size WxH` (`--hires-steps`, `--hires-strength`) to run both stages in one call:

- **img2img**: edit or restyle an existing image while preserving layout at lower strength.
- **2-stage hires**: generate a fast base image (for example `1024×1024`), then refine it at target resolution (for example `1536×1536` or `2048×2048`) with a lower strength.

```sh
./zig-out/bin/nano-ideogram generate \
  --model /path/to/ideogram-4.6 \
  --init-image stage1_1024.png \
  --prompt "Studio product shot of a matte black camera on oak" \
  --width 2048 --height 2048 --strength 0.4 \
  --output stage2_2048.png

./zig-out/bin/nano-ideogram generate \
  --model /path/to/ideogram-4.6 \
  --prompt "Studio product shot of a matte black camera on oak" \
  --width 1024 --height 1024 \
  --hires-size 2048x2048 --hires-steps 6 --hires-strength 0.45 \
  --output hires_2048.png
```

## Batching (`--num-images`)

Pass `--num-images N` (`1..4`) to generate multiple variations in one packed batch without reloading weights or re-encoding conditioning. Output files are named `<stem>_<i><ext>` (for example `botanical_0.png`..`botanical_3.png`).

```sh
./zig-out/bin/nano-ideogram generate \
  --model /path/to/ideogram-4.6 \
  --prompt "Hand-drawn botanical illustration of eucalyptus" \
  --width 1024 --height 1024 --num-images 4 --seed 100 \
  --output botanical.png
```

## Persistent server (`serve` + `tools/ideogram_adapter.py`)

Use `serve` to keep the transformer, VAE, Qwen3-VL encoder, and tokenizer resident in memory across requests, eliminating per-call load time. Drive it from Python with `tools/ideogram_adapter.py` (which uses in-memory PNG encode/decode without writing temp files when serving image payloads).

```sh
./zig-out/bin/nano-ideogram serve --model /path/to/ideogram-4.6 [--unpack-fp8 | --no-unpack-fp8] [--min-image-side 256]
```

## FP8 weight unpacking (`NANO_IDEOGRAM_UNPACK_FP8` / `--unpack-fp8` / `--no-unpack-fp8`)

On Metal 4.0 GPUs, `nano-ideogram` promotes per-row scaled FP8 (`e4m3fn`) transformer weights to BF16 on the GPU while keeping the exact F32 per-row scale in the epilogue (0 ULP loss) so GEMMs hit the fast NAX BF16 path.

- Auto-enabled on Metal 4.0 machines with `>= 48 GiB` unified memory.
- Override with `NANO_IDEOGRAM_UNPACK_FP8=1` (force on) or `NANO_IDEOGRAM_UNPACK_FP8=0` (force off).
- CLI overrides: `--unpack-fp8` (force on) or `--no-unpack-fp8` (force off; reduces resident weight memory at the cost of slower FP8 GEMMs).

## Inspection and microbenchmarks

```sh
./zig-out/bin/nano-ideogram inspect --model /path/to/ideogram-4.6
./zig-out/bin/nano-ideogram bench-dit --layers 34 --width 1024 --height 1024 --steps 12 --fp8 --profile
./zig-out/bin/nano-ideogram bench-vae --width 1024 --height 1024
./zig-out/bin/nano-ideogram tokenize --tokenizer /path/to/tokenizer.json --prompt "hello" --chat --add-gen-prompt
```

## NOVA Rational Winograd VAE (`NANO_IDEOGRAM_VAE_WINOGRAD`)

On Metal 4.0 GPUs with BF16 weights, Flux2 VAE stride-1 `3×3` convolutions (`in_c, out_c >= 64`) default to Zig `comptime`-verified **NOVA Rational Winograd** (`F(4,3)` over `{0, ±2/3, ±3/2, ∞}`, inspired by [arXiv:2512.18453](https://arxiv.org/abs/2512.18453)) with per-plane L2 diagonal balancing and single-dispatch batched Metal 4 NAX GEMMs (`0 B` threadgroup memory, reusing the existing `128 MiB` strip buffer).

- `NANO_IDEOGRAM_VAE_WINOGRAD=f43` (default on M4 BF16): **`1.67–1.71×`** faster decode (`278.5ms → 167.0ms` at `1024×1024`, `1285ms → 815ms` at `2048×2048`) at **`58.33 dB` PSNR (`0.10/255` MAE)** vs `im2col`.
- `NANO_IDEOGRAM_VAE_WINOGRAD=f63`: NOVA `F(6,3)` over `{0, ±1/2, ±1, ±2, ∞}` (`54.09 dB` PSNR on real `1024×1024` decode).
- `NANO_IDEOGRAM_VAE_WINOGRAD=0`: disables Winograd and runs baseline `im2col_3x3_nhwc`.

## Opt-in Sub-Cubic DiT (`NANO_IDEOGRAM_STRASSEN`)

Ideogram 4.6's bidirectional DiT dimensions (`4608`, `12288`, `13824`) divide `<2,2,2;7>` and `<4,4,4;49>` with zero padding and run deep in M5 Ultra's compute-bound regime. Opt-in modes combine **Karstadt–Schwartz alternative-basis Strassen** (Karstadt & Schwartz, JACM 2020; [arXiv:2612.40290](https://arxiv.org/abs/2612.40290)), **DropKS row peeling** ([arXiv:2612.03052](https://arxiv.org/abs/2612.03052)), and **`Diff4Diff` native Metal 4 `int8_t` NAX** ([arXiv:2611.36272](https://arxiv.org/abs/2611.36272), [arXiv:2612.18788](https://arxiv.org/abs/2612.18788)):

- `NANO_IDEOGRAM_STRASSEN=0` (default): standard dense Metal 4 NAX BF16 GEMM.
- `ks1`: 1-level Karstadt–Schwartz `<2,2,2;7>` at exact **`1.00×` BF16 weight RAM** (shares `w1`/`w3` input transform, fuses SwiGLU in post-C).
- `ks1_cached` / `ks2_cached`: offline-cached 7-block (`1.75×` RAM) and 2-level `<4,4,4;49>` (`49/64` FLOPs) Karstadt–Schwartz.
- `diff4diff` / `diff4diff_ks1`: exact 2×2 `(X_+, X_-)` row split running `Y_+` on BF16 (or KS-1) NAX and `Y_-` on zero-TG native `int8_t` NAX (`int32_t` accumulators).
- `NANO_IDEOGRAM_STRASSEN_F32_M=1`: optional FP32 intermediate `M_s` buffers (default `0` = BF16).

## M5 Ultra benchmarks

Measured end-to-end on Apple M5 Ultra (Metal 4.0 NAX, `ReleaseFast`, real `Ideogram-4.6-dev-fp8`):

| Workload | Baseline | Optimized | Notes |
| --- | ---: | ---: | --- |
| Flux2 VAE decode (`1024×1024`) | `278.5ms` | **`167.0ms`** (`1.67×`) | NOVA `F(4,3)`, `58.33 dB` PSNR (`0.10/255` MAE) |
| Flux2 VAE decode (`2048×2048`, synth) | `1285.0ms` | **`815.5ms`** (`1.58×`) | NOVA `F(4,3)`, `-470ms` |
| T2I `1024×1024` x1 (12 steps) | `12.40s` | **`11.09s`** (`-1.31s`) | `diff4diff_ks1` + NOVA `F(4,3)` (`ks1_cached`: `11.83s`) |
| T2I `1024×1024` x2 (`seq=8248`, 12 steps) | `26.24s` DiT | **`23.30s`** DiT (`-2.93s`) | `qkv+mlp`: `ks1` (`1.00×` RAM) `-6.2%`, `ks2_cached` `-10.8%`, `diff4diff_ks1` `-15.4%` |
| High-res T2I (`1536×1536`, 12 steps) | `34.5s` | — | baseline dense NAX |
