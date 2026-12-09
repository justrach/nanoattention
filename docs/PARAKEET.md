# Parakeet: speech to text

`nano transcribe` runs NVIDIA's 618M-parameter Parakeet Unified English model on Apple Silicon and returns punctuated, cased text. Its 24-layer FastConformer encoder runs on Metal. Feature extraction and greedy RNN-T decoding run on the CPU. The Mac CLI links this engine alongside the language engines and shares their Metal bridge and weight store. Zig packages can also import it as the `parakeet` module. [NVIDIA model card](https://huggingface.co/nvidia/parakeet-unified-en-0.6b)

| file | role |
| --- | --- |
| `src/parakeet/asr.zig` | the library: `Model.load`, `Model.transcribe`, `convert` |
| `src/parakeet/config.zig` | `config.json`, failing closed on anything not implemented |
| `src/parakeet/mel.zig` | NeMo's log-mel front end in float64 on the host |
| `src/parakeet/reference.zig` | the whole encoder on the host in float32: the reference |
| `src/parakeet/encoder.zig`, `kernels.metal`, `gpu.zig` | the conformer blocks on Metal |
| `src/parakeet/decoder.zig` | predictor, joint and greedy RNN-T decoding on the host |
| `src/parakeet/convert.zig`, `tools/parakeet_convert.py` | checkpoint conversion (the two write the same bytes) |
| `src/parakeet/kernel_tests.zig` | headless Metal tests of every kernel against CPU code |
| `src/parakeet/main.zig` | the `parakeet` CLI |

[Watch the 7-second promo](media/parakeet/parakeet-speed.mp4) or [inspect the test clips, transcripts and timings](media/parakeet/README.md).

## Use

Download the unmodified `parakeet-unified-en-0.6b-Q8_0.gguf` (plus NVIDIA Open Model License `LICENSE` and `NOTICE`) from [codegraff.com/parakeet](https://codegraff.com/parakeet):

```sh
curl -fLO https://codegraff.com/parakeet/download.sh && sh download.sh
```

The Mac release includes speech in the `nano` executable. Convert the model once and reuse it for subsequent clips.

```sh
./nano convert parakeet-unified-en-0.6b-gguf/parakeet-unified-en-0.6b-Q8_0.gguf checkpoint/
./nano transcribe clip.wav
./nano parakeet inspect checkpoint/
```

For a different checkpoint, run `./nano transcribe /path/to/checkpoint clip.wav` or set `NANO_PARAKEET_MODEL`. To build the standalone speech tool from source:

```sh
zig build parakeet -Doptimize=ReleaseFast        # needs no Lean: none of the generated bindings are used
zig-out/bin/parakeet convert parakeet-unified-en-0.6b-Q8_0.gguf CHECKPOINT
zig-out/bin/parakeet transcribe CHECKPOINT clip.wav
zig-out/bin/parakeet transcribe CHECKPOINT clip.wav --repeats=4      # JSON, the last (warm) run's timings
zig-out/bin/parakeet transcribe CHECKPOINT clip.wav --compare        # Metal's encoder against the host's
zig build test-parakeet
```

From another package (`build.zig.zon` dependency `nanoattention`):

```zig
const asr = b.dependency("nanoattention", .{ .target = target, .optimize = optimize }).module("parakeet");
// ...
var model = try asr.Model.load(gpa, io, checkpoint_dir);
defer model.deinit();
const result = try model.transcribe(gpa, pcm, .{});   // 16 kHz, one channel, f32
defer result.deinit(gpa);
```

## The checkpoint

A directory: `config.json` (`model_type` `parakeet`, the encoder, predictor, joint and front-end numbers, the 1,025-piece vocabulary) and `model.safetensors`. It is made from the GGUF that transcribe.cpp's converter publishes for this model (`handy-computer/parakeet-unified-en-0.6b-gguf`, `parakeet-unified-en-0.6b-Q8_0.gguf`, 731 MB — mirrored unmodified with `LICENSE` and `NOTICE` at [codegraff.com/parakeet](https://codegraff.com/parakeet)) and changes no value:

- F32 and F16 tensors are copied.
- A Q8_0 tensor (blocks of 32: an f16 scale `d` and 32 int8 `q`, value `d * q`) becomes the MLX affine 8-bit triple the weight store already binds: `X.weight` u8 codes (`q + 128`), `X.scales` f16 (`d`), `X.biases` f16 (`-128 d`), group size 32. `scale * code + bias` is `d * q` exactly; the converter refuses a bias that is not exact in f16.
- Shapes are row-major with singleton kernel axes dropped. The data section starts on a 64-byte boundary and every tensor is a whole number of words, so kernels read f32 and f16 arrays in place.

225 matrices are 8-bit, the 48 block pointwise convolutions f16, everything else f32; 729 MB mapped. The weights keep the NVIDIA Open Model License; nothing here relicenses or bundles them.

## What runs where

1. **Front end (host, float64).** Pre-emphasis 0.97, 256 zeros each side, 512-point FFT under a symmetric 400-sample Hann window every 160 samples, 128 Slaney mel filters, `ln(x + 2^-24)`, per-feature normalisation over the clip (unbiased deviation, eps on the deviation). The centred STFT's extra frame is dropped: `floor(n / 160)` frames. A clip shorter than 1.5 s is padded to it and 400 ms of silence follows every clip, as the model's publisher does.
2. **Encoder (Metal).** One command buffer per utterance, one launch per operation, a barrier between launches (the bridge's).
   - *Subsampling:* three stride-2 stages of 256 channels. The first two (conv 3x3, relu, depthwise 3x3) are one launch, so the largest image of the model is never stored; then pointwise, depthwise, pointwise, a channel-major flatten, and the projection to 1,024 scaled by 32. 80 ms a frame.
   - *Each of the 24 blocks:* LayerNorm; feed-forward (two linears, silu) at half weight; relative-position attention; the conv module (pointwise, GLU, depthwise 9 with the batch norm folded at load, silu, pointwise); feed-forward; LayerNorm. 23 launches a block. Bias, activation, scale and the residual add ride in the linear kernel's store.
3. **RNN-T (host, float32).** The predictor uses a token embedding and two 640-unit LSTM layers. The CPU thread pool shares the predictor projections, caches the first layer's input projection per token and uses Accelerate for the LSTM gates. The joint network projects all encoder frames in one matrix multiply. It scores up to eight frames with the current predictor, skips leading blanks and recomputes from the first emitted token. This preserves greedy decoding and its ten-symbol limit per frame.

Each `pk_linear_q8` threadgroup computes eight frame rows by 32 outputs. Its four SIMD groups each own one 8×8 result. A lane reads two byte codes, dequantizes directly into the float32 matrix fragment, and reuses the scales and biases across 32 input columns. Dense f16 and f32 projections stage their weights in threadgroup memory and use a 32-row by 64-output tile.

Attention is three matrix products per head on the same units, both operands read from the arena: content dots `(Q + u) K'` and position dots `(Q + v) PP'` in 32 x 32 tiles (the keys' side loaded transposed), one pass per score row that adds the shifted position term and takes the softmax in place, then the mix `A V`. A first version computed one score per thread; at 35 s of audio it took 86 of 234 ms and this takes about 10.

Arena arrays are padded to whole 32-row tiles. The encoder keeps the relative-position sinusoids for the longest utterance seen in its arena and takes a centered slice for shorter inputs. The softmax only counts valid frames.

## Correctness, as checked

- `zig build test-parakeet` checks the frontend (FFT power for tones, DC and Nyquist, filter shape and normalisation), config validation, conversion names and shapes, detokenisation, and greedy decoding across blank runs and the per-frame symbol limit. Metal kernels are compared against CPU code on random data with partly filled tiles (`kernel_tests.zig`).
- `--compare` on the real checkpoint: the Metal encoder's output (mel features in, encoder frames out) against `reference.zig`'s, which is written from the model's definition and shares no code with the kernels. Largest absolute difference 3.6e-6 (11 s clip) and 4.5e-6 (35 s clip) on values up to 2.9, with identical tokens.
- transcribe.cpp (the engine this model's GGUF is published for, built at commit `762cd9f9df`) gives the same text as this engine on `jfk.wav`, `dots.wav` and a 5.8 s synthesized sentence, character for character.
- Transcripts, Metal path, converted Q8_0 checkpoint: transcribe.cpp's `samples/jfk.wav` gives "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country." (its own test accepts this model's output within three edits of the comma form); `dots.wav`, `fleurs-en.wav` and `product-names.wav` read correctly by ear and eye. No word-error-rate run has been made.
- `parakeet convert` and `tools/parakeet_convert.py` produce the same `model.safetensors`, byte for byte (`cmp`).

There are no golden tensors from NeMo here: the upstream `.nemo` (2.5 GB, PyTorch) was not run. The reference is this repository's own host implementation plus the transcripts above.

## Speed

On an M3 Ultra, the optimized engine transcribed the 11.00-second JFK clip in **36.17 ms**, down from 52.59 ms for the previous native build. Matched MLX took 81.49 ms with the same audio, Q8_0 weights and FP32 activations. Each time is the median of 24 warm PCM-to-text runs. [Results for all three clips, stage timings and reproduction instructions](../benchmarks/parakeet/README.md)

### Earlier M4 Pro measurements

These measurements used the engine before the M3 Ultra optimizations. The M4 Pro had 10 performance cores, a 20-core GPU and 48 GB of memory. Times are milliseconds per warm utterance with `-Doptimize=ReleaseFast`.

| clip | audio | front end | encoder (Metal) | decode | total | x real time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| a 5.8 s sentence | 5.8 s | 2 | 41 | 8 | 51 | 113 |
| `jfk.wav` | 11.0 s | 3 | 58 | 9 | 70 | 156 |
| `dots.wav` | 35.3 s | 11 | 156 | 44 | 211 | 167 |

Against transcribe.cpp on the same machine, same weights (its Q8_0 GGUF), Metal backend, built from commit `762cd9f9df` with CMake's Release defaults: three rounds, the two engines alternating per clip, each process transcribing the clip five times and reporting its last run.

| clip | this engine | transcribe.cpp |
| --- | ---: | ---: |
| 5.8 s sentence | 50.1 to 51.2 ms | 54.5 to 66.9 ms |
| `jfk.wav` (11 s) | 68.5 to 70.1 ms | 82.2 to 87.1 ms |
| `dots.wav` (35 s) | 209.1 to 209.6 ms | 249.3 to 323.9 ms |

The comparison is not quite like for like, in transcribe.cpp's favour: this engine pads every clip (to 1.5 s, plus 400 ms of silence), so it encodes 5 more frames than transcribe.cpp's CLI on each clip. Stage by stage on `jfk.wav`: encoder 58 against 74 ms, decoder 9 against 10.5, front end 3 against 0.7. No lock, no thermal control, one machine: a measurement, not a benchmark suite.

Where the time went, in the order it was found (`FLINT_PROFILE=1`, the bridge's per-kernel profiler):

| change | `jfk.wav` | `dots.wav` |
| --- | ---: | ---: |
| first working version (subsampling and decoding on the host, one float32 thread) | 124 | 472 |
| subsampling on Metal | 89 | 370 |
| decoder: four-row fused multiply-add products, the first layer kept per token | 81 | 334 |
| decoder: products shared over three spinning workers | 73 | 288 |
| attention on the matrix units | 70 | 211 |

Tried and dropped: decoding on the 8-bit codes in place (a quarter of the bytes, but widening each code cost more than reading a float: 25 ms became 33).

Loading maps the checkpoint in 40 to 140 ms; the first utterance of a process also pays for Metal building each kernel on first use (about 0.4 s), which a caller hides by transcribing a second and a half of silence at load.

## Limits

- One model: the RNN-T head with full attention. TDT heads (parakeet-tdt v2 and v3), limited-context attention and streaming are refused at load.
- One utterance at a time, at most 1,536 encoder frames (123 s): the attention's score arrays grow with the square of the frames. Longer audio has to be cut by the caller.
- No vocabulary biasing, timestamps or confidences are returned, though the decoder has what they need.
- The Q8 projections use a fixed tile shape. Projections sharing an input (q, k, v) still use separate launches.
- No knobs and no fusion: launches run serially behind barriers.
- Lean certificates do not cover these kernels.
