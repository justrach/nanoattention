# Discrete code diffusion conditioned on a JEPA

This is a two-stage generator for short function bodies on Apple Silicon. Both models start from random weights. Checked Fire controls training, differentiation, AdamW and sampling. The numerical kernels use Metal 4. No Transformer blocks, MLX, pretrained weights or retrieval index are involved.

| Component | Trainable weights | Output |
| --- | ---: | --- |
| Compact prompt encoder and latent diffusion predictor | 11,010,048 | 512 prompt features and 512 predicted solution features |
| Masked discrete denoiser | 8,945,664 | 64 token IDs per example |
| Combined | 19,955,712 | 39,911,432 bytes for both anchored BF16 snapshots |

The target encoder maintains 8,912,896 extra exponential moving average weights while training the JEPA. They are excluded from both snapshots. Each training stage has independent optimizer state. The decoder learns on frozen, sampled features. Its cross-entropy gradients stop there.

## Model

1. Build the [JEPA](../jepa/README.md) in conditioner mode. This reduces the hidden width of both encoders from 2,048 to 1,024. Use independent 8,192-dimensional prompt and program views. The online encoder produces h. The target encoder supplies the training target for an eight-step cosine velocity objective. The optional anchor adds a fixed signed projection.
2. Freeze the JEPA. Sample z from Gaussian noise with eight deterministic reverse updates given h. In this build, sampling never uploads the program view. It exports interleaved rows of h and z. Use the same path to prepare decoder training inputs and new prompts.
3. During decoder training, choose a corruption time uniformly from 1 through 16 for each function. Mask positions independently with probability t/16, including padding. Predict hidden clean tokens with cross-entropy. Padding has weight 0.04. The optional `train-drop` mode removes all conditioning for 1/8 of rows and applies 50% inverted feature dropout to the other rows.
4. Concatenate the 1,024-way symbol indicator, h, z, 64-way position indicator and 64 sinusoidal mask-count features. Project 2,176 inputs to 768 channels. Each of three residual blocks applies layer normalization, shifts a quarter of the channels each way by 1, 2 or 4 positions, then maps 768 → 1,408 → 768 with SiLU. Shifts use zero boundaries within each function. A normalized 768 → 1,024 head scores symbols, restricting predictions to the active vocabulary.
5. Start generation with 64 masks. In each of 16 rounds choose a candidate per masked position, then commit the four most confident candidates in each row. Revealed symbols stay fixed. This is a confidence-based decoding heuristic. No parser, repair step or test oracle participates.

## Build and test

Use a bootstrapped Fire checkout, Xcode with Metal 4 and Python with NumPy for independent test oracles. Run from the nanoattention root.

```sh
export FIRELANG_ROOT=/path/to/firelang
export PYTHON=python3
JEPA_VARIANT=conditioner sh scripts/build_fire_jepa.sh
sh scripts/build_fire_discrete.sh
"$PYTHON" fire/discrete/tests/condition.py
"$PYTHON" fire/discrete/tests/check.py
for test in mask mix loss; do sh "fire/discrete/tests/$test.sh"; done
```

The scripts save checked Fire inputs, proof reports, shader sources, link records and binaries in `build/jepa-condition` and `build/discrete`. The Fire proofs cover the host contracts. GPU arithmetic is tested independently using synthetic fixtures. The default JEPA build still targets retrieval.

## Binary interface

All tensors are little-endian and row-major. Provide new output paths. Sampling requires one output per input block. Training cycles over the input blocks and distributes snapshots evenly over the requested steps. Snapshots contain BF16 inference weights only.

| File | One block |
| --- | --- |
| JEPA views | 128 × 8,192 BF16 prompt features followed by 128 × 8,192 BF16 program features. Zero the latter for queries. |
| JEPA sample | 128 × 1,024 BF16 with h then z per row. This is eight consecutive decoder blocks. |
| Decoder conditions | 16 × 1,024 BF16. Use complete training batches and trim padded evaluation rows before scoring. |
| Training labels and generated IDs | 16 × 64 unsigned 16-bit IDs. MASK is 0, PAD is 1, EOS is 2. Fit a vocabulary of at most 1,024 symbols on training bodies. |

For an example with 128 training rows, 16 queries padded to 128, and 217 vocabulary entries, provide `train.views`, `query.views` and `train.ids`. The caller handles text tokenization and formatting.

```sh
j=build/jepa-condition
d=build/discrete
"$j/fire-jepa" "$j/jepa.metal" train-anchor train.views 128 4000 500000 100 jepa.naf
"$j/fire-jepa" "$j/jepa.metal" sample train.views jepa.naf 43 0 train.cond
"$d/fire-discrete" "$d/discrete.metal" train-drop train.cond train.ids 217 9600 500000 100 decoder.naf
"$j/fire-jepa" "$j/jepa.metal" sample query.views jepa.naf 43 0 full.cond
dd if=full.cond of=query.cond bs=32768 count=1
"$d/fire-discrete" "$d/discrete.metal" sample query.cond decoder.naf 217 43 0 0 output.ids
```

The last training scalars specify the peak learning rate in billionths and weight decay in thousandths. The decoder sampling scalars after vocabulary size are seed, temperature in thousandths and ablation mode. Mode 0 keeps both features, 1 removes both, 2 removes z and 3 removes direct h. The sampled z still carries prompt information in mode 3.

The first log row gives parameter count and Metal buffer bytes. Decoder update rows record step, learning rate in billionths, masked loss and gradient norm in millionths, elapsed nanoseconds and correct/total masked non-PAD tokens. Sampling rows record block index and elapsed nanoseconds through Metal synchronization. They exclude process startup, loading weights and writing outputs. A decoded token rate should exclude padding and count each emitted token once across all rounds.
