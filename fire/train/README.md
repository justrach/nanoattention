# Training a 3B decoder in Fire

See [compact training and the modular-addition study](COMPACT.md) for the 20M build, packed epochs and periodic accuracy checks.

This is a separate executable in nanoattention. Checked Fire owns initialization, sampling, the layer graph, explicit reverse pass, global clipping, AdamW, validation, profiling and checkpoints. Metal 4 shaders do the tensor arithmetic. No autograd framework, Python interpreter or pretrained weights are needed to train on packed IDs.

## Build

Use Apple Silicon, macOS 26, Xcode with the Metal 4 compiler, and a bootstrapped [Firelang](https://github.com/justrach/firelang/pull/104) checkout. Tested with Fire commit `50cd3d36a542ce20cbf4ba760dca263650cefdd6`. Start in the nanoattention root.

```sh
export FIRELANG_ROOT=/path/to/firelang
sh scripts/build_fire_train.sh
sh scripts/build_fire_decode.sh
cat build/train/axioms.txt build/train/links.txt
```

The builds concatenate checked Fire modules and the common Store and Metal helpers in `fire/nemochonk/base.fire`. They check the generated source, compile the native objects, link the Fire runtime and lint the Metal source. The program loads the shader file at runtime. Keep sources and binaries from the same build. Review `imports.txt` for native dependencies. The Fire contracts cover specified properties such as dimensions, scheduling, file offsets and reduction ranges. Shader arithmetic, driver synchronization, data layout across handles and floating-point accuracy still need tests.

## Train from scratch

Use a machine with room for about 58.5 GB of Metal buffers, plus OS, file mappings and checkpoint traffic. A 256 GiB M3 Ultra was used for development. Keep the input files immutable while mapped. Each corpus file is a flat sequence of little-endian unsigned 16-bit token IDs in [0,8191]. Provide at least 257 training IDs and 1,025 validation IDs. The executable rejects invalid IDs at startup.

```sh
bin=build/train/fire-train
shader=build/train/train.metal
"$bin" "$shader" train.bin val.bin 64 64 0 0 run.naf 1 > train.tsv
awk '$1=="step" && ++i>2 {n++; s+=$6} END {if(n) print n*1024e9/s, "tokens/s"}' train.tsv
```

The fixed architecture has 2,994,932,736 parameters. There are 32 pre-norm blocks, width 3,072, 24 query and four KV heads of width 128, split-half RoPE with base 10,000, RMSNorm with epsilon 1e-5, SwiGLU width 7,680 and an 8,192-entry tied embedding. Each of four sequences has its own 256-position causal mask. Seed 43 initializes normal embeddings, fan-in scaled uniform projections, residual projections scaled down by eight, and unit RMSNorm weights. The corpus sampler uses PCG64(43). Validation uses one fixed batch from offsets 0, 256, 512 and 768.

BF16 activations and compute weights use FP32 matrix accumulation. Weight gradients, master weights and both moments are FP32. The optimizer clips the global gradient norm at one, uses AdamW betas 0.9 and 0.95, epsilon 1e-8 and decay 0.1, and rejects nonfinite norms. The rate warms up over ceil(horizon / 10) updates to 8e-5 then decays linearly. SFT peaks at 2e-5. A step updates all 290 parameter tensors. Blocks retain activations for the reverse pass and share gradient scratch buffers.

### Command line

```text
fire-train SHADER TRAIN VAL STOP HORIZON POLICY PROFILE [OUT FULL [INPUT [STAGE]]]
```

- STOP is the absolute number of completed updates to reach. HORIZON sets the learning rate schedule and must be between STOP and 1,000,000.
- POLICY 0 uses Metal Performance Primitives for all matrix products. POLICY 1 uses explicit SIMD-group tiles. POLICY 2 uses SIMD-group tiles for weight gradients only.
- PROFILE 0 does one synchronization per update. PROFILE 1 adds GPU markers using Firelang PR #104. PROFILE 2 synchronizes after each phase and times it from the CPU. Compare throughput with PROFILE 0.
- OUT must be a new path. FULL 0 writes BF16 weights only (5,989,870,208 bytes). FULL 1 also writes FP32 masters and moments (41,929,063,040 bytes). Omit both arguments for a benchmark without saving.
- INPUT must be a full checkpoint. STAGE 0 (default) resumes pretraining at the saved step, seeking to the corresponding PCG state. STAGE 1 starts answer-only fine-tuning from a full parent, retains its master weights and resets the optimizer and schedule. STAGE 2 resumes fine-tuning. Keep the original data, stage, policy and horizon for exact continuation. The file does not identify the data or training stage.

```sh
"$bin" "$shader" train.bin val.bin 8 64 0 0 partial.naf 1 > first.tsv
"$bin" "$shader" train.bin val.bin 64 64 0 0 final.naf 1 partial.naf > remaining.tsv
steps=$(($(wc -c < answers.bin) / 4096))
"$bin" "$shader" answers.bin val.bin "$steps" "$steps" 0 0 answers.naf 0 final.naf 1 > sft.tsv
```

For STAGE 1 or 2, TRAIN contains one 4 KiB block per update. Each block is four 256-position sequences of little-endian uint16 pairs (input ID, next-token label). Use 65535 as the label to ignore prompts and padding. The number of blocks must equal HORIZON. Use a valid input ID even for ignored slots. The GPU checks every block for invalid IDs or empty masks, zeros ignored gradients and divides the loss and gradient by the number of supervised labels. Validation always uses the plain corpus. See [greedy decoding](decode/README.md) for KV-cached inference.

### Predicting code representations

STAGE 3 uses the same supervised batches as STAGE 1 and adds a training-only conditional flow objective. Pass a full parent, use STOP equal to HORIZON (at most 65,536), and set FULL to 0. The exported decoder discards the predictor. This stage currently has no mid-pass resumption.

```sh
"$bin" "$shader" answers.bin val.bin "$steps" "$steps" 0 0 flow.naf 0 final.naf 3 > flow.tsv
```

For each paired window the first supervised input must be the answer delimiter (ID 3). The GPU packs a separate BOS (1) plus code-only view, leaving out ignored labels, EOS (2), the prompt and any code in later windows. Before any update, the parent encodes all these views. The cache stores the mean of the final code states after normalization, RMS-normalized again without learned weights. No gradient flows into the cache. Windows without this boundary or without code still contribute their supervised labels to cross-entropy. Use one contiguous answer per window.

The causal state at the delimiter gives the prompt representation h. Given the cached code vector z, normal noise e and a sampled time t, the auxiliary input is x = (1−t)e + tz. Four learned coefficients per channel predict A·h + B·x + C·t + D. The target velocity is z−e. Each update optimizes mean answer cross-entropy plus 0.1 times the mean squared velocity error across paired examples and channels. The flow gradient enters the decoder before final RMSNorm backward. All 12,288 extra parameters participate in the same clip and AdamW step.

This small coding experiment adapts [D-JEPA's flow-matching alternative](https://arxiv.org/abs/2410.03755) and the [paired-view hypothesis](https://arxiv.org/abs/2610.39302). Text specifications and code can be ambiguous. The two views may leak information about one another. Low feature variance or a predictor that ignores h can undermine this auxiliary task. Measure held-out answers against a matched STAGE 1 control.

### Checkpoints and state

NAFIRE01 starts with the eight-byte magic and little-endian uint64 values for tensor count, completed steps, horizon, full flag, file size, and element count per tensor. The 2,368-byte directory also ends the file. An interrupted write or mismatched layout is rejected. The format has no payload checksum or concurrent-writer protection. Use unique paths and trusted files.

The tensor order is embedding, 32 groups of attention norm, Q, K, V, O, FFN norm, gate, up and down, then final norm. Dense matrices are row-major [output, input]. The payload groups all BF16 tensors first, then each complete FP32 group for full files. The Fire parameter records in memory contain handles to weight, gradient, master, first and second moments, followed by element count, input and output widths. The engine holds these records and per-layer buffers. Engine slots 30–45 are reverse scratch, 60–67 are the embedding and head, 200–246 are kernel state, 270–294 are token state, and 300–303 hold phase boundaries.

## Measure and test

```sh
sh scripts/profile_fire_train.sh train.bin val.bin new-profile
# NumPy is used only for independent test oracles.
export PYTHON=python3
sh fire/train/tests/gemm/test.sh
DENSE_CONTROL=1 sh fire/train/tests/attention/test.sh
sh fire/train/tests/element/run.sh
sh fire/train/tests/optimizer/check.sh
sh fire/train/tests/tokens/check.sh
sh fire/train/tests/targets/check.sh
sh fire/train/tests/flow/test.sh
sh fire/train/tests/checkpoint/run.sh
python3 fire/train/decode/test.py build/decode
```

The sweep runs each policy twice for eight steps from identical initialization. It compares logged losses and norms, pools timings for steps 3–8, and probes the fastest policy with both profilers. Shared loads and temperature affect rankings. Confirm the result with longer runs.

The tab-separated rows contain integers. Timing fields use nanoseconds.

| Row | Fields after the tag |
|---|---|
| targets | Active pairs, mean per-coordinate population variance × 1e9 (STAGE 3 only) |
| model | Training parameters, allocated Metal bytes, policy, horizon, SFT flag, flow flag |
| validation | Step, mean cross-entropy × 1e6, wall time |
| step | Step, rate × 1e9, mean cross-entropy × 1e6, unclipped norm × 1e6, step wall, CPU encode, forward, backward, optimizer, layer 16 attention forward, FFN forward, FFN backward, attention backward, supervised labels, unweighted flow MSE × 1e6, active pairs |
| complete | Processed positions including padding, loop wall including logging, cumulative dispatches, barriers, commits |

GPU timestamps wait for preceding commands but may overlap following work. Their intervals need not cover the step. PROFILE 2 is the cross-check for phase totals. Missing measurements use zero. Step wall starts before sampling and ends after the optimizer fence. It excludes printing, setup, initial and final validation, and checkpoint I/O. Report supervised labels separately from padded positions for SFT.
