# A 19.9M diffusion JEPA in Fire

This experiment learns to predict one vector from another view of the same example. There is no attention mechanism, Transformer block, vocabulary projection, next-token objective, or pretrained network. The output is a vector. To perform retrieval, rank a supplied bank of candidates by cosine similarity to the output. This program does not generate source text.

The inputs are paired 8,192-dimensional feature rows. Both views use the same MLP shape. The online encoder has an 8,192 → 2,048 projection, SiLU, a 2,048 → 512 projection, then LayerNorm without learned affine coefficients. An exponential moving average of its weights encodes the target, with momentum 0.995 and no reverse pass. The learned denoiser concatenates the 512-dimensional context, noisy target and sinusoidal time features. Its two matrices map 1,536 → 1,024 → 512 with SiLU between them. The optimizer updates 19,922,944 weights. An additional 17,825,792 weights track the encoder moving average.

The [discrete decoder](../discrete/README.md) uses a separate compact conditioner build. That build emits paired prompt and predicted solution vectors for generation. The architecture and checkpoint sizes on this page describe the default retrieval build.

## Objective and sampling

The [Fire graph](graph.fire) drives [cosine diffusion](diffusion.metal). On each update draw a step t from 1 through 8 per example. With angle tπ/16, multiply the clean target by the cosine and independent Gaussian noise by the sine, then add them. Step 8 uses pure noise. The only loss is mean squared error against the corresponding velocity, cosine times noise minus sine times target. Only the online encoder and denoiser receive gradients.

[DDIM](https://arxiv.org/abs/2010.02502) sampling starts with fresh Gaussian noise at step 8. Each reverse step replaces the current latent by cos(π/16) times that latent minus sin(π/16) times the predicted velocity. The denoiser stays active for all eight steps. The runtime does not encode the candidates until the sampled vector is complete. Zero conditioning removes the prompt embedding and preserves the noise seed.

The optional `train-anchor` variant adds a fixed feature projection to each encoder output after LayerNorm. The [projection](element.metal) folds 16 slices with deterministic signs then uses a 512-wide unscaled Walsh–Hadamard transform. This adds no parameters. For the first 67 one-hot inputs it gives orthogonal vectors. General inputs can collide. It keeps a direct feature signal when the moving-average encoder collapses. The fixed term contributes no parameter gradients.

## Build and run

Use a bootstrapped Firelang compiler and Xcode's Metal 4 toolchain on Apple Silicon. Run from the repository root. The build reuses the checked runtime, dense matrix kernels and AdamW from the training branch. It compiles only the required Fire fragments and links system frameworks. The shader numerical checks complement the host contracts.

```sh
export FIRELANG_ROOT=/path/to/firelang
sh scripts/build_fire_jepa.sh
python3 -B fire/jepa/tests/check.py
sh fire/jepa/tests/element.sh
sh fire/jepa/tests/diffusion.sh
```

The integration test uses generated features. The two GPU differential tests use NumPy as an independent oracle. Set PYTHON to the interpreter with NumPy installed.

```text
fire-jepa SHADER train DATA N STEPS LR_NANO WD_MILLI OUT...
fire-jepa SHADER train-anchor DATA N STEPS LR_NANO WD_MILLI OUT...
fire-jepa SHADER sample DATA WEIGHTS SEED ZERO OUT...
```

Supply one or more fresh output paths, separated by spaces. Training saves evenly spaced inference snapshots. STEPS must be a multiple of the number of output paths. LR_NANO 500000 gives a peak learning rate of 0.0005. WD_MILLI 100 gives weight decay 0.1. The trainer warms up over the first tenth of the run, decays linearly, clips by global norm, and uses FP32 AdamW with BF16 compute weights. It cycles blocks in file order. Shuffle or otherwise order the input before starting. The zero flag is 0 for normal sampling or 1 for the prompt ablation.

```sh
b=build/jepa
"$b/fire-jepa" "$b/jepa.metal" train-anchor train.bin 118 1000 500000 100 model.naf
"$b/fire-jepa" "$b/jepa.metal" sample test.bin model.naf 43 0 embeddings.bin
```

Each block contains a row-major 128 × 8,192 BF16 input matrix followed by a target matrix of the same size, 4,194,304 bytes total. Pad the final block with zeros and supply the true training row count N. Use unit-length features. Each output block contains the sampled and target matrices in that order, each 128 × 512 BF16 (262,144 bytes together). Ignore padding when scoring. Sampling requires one output path per block. SEED is a uint32 incremented for each block.

Snapshots hold six row-major [output,input] BF16 matrices in order, the two online matrices, two denoiser matrices, then two moving-average matrices. The ordinary variant uses 75,497,472 bytes. The fixed projection variant prepends a little-endian uint64 tag of 1380275012. The reader identifies the variant by length and checks the extended tag. The format assumes trusted files and has no payload checksum or optimizer state. Use the same feature map for scoring.

The jepa row logs trainable parameter count and Metal allocation. Step columns are update, rate in nanounits, velocity MSE in millionths, gradient norm in millionths, elapsed nanoseconds and active examples. The timer includes upload and GPU completion, excluding checkpoint writes. The sample row gives block index and nanoseconds for prompt encoding and eight denoising steps, excluding candidate encoding, ranking, startup and I/O.

## Scope

[D-JEPA](https://arxiv.org/abs/2410.03755) connects joint embeddings and denoising in vision. [LLM-JEPA](https://arxiv.org/abs/2509.14252) explores paired text and code. [DiffuRec](https://arxiv.org/abs/2304.00686) uses diffusion to predict representations for ranking. This experiment adapts those ideas to small MLPs. The tests establish data isolation and kernel behavior. The method carries no guarantee of generalization.
