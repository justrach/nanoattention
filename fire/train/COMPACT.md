# A 19,929,600-parameter Fire decoder

Use `FIRE_MODEL=20m` to train on ordinary 256-token sequences or `FIRE_MODEL=20m-study` for independent eight-token questions. Both have six layers, width 512, four query heads, one KV head, head width 128, SwiGLU width 1,280 and an 8,192-entry tied embedding. Each step processes 4 × 256 positions. The 3B build is still the default. Build and run from the repository root on a Metal 4 Mac with a bootstrapped Firelang checkout.

```sh
export FIRELANG_ROOT=/path/to/firelang
FIRE_MODEL=20m sh scripts/build_fire_train.sh
FIRE_MODEL=20m sh scripts/build_fire_decode.sh
FIRE_MODEL=20m-study sh scripts/build_fire_train.sh
python3 fire/train/tests/fit/check.py
```

Use the shader in the same directory as each executable. Fire checks the shader variant at startup. The study shader resets position and restricts causal attention to each eight-token segment, so neither inputs nor gradients cross problem boundaries. Use the study binary for all its evaluations. Checkpoint shape validation distinguishes widths but cannot tell the two attention masks apart.

## Test delayed generalization

[Grokking](https://arxiv.org/abs/2201.02177) refers to a late improvement in generalization after training examples have been memorized. The included generator uses only the Python standard library. It produces the tokens for `(a+b)%67<answer>` and supervises one label at the final position. The label is never an input. Each split contains 17 examples of each possible sum. Both orientations of an unordered pair stay in one split. The reverse files swap operands, including diagonals that remain unchanged.

```sh
python3 fire/train/tests/fit/modular.py study
bin=build/train-20m-study
"$bin/fire-fit" "$bin/train.metal" study/train.bin study/train.bin study/dev.bin 12000 12000 0 500000 1000 100 model.naf > curve.tsv
"$bin/fire-fit" "$bin/train.metal" model.naf study/train-reversed.bin study/dev-reversed.bin
"$bin/fire-fit" "$bin/train.metal" study/random.bin study/random.bin study/dev.bin 12000 12000 0 500000 1000 100 control.naf > control.tsv
```

The control shuffles training labels once, preserving the prompts and label histogram. It evaluates the original held-out rule. The study cycles nine batches in order, warms up over 100 updates and holds the rate constant. This is a controlled supervised task. It does not measure free-form program generation.

To check sensitivity to the data split, repeat the study from the same initial weights with different training pairs, operand orientations and row order. For example, use `python3 fire/train/tests/fit/modular.py replicate --seed 97` and rerun the two real-label commands using the files in `replicate/` and fresh output paths. The seed affects the dataset only. Report the full curve, since perfect held-out accuracy can be temporary. The original and reversed train and held-out files collectively cover all 4,489 ordered pairs, counting each diagonal once.

## Packed training

```text
fire-fit SHADER TRAIN PROBE HELDOUT STOP HORIZON POLICY PEAK_NANO WD_MILLI EVERY OUT [INPUT [RESET]]
fire-fit SHADER CHECKPOINT PROBE HELDOUT
```

Every data file is an integral number of 4 KiB batches in [the masked answer format](README.md). A training example is one uint16 little-endian input and one uint16 target per position. Mask unsupervised targets with 65535. Each batch must have at least one valid label. The ordinary 20M and 3B variants visit each packed batch once, in file order, and use the warmup and decay schedule. Set HORIZON equal to file size divided by 4096. Shuffle the sequence windows before packing. For continuous code, shift targets by one token and pad the final sequence and batch. Reserve separate sequences for validation.

STOP is the absolute update to reach. PEAK_NANO 600000 means a learning rate of 0.0006. WD_MILLI 100 means AdamW weight decay of 0.1. POLICY is the matrix kernel choice from the main guide. OUT must be a fresh path. INPUT resumes a full checkpoint with the same horizon. To start a new optimizer and schedule from a full parent's weights, append 1 for RESET. Keep all data, optimizer settings and build options unchanged for exact resumption. Run the second command to evaluate either a full or a BF16-only checkpoint without updating it.

The `probe` and `heldout` rows contain the completed step, supervised count, correct top-1 count over 8,192 logits and total cross-entropy in millionths of a nat. Evaluation-only reports step zero. Divide the last field by the count and by one million. Batch means are rounded to the nearest millionth before aggregation. Evaluate at initialization, each EVERY steps and at the final step. The `step` fields follow the main guide. Timings exclude evaluation and checkpoint writes.

For answer-only tuning or paired flow, use `build/train-20m/fire-train` with the flags in [the training guide](README.md). Its default peak rates are 0.0006 for pretraining and 0.0001 for tuning. A compact full checkpoint occupies 279,015,392 bytes. A weights-only checkpoint occupies 39,860,192 bytes. See [generation](decode/README.md) for inference.
