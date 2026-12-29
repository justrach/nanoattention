# Training with checked Fire graphs

This opt-in experiment trains a causal decoder from random weights on Apple Silicon. It shares [Fire greedy selection](../fire/greedy.fire) with nanoattention. It leaves the released Zig and Swift inference builds unchanged.

## Execution and verification

| Source | What it supplies | What the checker covers |
| --- | --- | --- |
| [graph.fire](graph.fire) | The residual attention and SwiGLU block used for training and cached decode, masked cross-entropy, and optional paired flow loss | Encoded instruction size, valid input register bounds at each node call and program extents |
| [adam.fire](adam.fire) | Bias-corrected AdamW tensor equations and coefficients | Instruction and operand bounds, result registers and exit |
| [schedule.fire](schedule.fire) | Phase clock, warmup and decay, sample offsets and answer masks | Exact phase and mask behavior, legal sample windows, positive bounded rates during training, zero after halt |
| [greedy.fire](../fire/greedy.fire) | Earliest maximum with nonfinite rejection | Checked word accesses. Its partial definition does not prove termination |

The build compiles checked native library objects. Every exported call checks the two-word result ABI. [backend.py](backend.py) lowers the Fire register instructions to MLX operations. [adam.py](adam.py) compiles the elementwise optimizer program once using MLX. The runtime uses MLX-LM for parameter layout, embeddings, normalization, rotary positions, masks, KV caches and attention primitives. Python hosts data loading, iteration, gradient clipping at global norm 1, checkpoint I/O and timing. MLX supplies autodifferentiation and Metal kernels. This is a hybrid training path. The checker does not prove matrix shapes, floating-point results, gradients, compiler correctness, or the runtime. Differential tests exercise those interfaces against independent implementations and mutations.

## Reproduce on macOS arm64

Use Python 3.12, Xcode command-line tools, Git, uv, pkg-config and Z3. From the nanoattention root, set `FIRE` to an absolute path. The commands below pin the tested [Fire revision](https://github.com/justrach/firelang/tree/c2ccff93579ca7d2aaca321d036ab78bea82e6d4).

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r training/requirements.txt
git clone https://github.com/justrach/firelang.git .venv/firelang
git -C .venv/firelang checkout --detach c2ccff93579ca7d2aaca321d036ab78bea82e6d4
export FIRE="$PWD/.venv/firelang/fire"
pkg-config --exists z3
sh training/build.sh
.venv/bin/python -m unittest discover -s training -t . -v
```

The build records source digests, `fire axioms`, `nm -u` and `otool -L` in `training/build/`. Rebuild after editing any Fire source. Each training command creates a fresh output folder. Keep existing runs intact by changing `--name`.

## Scratch run

```sh
.venv/bin/python -m training.corpus
.venv/bin/python -m training.pretrain --steps 64 --width 256 --batch-size 4
.venv/bin/python -m training.sample --checkpoint runs/pretrain --prompt 'Implement add(a, b).'
.venv/bin/python -m training.profile_inference runs/pretrain
```

The corpus command downloads and hashes a pinned [CPython source release](https://www.python.org/downloads/release/python-3142/). It retains the license and file hashes, deduplicates files, fits an 8,192-token byte-level BPE on the training split, and produces little-endian uint16 streams under `runs/corpus/`. To bring your own data, supply `train.bin`, `val.bin` and a matching `models/scratch/tokenizer.json`. The special tokens pad, BOS, EOS and answer have IDs 0 through 3 in that order. Keep the tokenizer alongside the checkpoints.

The default model has 2,994,932,736 parameters, 32 blocks, width 3,072, 24 query heads, four KV heads, a 7,680-wide feed-forward layer and tied embeddings. All parameters train. BF16 computation uses FP32 master weights and moments. The default validation slice has 1,024 targets. A 64-update smoke run exposed the decoder to only 65,536 tokens and used about 53 GiB of peak MLX allocations on a 256 GiB M3 Ultra. Allow additional system headroom. Each exported BF16 decoder occupies about 6 GB. These are inference checkpoints. They omit optimizer state and cannot exactly resume a run. The quick run tests execution and has no claim to coding proficiency.

## Distillation and the flow ablation

Supply `runs/curriculum.jsonl` with one object per line, in training order. Each needs a unique string `id`, nonempty `prompt` and `source` strings, `split` equal to `train`, and boolean `passed` equal to true. Check code externally in an isolated runner first. The loader trusts the verdict and never executes code.

```sh
.venv/bin/python -m training.distill --name sft
.venv/bin/python -m training.distill --name flow --flow
.venv/bin/python -m training.sample --checkpoint runs/flow --interactive
```

Both branches start from the same local BF16 parent with fresh optimizer state. The target mask includes the first answer token and EOS and excludes prompt and padding. The optional loss conditions a training-only head on the last pre-answer state and an interpolation between noise and a frozen representation of the standalone solution. It predicts solution minus noise. The coefficient is 0.1. This adapts [D-JEPA](https://arxiv.org/abs/2410.03755), the [paired views hypothesis](https://arxiv.org/abs/2610.39302) and [LLM-JEPA](https://arxiv.org/abs/2509.14252) to a small experiment. Evaluate on held-out tests before drawing any conclusion from training loss.

The profiler sweeps BF16 and group-64 affine 8-bit and 4-bit weights in memory. It records cold load, steady prompt and decode throughput, first-token latency, KV allocation, peak MLX allocation and per-token samples. Fixed synthetic prompts exclude tokenizer time and early EOS. Test task quality separately. Neither speed nor output equivalence is guaranteed by quantization.
