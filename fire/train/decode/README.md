# Native greedy decoding for the 20M and 3B trainers

From the nanoattention root, point `FIRELANG_ROOT` to a bootstrapped Firelang checkout. Use the same Metal 4 toolchain and `FIRE_MODEL` setting as the trainer. For the six-layer 20M decoder, run

```sh
export FIRE_MODEL=20m
sh scripts/build_fire_decode.sh
python3 fire/train/decode/test.py build/decode-20m
build/decode-20m/fire-decode build/decode-20m/decode.metal weights.naf prompts.bin 128 > completions.tsv
```

For the default 32-layer 3B decoder, run

```sh
export FIRE_MODEL=3b
sh scripts/build_fire_decode.sh
python3 fire/train/decode/test.py build/decode
build/decode/fire-decode build/decode/decode.metal weights.naf prompts.bin 128 > completions.tsv
```

The executable accepts full or weights-only NAFIRE01 checkpoints of the selected size. It checks the tensor directory, length and footer, then binds the original file to Metal. The file must stay unchanged until the process exits. Only the leading BF16 weights are read by the kernels. For full checkpoints the mapping covers the FP32 optimizer state too, so the reported buffer allocation can exceed physical residency.

| Build | Tensors | Channels | Query / KV heads | Cache |
|---|---:|---:|---:|---:|
| 20M | 56 | 512 | 4 / 1 | 48 MiB |
| 3B | 290 | 3,072 | 24 / 4 | 1 GiB |

The prompt file contains 16,416 little-endian unsigned 32-bit integers.

1. Write 32 lengths. Use zero for inactive lanes.
2. Write 32 rows of 512 IDs each, starting each prompt at column zero and padding the rest with zeros. For a coding prompt, include BOS, prompt IDs and the answer delimiter from the matching tokenizer.

All IDs must be below 8192. Supply at least one active lane and a positive generation budget. Each prompt plus the budget must fit in 512 positions. This cache size exceeds the 256-token training windows. Accuracy at longer positions requires separate evaluation.

The decoder processes one position per lane per pass. It aligns the last prompt position across the batch while indexing the KV cache and applying RoPE at each row's own positions. Every output row starts with `completion`, its zero-based lane number and generated IDs. The first EOS (2) is included when present. Execution runs to the requested budget even when a row finishes earlier.

The final tab-separated row contains `profile`, active lanes, prompt tokens, reported generated tokens, longest prompt, elapsed nanoseconds, Metal buffer bytes, prefill nanoseconds and decode nanoseconds. Prefill includes the first generated token per active lane. Timings bracket Fire dispatch and GPU completion. Startup, checkpoint validation and printing are excluded. Page faults during computation are included. For aggregate useful throughput, count actual generated tokens across the batch.

```sh
awk '$1 == "profile" {
  printf "Overall %.2f generated tokens/s\n", $4 * 1e9 / $6
  if ($9 > 0 && $4 > $2)
    printf "After prefill %.2f generated tokens/s\n", ($4 - $2) * 1e9 / $9
}' completions.tsv
```

The GPU sums eight FP32 partial products per projection and rounds activations to BF16. This and the incremental attention reduction order can change logits compared with the trainer. Ties select the lowest ID. The sparse test uses a full-size file with holes to exercise cached history, grouped queries, tied logits, unequal lengths, EOS and invalid inputs. It needs a filesystem that supports sparse files. Python only constructs the fixture and checks results. Fire checks host code contracts. Shader arithmetic, runtime services and hardware remain trusted. See the generated `axioms.txt`, `imports.txt` and `links.txt` in the build directory for the external dependencies.

## Optional comparison with full-sequence training

Build both programs with the default output directories, then run the following with the same checkpoint and prompt file.

```sh
sh scripts/build_fire_train.sh
python3 fire/train/decode/compare.py weights.naf prompts.bin
```

To reuse existing decoder output, append `--replay completions.tsv` from exactly those inputs and a budget of at least two. The test packs up to four prompts of length 1–255 and appends each decoder's first prediction. One checked training forward pass produces BF16 logits at both decision positions. The test compares greedy IDs, stopping at EOS, and exits nonzero on disagreement. The second position is conditioned on the decoder's first ID even if the two implementations diverged. The temporary trainer omits FP32 gradient, master and moment allocations and restores only the BF16 parameter group.

## Evaluate answer cross-entropy

After building the trainer, supply packed SFT batches and one or more checkpoints. No decoder build is needed for this command. To evaluate the segmented 20M study, build and evaluate with `FIRE_MODEL=20m-study`. This evaluation uses the trainer's eight-position segments. Greedy decoding and the comparison above support the regular 20M and 3B contexts only.

```sh
python3 -B fire/train/decode/evaluate.py dev-answers.bin first.naf second.naf
```

Each 4,096-byte batch contains 1,024 little-endian pairs of unsigned 16-bit input and target IDs. Target 65535 masks a position. Every batch must contain at least one unmasked target. Use the same examples, tokenization and masking for all compared checkpoints. Include only development examples when choosing a checkpoint.

The evaluator loads the BF16 decoder weights and executes the training forward pass in file order. It reads only the supervised count and mean loss from each completed batch. Fire weights the batch means by supervised token count before summation. The trainer reports each mean rounded to the nearest millionth of a nat. The Python launcher emits one JSON object per checkpoint with the batch count, total answer tokens and weighted mean `ce` in nats per supervised token. There is no backward pass, parameter update or auxiliary flow loss. Track execution success separately from this teacher-forced prediction metric.
