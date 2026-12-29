# Absorbing mask test

From the workspace that contains the Fire compiler and nanoattention, run

```sh
FIRELANG_ROOT="$PWD/.tools/train-firelang" PYTHON="$PWD/.venv/bin/python" \
  sh nanoattention/fire/discrete/tests/mask.sh
```

The script builds a Fire harness in a temporary directory, dispatches the production Metal kernels, and compares their outputs with a NumPy implementation. It needs a Metal device with BF16 support and 32-lane SIMD groups. No checkpoint or dataset is needed.

Each training row has 64 slots, including EOS and PAD. A step and row determine a uniform integer time from 1 to 16. Each slot is independently replaced by MASK at rate `time / 16`. Sampling starts with all slots masked. The features use the observed mask count divided by four as the time coordinate, so partially corrupted training rows need no extra time labels. In sampling, that coordinate decreases by one each step.

The sampler selects one candidate at each remaining slot. At temperature zero the candidate is the legal argmax. At positive temperature the sampler adds Gumbel noise scaled by the temperature before taking the argmax. It ranks slots by each chosen token's original log probability over legal IDs. Exact ties favor the lower ID and then the earlier slot. Revealing the four most confident slots per row is a decoding heuristic. Previously revealed tokens stay fixed.

Training mode `4 + step` drops an entire conditioning row with probability 1/8. For the other rows it drops each prompt and latent feature with probability 1/2 and doubles retained values. All 64 slots in a row share the same feature mask. The oracle checks every BF16 value at steps 0 and 1, then replays step 0 on the same token state to verify reproducibility. Both steps include fully dropped rows and partial dropout in each half of the remaining rows.

The fixture checks 32 corruption batches, nine full feature tensors (four ablations, three training passes, fully masked and fully visible), and five complete 16-step trajectories. It exercises ties, shifts of the logits that preserve probabilities, repeated and changed seeds, and legal vocabulary sizes of 37 and 1024. MASK and unused classes have deliberately high logits. The test checks discrete outputs exactly and allows BF16 rounding plus trigonometric error in the time features. The logits are fixed across steps, so this test measures kernel correctness only.
