# Masked discrete loss

From the nanoattention root, point `FIRELANG_ROOT` to a bootstrapped Firelang
checkout and `PYTHON` to an interpreter with NumPy. Run the isolated GPU test.

```sh
sh fire/discrete/tests/loss.sh
```

The Fire fixture compiles and dispatches the three kernels in `loss.metal`.
All use 256 threads per group and one barrier between dependent dispatches.
Bind the active vocabulary size V (3 to 1024 inclusive) at parameter 0
before counting. The buffers in each row start at Metal slot 0.

| Kernel | Groups | Buffers in order |
| --- | ---: | --- |
| `d_count` | 1 | gold, state, normalizer |
| `d_loss` | 1024 | logits, gold, state, gradient, stats, normalizer |
| `d_reduce` | 1 | stats, metrics |

Gold and state are 1024 uint16 IDs. Logits and gradients are row-major BF16
arrays of shape [1024,1024]. A position contributes only if its state is 0.
The softmax omits ID 0 and IDs at or above V. PAD (1) has weight 0.04,
including when every masked position is PAD. EOS (2) and all other gold
IDs have weight 1. The float32 normalizer is the sum of masked weights.
Loss and gradient both divide by this value.

Each float32 stats row holds normalized loss contribution, hit flag, scored
flag and error flag. The four uint32 metrics give batch CE in millionths,
hits, scored positions and error flag. Accuracy excludes visible positions
and PAD targets. Ties choose the lowest eligible ID. Invalid IDs, a missing
mask, nonfinite logits in any column and unrepresentable aggregate losses
produce `[0xffffffff, 0, 0, 1]`. Discard the batch on error. In particular a
nonfinite row can leave valid gradients in other rows.

The float64 reference checks all gradients and per-position statistics
for full and partial vocabularies, mixed masking, all PAD and one EOS.
Tests include logits of ±1000, oversized excluded logits, tied maxima,
and invalid token, vocabulary, NaN, infinity and empty-mask cases.
