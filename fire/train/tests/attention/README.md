# Causal attention control

From the nanoattention checkout on an Apple GPU with Metal 4, set
`FIRELANG_ROOT` to a bootstrapped Firelang checkout. The optional `PYTHON`
interpreter must have Python 3.10+ and NumPy.

```sh
export FIRELANG_ROOT=../firelang
for model in 20m 20m-study 3b; do
    FIRE_MODEL=$model DENSE_CONTROL=1 sh fire/train/tests/attention/test.sh
done
```

Fire compiles and runs the production kernels at head dimension 128. The
default 3b configuration has 24 query heads and four KV heads. Both compact
variants use four query heads sharing one KV head. All configurations store
four rows of 256 positions. The 20m-study shader resets RoPE and the causal
mask every eight positions. Its oracle treats the batch as 128 separate
eight-token sequences to detect leakage between adjacent segments.

Python only prepares fixtures and checks the returned tensors. The CPU oracle checks its
gradients by finite differences on a small case, then checks the full GPU
output and all three input gradients. Each batch and head must have relative
L2 error at most 1% against FP32 calculations with BF16 inputs and rounded
RoPE operands. A second comparison models intermediate BF16 rounding.

The three times measure 32 consecutive forward and backward passes each,
including dispatch and final synchronization. They reuse buffers and rotate
Q and K in place on every pass. Only the first untimed pass supplies the
numerical comparison. Run on an idle GPU to limit contention.

`DENSE_CONTROL=1` repeats the same workload after disabling tile skipping
in a temporary copy of the shader. Both versions mask future tokens.
The test compares all four output files byte for byte.
