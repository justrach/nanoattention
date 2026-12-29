# Two-dimensional speculative decoding on the CPU

This experiment uses a tiny model with a 97-token vocabulary and four
passes through a shared block. It compares speculative generation against
ordinary autoregressive generation on the same model, entirely on the CPU.

From the repository root, use Zig 0.17.0 and the Lean toolchain pinned in
`proofs/lean-toolchain`.

```sh
zig test src/twodsd.zig
zig run -O ReleaseFast src/twodsd_bench.zig -- --tokens 64 --prompt 8 --k 4 --stage stage2b --repeats 7
(cd proofs && lean TwoDsd.lean)
```

The benchmark exits on any difference from greedy autoregressive output.
It writes JSON with the number of loop steps, elapsed time, token sources,
and estimated KV storage. The total prompt and output length must fit in
512 tokens. The block width `--k` ranges from 1 to 16. Set `--causal 0` to
run the simpler noncausal test model.

## How the scheduler works

The scheduler follows the tree stages in
[2DSD by Kim and collaborators](https://github.com/SqueezeAILab/2DSD).
It proposes a block of up to `k` tokens and evaluates candidates at
intermediate loop depths before the final verification pass.

1. Prefill runs all four passes. The target chooses the first output token,
   using its final distribution if sampling is enabled.
2. Stage 1 checks the proposed tokens at the first review depth. A
   disagreement freezes the remaining suffix until verification.
3. Stage 2a can reactivate a frozen branch if a deeper review favors it.
   Stage 2b can also create a separate alternative branch.
4. The final loop verifies the candidates. Greedy decoding follows the
   target's top token. Sampling uses rejection with a residual distribution.

The benchmark uses an oracle continuation when `k > 1`. A separate unit
test exercises the history drafter in `src/speculative.zig`. The
`k = 1` Markov test checks sampling against a five-state distribution.

## Limits

The last-loop KV experiment estimates storage. Each in-flight window must
hold at least `R × k` tokens for `R` passes per token. The Lean file checks
this condition, the KV accounting, greedy prefix acceptance, and the
integer rejection inequality.

Flint and LFM use distinct layers. Inkling 2 Mini repeats its core but runs
each token's passes sequentially. Overlapping decoding there would require
a different GPU schedule, KV layout, and rollback mechanism. This experiment
is separate from the shipping CLI and uses no checkpoints or Metal kernels.

See [CPU benchmark results](../benchmarks/twodsd.md).
