# Reusing prompts in a Glimmer batch

Pass `--prefix-cache` a private, writable directory on local storage. The cache stores input token IDs and model state. Use a different directory when replacing model files in place. Remove old entries when they are no longer needed. Keep one writer per directory. There is no automatic eviction.

The input file below contains one comma-separated row of token IDs per prompt. The batch sizes are 2, 4 and 8. This is the static CLI for a known set of prompts. The resident single-prompt protocol is described in [Glimmer sessions](glimmer-session.md).

```sh
cache=$(mktemp -d)
build/glimmer/nano-glimmer --model "$MODEL" --shaders build/glimmer \
  --batch 2 --batch-prompt-tokens prompts.csv --prefix-cache "$cache" \
  --chunk 512 --max-ctx 2048 --max-tokens 24 --no-draft --disable-ane --bench
```

Run again with the same directory. A full hit restores the first generated token and the corresponding global and sliding attention state to the current lane, even if the rows have changed order. The engine skips prompt processing for that lane. A batch with one new row still benefits from all the hits.

If the exact prompt is absent, the engine checks the last whole chunk shorter than the prompt, when rounding down by the specified chunk size produces a nonzero shorter length. For example, a 576-token input with a 512-token chunk can reuse a saved 512-token input. An exact multiple with a miss has no shorter probe. This bounded lookup does not enumerate the directory. Only matching configurations and prompt token IDs are reused. Each new or extended prompt is saved after prefill, before generation can overwrite its ring. Identical prompts are saved once per batch after a successful write.

The header, token IDs and file dimensions are validated. Use only trusted cache files. A missing entry or invalid metadata triggers recomputation. A cache miss still generates normally if the cache cannot be written. Use `PREFIX_CACHE` lines on standard error to distinguish hits, remaining work and successful writes. Full layer statistics require recomputation, so `--dump-layer-stats` bypasses caching.

## Repeat the measurements

Build the baseline and candidate in separate checkouts with `scripts/build_glimmer_fire.sh`. Use a trained Glimmer checkpoint. This command runs the trained benchmark at B=2 and B=4, with each input drawn from source files in this checkout.

```sh
python3 tools/bench_glimmer_batch_cache.py --model "$MODEL" \
  --baseline "$OLD_CHECKOUT/build/glimmer/nano-glimmer" \
  --candidate build/glimmer/nano-glimmer --output /tmp/glimmer-bench --all-partial
```

The runner prints a fresh results directory. Each process has a log. The file `events.jsonl` records individual trials, binary fingerprints, timings and cache events. Only a successful comparison produces `verified.json`. The CLI emits output IDs for the last pass in each process. The runner checks every emitted lane against an uncached control with the same input lengths, order and chunk size.

The first pass pays cache creation costs. Read the process wall times for whole-run comparisons. The warm prompt metric includes loading entries and excludes startup, model loading and cache writes. Requests per second combine prompt processing and decoding. The benchmark reports decoding separately so a faster prefill cannot hide a slower decode.

See the [test plan](glimmer-batch-cache-test-plan.md) for shorter regression checks.
