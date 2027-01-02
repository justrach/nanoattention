# Glimmer CLI batch cache regression

Run on a Metal-capable Mac with local weights. Each call starts a fresh process. Each group of checks uses a private temporary cache that the script deletes on exit. All prompts are synthetic token IDs. The script disables ANE and draft decoding and needs no tokenizer or downloads.

```sh
python3 scripts/check_glimmer_batch_cache.py --bin build/glimmer/nano-glimmer \
  --shaders build/glimmer --model "$MODEL"
```

Use `--force-m3 --check-native-identity` for the small synthetic INT8 checkpoint on M4 Pro. Its hidden width of 256 can round differently on small native M4 batches. BC-9 explicitly omits `--force-m3` and checks cache identity only. Select `--batch 2` or `--batch 4` to isolate one width. The default runs both. BC-1 through BC-5 compare all eight generated IDs per lane with an uncached invocation at the same width, order, prompt lengths and configured chunk size of 64.

| ID | Action | Expected result |
|---|---|---|
| BC-1 | Start empty with lengths 64, 64 at B=2 or 64, 64, 96, 128 at B=4. | No hits. Each prompt gets its own v1 file with matching key, dimensions, length, stored IDs and first generated token. |
| BC-2 | Reverse the lane order. | One full hit per prompt. The correct stream follows each prompt to its new lane. |
| BC-3 | Change only the first ID in one lane. | Only that lane misses and writes a new entry. The original stays usable. |
| BC-4 | Extend the original 64-token prompt to 96 while its peers repeat. Run the extension again. | One partial hit with 32 remaining and full hits elsewhere. The new first token and continuation match cold output. The next run gets all full hits. |
| BC-5 | Damage the magic of one file and change the last stored token of another, retaining names and sizes. Run twice. | Only intact peers hit. The invalid entries are rebuilt and all lanes hit on the next run. |
| BC-6 | Set byte 72 of the second prompt's v1 header to 2, an invalid `hasDraft` value. | Only that prompt misses. Its header is repaired and all streams match the cold run. |
| BC-7 | Repeat one prompt across all lanes of a cold batch, then repeat the batch. | One successful save is reported. Every lane hits on the repeat and produces the same tokens. |
| BC-8 | Prime the cache, then request `--dump-layer-stats` for the same batch. | Every target layer counts every prefill row, with zero cache hits. |
| BC-9 | With `--check-native-identity`, save a prompt in scalar mode and put it in lane 1 of a native batch with the same GPU-only flags. | Exactly one full hit. The scalar file remains untouched and each prompt has one cache key. |

## Reproduction

On `b34473f` both sizes failed BC-1 with zero files. A separate repeat on the same baseline also reported no hits.

On `5ac422b` the 14 original checks passed. The four new cases each failed at both batch widths on an M4 Pro with the synthetic INT8 checkpoint.

| Case | Observed before the fix |
|---|---|
| BC-6 | All lanes hit, including the file with the invalid draft flag. |
| BC-7 | Two or four successful writes to the same key, each 3,408,256 bytes. |
| BC-8 | Zero prefill rows per layer. The inputs contained 128 rows at B=2 and 352 at B=4. |
| BC-9 | No full hit at either width. The two-prompt batch left three files after scalar priming. |

## Mutation pass

Three tried, three killed, zero surviving. Each change was compiled separately against `5ac422b`. The original production files were restored byte for byte. Both widths caught each change using the synthetic checkpoint and `--force-m3`.

| Change | Detection |
|---|---|
| Restore all global KV into lane 0. | BC-2 produced different tokens in lane 0 at B=2 and lane 3 at B=4. |
| Save every sliding KV ring from lane 0. | BC-2 produced different tokens in lane 0 at both widths. |
| Skip the stored token ID comparison. | BC-5 reported an extra full hit for the 64-token prompt at both widths. |

These checks cover the static CLI and the per-prompt disk format. The synthetic runs did not exercise trained weights, live draft generation or long prompts that wrap a KV ring.

## Retest

After the fixes in `11b1ccc`, the 22 checks passed on M4 Pro with the small INT8 checkpoint, including both native cross-mode identity checks. A supplementary run restored the two fragments of a 4,097-token sliding ring into a reordered batch. An eight-lane run mixed three partial hits, three full hits and two identical new prompts. Both matched uncached output.

A separate check on the trained Glimmer INT4 target and INT4 assistant filled two 512-token prompts, then switched their lane order in a fresh process. Both were full hits. All 12 generated IDs per lane matched the corresponding uncached result. The trained performance comparison in the PR uses the target alone. See [batch cache usage and benchmark commands](glimmer-batch-cache.md).
