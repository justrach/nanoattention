# Glimmer CLI batch cache regression

Run on a Metal-capable Mac with local weights. Each call starts a fresh process. The script creates a private temporary cache for each batch width and deletes it on exit. All prompts are synthetic token IDs. It disables ANE and draft decoding and needs no tokenizer or downloads.

```sh
python3 scripts/check_glimmer_batch_cache.py --bin build/glimmer/nano-glimmer \
  --shaders build/glimmer --model "$MODEL"
```

Use `--force-m3` for the small synthetic INT8 checkpoint. Its hidden width of 256 can round differently on small native M4 batches. Select `--batch 2` or `--batch 4` to isolate one width. The default runs both. Every case compares all eight generated IDs per lane with an uncached invocation at the same width, order, prompt lengths and configured chunk size of 64.

| ID | Action | Expected result |
|---|---|---|
| BC-1 | Start empty with lengths 64, 64 at B=2 or 64, 64, 96, 128 at B=4. | No hits. Each prompt gets its own v1 file with matching key, dimensions, length, stored IDs and first generated token. |
| BC-2 | Reverse the lane order. | One full hit per prompt. The correct stream follows each prompt to its new lane. |
| BC-3 | Change only the first ID in one lane. | Only that lane misses and writes a new entry. The original stays usable. |
| BC-4 | Extend the original 64-token prompt to 96 while its peers repeat. Run the extension again. | One partial hit with 32 remaining and full hits elsewhere. The new first token and continuation match cold output. The next run gets all full hits. |
| BC-5 | Damage the magic of one file and change the last stored token of another, retaining names and sizes. Run twice. | Only intact peers hit. The invalid entries are rebuilt and all lanes hit on the next run. |

On `b34473f` both sizes failed BC-1 with zero files. A separate repeat on the same baseline also reported no hits. The check deliberately covers the static `--batch` CLI and per-prompt disk format only.
