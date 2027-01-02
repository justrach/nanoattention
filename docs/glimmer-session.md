# Resident Glimmer generation

Use `--session` when a client makes repeated, sequential requests to the same local model. The process loads the target, optional DFlash2 draft and Metal pipelines once. Both INT4 and INT8 checkpoints work with this interface. To change weights, stop the process and launch a new session.

```sh
build/glimmer/nano-glimmer --model "$MODEL" --draft "$DRAFT" --draft-tree \
  --session --raw --max-ctx 16384 --disable-ane --shaders build/glimmer
```

This mode runs one greedy text request at a time. Omit both draft flags to run the target alone. Add `--prefix-cache DIR` for the same optional disk cache as one-shot generation. Use a private directory and remove it when the session is over. A prompt can leave a cache entry on disk.

With caching enabled, the session checks for an exact prompt hit first. It then tries the previous cached input length and the current chunk boundary, longest first. Each hit must match the configuration and token IDs. For example, extending a cached 7,048-token input to 7,533 tokens can begin at `PREFILL 7048 7533`. Only the remaining 485 tokens need prefill.

## Pipe protocol

Read stdout one newline-terminated record at a time. Send commands on stdin and flush after each line. Stderr carries diagnostics. The following exchange shows the shape of the records, with illustrative token IDs.

```text
← READY
→ GENERATE 3 110,115,120
← PREFILL 0 3
← PREFILL 3 3
← DECODE 1
← DECODE 3
← STATS load_ms=0 prompt_tok=3 gen_tok=3 ...
← GEN_TOKENS 42,43,44
→ QUIT
```

- Wait for `READY` once. Model initialization happens before this record.
- Send `GENERATE`, a positive output limit and one comma-separated list of decimal token IDs. Supply the entire prompt, including any conversation history and special tokens. Each request resets the target and draft positions. Prompt length plus output limit must fit `--max-ctx`.
- `PREFILL done total` counts prompt tokens. A cache hit can skip intermediate counts. `DECODE count` counts committed tokens. Speculative verification can commit several tokens at once. Generation may stop before the limit.
- `STATS` reports per-request measurements. `GEN_TOKENS` ends a successful request. The client decodes these token IDs. An `ERROR` record ends a rejected command. The same process can receive the next command. Unexpected EOF indicates the process has stopped.
- Send `QUIT` or close stdin between requests to unload the model.

## Verification

Run the command below against the built binary and a local checkpoint. It uses synthetic token IDs and a temporary cache. It checks prompt and decode progress, bad input recovery, reuse after a different prompt, clean shutdown and parity with one-shot generation.

```sh
python3 scripts/check_glimmer_session.py --bin build/glimmer/nano-glimmer \
  --model "$MODEL" --draft "$DRAFT" --draft-tree --disable-ane \
  --shaders build/glimmer
```

Add `--check-partial-cache` for a short chain or `--check-session-prefix --max-ctx 8192` for the 7,048-token case. Both check a one-token extension against uncached generation, repeat an exact input and require a cold miss after changing the first token. Add `--check-second-cold` to compare the first extension with an uncached run too.
