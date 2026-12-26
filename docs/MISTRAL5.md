# Mistral 5 (`NemoChonk-Nano-95B`) in `src/mega/`

`src/mega/` supports `mistral_large5` (`NemoChonk-Nano-95B-A7B-Preview`, including quantized `oQ4e-mtp` checkpoints) with zero-copy safetensors loading, automatic Metal 3 / MSL 4.0 / MSL 4.1 fallback, BF16 DSA long-context KV cache, Lightning MTP speculative decoding, and Tekken v15 tokenization.

This extends the `src/mega/` megakernel engine and leaves `fire/` and `src/nemochonk/` untouched.

## Quickstart

Build the CLI:

```sh
zig build nano -Doptimize=ReleaseFast
```

Run or chat (`--knobs nemo-oq4e` is the default preset for `mistral_large5`):

```sh
./zig-out/bin/nano run /path/to/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp \
  --knobs nemo-oq4e --effort high "Write an LRU cache in Python"

./zig-out/bin/nano run /path/to/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp \
  --knobs nemo-oq4e --mtp "Write an LRU cache in Python"

./zig-out/bin/nano chat /path/to/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp --mtp
```

Key flags:
- `--knobs nemo-oq4e`: enables W8A8/BF16/MXFP4 NAX prefill, fused GDP WY8, BF16 DSA cache, and zero-copy Q8 kernels (use `--knobs nemo` for unquantized checkpoints).
- `--mtp`: enables 1-layer Lightning MTP with FR-Spec draft vocabulary (`--mtp-draft-vocab`, default `65536`), adaptive depth (`--mtp-depth`), single-CB GPU draft, 16-row verify, and O(1) suffix-automaton copy drafting (`--no-context-copy` disables copy).
- `--effort low|high|max`: sets Mistral 5 `reasoning_effort` in the chat template (default `high` when thinking is enabled, `low` with `--no-think`).

## OpenAI-Compatible Serving & Cartridges

`tools/nemo_adapter.py` wraps `./nano session` with Tekken v15 `[THINK]`/`[/THINK]` and `[TOOL_CALLS]`/`[ARGS]` parsing (`tools/nemo_tool_protocol.py`), reasoning-effort normalization, and persistent prefix caching:

```sh
python3 tools/nemo_adapter.py /path/to/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp \
  --mtp --context 32768 --cache-dir /path/to/cache --port 8080
```

- `NANOKV01 v2` cartridges store mixed BF16 + FP32 persistent states (backwards-compatible with `v1` pure-FP32 cartridges).
- `NANOMTP1` sidecars (`.mtp`) cache MTP hidden/KV state alongside `NANOKV01` files without colliding with DFlash2 `.df2` sidecars.

## Helper Tools

- `tools/pad_safetensors_align.py`: checks and optionally pads safetensors headers to 128-byte alignment for zero-copy Q8 loads (refuses symlinks on `--apply` unless `--follow-symlinks` is passed).
- `tools/check_nemo_niah.py`: multi-position needle-in-a-haystack and cartridge parity verifier (`--model`, `--check-cartridge`, `--self-test`).
- `tools/check_nemo_ref.py`: reference MXFP4 / golden-fixture dumper (`--model`, optional `--omlx-root` or `OMLX_ROOT` env var for MLX reference comparison).

## Metal Backend & Fallback

`src/metal.m` selects the highest supported Metal/MSL path automatically:
- **macOS 27+ on Apple10 (M5):** MSL 4.1 (`NANO_METAL4=msl4` forces MSL 4.0) with W8A8 INT8 linear NAX, zero-TG direct-CT MXFP4 `w1`, native `fp4_e2m1` + `ue8m0` grouped MoE `w2` NAX (`BM <= 32`, 16B-aligned experts), 1-wave WY8 GDP, and BF16 DSA NAX.
- **macOS 26 / non-FP4 MPP:** MSL 4.0 zero-TG MXFP4 fallback (verified with `NANO_METAL4=msl4`).
- **M1–M4 / Metal 3 (`NANO_METAL4=0 NANO_NEMO_MPP=0`):** pure MSL 3 kernels with zero MPP or Metal 4 dependency.

## Memory & Formal Proofs

- **BF16 DSA KV cache:** `10 KiB/tok` (`10 GiB` at `1M` context on Nemo 95B).
- **Lean 4.35 proofs (`proofs/Nemo.lean`):** 47 theorems covering GDP ring/snapshot bounds, BF16 radix ordering, E8M0 scale guards, MoE tile bounds, MTP hysteresis, and W8A8 INT8 centering (zero `sorry`, standard axioms only).

## M5 Ultra Measurements (`oQ4e-mtp`, `ReleaseFast`, `--knobs nemo-oq4e`)

| Workload | Throughput | Notes |
| --- | ---: | --- |
| Prefill `T=512` | `4,059–4,066 tok/s` | MSL 4.1 FP4 `w2` (`ck=3596`) |
| Prefill `T=1024` | `5,082 tok/s` | `ck=2950` |
| Prefill `T=2048` | `5,600 tok/s` | `ck=3387` |
| Prefill `T=8192` (`ctx=16384`) | `5,653–5,657 tok/s` | `ck=2190` |
| Decode raw 1:1 (`T=64`) | `122.7–123.1 tok/s` | 556 dispatches |
| Decode MTP prose (`d=1`/`d=2`) | `143.4–152.2 tok/s` | `draft_vocab=65536`, exact greedy |
| Decode MTP code (`auto`) | `190.3 tok/s` | `2.42 tok/step`, exact greedy |
| Decode MTP copy-heavy (`auto`) | `221.1–234.1 tok/s` | exact greedy |

`T=512` logit parity vs `mxfp4_fused=false` reference (262,144 logits): `max_abs=0.31915`, `mean_abs=0.038786`, `corr=0.99974385`, `top5_eq=True`.
