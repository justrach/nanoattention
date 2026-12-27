# Add Mindfall MongrelKV (`MKKV` v1/v2 + `MHSP` v1/v2) Support to NanoAttention

## Summary

Adds opt-in, fail-closed Mindfall **MongrelKV** precomputed KV and hybrid-state hydration to NanoAttention across its megakernel engine (`exec.Engine`), JSONL session server (`nano session`), CLI (`nano run`, `nano chat`, `nano generate`, `nano eval`), Zig application API (`nano.Model`), and C ABI (`include/nano.h`, `libnano.a`).

All binary wire decoding, CRC32/SHA-256/HMAC-SHA256 verification, FP64-accumulated RoPE rebasing, and confined POSIX file loading consume the canonical single-header C11 library (`mongrelkv.h`) directly through Zig `b.addTranslateC` and a 3-line C11 compilation unit (`lib/mongrelkv_impl.c`) — **zero duplicated wire codec code**.

## Architecture & Changes

- **Build & C11 Bridge (`build.zig`, `lib/mongrelkv_impl.c`)**:
  - Configurable `-Dmongrelkv-c-dir=<path>` build option (fallback: `MONGRELKV_C_DIR` env var, then portable relative `../mongrelkv/c`).
  - Wired into both Linux CUDA (`nano`, `libnano.a`, `test-mongrelkv-gpu`) and Apple Silicon macOS/iOS Metal (`nano`, `libnano.a`, `nano` module, `test-mongrelkv-gpu`) build graphs, plus a cross-platform `zig build test-mongrelkv` CPU conformance suite.
- **Fail-Closed Security & Codec SDK (`src/mongrelkv/{security,page,request,host,root,conformance_test}.zig`)**:
  - Disabled by default (`--enable-mongrel-kv-dir` allowlist required for disk pages; `--enable-mongrel-kv-inline` required for base64 inline payloads; zero overhead on standard paths).
  - POSIX confined loader (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, component-wise symlink/FIFO/traversal rejection, 256 MiB page / `.raw` ceiling, 4 MiB manifest ceiling).
  - HMAC key file loader (`readHmacKeyFile` with `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, `S_ISREG`, current UID, mode `0600`).
  - Closed companion manifest schema rejecting unknown keys, unsigned top-level aliases, duplicate JSON keys, unsigned client manifests, `enable_thinking: true`, non-boolean `is_oscar_rv_folded`, and missing `.raw` `content_hash`/`checksum` page binding when HMAC is enabled.
  - Mandatory `system_prompt_sha256` binding against the effective system prompt (failing closed on raw prompts without a system boundary), trusted model-directory `mindfall_base_fingerprint.json` (`vo_basis_sha256` + `is_oscar_rv_folded`) verification, and hybrid `captured_token_origin == 0` + `SHA256(le32(tok_hist)) == envelope.prefix_token_sha256` provenance checks.
  - Normative `spec/SECURITY.md` §5 binary isolation salt transcript (`mongrelkv:<sha256>`, rejecting NUL in `tenant_id`) and `"mongrelkv:"` -> `"standard:mongrelkv:"` standard salt escaping.
- **IR Geometry & Two-Phase Atomic GPU Hydration (`src/mega/mongrelkv_hydrate.zig`, `src/mega/exec.zig`)**:
  - Derives exact `ModelGeometry` directly from `ir.Program`:
    - Pure attention models (`nanbeige` looped transformer): native `MKKV` v1/v2 hydration + FP64 RoPE rebasing (`delta_pos = pos_offset - captured_token_origin`, verifying standard RoPE frequency tables and rejecting post-RoPE K-norm or non-standard scaling tables) + prefill of `prefix_tokens[0..pos_offset)`. Enforces 100% global-layer coverage and all-or-zero SWA coverage (rejecting duplicate layer IDs and partial coverage), and fails closed with `error.UnsupportedArchitecture` on sparse unpopulated-SWA pages because NanoAttention's CUDA/Metal attention kernels currently evaluate every `t in [start, position]` without an unpopulated-SWA skip-range mask.
    - Qwen4 hybrid (`qwen4_moe` / `qwen4_moe_text`): native `MHSP` v1/v2 hydration on both CUDA (`qwen4_cuda`: `k`/`v` in `f32`/`bf16`, GDN `conv` ring + `rec` in `f32`/`f16`, PLE `ple_conv` dilated ring + `.ple_gather_cuda` `tok_ring`, QSA `qsa_layers` FP16 `raw_k`/`pooled_k`) and Metal (`qwen4_moe`: `k`/`v`, GDN `conv`/`rec`, PLE `ple_conv`/`ple_tok_hist`, QSA `idx_raw_k`/`idx_blk_k`). Fails closed if `c.src >= conv_taps_by_state.len` or multi-PLE.
    - All other architectures (`lfm3`, `lfm2`, `qwen3_5`, `inkling2_loop`) and all `CHSP` pages fail closed with `error.UnsupportedArchitecture`.
  - Two-phase atomic commit & preflight: all callers (`session.zig`, `cli.zig`, `main.zig`, `api.zig`) preflight vocab bounds and total context budget BEFORE `hydrateEngine` mutates live GPU state; `hydrateEngine` verifies TOCTOU digest (`verifyStagedIntegrity`), rejects `slots != 1`, unsupported quantized KV/GDN dtypes (`kv_dtype > 1` / `gdn_dtype > 1`), and multimodal inputs; stages all host upload buffers in an arena before mutating any live GPU buffer; commits atomically and calls `syncDerivedCaches(hydrated_end)`.
  - Cross-turn & engine isolation (`SessionIsolation` + `exec.Engine.mongrel_kv_isolated` & `mongrel_kv_salt`, cleared on `reset()`): blocks standard turns from continuing on top of MongrelKV-isolated state without `reset: true`, enforces cross-tenant `cache_salt` match across standard turns, escapes `"mongrelkv:"` salts to `"standard:mongrelkv:"`, blocks `.nkv` cartridge export (`kv_out`), blocks post-hydration multimodal generation (`nano_generate_tokens_with_images`, `nano_generate_multimodal`, `nano chat /image`), aligns `nanbeige`'s rendered `default_system` with `system_prompt_sha256` verification, invalidates `Model.held` prefix reuse on standard `api.zig` calls, and bypasses unhydrated DFlash2 speculative draft models.
- **Surfaces (`src/mega/{session,main,cli,api,c_api}.zig`, `include/nano.h`)**:
  - `nano session`: all 9 `mongrel_kv_*` JSONL fields + `system_prompt` + `enable_thinking` + `cache_salt` escape; rejects `kv_in`/`kv_out`/vision/thinking conflicts.
  - `nano run` / `nano chat` / `nano generate` / `nano eval`: opt-in policy & page CLI flags (`--enable-mongrel-kv-dir`, `--mongrel-kv-hmac-key-file`, `--mongrel-kv-system-prompt-sha256`, `--mongrel-kv-base-fingerprint`, `--enable-mongrel-kv-inline`, `--mongrel-kv-page`, `--mongrel-kv-pos-offset`, `--mongrel-kv-tenant-id`).
  - Zig API (`api.zig`): `Model.replyWithMongrelKv(...)` + prefix-cache isolation in `Model.reply(...)`.
  - C ABI (`include/nano.h`, `c_api.zig`): `NanoMongrelKvPolicy`, `NanoMongrelKvRequest`, `nano_set_mongrel_kv_policy`, `nano_hydrate_mongrel_kv_page`.

## Verification

### Verified on Linux x86_64 + NVIDIA GeForce RTX 5080 (Blackwell `sm_120a`, CUDA Toolkit + Zig 0.17)
- `zig build -Dcuda-path=/opt/cuda --summary all`: **13/13 steps succeeded** (built `zig-out/bin/nano`, `zig-out/lib/libnano.a`, installed `zig-out/include/nano.h`).
- `zig build test-mongrelkv -Dcuda-path=/opt/cuda --summary all`: **10/10 tests PASS** (all 11 positive MKKV/MHSP/CHSP v1/v2 fixtures, all 33 negative conformance fixtures, all 3 FP64 RoPE vectors, closed manifest schema/HMAC/duplicate-key/bound-bundle security, POSIX symlink/FIFO/traversal confinement, normative isolation salt, QSA circular ring linearization, PLE token tail, HTTP/session validation).
- `zig build test-mongrelkv-gpu -Dcuda-path=/opt/cuda --summary all`: **9/9 tests PASS on live RTX 5080 SM120 CUDA GPU**:
  - Synthetic `nanbeige` (`MKKV` v2 + FP64 RoPE rebasing at `pos_offset = 2` in both FP32 `kv_dtype=0` and BF16 `kv_dtype=1`, bit-exact device readback via `Buffer.download`, live continuation `Engine.forward` with finite logits, TOCTOU / FP8 / multimodal / CHSP / MHSP fail-closed checks).
  - Synthetic `qwen4_moe_text` (`MHSP` v1 / v2-bf16 / v2-int8-g32 real conformance fixtures hydrated into live CUDA `k`/`v`, GDN `conv`/`rec`, and PLE `ple_conv` in both FP32 and BF16/FP16 modes with bit-exact device readback, plus `lfm3` unsupported-architecture fail-closed verification).
  - `session.zig` (5/5 tests) and `cli.zig` (2/2 tests).
- Strict C11 ASan + UBSan bridge (`tests/test_mongrelkv_c_bridge.c` + `lib/mongrelkv_impl.c`) under both **GCC** and **Clang** (`-std=c11 -O1 -g -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined`): **0 failures, 0 sanitizer findings**.

### Not Verified on This Host (Apple Silicon Metal / iOS Scope)
- Native Apple Silicon macOS/iOS Metal builds (`src/metal.m`, `qwen4_moe.zig` Metal `qsa_attention`/`ple_tok_hist`, `zig build test-mega` on Metal) could not be executed on this Linux x86_64 host. All Metal build wiring (`build.zig`), unified `Buffer.upload`/`download` calls, and Metal IR state mappings (`idx_raw_k`, `idx_blk_k`, `ple_tok_hist`, `ple_gate_conv`) were syntax-checked (`zig ast-check`) and aligned against `src/mega/qwen4_moe.zig` and `src/mega/qwen4.metal`, and should be verified on an Apple Silicon runner with `zig build nano && zig build test-mongrelkv && zig build test-mongrelkv-gpu`.
