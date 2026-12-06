# Apple M1 Max (`Apple7`) Qwen4-35B-A3B + DFlash2 Guide

This branch (`feat/m1-max-apple7-opt`) adds zero-spill Apple7 Metal kernels, 100% pure-FP32 Q4 prefill, tuned DFlash2 speculative decoding, live token-by-token SSE streaming, and lossless multi-session KV/GDN/DFlash2 cartridge caching for Apple M1 Max (Mac Studio, 64 GiB).

## Build

```bash
zig build nano -Doptimize=ReleaseFast -Dskip-proofs=true
```

This produces `zig-out/bin/nano`.

## Serve (OpenAI-Compatible Loopback API with Streaming + DFlash2 + Prompt Cache)

```bash
NANO_ALIGN_MOE=0 NANO_DFLASH_VERIFY_MAX=8 \
python3 tools/qwen4_adapter_stream.py \
  /path/to/qwen4-35b-a3b-4bit \
  --binary ./zig-out/bin/nano \
  --knobs tools/m1_max_dflash_knobs.json \
  --draft /path/to/qwen4-35b-a3b-dflash2 \
  --cache-dir ~/.cache/nanoattention-kv \
  --cache-max-gb 12 \
  --port 8088 --context 32768 --max-tokens 8192 --reasoning-effort low
```

### Key Flags & Environment Variables

- `NANO_ALIGN_MOE=0`: Keeps MoE expert weights unaligned so the zero-spill Apple7 `sorted64` prefill and `M=1..8` verify kernels run without extra padding memory.
- `NANO_DFLASH_VERIFY_MAX=8`: Optimal DFlash2 verification cap on 24-core M1 Max with `dflash_dcut: true` and `dflash_quant: 3` (set in `tools/m1_max_dflash_knobs.json`).
- `--cache-dir` / `--cache-max-gb`: Enables the lossless `f32` LRU cartridge cache for parallel/interleaved sessions (saves all 30 GDN recurrent states, conv4/PLE rings, 10 full-attention KV layers, and the 5-layer DFlash2 draft ring in a `.df2` sidecar). On macOS unified memory, cartridges stay hot in RAM page cache while persisting across restarts. Set `--cache-max-gb 0` or omit `--cache-dir` to disable.
- `--no-draft`: Disables DFlash2 if you only want raw `M=1` decoding (~71–78 tok/s).

## Verified Performance on 24-Core M1 Max (Qwen4-35B-A3B `Q4_g64` + DFlash2 `q3`)

| Workload | Stock `v0.3.7` | `feat/m1-max-apple7-opt` | Gain |
|---|---:|---:|---:|
| 2K Prefill (raw, 100% FP32) | 173.6 tok/s | **684.1 tok/s** | 3.94x |
| 4K Prefill (raw, 100% FP32) | 169.5 tok/s | **661.1 tok/s** | 3.90x |
| 4K Prefill (with DFlash2) | Failed | **591–601 tok/s** | ~3.5x |
| 8K Prefill (raw, 100% FP32) | ~165 tok/s | **649.1 tok/s** | ~3.9x |
| Raw `M=1` Decode (short / 2K–4K) | 35.2 / 34.1 tok/s | **78.2 / 70.9–72.2 tok/s** | 2.1–2.2x |
| DFlash2 Real Coding (3-turn geomean) | Failed | **89.8 tok/s** (79.9–99.2) | 2.63x vs stock raw |
| DFlash2 Structured Coding (`coding_2k`) | Failed | **161.0 tok/s** (256/256 exact) | 4.72x vs stock raw |
| Multi-Session 4K Switch (TTFT) | ~24 s cold | **0.30–0.34 s** (`0.00e+00` bit-exact) | ~75x |

- Determinism (`DET_64`, `DET_2048`, `DET_4096`, repeat & concurrent-vs-serial): **`0.00e+00`**.
- Precision vs clean FP32 reference (`coding_0_512+16`): **`mean_KL = 0.0160`** (`80x` lower than stock FP16 prefill `1.2726`), `pos0_abs = 0.0064`.

See [M1_MAX_APPLE7_ENGINEERING_LOG.md](M1_MAX_APPLE7_ENGINEERING_LOG.md) for the full wave-by-wave engineering log, measurement methodology, dead ends, and pitfalls.

## One-Command Benchmark & A/B Verification Suite

To reproduce all benchmarks on any Apple Silicon Mac (M1/M2/M3/M4/M5, including rented or Ultra machines) with zero external prompt fixtures:

```bash
# Benchmark current checkout (raw 64/2K/4K/8K, Pi agentic coding turns, structured code, prose,
# DFlash2 v4/v6/v8 exact parity, M=2..8 logit audit, and Wave 21 cartridge swap):
python3 tools/bench_qwen4_ab.py \
  --model /path/to/qwen4-35b-a3b-4bit \
  --draft /path/to/qwen4-35b-a3b-dflash2

# Full apples-to-apples A/B comparison against upstream/main (builds stock in a temp worktree):
python3 tools/bench_qwen4_ab.py \
  --model /path/to/qwen4-35b-a3b-4bit \
  --draft /path/to/qwen4-35b-a3b-dflash2 \
  --compare-ref upstream/main

# Fast ~3-minute sanity check:
python3 tools/bench_qwen4_ab.py \
  --model /path/to/qwen4-35b-a3b-4bit \
  --draft /path/to/qwen4-35b-a3b-dflash2 \
  --quick
```
