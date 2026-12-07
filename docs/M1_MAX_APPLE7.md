# Apple Silicon (`Apple7` / M1–M4+) Qwen4-35B-A3B + DFlash2 Guide

This branch (`feat/m1-max-apple7-opt`) adds zero-spill Apple Silicon Metal kernels, 100% pure-FP32 prefill / `M=1` decode / `M=2..8` DFlash2 verify (with zero `1024.0f` cancellation and 100% exact greedy parity), live token-by-token SSE streaming, and lossless multi-session KV+GDN+DFlash2 cartridge caching.

## Build

Requires **Zig >= 0.17.0** (e.g. `0.17.1`):

```bash
zig build nano -Doptimize=ReleaseFast -Dskip-proofs=true
```

This produces `zig-out/bin/nano`.

## Serve (OpenAI-Compatible Loopback API with Streaming + DFlash2 + Prompt Cache)

```bash
NANO_ALIGN_MOE=0 NANO_DFLASH_VERIFY_MAX=8 \
python3 tools/qwen4_adapter_stream.py \
  ~/models/qwen4-35b-a3b-4bit \
  --binary ./zig-out/bin/nano \
  --knobs tools/m1_max_dflash_knobs.json \
  --draft ~/models/qwen4-35b-a3b-dflash2 \
  --cache-dir ~/.cache/nanoattention-kv \
  --cache-max-gb 12 \
  --port 8088 --context 32768 --max-tokens 8192 --reasoning-effort low
```

### Key Flags & Environment Variables

- `NANO_ALIGN_MOE=0`: Keeps MoE expert weights unaligned so the zero-spill `sorted64` prefill and `M=1..8` verify kernels run without extra padding memory.
- `NANO_DFLASH_VERIFY_MAX=8`: Tuned DFlash2 verification cap with `dflash_dcut: true` and `dflash_quant: 3` (set in `tools/m1_max_dflash_knobs.json`).
- `--cache-dir` / `--cache-max-gb`: Enables the lossless `f32` LRU cartridge cache for parallel/interleaved sessions (saves all 30 GDN recurrent states, conv4/PLE rings, 10 full-attention KV layers, and the 5-layer DFlash2 draft ring in a `.df2` sidecar). On macOS unified memory, cartridges stay hot in RAM page cache while persisting across restarts. Set `--cache-max-gb 0` or omit `--cache-dir` to disable.
- `--no-draft`: Disables DFlash2 if you only want raw `M=1` decoding.

## Verified Performance (Wave 22, 100% Pure-FP32 & 100% Exact Greedy Parity)

### 24-Core Apple M1 Max (`Apple7`, 64 GiB)
| Workload | Stock `v0.3.7` | Fork (Wave 22) | Gain |
|---|---:|---:|---:|
| 2K / 4K Prefill (raw, 100% FP32) | 173.6 / 169.5 tok/s | **696.6 / 673.6 tok/s** | **4.0x** |
| Raw `M=1` Decode (short / 2K–4K) | 35.2 / 34.1 tok/s | **75.5 / 69.6 tok/s** | **2.1x** |
| DFlash2 Real Pi Coding (5-task gm / `coding_2k`) | Failed | **85.0 / 141.9 tok/s** (`2,048/2,048` exact) | **2.5x–4.2x vs stock raw** |
| Multi-Session 4K Switch (TTFT) | ~24 s cold | **0.30–0.34 s** (`0.00e+00` bit-exact) | **~75x** |

### 20-Core Apple M4 Pro (`Apple9`, 48 GiB)
| Workload | Stock `v0.3.71` (`17d0673`) | Fork (Wave 22) | Gain |
|---|---:|---:|---:|
| 2K / 4K Prefill (raw, 100% FP32) | 883.7 / 865.3 tok/s | **905.5 / 883.8 tok/s** | **+2.5% / +2.1%** |
| Raw `M=1` Decode (`64` / `2K` / `4K`) | 60.9 / 58.2 / 58.2 tok/s | **85.3 / 78.6 / 79.3 tok/s** | **+40% / +35% / +36%** |
| DFlash2 `coding_2k` (`v8`) | 95.6 tok/s | **100.8 tok/s** (`256/256` exact) | **+5.5%** |
| DFlash2 `agent_4k` (`v8`) | 82.7 tok/s | **108.3 tok/s** (`384/384` exact) | **+31.0%** |
| DFlash2 `prose` (`v4` / `v8`) | 76.9 tok/s | **82.2 / 80.7 tok/s** (`256/256` exact) | **+6.9% / +4.9%** |
| Wave 21 Cartridge Reload (1,800 tok) | Unsupported | **29.8 ms** (`0.0` bit-exact) | — |

- Determinism (`DET_64`, `DET_2048`, `DET_4096`): **`0.00e+00`**.
- `M=2/4/6/8` vs `M=1` FP32 verify logit `max_abs`: **`1.9e-5`–`3.2e-5`** (`cos = 1.0000000`).
- Prefill precision vs clean FP32 reference (`coding_0_512+16`): **`mean_KL = 0.0160`** (`80x` lower than stock FP16 prefill `1.2726`).

See [M1_MAX_APPLE7_ENGINEERING_LOG.md](M1_MAX_APPLE7_ENGINEERING_LOG.md) for the full wave-by-wave engineering log, measurement methodology, dead ends, and pitfalls.

## Reproducing the Full A/B Benchmark Suite (Any Apple Silicon Mac)

Requirements: Apple Silicon Mac (**>= 48 GiB RAM** recommended for 32K context; pass `--context-lengths 1024,4096,8192` on 32 GiB), **~40 GB free disk**, plugged into **AC power**.

```bash
# 1. Clone the repo (if feat/m1-max-apple7-opt is not default, run `git checkout feat/m1-max-apple7-opt`)
git clone https://github.com/mrexodia/nanoattention
cd nanoattention

# 2. Install Zig 0.17.1 locally (skip if `zig version` is already >= 0.17.0)
mkdir -p .tools
curl -L https://ziglang.org/download/0.17.1/zig-aarch64-macos-0.17.1.tar.xz | tar -xJ -C .tools
export PATH="$PWD/.tools/zig-aarch64-macos-0.17.1:$PATH"
zig version

# 3. Create a Python venv with tokenizer + benchmark dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -U "huggingface_hub[cli]" transformers numpy

# 4. Download Qwen4-35B-A3B-4bit (~32 GB) + DFlash2 draft (~754 MB)
mkdir -p ~/models
hf download mlx-community/Qwen4-35B-A3B-4bit --local-dir ~/models/qwen4-35b-a3b-4bit
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/qwen4-35b-a3b-dflash2

# 5. Run the full like-for-like A/B benchmark vs stock upstream v0.3.71 (17d0673)
#    Builds both binaries automatically, uses caffeinate, and outputs REPORT.md + results.json
#    covering 1K->32K prefill & DFlash2 decode, ms/step, AL, live LRU Python, Pi agentic
#    coding turns, 100% greedy parity, M=2..8 logit audit, and Wave 21 cartridge swap.
python3 tools/bench_qwen4_ab.py \
  --model ~/models/qwen4-35b-a3b-4bit \
  --draft ~/models/qwen4-35b-a3b-dflash2 \
  --compare-ref 17d0673 \
  --out-dir ./bench-ab-results
```

- **Fast ~3-minute sanity check:** add `--quick` to step 5.
- **Shareable output:** `./bench-ab-results/REPORT.md` and `./bench-ab-results/results.json`.
