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
python3 tools/qwen4_adapter.py \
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

## Verified Performance (100% Pure-FP32 & 100% Exact Greedy Parity)

### 24-Core Apple M1 Max (`Apple7`, 64 GiB) — `bench_qwen4_ab.py` (`b28_sk4` + `verify_dspark_v2`)
| Workload | Stock `v0.3.7` / `17d0673` | Fork (`HEAD`) | Gain |
|---|---:|---:|---:|
| 2K / 4K / 8K Prefill (raw, 100% FP32) | 173.6 / 169.5 / — tok/s | **700.0 / 676.5 / 661.0 tok/s** | **4.0x** |
| Raw `M=1` Decode (`64` / `2K` / `4K` / `32K`) | 35.2 / 34.1 / — / — tok/s | **79.1 / 73.4 / 71.9 / 70.7 tok/s** (`543` disp/tok) | **2.2x–2.3x** |
| DFlash2 6-Workload Geomean (`v8`, `2,560/2,560` exact) | OOM on 64 GiB | **104.7 tok/s** (`Pi-3` gm **96.6**, `coding_2k` **144.5**, `lru_python` **123.4**, `pi_edit` **116.0**, `pi_agent_repo` **89.5**, `pi_game` **86.9**, `prose` **81.9**) | **3.1x–4.2x vs stock raw** |
| DFlash2 Verbatim Code Copy (`T=0.0` / `T=1.0`, 3-gram bypass) | OOM on 64 GiB | **176.4 / 136.4 tok/s** | **4x–5x vs stock raw** |
| Multi-Session Cartridge Swap (`2,186` tok = 180 MiB) | Unsupported | **42.7 ms** reload (`0.00e+00` bit-exact, async background save) | **~75x vs cold prefill** |

### 20-Core Apple M4 Pro (`Apple9`, 48 GiB) — Wave 22 (`6501697`; M2–M5 rerun pending)
| Workload | Stock `v0.3.71` (`17d0673`) | Fork (Wave 22) | Gain |
|---|---:|---:|---:|
| 2K / 4K Prefill (raw, 100% FP32) | 883.7 / 865.3 tok/s | **905.5 / 883.8 tok/s** | **+2.5% / +2.1%** |
| Raw `M=1` Decode (`64` / `2K` / `4K`) | 60.9 / 58.2 / 58.2 tok/s | **85.3 / 78.6 / 79.3 tok/s** | **+40% / +35% / +36%** |
| DFlash2 `coding_2k` (`v8`) | 95.6 tok/s | **100.8 tok/s** (`256/256` exact) | **+5.5%** |
| DFlash2 `agent_4k` (`v8`) | 82.7 tok/s | **108.3 tok/s** (`384/384` exact) | **+31.0%** |
| DFlash2 `prose` (`v4` / `v8`) | 76.9 tok/s | **82.2 / 80.7 tok/s** (`256/256` exact) | **+6.9% / +4.9%** |
| Wave 21 Cartridge Reload (1,800 tok) | Unsupported | **29.8 ms** (`0.0` bit-exact) | — |

- Determinism (`DET_64`, `DET_2048`, `DET_4096`): **`0.00e+00`**.
- `M=2/4/6/8` vs `M=1` FP32 verify logit `max_abs`: **`2.3e-5`–`2.9e-5`** (`mean_abs = 3e-6`–`4e-6`, `cos = 1.0000000`, `argmax_eq = True`); `feed=2..16` vs `feed=1` `max_abs`: **`2.3e-5`–`6.7e-5`** (`feed=12` repeat `0.00e+00`) on both `NANO_M1_TUNED=1` and `NANO_M1_TUNED=0` paths.
- Non-M1 GPUs (M2/M3/M4/M5, including Ultra) automatically bypass M1-only low-TG kernels (`Engine.m1_tuned`) while keeping all universal wins (fused router+shared-gate, full weights-as-operand-A `dspark` verify MMA down to `rows>=2` across `in_proj`/`o_proj`/`lm_head`/`hyper_down_gate`/`hyper_up_mix`/shared GLU/unified 4-way split-K routed MoE `b2..b8`, shared-expert `down_proj`, pure-FP32 BF16 router/indexer/draft `dspark`, `dspark` Q4_0 DFlash2 draft body, 98K active-vocab draft `lm_head` with auto-widening, 3-gram context-copy, per-request speculation give-up guard, bit-exact 512/1024-thread QSA top-k, parallel 64-thread QSA stripe merge, 512-thread 1-barrier HC combine+RMSNorm, 8-SIMD parallel-V GDN verify tape, prefetched-scale/bias `dspark` (`NT=3` multi-Q4, 2-SIMD `NT=4` MoE down), native half-MMA GQA-8 draft attention, dual-regime context-bucketed adaptive DFlash2 depth, and async KV cartridge writer).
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
pip install -U "huggingface_hub[cli]" transformers numpy jinja2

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
