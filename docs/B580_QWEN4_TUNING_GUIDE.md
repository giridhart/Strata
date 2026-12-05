# Intel Arc B580 (12 GB): Qwen4-35B-A3B Tuning & Python Server Guide

This guide covers choosing the right **Qwen4-35B-A3B** engine and quantization tier for an **Intel Arc B580 (12 GB VRAM, Xe2 `bmg_g21`)**, running the B580 kernel-tuning sweep to generate per-shape dispatch tables, and serving the model through Strata's Python OpenAI/Anthropic server (`terminal/serve/server.py`) with a JSON config file.

---

## 1. Prerequisites

- **GPU:** Intel Arc B580 (`intel_gpu_bmg_g21`, 12 GB GDDR6) with Linux Level Zero driver.
- **Compiler (for building/tuning):** Intel oneAPI DPC++/C++ (`icx`, `icpx`, `ocloc` for AOT).
  ```sh
  source /opt/intel/oneapi/setvars.sh --force
  ```
- **Python environment:** Strata's `terminal/` dependencies (`python3`, `tokenizers`, etc.).
- **System RAM:**
  - `Compact` (`.strata`, ~11.5 GB): 16 GB+ RAM (fits 100% in 12 GB VRAM).
  - `Balanced` (`.strata`, ~22.6 GB) or `Ultra` (`.strata`, ~28.1 GB): 32 GB+ RAM (64–125 GB RAM gives plenty of headroom for pinned host-USM overflow, PLE tables, and long KV contexts).
  - `qwen4exp` GGUF (`UD-Q4_K_XL` / `UD-Q6_K_XL`): 64 GB+ RAM (125 GB RAM allows keeping high-precision experts and PLE in RAM while B580 caches the hottest experts in VRAM).

---

## 2. Choosing the Engine & Model Tier

You have two SYCL engines for Qwen4-35B-A3B on Arc B580:

### Option A: `strata-q4-lite` (`.strata` packs — Compact / Balanced / Ultra)
Uses packed S8P trunk projections (Xe2 ESIMD 2D-block-load + `joint_matrix` XMX) and `S1.5`/`S2_E8P`/`S4_K`/`S6_K`/`S8_K` routed experts. When a tier exceeds 12 GB VRAM, the SYCL port spills overflowing experts into **zero-copy Level Zero pinned host USM** (`--vram-budget 11`) while keeping the packed S8 trunk and KV cache in GDDR6.

Published BF16 drift numbers on the 36-probe golden suite ([engine/tests/qwen4/README.md](../engine/tests/qwen4/README.md)):

| Tier | Size | Top-1 vs BF16 | Mean KL vs BF16 | High-Conf (`p≥0.9`) Flips | B580 (12 GB VRAM) Profile |
|---|---:|---:|---:|---:|---|
| **Compact** | ~11.5 GB | `89.29%` | `0.2131` | `3.69%` | **Fastest** — fits 100% in 12 GB VRAM (zero PCIe spillover); noticeable quant drift |
| **Balanced** | ~22.6 GB | **`96.79%`** | **`0.0266`** *(8× lower)* | **`0.13%`** *(29× fewer)* | **Best quality/speed sweet spot** on `.strata` (`--vram-budget 11`) |
| **Ultra** | ~28.1 GB | **`97.62%`** | **`0.0134`** *(16× lower)* | **`0.043%`** | **Highest quality** on `.strata` (`--vram-budget 11`; slower decode due to PCIe x8 expert reads) |

### Option B: `strata` (`STRATA_GEOMETRY=q4_lite`, GGUF packs)
Runs GGUF packs (prefer **ISTA-DASLab → Unsloth → Gyro**, e.g., `UD-Q4_K_XL` or `UD-Q6_K_XL`) with a **CPU + GPU hybrid expert pool**: B580 runs the trunk, attention, and hot VRAM-cached experts (`--expert-cache auto`), while your CPU cores compute cold experts directly out of system RAM in parallel.

- **When to pick `strata-q4-lite`:**
  - You want **maximum speed** in 12 GB VRAM (**Compact** + `MTP.strata`), or
  - You want simple `.strata` deployment with **Balanced** / **Ultra** + optional `MTP.strata` speculative drafting or Dual-Coda Loop Adapter.
- **When to pick `strata` (`q4_lite` GGUF):**
  - You have **64–125 GB of fast system RAM** and want **Ultra-class quality (`UD-Q6_K_XL` / `UD-Q4_K_XL`) at higher decode tok/s** than PCIe 4.0 x8 spillover (CPU RAM bandwidth is typically 4–8× wider than B580's PCIe x8 link).

---

## 3. Step 1: Run the One-Command B580 Tuning Sweep

Run this once on the Arc B580 machine. It builds both engines AOT for `intel_gpu_bmg_g21`, verifies kernel parity, benchmarks every heavy 40-layer Qwen4-35B-A3B projection shape across batch sizes `T`, writes ready-to-use dispatch tables, and cleans up its temporary build directories:

```sh
./tools/tune_b580_qwen4.sh --target b580
```

Flags:
- `--preset quick|standard|full` (default: `standard`; use `full` for the densest `T` grid)
- `--out-dir <DIR>` (default: `bench_results/qwen4_b580_<timestamp>`)
- `--keep-build` (keep temporary build directories if you want to inspect binaries)

Output files in `<OUT_DIR>`:
- `q4lite_trunk_table.txt` — dispatch table for `strata-q4-lite` (`Q4_SYCL_TRUNK_TABLE`) covering all 12 S8P trunk shapes (including `qsa_ixqk 640x2048`).
- `q4exp_xmx_gemm_table.txt` — dispatch table for `strata` (`STRATA_XMX_GEMM_TABLE`) covering all 15 BF16/FP16 dense shapes (including `moe_gu 1024x2048`).
- `q4lite_parity.log`, `q4lite_perf.log`, `q4exp_parity.log`, `q4exp_kernels_perf.log`, `q4exp_dense_summary.log`.

---

## 4. Step 2: Build the Production Binary for Arc B580 (AOT)

Build the engine you chose with B580 AOT (`intel_gpu_bmg_g21`):

### Build `strata-q4-lite` (`.strata` engine)
```sh
./tools/build_q4lite_sycl.sh --target b580
# Output binary: build_q4lite_sycl/strata-q4-lite
```

### Build `strata` (`qwen4exp`, `q4_lite` GGUF engine)
```sh
./tools/build_sycl.sh --geometry q4_lite --target b580
# Output binary: build/strata  (or BUILD_DIR=build_q4exp_sycl ./tools/build_sycl.sh ...)
```

> **GGUF preparation (only for `strata` / `qwen4exp`):** Follow [QWEN4_35B.md](QWEN4_35B.md#2-the-trunk-view-and-the-pack) to create the 40-block trunk view (`qwen4_split_gguf.py`), pack it (`iq_pack.py --compat-bf16`), and generate the uniform expert profile (`tools/make_profile.py --no-base --n-layer 40 --n-expert 256`).

---

## 5. Step 3: Choosing Runtime Modes & Environment Overrides

You can set these directly inside the `"env"` block of your server config JSON:

### `strata-q4-lite` Modes
- **Recommended (default):** `Q4_SYCL_TRUNK_TABLE=/abs/path/to/q4lite_trunk_table.txt`
  - Uses your measured B580 winner per `(rows, K, T)` for prompt prefill and multi-token verify (`N >= 4`).
- **Built-in heuristic (no table needed):** omit `Q4_SYCL_TRUNK_TABLE` or set `Q4_SYCL_TRUNK_MODE=hybrid`.
- **Manual force (for A/B testing):** `Q4_SYCL_TRUNK_MODE=jm|jm16|jm32|esimd8|esimd16|esimd32`.
- **VRAM / overflow knobs (CLI args in `"args"`):**
  - `--vram-budget 11` — caps VRAM at 11 GiB on a 12 GB B580, reserving room for KV cache, activations, and packed S8 trunk, and spilling remaining experts to pinned host USM.
  - `--vram-reserve 1024` — MiB to keep free on the GPU (raise to `1536`–`2048` if driving a desktop display on the same card).
  - `--embed-host auto|on|off` — `auto` (default) moves `embed_tokens` to pinned host RAM whenever the full model exceeds VRAM.
  - `--pack-trunk auto|on|off` — `auto` (default) keeps packed S8 trunk weights in VRAM so XMX/ESIMD trunk GEMM stays active even on 12 GB cards.
  - `--mtp /path/to/MTP.strata --spec 2` — enables MTP speculative drafting (optional; faster decode).
  - `--loop-adapter /path/to/Loop.safetensors --loop-passes 2 --loop-coda universal` — enables Dual-Coda Loop reasoning (note: Loop and MTP are mutually exclusive; use `"qwen4_loop"` in JSON instead of putting loop flags in `"args"` so `server.py` manages effort bypass cleanly).

### `strata` (`q4_lite` GGUF) Modes
- **Recommended:** `STRATA_XMX_GEMM_TABLE=/abs/path/to/q4exp_xmx_gemm_table.txt`
  - Tunes all dense BF16/FP16 prefill GEMMs (`T >= 2`) for your B580.
- **Fused GR ESIMD 2D-block-load (decode `T=1..4`):** `STRATA_GR_ESIMD_2D=auto` (default on Xe2; set `0` to A/B against stock SYCL).
- **Manual GEMM force (for A/B testing):** `STRATA_XMX_GEMM_MODE=hybrid|jm|esimd16|esimd32`.

---

## 6. Step 4: Config JSON Examples for `terminal/serve/server.py`

All configs below bind to `127.0.0.1` by default (local only). Replace `/data/qwen4/...` and `/path/to/Strata/...` with your actual paths.

### Config A: `strata-q4-lite` — Balanced or Ultra (Best Quality, 12 GB B580 + 32–125 GB RAM)

Save as `b580-qwen4-strata.json`:

```json
{
  "arch": "qwen4exp_q4_lite",
  "backend": "sycl",
  "model_name": "Qwen4-35B-A3B-Balanced",
  "exe": "/path/to/Strata/build_q4lite_sycl/strata-q4-lite",
  "tokenizer": "/data/qwen4/tokenizer",
  "gpu": [0],
  "args": [
    "--model", "/data/qwen4/Qwen4-35B-A3B-Balanced.strata",
    "--ple-gguf", "/data/qwen4/Qwen4-35B-A3B-PLE.gguf",
    "--max-ctx", "32768",
    "--chunk", "256",
    "--vram-budget", "11",
    "--vram-reserve", "1024",
    "--embed-host", "auto",
    "--device", "0"
  ],
  "qwen4_mtp": "/data/qwen4/Qwen4-35B-A3B-MTP.strata",
  "qwen4_mtp_mode": "auto",
  "effort": "high",
  "env": {
    "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
    "SYCL_CACHE_PERSISTENT": "1",
    "SYCL_UR_USE_LEVEL_ZERO_V2": "1",
    "Q4_SYCL_TRUNK_TABLE": "/path/to/Strata/bench_results/qwen4_b580_latest/q4lite_trunk_table.txt"
  }
}
```

> **Switching to Ultra:** change `"model_name"` to `"Qwen4-35B-A3B-Ultra"` and `--model` to your `Ultra.strata` file (keep `--vram-budget 11`).
> **Enabling Dual-Coda Loop instead of MTP:** remove `"qwen4_mtp"` / `"qwen4_mtp_mode"` and add `"qwen4_loop": "/data/qwen4/Qwen4-35B-A3B-Loop.safetensors"`.

### Config B: `strata-q4-lite` — Compact (Fastest, 100% Resident in 12 GB VRAM)

Save as `b580-qwen4-compact.json`:

```json
{
  "arch": "qwen4exp_q4_lite",
  "backend": "sycl",
  "model_name": "Qwen4-35B-A3B-Compact",
  "exe": "/path/to/Strata/build_q4lite_sycl/strata-q4-lite",
  "tokenizer": "/data/qwen4/tokenizer",
  "gpu": [0],
  "args": [
    "--model", "/data/qwen4/Qwen4-35B-A3B-Compact.strata",
    "--ple-gguf", "/data/qwen4/Qwen4-35B-A3B-PLE.gguf",
    "--max-ctx", "32768",
    "--chunk", "256",
    "--vram-reserve", "768",
    "--embed-host", "auto",
    "--device", "0"
  ],
  "qwen4_mtp": "/data/qwen4/Qwen4-35B-A3B-MTP.strata",
  "qwen4_mtp_mode": "auto",
  "effort": "high",
  "env": {
    "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
    "SYCL_CACHE_PERSISTENT": "1",
    "SYCL_UR_USE_LEVEL_ZERO_V2": "1",
    "Q4_SYCL_TRUNK_TABLE": "/path/to/Strata/bench_results/qwen4_b580_latest/q4lite_trunk_table.txt"
  }
}
```

### Config C: `strata` (`q4_lite` GGUF — Hybrid CPU + B580 for 64–125 GB RAM)

Save as `b580-qwen4-gguf.json`:

```json
{
  "arch": "qwen4exp_q4_lite",
  "backend": "sycl",
  "model_name": "Qwen4-35B-A3B-UD-Q4_K_XL",
  "exe": "/path/to/Strata/build_q4exp_sycl/strata",
  "tokenizer": "/data/qwen4/tokenizer",
  "gpu": [0],
  "args": [
    "--pack", "/data/qwen4/pack-trunk40",
    "--native", "/data/qwen4/qwen4-35b-a3b-trunk40.gguf",
    "--native-dense-gguf", "/data/qwen4/qwen4-35b-a3b-trunk40.gguf",
    "--ple-gguf", "/data/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    "--expert-profile", "/data/qwen4/expert-profile.bin",
    "--expert-cache", "auto",
    "--kv", "int8",
    "--prefill", "2048",
    "--max-context", "65536",
    "--spec", "2",
    "--vram-reserve-mib", "768"
  ],
  "effort": "high",
  "env": {
    "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
    "SYCL_CACHE_PERSISTENT": "1",
    "SYCL_UR_USE_LEVEL_ZERO_V2": "1",
    "STRATA_GR_ESIMD_2D": "auto",
    "STRATA_XMX_GEMM_TABLE": "/path/to/Strata/bench_results/qwen4_b580_latest/q4exp_xmx_gemm_table.txt"
  }
}
```

> **Note:** On `strata` (`q4_lite` GGUF), `--kv int8` is the recommended KV cache format (~0.32 GiB at 32K context, ~0.64 GiB at 64K context). If your host has 125 GB RAM, you can comfortably raise `--max-context` to `131072` or `262144` (with `--kv-resident 20480` if you want long-context KV pinned in host RAM).

---

## 7. Step 5: Start the Python Server & Verify

Source the oneAPI runtime (so Level Zero / SYCL shared libraries are on `LD_LIBRARY_PATH`) and launch `terminal/serve/server.py`:

```sh
source /opt/intel/oneapi/setvars.sh --force

PYTHONPATH=terminal python3 -m serve.server \
  --engine strata \
  --config b580-qwen4-strata.json \
  --host 127.0.0.1 \
  --port 8080
```

> Keep `--host 127.0.0.1` unless you explicitly want LAN access (if exposing beyond localhost, set an API key with `--api-key-env`).

### Verify Startup & Tune Table Activation
1. Watch the server/engine log for one of these lines confirming your B580 table loaded:
   - `strata-q4-lite sycl: loaded N trunk GEMM rules from ...`
   - `strata xmx_gemm: loaded N dispatch rules from ...`
2. For `strata-q4-lite` on 12 GB B580, check the model load report in the log to see how many experts landed in VRAM vs pinned host USM and confirm `packed S8 trunk` succeeded.
3. Run a quick health + chat completion smoke test:
   ```sh
   curl -s http://127.0.0.1:8080/health

   curl -s http://127.0.0.1:8080/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{
       "model": "Qwen4-35B-A3B-Balanced",
       "messages": [{"role": "user", "content": "Say hello in one sentence."}],
       "max_tokens": 64,
       "temperature": 0.2
     }'
   ```

---

## 8. Troubleshooting

- **Multiple Intel GPUs (e.g. integrated GPU + discrete Arc B580):** run `sycl-ls` to find the Level Zero index of the Arc B580, then set `"gpu": [<idx>]`, `"ONEAPI_DEVICE_SELECTOR": "level_zero:<idx>"`, and `--device <idx>`.
- **Out of VRAM during load or long prefill on `strata-q4-lite`:** lower `--vram-budget` from `11` to `10.2` (or raise `--vram-reserve` to `1536`) so the packed S8 trunk and KV cache always have headroom.
- **Confirming ESIMD vs JM speed on your B580:** run an A/B check by temporarily changing `Q4_SYCL_TRUNK_MODE=jm` vs `Q4_SYCL_TRUNK_TABLE=...` (or `STRATA_XMX_GEMM_MODE=jm` vs `STRATA_XMX_GEMM_TABLE=...`) on a 4K-token prompt.
