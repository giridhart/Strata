# Arc B580 Qwen4-35B-A3B (`q4_lite`) — Build and A/B Testing Guide

This guide covers building the upstream-based SYCL engine (`b580-qwen4-upstream`) for **Qwen4-35B-A3B (`GSQ-RCO-IQ3_S`, `-DSTRATA_GEOMETRY=q4_lite`)** on an **Intel Arc B580 (12 GB VRAM, `bmg-g21`, Linux Level Zero)**, generating a per-shape `STRATA_XMX_GEMM_TABLE`, and running interleaved end-to-end A/B benchmarks with greedy token-parity checks.

---

## 1. Prerequisites

- Linux with Intel `xe` kernel driver and Level Zero runtime.
- Intel oneAPI Base Toolkit (`icx`, `icpx`, `ocloc` for `bmg-g21` AOT compilation, and matching oneMKL).
- `cmake`, `ninja`, and Python 3.
- A Qwen4-35B-A3B native pack directory (`--pack`) and model GGUF shard 1 (`--native`, e.g. `GSQ-RCO-IQ3_S-00001-of-00002.gguf`).

---

## 2. Checkout and Build (`bmg-g21` AOT)

```bash
git fetch origin
git checkout b580-qwen4-upstream
source /opt/intel/oneapi/setvars.sh --force

cmake -S engine/sycl -B build_q4_b580 -G Ninja \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_SYCL_AOT=bmg-g21

cmake --build build_q4_b580 \
  --target strata xmx_dense_gemm_select xmx_dense_gemm_table_test \
  -j$(nproc)
```

Verify the CPU dispatch-table unit test passes:

```bash
./build_q4_b580/xmx_dense_gemm_table_test
# Expected: xmx_dense_gemm_table_test: all OK
```

> **Note (oneMKL version mismatch or no-oneMKL build):** Linux builds link oneMKL by default (`-qmkl=sequential`). If your local oneAPI compiler and oneMKL versions differ (for example `libsycl.so.9` vs `libsycl.so.8`), either source a matched compiler+oneMKL pair or configure with `-DSTRATA_SYCL_NO_ONEMKL=ON` to build using only Strata's own XMX/ESIMD dense GEMM kernels.

---

## 3. Generate `STRATA_XMX_GEMM_TABLE` for Your B580

`xmx_dense_gemm_select` sweeps all 15 Qwen4 (`q4_lite`, 40 layers = 30 GDN + 10 QSA) dense GEMM shapes across `bf16` and `f16` and `T = 64, 128, 256, 512, 1024, 2048, 4096`. For each `(dtype, N, K, T)` it:

1. Checks numerical parity against an FP64 host reference (`max rel err <= 2e-3`, plus `beta = 1.0` accumulation when `--check-beta1` is passed).
2. Times every eligible candidate kernel: `mkl` (when oneMKL is linked), `esimd16` (16x32 2D block-load XMX), `esimd32` (32x32 2D block-load XMX), `pk` (packed `joint_matrix` 128x64x32), and `jm` (SLM-tiled `joint_matrix`).
3. Prints 40-layer weighted totals and writes a table containing only shapes that beat the baseline by at least `--margin` (default 3%).

### Standard oneMKL build (recommended)

```bash
./build_q4_b580/xmx_dense_gemm_select \
  --preset q4_lite \
  --dtype both \
  --check-beta1 \
  --margin 0.03 \
  --emit-table q4_xmx_gemm_table.txt
```

### Optional: no-oneMKL table (for `STRATA_DENSE_XMX=1` or `-DSTRATA_SYCL_NO_ONEMKL=ON`)

```bash
./build_q4_b580/xmx_dense_gemm_select \
  --preset q4_lite \
  --dtype both \
  --no-mkl \
  --check-beta1 \
  --margin 0.03 \
  --emit-table q4_xmx_gemm_table_nomkl.txt
```

### Table rule format

Each non-comment line has six fields (first matching rule wins):

```text
<dtype> <N> <K> <T_min> <T_max> <kernel>
```

- `dtype`: `f16`, `fp16`, `bf16`, `*`, or `any`
- `N`, `K`: positive integer, or `*` / `any` / `-1`
- `T_min`, `T_max`: inclusive range (`*` allowed for unbounded `T_max`)
- `kernel`: `mkl`, `esimd16` (alias `esimd`), `esimd32`, `pk`, `jm` (alias `ours`), `plain`, or `auto`

### Runtime environment variables

- `STRATA_XMX_GEMM_TABLE=/path/to/q4_xmx_gemm_table.txt` — enable per-shape dispatch table.
- `STRATA_XMX_GEMM_MODE=auto|mkl|esimd16|esimd32|pk|jm|plain` — force a single kernel for A/B testing (overrides table when set to a concrete kernel).
- `STRATA_XMX_GEMM_VERBOSE=1` — log the first dispatch decision per unique `(dtype, N, K, T)` to `stderr` to confirm rules are firing.
- When both `STRATA_XMX_GEMM_TABLE` and `STRATA_XMX_GEMM_MODE` are unset, stock upstream dispatch is completely unchanged.

---

## 4. Known Arc B580 Qwen4 (`GSQ-RCO-IQ3_S`) Runtime Rules

Verified on Arc B580 (12 GB VRAM, 125 GB RAM) on `upstream/main`:

- **Always pass `--stream-experts`:** on Linux `xe`, the non-USM host arena faults `ccs0` when accessed from the GPU; `--stream-experts` uses the USM pinned mirror.
- **Do not set `STRATA_VERIFY_NO_HOST=1` or `STRATA_VERIFY_DEVICE_PLAN=1`:** on `q4_lite` `GSQ-RCO-IQ3_S`, both caused output corruption/spiraling in testing. Removing both gave clean output at 49.6-62.0 tok/s decode and 1,800+ tok/s peak prefill.
- **Keep `--spec 2` minimum** for native IQ packs and leave `--kv-resident` off at 64K `int8` context (fits in 12 GB VRAM alongside the expert cache).

---

## 5. End-to-End Interleaved A/B Benchmarks

`engine/sycl/tools/ab_qwen4_b580.py` runs interleaved rounds (`arm A, arm B, ..., arm A, arm B, ...`) to cancel thermal drift and OS page-cache warmup, strips stale `STRATA_*` env vars before each arm, verifies exact greedy output token parity (`--greedy`), and reports median prefill tok/s, decode tok/s, and TTFT.

Set your paths once:

```bash
PACK=/PATH/TO/PACK
SHARD1=/PATH/TO/GSQ-RCO-IQ3_S-00001-of-00002.gguf
```

### A/B 1 — Dense GEMM suite at 4K prompt (stock oneMKL vs `STRATA_DENSE_XMX=1` vs table)

```bash
python3 engine/sycl/tools/ab_qwen4_b580.py \
  --strata ./build_q4_b580/strata \
  --pack "$PACK" \
  --native "$SHARD1" \
  --table ./q4_xmx_gemm_table.txt \
  --prompt-tokens 4096 \
  --max-new 64 \
  --rounds 3 \
  --warmup-round \
  --json ab_q4_gemm_4k.json
```

### A/B 2 — Longer prompt (16K, four 4096-token prefill chunks)

```bash
python3 engine/sycl/tools/ab_qwen4_b580.py \
  --strata ./build_q4_b580/strata \
  --pack "$PACK" \
  --native "$SHARD1" \
  --table ./q4_xmx_gemm_table.txt \
  --prompt-tokens 16384 \
  --max-new 64 \
  --rounds 3 \
  --json ab_q4_gemm_16k.json
```

### A/B 3 — Shorter prompt (512 tokens, where ESIMD typically widens its lead over oneMKL)

```bash
python3 engine/sycl/tools/ab_qwen4_b580.py \
  --strata ./build_q4_b580/strata \
  --pack "$PACK" \
  --native "$SHARD1" \
  --table ./q4_xmx_gemm_table.txt \
  --all-modes \
  --prompt-tokens 512 \
  --max-new 64 \
  --rounds 3 \
  --json ab_q4_gemm_512.json
```

### A/B 4 — Upstream opt-in decode switches (with greedy parity verification)

Tests `STRATA_VERIFY_QDEDUP=1`, `STRATA_LFUSE=1` + `STRATA_QFUSE=1`, `STRATA_ONE_TOKEN_COMMIT=1`, and their combination on top of the clean `--stream-experts` baseline:

```bash
python3 engine/sycl/tools/ab_qwen4_b580.py \
  --strata ./build_q4_b580/strata \
  --pack "$PACK" \
  --native "$SHARD1" \
  --table ./q4_xmx_gemm_table.txt \
  --suite decode \
  --prompt-tokens 4096 \
  --max-new 128 \
  --rounds 3 \
  --json ab_q4_decode.json
```

### A/B 5 — Custom arms (example: `--kv int8` vs `--kv k8v4`, or verifying verbose table hits)

Use `--tokens-file` to test on a real pre-tokenized prompt, or `--arm NAME:K=V,...` for custom environment comparisons:

```bash
# Confirm table rules fire on a single run:
python3 engine/sycl/tools/ab_qwen4_b580.py \
  --strata ./build_q4_b580/strata \
  --pack "$PACK" \
  --native "$SHARD1" \
  --arm "stock:" \
  --arm "table:STRATA_XMX_GEMM_TABLE=$(pwd)/q4_xmx_gemm_table.txt,STRATA_XMX_GEMM_VERBOSE=1" \
  --prompt-tokens 4096 --max-new 32 --rounds 1

# Compare --kv k8v4 (816 B/cell vs int8's 1056 B/cell):
python3 engine/sycl/tools/ab_qwen4_b580.py \
  --strata ./build_q4_b580/strata \
  --pack "$PACK" \
  --native "$SHARD1" \
  --table ./q4_xmx_gemm_table.txt \
  --kv k8v4 --max-context 65536 --prompt-tokens 4096 --max-new 128 --rounds 3 \
  --json ab_q4_k8v4.json
```

---

## 6. Launching the Interactive Server With the Table

Once A/B confirms greedy parity and a net speedup, launch the web UI / API server with `STRATA_XMX_GEMM_TABLE` exported:

```bash
export SYCL_CACHE_PERSISTENT=1
export STRATA_XMX_GEMM_TABLE=$(pwd)/q4_xmx_gemm_table.txt

python3 terminal/serve/server.py \
  --engine ./build_q4_b580/strata \
  --pack "$PACK" \
  --native "$SHARD1" \
  --stream-experts \
  --ple-io ram \
  --kv int8 \
  --prefill 4096 \
  --max-context 65536 \
  --spec 2
```

---

## 7. Interpreting Results and Next Levers

- **Check `greedy parity` first:** small FP32 summation-order differences between oneMKL and ESIMD/JM can occasionally shift a near-tie token late in generation, so inspect `prefix K/N` and check chat quality if not `EXACT`. Any immediate divergence (`diff@0`) or NaN indicates a bug — re-run `xmx_dense_gemm_select --check-beta1` to isolate the shape.
- **Read the `prefill timing:` breakdown:** dense GEMMs (`hc read`, `gdn`, `qsa proj`, `router + shared`, `ple`) are only ~15-20% of total Qwen4 prefill time. If you want larger prefill gains after dense GEMMs are tuned, focus next on the dominant buckets: `qsa attn` (e.g. Battlemage TLA prompt attention `STRATA_SYCL_TLA_ATTN=1`), `dequant`, and routed MoE `gate/up` + `down` (`STRATA_SYCL_BMG_ROUTED_EXPERTS` / `STRATA_PREFILL_MMQ`).
- **Decode speed is unaffected by `STRATA_XMX_GEMM_TABLE`** (decode uses `mmvq`/GEMV kernels). Use A/B 4 (`--suite decode`), `--kv k8v4`, and `--spec 3`/`4` to measure decode gains.
