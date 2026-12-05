# Intel Arc B580 (12 GB): Systematic SYCL A/B Testing Guide (Upstream vs Native Port)

This guide provides a reproducible, apples-to-apples A/B testing protocol on **Intel Arc B580 (12 GB VRAM, `bmg_g21`)** for comparing:
1. **Upstream `engine/sycl/`** vs **Our Native SYCL Port (`engine/src/*/sycl/`)** on **Qwen4-35B-A3B (`q4_lite` GGUF)** (and optionally Qwen3.8-Flash-Next).
2. **Upstream `strata-q4-lite` (`jm`)** vs **Our ESIMD 2D-Block-Load + B580 Tune Table** on **Qwen4-35B-A3B (`.strata` Compact / Balanced / Ultra)**.

See [B580_QWEN4_TUNING_GUIDE.md](B580_QWEN4_TUNING_GUIDE.md) for initial model setup, config JSON templates, and tier quality metrics.

---

## 1. Fair-Comparison Rules & Common Pitfalls

Before measuring:
1. **Same environment:** source the exact same Intel oneAPI toolchain (`source /opt/intel/oneapi/setvars.sh --force`) and pin the same GPU (`ONEAPI_DEVICE_SELECTOR=level_zero:0`).
2. **Same AOT target:** compile **both** binaries AOT for Arc B580 (`bmg-g21` / `bmg_g21`). Do not compare AOT against `spir64` JIT.
3. **Disable profiling/timing flags during speed runs:** keep `STRATA_VERIFY_PROFILE`, `STRATA_PREFILL_TIMING`, `STRATA_DECODE_TIMING`, and `STRATA_PIN_DEBUG` **unset** (they insert GPU syncs). Only turn them on in Stage 4 to inspect per-kernel breakdowns.
4. **Quick checklist on your target machine's existing config JSON:**
   - Verify Level Zero env var spellings (`UR_L0_DEVICE_SCOPE_EVENTS`, `SYCL_PI_LEVEL_ZERO_DEVICE_SCOPE_EVENTS`, `--mtp-window`) and confirm no profiling flags are left on.
   - If migrating a Qwen3.8-Flash-Next config (`512` experts × `48L`, `FF=640`) to Qwen4-35B-A3B (`256` experts × `40L`, `FF=512`), test `--expert-cache auto` alongside your existing `--expert-cache` value—Qwen4's smaller experts let a much larger share fit in 12 GB VRAM.
   - Note that any Flash-Next `STRATA_SYCL_TUNING_V1` file (`2560/640/6144/10240`) will not match Qwen4 shapes (`2048/512/4096/8192`).
5. **Alternate arm order across rounds:** always use [terminal/tools/ab_engine.py](../terminal/tools/ab_engine.py), which restarts the server per arm, alternates order (`A→B`, `B→A`, ...), warms up, uses greedy decoding (`temperature=0`), and reports medians.

---

## 2. Step 1: Generate Your B580 Tune Tables (Once)

Run the tuning sweep once on the Arc B580 machine to emit both B580 dispatch tables:

```sh
./tools/tune_b580_qwen4.sh --target b580 --out-dir bench_results/qwen4_b580
```

This writes:
- `bench_results/qwen4_b580/q4exp_xmx_gemm_table.txt` (`STRATA_XMX_GEMM_TABLE`)
- `bench_results/qwen4_b580/q4lite_trunk_table.txt` (`Q4_SYCL_TRUNK_TABLE`)

---

## 3. Step 2: Build A/B Binaries (AOT for Arc B580)

```sh
source /opt/intel/oneapi/setvars.sh --force

# 1. Upstream engine/sycl/ (q4_lite, AOT bmg-g21)
cmake -S engine/sycl -B build_ab_upstream_sycl -G Ninja \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_SYCL_AOT=bmg-g21
cmake --build build_ab_upstream_sycl --target strata -j"$(nproc)"

# 2. Our native SYCL port (q4_lite, AOT bmg_g21)
BUILD_DIR=build_ab_ours_sycl ./tools/build_sycl.sh --geometry q4_lite --target b580

# 3. strata-q4-lite SYCL (.strata packs, AOT bmg_g21)
BUILD_DIR=build_ab_q4lite_sycl ./tools/build_q4lite_sycl.sh --target b580
```

---

## 4. Step 3A: 4-Arm A/B for `strata` (`q4_lite` GGUF) — Upstream vs Ours

Start from **your target machine's working config JSON** (or `b580-qwen4-gguf.json` from [B580_QWEN4_TUNING_GUIDE.md](B580_QWEN4_TUNING_GUIDE.md#config-c-strata-q4_lite-gguf--hybrid-cpu--b580-for-64125-gb-ram)) with profiling env vars removed. Keep your base config untouched and pass per-arm overrides via `ab_engine.py`:

### Quick 4-Arm Interleaved A/B (`ab_engine.py`)
Tests **Default-vs-Default** and **Best-Tuned-vs-Best-Tuned** in one run (adjust `YOUR_BASE_CONFIG.json` and `COMMON_TUNE` to match the env knobs you use on the target machine):

```sh
BASE_CFG="/path/to/your-b580-qwen4-gguf.json"
COMMON_TUNE="SYCL_CACHE_PERSISTENT=1,NEO_CACHE_PERSISTENT=1,SYCL_UR_USE_LEVEL_ZERO_V2=1,UR_L0_DEVICE_SCOPE_EVENTS=2,STRATA_COPY_ENGINE=1,STRATA_VERIFY_DEVICE_PLAN=1,STRATA_ATTN_MERGE_ACTIVE=1,STRATA_MMVQ_DECODE_256GRF=0,STRATA_VERIFY_GRAPH=split,STRATA_VERIFY_GRAPH_CHUNK=4,STRATA_FUSED_GDN=1"

PYTHONPATH=terminal python3 terminal/tools/ab_engine.py \
  "${BASE_CFG}" \
  "up_default:exe=$(pwd)/build_ab_upstream_sycl/strata,SYCL_UR_USE_LEVEL_ZERO_V2=1" \
  "up_tuned:exe=$(pwd)/build_ab_upstream_sycl/strata,${COMMON_TUNE}" \
  "ours_default:exe=$(pwd)/build_ab_ours_sycl/strata,SYCL_UR_USE_LEVEL_ZERO_V2=1" \
  "ours_tuned:exe=$(pwd)/build_ab_ours_sycl/strata,${COMMON_TUNE},STRATA_B6_MMVQ_ROWS=1,STRATA_GR_ESIMD_2D=1,STRATA_XMX_GEMM_TABLE=$(pwd)/bench_results/qwen4_b580/q4exp_xmx_gemm_table.txt" \
  --rounds 3 --max-new 128 --long-words 3000 --log bench_results/ab_qwen4_gguf_4arm.log
```

What each pair isolates:
- `up_default` vs `up_tuned`: whether your B580 env knobs help or hurt upstream's built-in Battlemage defaults (`Q8_0` trunk XMX SoA slab, ESIMD GR, `esimd_moe`).
- `ours_default` vs `ours_tuned`: net speedup of your B580 env knobs + `STRATA_B6_MMVQ_ROWS=1` + `STRATA_GR_ESIMD_2D=1` + `STRATA_XMX_GEMM_TABLE`.
- `up_tuned` vs `ours_tuned`: true **best-vs-best** winner on B580.

### Full Suite Side-by-Side Report (`strata_bench.py --compare`)
Once you pick the top upstream arm and top native arm, save their two JSON configs (`b580-qwen4-gguf-upstream.json` and `b580-qwen4-gguf-ours.json`) and run:

```sh
PYTHONPATH=terminal python3 terminal/tools/strata_bench.py \
  --config b580-qwen4-gguf-upstream.json --runs 3 --long \
  --out bench_results/ab_suite_q4exp_upstream

PYTHONPATH=terminal python3 terminal/tools/strata_bench.py \
  --config b580-qwen4-gguf-ours.json --runs 3 --long \
  --out bench_results/ab_suite_q4exp_ours \
  --compare bench_results/ab_suite_q4exp_upstream
```

This compares **short chat decode, 4K prompt, 16K prompt, 32K prompt (`--long`), multi-turn agent decode + prefix cache hit rate, and TTFT**.

---

## 5. Step 3B: A/B for `strata-q4-lite` (`.strata` Compact / Balanced / Ultra)

Because our `strata-q4-lite` optimizations live directly in `engine/src/q4lite/sycl/port/`, one binary lets you A/B upstream's `jm` path against our built-in `hybrid` and B580 tune table:

### Interleaved Server A/B (`ab_engine.py`)
```sh
PYTHONPATH=terminal python3 terminal/tools/ab_engine.py \
  b580-qwen4-strata.json \
  "upstream_jm:exe=$(pwd)/build_ab_q4lite_sycl/strata-q4-lite,Q4_SYCL_TRUNK_MODE=jm" \
  "ours_hybrid:exe=$(pwd)/build_ab_q4lite_sycl/strata-q4-lite,Q4_SYCL_TRUNK_MODE=hybrid" \
  "ours_tuned:exe=$(pwd)/build_ab_q4lite_sycl/strata-q4-lite,Q4_SYCL_TRUNK_TABLE=$(pwd)/bench_results/qwen4_b580/q4lite_trunk_table.txt" \
  --rounds 3 --max-new 128 --long-words 3000 --log bench_results/ab_q4lite.log
```

### Direct Engine Context Sweep (`--bench-ctx`, zero HTTP overhead)
```sh
# Upstream JM baseline
Q4_SYCL_TRUNK_MODE=jm ./build_ab_q4lite_sycl/strata-q4-lite \
  --model /data/qwen4/Qwen4-35B-A3B-Balanced.strata \
  --ple-gguf /data/qwen4/Qwen4-35B-A3B-PLE.gguf \
  --vram-budget 11 --bench-ctx 512,2048,4096,8192 --bench-gen 128 \
  | tee bench_results/q4lite_ctx_jm.log

# Our B580 tune table
Q4_SYCL_TRUNK_TABLE=bench_results/qwen4_b580/q4lite_trunk_table.txt \
  ./build_ab_q4lite_sycl/strata-q4-lite \
  --model /data/qwen4/Qwen4-35B-A3B-Balanced.strata \
  --ple-gguf /data/qwen4/Qwen4-35B-A3B-PLE.gguf \
  --vram-budget 11 --bench-ctx 512,2048,4096,8192 --bench-gen 128 \
  | tee bench_results/q4lite_ctx_tuned.log
```

### Cross-Engine Quality/Speed Comparison (125 GB RAM + 12 GB B580)
Run `strata_bench.py --compare` between your winning `strata-q4-lite` config (`Balanced` or `Ultra` with `--vram-budget 11`) and your winning `strata` (`q4_lite` GGUF hybrid CPU+GPU) config to pick your daily driver:

```sh
PYTHONPATH=terminal python3 terminal/tools/strata_bench.py \
  --config b580-qwen4-strata.json --runs 3 --long \
  --out bench_results/ab_suite_q4lite_balanced \
  --compare bench_results/ab_suite_q4exp_ours
```

---

## 6. Stage 4: Kernel Breakdown & Exactness Check

### Diagnose *Why* One Arm Won (Per-Kernel Timing)
Run one short request on each winning arm with timing enabled (never leave these on for final throughput numbers):
```sh
STRATA_DECODE_TIMING=1 STRATA_PREFILL_TIMING=1 \
  PYTHONPATH=terminal python3 -m serve.server --engine strata --config b580-qwen4-gguf-upstream.json --port 8080
```
Compare the `GR`, `GDN`, `QSA`, `MoE`, and `Dense GEMM` timings in the engine log between upstream and our port.

### Verify Numerical Parity Between Arms
1. **Greedy text check:** verify outputs in `bench_results/ab_qwen4_gguf_4arm.log` and `bench_results/ab_q4lite.log` match closely (or are identical) across arms at `temperature=0`.
2. **Formal logit drift check (`.strata`):** use [engine/tests/qwen4/q4_exact.py](../engine/tests/qwen4/q4_exact.py) (`--jobs`) comparing `Q4_SYCL_TRUNK_MODE=jm` vs `Q4_SYCL_TRUNK_TABLE=...` (expect >99.5% top-1 agreement and KL < `1e-4`).

---

## 7. Interpreting Results & Next Steps

| Observed B580 Result | Recommended Action |
|---|---|
| Upstream `engine/sycl/` wins decode, ours wins prefill | Adopt upstream `engine/sycl/` as base and port only `ESIMD32` + `STRATA_XMX_GEMM_TABLE` into `engine/sycl/src/prefill/xmx_dense_gemm.dp.cpp` |
| Upstream `engine/sycl/` wins both decode and prefill | Adopt upstream `engine/sycl/` for `qwen4exp`; keep our enhanced `engine/src/q4lite/sycl/port/` for `.strata` |
| Our native port wins decode or prefill | Check Stage 4 kernel timings to isolate the winning kernel (`STRATA_B6_MMVQ_ROWS`, `STRATA_GR_ESIMD_2D`, `STRATA_XMX_GEMM_TABLE`, or HotRod) and port just that kernel onto `engine/sycl/` |
| `strata-q4-lite` `ours_tuned` beats `upstream_jm` | Keep `Q4_SYCL_TRUNK_TABLE` enabled in production and consider upstreaming the ESIMD S8P GEMM + B580 overflow PR |

---

## 8. Cleanup After A/B Testing

Once you have recorded your results in `bench_results/`, remove the temporary A/B build directories:

```sh
rm -rf build_ab_upstream_sycl build_ab_ours_sycl build_ab_q4lite_sycl
```
