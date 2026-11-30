# Inkling-2-Mini SYCL Platform Tuning Guide

This guide explains how to systematically test build flags and runtime environment variables on any Intel Arc / Xe2 GPU (Arc B580 `bmg_g21`, Arc Pro B70 `bmg_g31`, Lunar Lake `lnl_m`, Alchemist `acm_g10`) to find the fastest **parity-clean** configuration for `strata-inkling-sycl`.

Every optimization flag in `engine/src/inkling2/sycl/` is **opt-in**. The default path stays unchanged until a flag is proven both parity-clean and faster on the target GPU.

> [!TIP]
> For a dedicated guide specifically focused on the **Intel Arc B580 (12 GB)** and **Inkling-2-Mini SQ-20 v2** hybrid co-execution, see **[docs/B580_INKLING2_SQ20_TUNING_GUIDE.md](B580_INKLING2_SQ20_TUNING_GUIDE.md)**, which includes pre-built platform presets and an automated sweep script (`tools/tune_b580_inkling2.sh`).

---

## 1. Ground Rules

1. **Test one variable at a time.** Hold all other flags fixed while sweeping one knob so you know what helped and what regressed.
2. **Parity before speed.** Never keep a flag that fails `sycl_inkling2_kernels_parity`, `sycl_inkling2_graph_limit_test`, or greedy (`temp=0`) token-ID match on a real model.
3. **Always set `IGC_EnableGEPSimplification=0` on Xe2 / Battlemage.** On `bmg_g21`, `bmg_g31`, and `lnl_m`, IGC GEP simplification can cause miscompilation or `UR_RESULT_ERROR_DEVICE_LOST`. The runtime logs a startup warning if this variable is not `0`.
4. **Record your environment with every result.** Always save `sycl-ls`, `icpx --version`, the exact env vars, and the benchmark JSON output.

---

## 2. Available Tuning Knobs

### Build-Time Options (`tools/build_inkling_sycl.sh` / `engine/src/inkling2/sycl/build_inkling_sycl.sh`)

| Variable / Flag | Values | Purpose |
|---|---|---|
| `tools/build_inkling_sycl.sh` | `--binary` \| `--tests` \| `--perf` \| `--all` | Quiet build wrapper (mirrors `tools/build_sycl.sh`): sources oneAPI, sets Xe2 env defaults, builds standalone binary and/or CMake parity + benchmark targets. |
| `TARGET_MODE` | `bmg` \| `fat` \| `acm` \| `jit` | Selects AOT/JIT targets (`bmg` targets `intel_gpu_bmg_g21,intel_gpu_bmg_g31,intel_gpu_lnl_m,spir64` when `ocloc` is installed, else `spir64` JIT). |
| `AOT_BMG` / `AOT_DEVICE` | `1` / `bmg_g21` \| `bmg_g31` \| `lnl_m` \| `acm_g10` | Enables AOT compilation or overrides the AOT target device (with `spir64` fallback). |
| `GRF_MODE` | unset \| `128` \| `256` | Forces AOT compiler register file mode (`-ze-opt-regular-grf-kernel` vs `-ze-opt-large-register-file`). |
| `STRATA_SYCL_USE_ONEMKL` | `0` (default) \| `1` | Links legacy oneMKL BLAS instead of zero-oneMKL native SG16 `joint_matrix` XMX. |

`build_inkling_sycl.sh` automatically passes `-fsycl-device-code-split=per_kernel` and `-fsycl-id-queries-fit-in-int` alongside `-Xspirv-translator --spirv-ext=+SPV_KHR_integer_dot_product`.

### Runtime Environment Variables

| Env Var | Values | Default | Scope |
|---|---|---|---|
| `IGC_EnableGEPSimplification` | `0` | auto `0` on Xe2 | **Required on Xe2/Battlemage** to avoid IGC miscompilation / `DEVICE_LOST`. Automatically gated via dynamic `libigc.so.2` version check on versions `[2.25, 2.32)`. |
| `STRATA_INK_SYCL_MOE_SPEC` | `0` \| `1` | `0` | Dedicated SG16 MoE decode kernels for `SF4` and `MX8` (2 KiB SLM256 lookup tables, explicit 128-GRF default, 128B coalesced LSC loads). |
| `STRATA_INK_SYCL_ESIMD_MOE` | `0` \| `1` | `0` | Zero-SLM, zero-barrier ESIMD `xmx::dpas<8, 8, fp16, fp16>` MoE prefill GEMM for `SF4` and `MX8` ($M \ge 16$). |
| `STRATA_INK_SYCL_HEAD_SCREEN` | `0` \| `1` | `0` | Exact Cauchy-Schwarz INT8 head screening with $L_2$ error bounds. Halves unembed DRAM read traffic (**saves 461 MB/token** on $V=200058$) with bit-identical Top-128 logits. |
| `STRATA_INK_SYCL_PREFILL_CHUNK` | `1024` \| `2048` \| `4096` | auto | Decoupled prefill chunk override on Battlemage to use intra-chunk SWA staging (`b_k_chunk`/`b_v_chunk`), reducing 4K prefill PCIe passes from 8 down to 1–2. |
| `STRATA_INK_SYCL_HYBRID_GRAPH` | `0` \| `1` | `0` | Graph-captured Level Zero uncached device doorbell for hybrid decode. Keeps hybrid CPU/GPU MoE decode inside `command_graph` across 48 visits with zero host sync bubbles. |
| `STRATA_INK_TAIL_SKIP` | `off` \| `turbo` \| `turbo-max` \| custom | `off` | Opt-in router tail-skip. Prunes low-confidence tail experts (e.g. rank 7–8 with share $\le 8\%$ on late layers). Speeds router by 29–32% and skips cold expert GEMV/PCIe transfers. |
| `STRATA_INK_SYCL_MOE_VEC` | `0` \| `1` | `0` | Vectorized MoE `w13` + `w2` (`SF4` `uint2`+branchless `e2m1_fast`, `MX8` coalesced `uchar16` with hoisted FP8 dequant, templated `S2..S8`). |
| `STRATA_INK_SYCL_KREG` | `1` \| `2` \| `4` | `1` | Multi-row-per-subgroup dense decode GEMV (`Q8_ROW` dp4a, `MX8`, `S2..S8`) with `M==1` decode specialization. |
| `STRATA_INK_SYCL_STREAM_L3` | `0` \| `1` | `0` | L3 `cache_mode::streaming` `annotated_ptr` weight loads in dense decode GEMV (prevents weight streaming from evicting activations/KV from L3). |
| `STRATA_INK_SYCL_256GRF` | unset \| `0` \| `1` | unset | Per-kernel GRF override (`0` = 128 GRF, `1` = 256 GRF) on opt-in vectorized/KREG kernels. |
| `STRATA_INK_SYCL_VEC_LSC` | `0` \| `1` | `0` | Independent override for `k_linear_q8row_vec_dp4a_sg16` in `InkSyRunner`. |
| `STRATA_INK_SYCL_XMX` | `0` \| `1` | `0` | Independent override for SG16 `joint_matrix` XMX prefill GEMM & MoE (`M >= 16`). |
| `STRATA_INK_SYCL_XMX_VNNI` | `0` \| `1` | `0` | VNNI2-packed SLM (`ext_intel_packed`) + `GM=2` L3 cache striping in BF16/MX8 XMX GEMMs (eliminates 16-way `sB` SLM bank conflicts and per-K-step repacking). |
| `STRATA_INK_SYCL_ESIMD_GEMM` | `0` \| `1` | `0` | Zero-SLM, zero-barrier ESIMD INT8 DPAS `Q8_ROW` prefill GEMM (`M >= 16`, 256 GRF). |
| `STRATA_INK_SYCL_GQA_GROUP` | `0` \| `1` | `0` | 3:1 GQA head-grouped + 16B vectorized KV decode attention (reads KV once per 3 Q heads). |
| `STRATA_INK_SYCL_SPLITK_ATTN` | `0` \| `1` | `0` | Active-chunk-bounded Split-K FlashDecoding (`S=8`) + 3:1 GQA grouping + 16B KV loads for `M == 1` long-context decode. |
| `STRATA_INK_SYCL_DSPARK_GROUP` | `0` \| `1` | `0` | 3:1 GQA head-grouped + 16B vectorized KV DSpark block attention. |
| `INK_SY_GRAPH` | `0` \| `1` | `0` | Enables SYCL `command_graph` capture/replay for decode, candidate decode, and verify steps. |
| `STRATA_INK_SYCL_GRAPH_CAP` | `-1` \| `0` \| `N` | `16` | LRU cap on cached executable `command_graph` keys (`<= 0` or `off` disables graphs; `N > 0` caps at `N`). |
| `STRATA_INK_SYCL_GRAPH_NATIVE` | `0` \| `1` | `0` | Enables `no_cycle_check` graph recording property. |
| `STRATA_INK_HYBRID_FAST` | `0` \| `1` | `0` | Enables fast hybrid (`hybrid=1`) co-execution: `max_cpu_m=16` (keeps DSpark/DFlash2 verify on CPU+GPU instead of PCIe-only), CPU+PCIe cold-expert split (`pcie_split=2`), and dedicated Level Zero copy engine. |
| `STRATA_INK_HYBRID_MAX_M` | `N` | `2` (or `16` w/ `HYBRID_FAST=1`) | Max batch size `M` handled by CPU+GPU hybrid co-execution before falling back to PCIe-only streaming. |
| `STRATA_INK_HYBRID_PCIE_SPLIT` | `0` \| `1` \| `2` | `0` (or `2` w/ `HYBRID_FAST=1`) | Number of heaviest cold experts per visit peeled off to stream over PCIe `Q_copy()` in parallel with the CPU AVX2 pool (Qwen `STRATA_PCIE_BALANCE` pattern). |
| `STRATA_INK_SYCL_COPY_ENGINE` | `0` \| `1` | `0` (or `1` w/ `HYBRID_FAST=1`) | Binds `Q_copy()` to a dedicated Level Zero hardware copy-only queue (`COPY && !COMPUTE`). |
| `STRATA_INK_SYCL_L0_V2` | `0` \| `1` | `0` | Independent override for Level Zero V2 immediate command lists. |
| `STRATA_INK_INTELARC` | `0` \| `1` | `0` | Enables the full Intel Arc profile (auto-clamped to `EXACT` on Battlemage unless individual flags above override it). |
| `STRATA_INK_INTELARC_EXACT` | `0` \| `1` | `0` | Restricts `STRATA_INK_INTELARC=1` to 100% lossless exact-math optimizations. |
| `SYCL_CACHE_PERSISTENT` | `1` | auto `1` | Persists compiled SPIR-V/IGC kernel binaries across runs to cut startup time. |
| `NEO_CACHE_PERSISTENT` | `1` | unset | Persists Intel NEO driver shader cache across runs. |
| `INK_SY_PROF` / `INK_SY_TIMING` | `0` \| `1` \| `2` | `0` | Prints per-stage GPU wall time (`INK_SY_PROF=1|2`) or host-submit vs total time (`INK_SY_TIMING=1`) per decode step. |

---

## 3. Step-by-Step Tuning Protocol

### Stage 0: Build the Test & Benchmark Harness and Capture Baseline

Source oneAPI and build the standalone binary plus the parity and Google Benchmark targets:

```bash
source /opt/intel/oneapi/setvars.sh

# 1. Record hardware & toolchain
sycl-ls
icpx --version | head -n 2

# 2. Build strata-inkling-sycl binary + parity tests + microbenchmark harness
AOT_BMG=1 AOT_DEVICE=bmg_g21 ./tools/build_inkling_sycl.sh --all

# (Or for portable JIT across Xe2 devices like Lunar Lake / B580:)
# ./tools/build_inkling_sycl.sh --all

# 3. Verify baseline parity and graph cache hygiene
IGC_EnableGEPSimplification=0 ctest --test-dir build-inkling-sycl -R "sycl_inkling2_|ink_sy_fit" --output-on-failure

# 4. Record baseline microbenchmarks
mkdir -p engine/perf/results
IGC_EnableGEPSimplification=0 ./build-inkling-sycl/perf_inkling2_kernels \
  --benchmark_min_time=0.25s \
  --benchmark_out=engine/perf/results/baseline.json \
  --benchmark_out_format=json
```

### Stage 1: MoE Vectorization (`STRATA_INK_SYCL_MOE_VEC`)

Test `STRATA_INK_SYCL_MOE_VEC=1` against baseline on parity and all MoE formats (`SF4`, `MX8`, `S4`):

```bash
IGC_EnableGEPSimplification=0 STRATA_INK_SYCL_MOE_VEC=1 \
  ./build-inkling-sycl/sycl_inkling2_kernels_parity

IGC_EnableGEPSimplification=0 STRATA_INK_SYCL_MOE_VEC=1 \
  ./build-inkling-sycl/perf_inkling2_kernels \
  --benchmark_min_time=0.25s --benchmark_filter="BM_MoE" \
  --benchmark_out=engine/perf/results/moe_vec.json --benchmark_out_format=json
```

**Decision rule:** Enable `STRATA_INK_SYCL_MOE_VEC=1` if all parity checks pass (`ALL PASS`) and your model's expert format (`SF4`, `MX8`, or `S_K`) shows higher GB/s and lower µs/call.

### Stage 2: Dense Decode Row-Reuse (`STRATA_INK_SYCL_KREG`)

Sweep `KREG=1`, `2`, `4` on dense decode GEMV (`Q8_ROW` dp4a, `MX8`, `S4_K`):

```bash
for kreg in 1 2 4; do
  echo "=== KREG=${kreg} ==="
  IGC_EnableGEPSimplification=0 STRATA_INK_SYCL_KREG=${kreg} \
    ./build-inkling-sycl/sycl_inkling2_kernels_parity | grep -E "Q8_ROW|MX8 linear|S4_K linear|ALL PASS|FAIL"
  IGC_EnableGEPSimplification=0 STRATA_INK_SYCL_KREG=${kreg} \
    ./build-inkling-sycl/perf_inkling2_kernels \
    --benchmark_min_time=0.25s --benchmark_filter="BM_Dense" \
    --benchmark_out="engine/perf/results/dense_kreg${kreg}.json" --benchmark_out_format=json
done
```

**Decision rule:** Pick the `KREG` value with the lowest µs/call on your model's dense formats. Typically `KREG=2` is the best balanced choice (faster on both `Q8_ROW` and `S_K` without spilling); `KREG=4` can be faster on `Q8_ROW` at larger batch sizes (`M=8`) but may regress `S_K` due to register pressure.

### Stage 3: Register File Size (`STRATA_INK_SYCL_256GRF` / `GRF_MODE`)

Compare compiler default (unset), forced 128 GRF (`0`), and forced 256 GRF (`1`):

```bash
for grf in "" 0 1; do
  tag="${grf:-default}"
  echo "=== 256GRF=${tag} ==="
  IGC_EnableGEPSimplification=0 STRATA_INK_SYCL_MOE_VEC=1 STRATA_INK_SYCL_KREG=2 \
    STRATA_INK_SYCL_256GRF="${grf}" \
    ./build-inkling-sycl/perf_inkling2_kernels \
    --benchmark_min_time=0.25s --benchmark_filter="BM_MoE.*(/1/|/16/)|BM_Dense" \
    --benchmark_out="engine/perf/results/grf_${tag}.json" --benchmark_out_format=json
done
```

**Decision rule:** Keep `STRATA_INK_SYCL_256GRF` unset (or `0`) unless `1` measurably improves throughput. Memory-bound decode kernels usually prefer 128 GRF for higher thread occupancy.

### Stage 4: Prefill XMX (`STRATA_INK_SYCL_XMX`)

Check `k_jm_gemm_q8row_s8_sg16` parity and speed against `k_gemm_q8row_sg16`:

```bash
IGC_EnableGEPSimplification=0 ./build-inkling-sycl/sycl_inkling2_kernels_parity \
  | grep -E "q8row|ALL PASS|FAIL"

IGC_EnableGEPSimplification=0 ./build-inkling-sycl/perf_inkling2_kernels \
  --benchmark_min_time=0.25s --benchmark_filter="BM_Prefill_Q8Row" \
  --benchmark_out=engine/perf/results/prefill_xmx.json --benchmark_out_format=json
```

**Decision rule:** Enable `STRATA_INK_SYCL_XMX=1` if `k_jm_gemm_q8row_s8 (XMX)` passes parity without `DEVICE_LOST` and beats `k_gemm_q8row_sg16` at `M=64, 128`.

### Stage 5: SYCL `command_graph` Cache Cap & Level Zero V2

1. Stress the bounded LRU cache with your target cap (`8`, `16`, `32`):
   ```bash
   for cap in 8 16 32; do
     IGC_EnableGEPSimplification=0 STRATA_INK_SYCL_GRAPH_CAP=${cap} \
       ./build-inkling-sycl/sycl_inkling2_graph_limit_test
   done
   ```
2. On multi-slot serving (up to 32 slots), keep `STRATA_INK_SYCL_GRAPH_CAP=16` (default) or `32` so Level Zero command lists stay bounded and never hit `UR_RESULT_ERROR_DEVICE_LOST`.

### Stage 6: Hybrid (`hybrid=1`) Co-Execution Tuning (12 GB Arc B580 + `SQ-20`)

When a model exceeds VRAM (for example `SQ-20` on a 12 GB Arc B580, where `~1582/3072` experts reside in VRAM and `~1490` run in host RAM), check the startup log for `hybrid=1` and tune the hybrid co-execution knobs:

1. **Enable fast hybrid co-execution (`STRATA_INK_HYBRID_FAST=1`):**
   - Raises `max_cpu_m` from `2` to `16` so decode and speculative verify (`M <= 16`) stay on CPU+GPU co-execution instead of streaming all cold experts over PCIe.
   - Uses the dedicated Level Zero hardware copy-engine queue (`STRATA_INK_SYCL_COPY_ENGINE=1`) and main-thread work-stealing.
   - Always uses the zero-`h2d_sync` pinned USM `bell->vram_*` plan (eliminating 240 blocking syncs/token).
2. **Sweep `STRATA_INK_HYBRID_PCIE_SPLIT` (`0`, `1`, `2`):**
   - Peels off the `N` heaviest cold experts per visit to stream over PCIe `Q_copy()` in parallel with the CPU AVX2 worker pool (`STRATA_PCIE_BALANCE` pattern).
   - On fast PCIe Gen4/Gen5 links with many CPU cores, compare `0` vs `1` vs `2` to find the best CPU/PCIe balance.
3. **Drafter & KV cache on 12 GB hybrid runs:**
   - Use `--kv fp8` to halve KV VRAM at `ctx=8192` (`416 MiB -> 208 MiB`), freeing room for ~26 extra VRAM-resident experts.
   - Avoid DSpark (`dspark=1`) when acceptance is low (`<30%`): `M=8` verify explodes the cold-expert union on CPU. Use **`--draft off`** (or **`--draft on`** if `dflash2.safetensors` is present, which achieves 70–90% acceptance).
   - For 100% VRAM residency (`hybrid=0`, `INK_SY_GRAPH=1` active) on a 12 GB card, use **`SQ-10`**.

```bash
# Example 12 GB Arc B580 hybrid SQ-20 sweep at ctx=8192
for split in 0 1 2; do
  echo "=== HYBRID_PCIE_SPLIT=${split} ==="
  IGC_EnableGEPSimplification=0 SYCL_CACHE_PERSISTENT=1 NEO_CACHE_PERSISTENT=1 \
    STRATA_INK_HYBRID_FAST=1 STRATA_INK_HYBRID_PCIE_SPLIT=${split} \
    STRATA_INK_SYCL_MOE_VEC=1 STRATA_INK_SYCL_KREG=2 STRATA_INK_SYCL_STREAM_L3=1 \
    STRATA_INK_SYCL_XMX=1 STRATA_INK_SYCL_XMX_VNNI=1 STRATA_INK_SYCL_ESIMD_GEMM=1 \
    STRATA_INK_SYCL_SPLITK_ATTN=1 STRATA_INK_SYCL_GQA_GROUP=1 \
    INK_SY_PROF=1 INK_SY_TIMING=1 \
    ./build-inkling-sycl/strata-inkling-sycl --model "$MODEL" --ctx 8192 --kv fp8 --draft off --gen 128 --bench
done
```

### Stage 7: End-to-End Real Model A/B Verification

Before locking in a config for a platform, run `strata-inkling-sycl` on a real Inkling-2-Mini model (`.strata` or `.gguf`) with greedy decoding (`--temp 0`):

```bash
MODEL=/path/to/inkling2-mini.strata
PROMPT="Explain why memory bandwidth limits autoregressive token decode in one paragraph."

# 1. Baseline run
IGC_EnableGEPSimplification=0 SYCL_CACHE_PERSISTENT=1 NEO_CACHE_PERSISTENT=1 \
  ./build-inkling-sycl/strata-inkling-sycl --model "$MODEL" --prompt "$PROMPT" \
  --max-tokens 128 --temp 0 --seed 42 > /tmp/ink_base.txt

# 2. Candidate optimized config run (add INK_SY_PROF=1 INK_SY_TIMING=1 to inspect per-stage timings)
IGC_EnableGEPSimplification=0 SYCL_CACHE_PERSISTENT=1 NEO_CACHE_PERSISTENT=1 \
  STRATA_INK_SYCL_MOE_VEC=1 STRATA_INK_SYCL_KREG=2 STRATA_INK_SYCL_STREAM_L3=1 \
  STRATA_INK_SYCL_XMX=1 STRATA_INK_SYCL_XMX_VNNI=1 STRATA_INK_SYCL_ESIMD_GEMM=1 \
  STRATA_INK_SYCL_GQA_GROUP=1 STRATA_INK_SYCL_SPLITK_ATTN=1 \
  INK_SY_GRAPH=1 STRATA_INK_SYCL_GRAPH_CAP=16 \
  ./build-inkling-sycl/strata-inkling-sycl --model "$MODEL" --prompt "$PROMPT" \
  --max-tokens 128 --temp 0 --seed 42 > /tmp/ink_opt.txt

# 3. Verify greedy output match
diff -u /tmp/ink_base.txt /tmp/ink_opt.txt
```

Also test with `STRATA_INK_SYCL_VEC_LSC=1`, `STRATA_INK_SYCL_GRAPH_NATIVE=1`, and `STRATA_INK_SYCL_L0_V2=1` one at a time on the real model to confirm they improve tok/s and stay crash-free on long prompts and multi-slot runs.

---

## 4. Automated Microbenchmark Sweep Script

Save and run this script on a new GPU to sweep Stages 0–4 automatically and store all JSON results in `engine/perf/results/<tag>/`:

```bash
#!/usr/bin/env bash
set -euo pipefail

TAG="${1:-target_$(date +%Y%m%d_%H%M%S)}"
OUT="engine/perf/results/${TAG}"
BIN="./build-inkling-sycl"
mkdir -p "${OUT}"

export IGC_EnableGEPSimplification=0
export SYCL_CACHE_PERSISTENT=1
export NEO_CACHE_PERSISTENT=1

{ sycl-ls; icpx --version | head -n 2; } > "${OUT}/env.txt"

echo "[1/5] Parity + graph limit gate..."
"${BIN}/sycl_inkling2_kernels_parity" > "${OUT}/parity_base.txt"
STRATA_INK_SYCL_MOE_VEC=1 STRATA_INK_SYCL_KREG=2 "${BIN}/sycl_inkling2_kernels_parity" > "${OUT}/parity_opt.txt"
"${BIN}/sycl_inkling2_graph_limit_test" > "${OUT}/graph_limit.txt"

echo "[2/5] Baseline perf..."
"${BIN}/perf_inkling2_kernels" --benchmark_min_time=0.25s \
  --benchmark_out="${OUT}/00_baseline.json" --benchmark_out_format=json

echo "[3/5] MoE vec..."
STRATA_INK_SYCL_MOE_VEC=1 "${BIN}/perf_inkling2_kernels" --benchmark_min_time=0.25s \
  --benchmark_filter="BM_MoE" \
  --benchmark_out="${OUT}/01_moe_vec.json" --benchmark_out_format=json

echo "[4/5] Dense KREG=2 and KREG=4..."
for kreg in 2 4; do
  STRATA_INK_SYCL_KREG=${kreg} "${BIN}/perf_inkling2_kernels" --benchmark_min_time=0.25s \
    --benchmark_filter="BM_Dense" \
    --benchmark_out="${OUT}/02_dense_kreg${kreg}.json" --benchmark_out_format=json
done

echo "[5/5] 256GRF A/B..."
STRATA_INK_SYCL_MOE_VEC=1 STRATA_INK_SYCL_KREG=2 STRATA_INK_SYCL_256GRF=1 \
  "${BIN}/perf_inkling2_kernels" --benchmark_min_time=0.25s \
  --benchmark_filter="BM_MoE.*(/1/|/16/)|BM_Dense" \
  --benchmark_out="${OUT}/03_256grf.json" --benchmark_out_format=json

echo "Done. Results saved in ${OUT}/"
```

---

## 5. Reference Measured Results & Example Config

Measured on `Intel(R) Graphics [0x64a0]` (Lunar Lake Xe2, Intel Core Ultra 5 226V, 7 Xe2 cores), Intel oneAPI DPC++ 2026.1.1, Level Zero V2 NEO 26.05.37020.3, `IGC_EnableGEPSimplification=0` (full JSONs in [b580_inkling2_baseline.json](../engine/perf/results/b580_inkling2_baseline.json) and [b580_inkling2_optimized.json](../engine/perf/results/b580_inkling2_optimized.json)):

| Knob | Measured Effect on Lunar Lake Xe2 (`0x64a0`) | Verdict on `0x64a0` |
|---|---|---|
| `STRATA_INK_SYCL_MOE_VEC=1` | `MX8` **1.27x–1.39x** (with hoisted FP8 dequant; up to **2.02x** vs unvectorized), `S4` **1.34x–1.50x**, `SF4` **1.06x** faster; parity `rel_l2 ~ 2e-7` | **Keep ON** |
| `STRATA_INK_SYCL_KREG=2` + `STRATA_INK_SYCL_STREAM_L3=1` | `Q8_ROW` **1.15x–1.30x** (bit-exact), `MX8` **1.13x** (`M=4`), `S4_K` **1.48x–1.61x** faster | **Keep `KREG=2`, `STREAM_L3=1`** |
| `STRATA_INK_SYCL_KREG=4` | `Q8_ROW` slightly faster at `M=8` (201 vs 204 µs), but regressed `S4_K` (294 vs 153 µs) | Use only if model has no `S_K` dense layers |
| `STRATA_INK_SYCL_256GRF=1` | ~15–20% slower on MoE `MX8` and `S4` vs default 128 GRF | **Leave unset** |
| `STRATA_INK_SYCL_XMX=1` + `STRATA_INK_SYCL_XMX_VNNI=1` | `MX8` XMX prefill **1.39x–1.56x** faster (bit-exact to baseline JM); `BF16` XMX **1.28x** faster (1530 vs 1959 µs) | **Keep ON** |
| `STRATA_INK_SYCL_ESIMD_GEMM=1` | `Q8_ROW` prefill **2.26x–3.11x** faster than scalar GEMM and **1.63x–1.73x** faster than `joint_matrix` XMX (326 / 629 / 914 µs at `M=16 / 64 / 128`) | **Keep ON** |
| `STRATA_INK_SYCL_SPLITK_ATTN=1` | `M=1` decode attention **1.96x** (`ctx=1024`), **2.55x** (`ctx=4096`), **2.74x** (`ctx=8192`, 51.2 GB/s); `rel_l2 = 2.67e-7` | **Keep ON** |
| `STRATA_INK_SYCL_GQA_GROUP=1` | Multi-token / non-Split-K GQA attention **1.12x–1.42x** faster (bit-exact) | **Keep ON** |
| `STRATA_INK_SYCL_GRAPH_CAP=16` | 96 distinct graph keys ran cleanly (80 LRU evictions, 0 `DEVICE_LOST`) | **Keep `16`** |

### Resulting Platform Config (Example `.env` for Lunar Lake Xe2 `0x64a0`)

```bash
export IGC_EnableGEPSimplification=0
export SYCL_CACHE_PERSISTENT=1
export NEO_CACHE_PERSISTENT=1
export STRATA_INK_SYCL_MOE_VEC=1
export STRATA_INK_SYCL_KREG=2
export STRATA_INK_SYCL_STREAM_L3=1
export STRATA_INK_SYCL_XMX=1
export STRATA_INK_SYCL_XMX_VNNI=1
export STRATA_INK_SYCL_ESIMD_GEMM=1
export STRATA_INK_SYCL_GQA_GROUP=1
export STRATA_INK_SYCL_SPLITK_ATTN=1
export INK_SY_GRAPH=1
export STRATA_INK_SYCL_GRAPH_CAP=16
# For hybrid runs (e.g. SQ-20 on 12 GB Arc B580):
# export STRATA_INK_HYBRID_FAST=1
# export STRATA_INK_HYBRID_PCIE_SPLIT=2
# export STRATA_INK_SYCL_COPY_ENGINE=1
```

On a different GPU (such as Arc B580 `bmg_g21` with 20 Xe2 cores and 456 GB/s GDDR6, or Arc Pro B70 `bmg_g31`), re-run Stages 0–7 above rather than assuming identical winners—especially `KREG=2` vs `4`, `GRF_MODE=128` vs `256`, `STRATA_INK_HYBRID_PCIE_SPLIT=0|1|2`, and `STRATA_INK_SYCL_GRAPH_CAP=16` vs `32`.
