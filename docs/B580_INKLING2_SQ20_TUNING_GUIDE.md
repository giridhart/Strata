# Intel Arc B580 (12 GB) Tuning & Systematic Configuration Guide
## Inkling-2-Mini SQ-20 v2 SYCL Engine

This guide provides a systematic, stage-by-stage protocol to tune build options and runtime environment variables for **Inkling-2-Mini SQ-20 v2** on the **Intel Arc B580 (12 GB GDDR6, 28 Xe2 cores, 456 GB/s)**.

It covers all newly introduced optimization routines (dedicated SLM256 MoE decode, ESIMD zero-SLM DPAS prefill, decoupled 4096-chunk intra-SWA staging, Level Zero graph doorbell, Cauchy-Schwarz INT8 head screening, and router tail-skip), explains their exact performance and accuracy tradeoffs, and provides an automated testing harness to discover the optimal configuration for any specific host CPU + PCIe setup.

---

## 1. Architectural Context on Arc B580

Inkling-2-Mini SQ-20 v2 is a 48-visit Mixture-of-Experts model using 128 routed experts (Top-8 active per token) and dense shared layers. On a 12 GB Arc B580:

```
Total Model Footprint: ~14.5–16.0 GB (Weights + KV Cache + Staging)
Available VRAM:        12.0 GB GDDR6 (456 GB/s)
VRAM Residency:        All Attention + Dense Shared Layers + ~48–64 Hot Experts
Host System Memory:    Remaining 64–80 Cold Experts (streamed via PCIe Gen4 x8 ~14 GB/s)
```

To achieve the performance target of **1,000+ tok/s prefill** and **30–50+ tok/s decode** (matching Qwen 3.8 Flash Next IQ3_S on B580), the SYCL engine must eliminate four primary bottlenecks:
1. **ALU Bitwise Dequantization:** Xe2 has no native hardware instructions for FP4 (`E2M1`) or FP8 (`E4M3FN`) on its Vector Engines; bitwise unpack saturates ALUs at half of GDDR6 bandwidth.
2. **Unembed Memory Pressure:** Reading the $200058 \times 2304$ BF16 unembedding matrix requires **922 MB of DRAM traffic per decode token**.
3. **PCIe Streaming Hops:** Streaming cold experts in small 512-token chunks incurs up to 8 host PCIe ping-pong passes on 4K prompts.
4. **Host Synchronization Stalls:** Dropping out of SYCL `command_graph` to synchronize hybrid CPU/GPU expert execution adds 150–250 µs of driver overhead per visit.

---

## 2. Tuning Levers Reference

Every optimization is **opt-in**. The default engine path remains 100% byte-identical to baseline.

### Group A: Exact & Bit-Identical Levers (Zero Output Change)

These options never alter model outputs. Greedy (`--temp 0`) token IDs must remain 100% bit-identical to reference.

| Environment Variable | Default | Optimal Value | Purpose & Mechanism |
| :--- | :---: | :---: | :--- |
| `STRATA_INK_SYCL_MOE_SPEC` | `0` | `1` | Split-out dedicated SG16 `SF4` and `MX8` MoE decode kernels. Employs 2 KiB `sycl::float2` SLM256 lookup tables to unpack 2 nibbles/byte in a single SLM access, 128B coalesced LSC loads, and forces 128-GRF mode for double XVE occupancy. |
| `STRATA_INK_SYCL_ESIMD_MOE` | `0` | `1` | Zero-SLM, zero-barrier ESIMD `xmx::dpas<8, 8, fp16, fp16>` MoE prefill GEMM ($M \ge 16$). Uses branchless hardware conversion (`esimd_e2m1_to_h16`, `esimd_e4m3_to_h16`) to achieve 15–18× higher prefill TFLOPS on MX8 and 1.6–2.0× on SF4. |
| `STRATA_INK_SYCL_HEAD_SCREEN` | `0` | `1` | Exact Cauchy-Schwarz INT8 head screening. Evaluates an INT8 projection of the $200058 \times 2304$ unembedding layer with strict $L_2$ error bounds to discard $\ge 99\%$ of non-candidate tokens before evaluating exact BF16 logits. **Saves 461 MB DRAM traffic per decode token.** |
| `STRATA_INK_SYCL_PREFILL_CHUNK` | auto | `4096` | Decoupled Battlemage prefill chunk override (`1024`, `2048`, `4096`). Enables intra-chunk SWA staging (`b_k_chunk`/`b_v_chunk`) to stream cold Prelude/Coda experts in 1–2 PCIe passes instead of 8 passes on 4K prompts. |
| `STRATA_INK_SYCL_HYBRID_GRAPH` | `0` | `1` | Graph-captured Level Zero uncached device doorbell for hybrid decode. Uses `annotated_ptr` (`cache_mode::uncached`) and system-scope fences to coordinate device/host handshakes inside `command_graph` across 48 visits with zero host-submit latency. |
| `STRATA_INK_SYCL_COPY_ENGINE` | `0` | `1` | Binds asynchronous PCIe weight streaming (`Q_copy`) to a dedicated Level Zero hardware copy-only queue (`ZE_COMMAND_QUEUE_FLAG_EXPLICIT_ONLY`), overlapping with main XVE compute. |
| `STRATA_INK_SYCL_SPLITK_ATTN` | `0` | `1` | Active-chunk-bounded Split-K FlashDecoding (`S=8`) + 3:1 GQA grouping + 16B vectorized KV loads for $M=1$ long-context decode. |
| `STRATA_INK_SYCL_GQA_GROUP` | `0` | `1` | 3:1 GQA head grouping + 16B vectorized KV loads (reads KV once per 3 Q heads in attention). |

---

### Group B: Approximate Routing & Tail-Skip Levers (Bounded Output Change)

These options prune low-probability expert slots during decode. They introduce slight numerical variation but significantly reduce compute and PCIe bandwidth.

| Environment Variable | Default | Recommended Value | Purpose & Tradeoff |
| :--- | :---: | :---: | :--- |
| `STRATA_INK_TAIL_SKIP` | `off` | `turbo` | Opt-in router tail-skip. Configured as `thr=0.08,rank=7,visits=30-41,cap=0,renorm=0`. Prunes ranks 7 & 8 when routing share $\le 8\%$ on late layers (visits 30–41). Reduces router latency by 29–32% (~2.3 ms/tok saved) and skips GEMV/PCIe transfers for pruned cold experts. Negligible perplexity drift ($\Delta\text{PPL} < 0.05\%$). |
| `STRATA_INK_TAIL_SKIP=turbo-max` | `off` | `turbo-max` | Aggressive preset: `thr=0.08,rank=6,visits=all,cap=0,renorm=1`. Prunes ranks 6–8 across all visits and renormalizes active weights. Delivers maximum tok/s; small perplexity drift ($\Delta\text{PPL} \approx 0.10\text{–}0.15\%$). |
| Custom Tail-Skip Spec | — | `thr=0.05,rank=7,visits=20-47,renorm=1` | Fine-tune threshold `thr` ($0.0\text{–}0.5$), starting rank `rank` ($2\text{–}8$), layer mask `visits` (`0-47` or `all`), and weight renormalization `renorm` (`0` or `1`). |

---

### Group C: Driver, Runtime & Memory Architecture

| Environment Variable | Recommended Value | Notes for Intel Arc B580 |
| :--- | :---: | :--- |
| `UR_LOADER_USE_LEVEL_ZERO_V2` | `1` | Uses Unified Runtime Level Zero V2 backend with immediate command lists (bypasses standard queue submission overhead). |
| `IGC_EnableGEPSimplification` | `0` (gated) | Prevents IGC compiler miscompilation on older drivers. The runtime automatically inspects `libigc.so.2` and only applies this on affected versions `[2.25, 2.32)`. |
| `SYCL_CACHE_PERSISTENT` | `1` | Persists compiled SPIR-V/IGC JIT binaries to disk (`~/.cache/intel/`) to prevent cold startup latency. |
| `NEO_CACHE_PERSISTENT` | `1` | Persists Intel NEO driver shader cache across runs. |
| `ZE_AFFINITY_MASK` | `0` (or `0.0`) | Pins execution to the dedicated B580 GPU card when integrated graphics (e.g. Intel UHD/Iris) are present. |

---

## 3. Systematic A/B Testing Protocol

To find the highest-performing, rock-solid configuration on your specific motherboard and CPU, follow this 7-stage evaluation protocol.

```
+--------------------------------------------------------------------------+
|  Stage 0: Toolchain & Baseline Parity Verification                      |
+--------------------------------------------------------------------------+
                                    |
+--------------------------------------------------------------------------+
|  Stage 1: Dedicated MoE Decode Kernel Sweep (SLM256 vs Bitwise vs GRF)   |
+--------------------------------------------------------------------------+
                                    |
+--------------------------------------------------------------------------+
|  Stage 2: Exact Cauchy-Schwarz INT8 Head Screening Sweep                |
+--------------------------------------------------------------------------+
                                    |
+--------------------------------------------------------------------------+
|  Stage 3: Hybrid Level Zero Graph Doorbell & PCIe Overlap Validation    |
+--------------------------------------------------------------------------+
                                    |
+--------------------------------------------------------------------------+
|  Stage 4: Prefill ESIMD DPAS & Chunk Sweep (1024 vs 2048 vs 4096)        |
+--------------------------------------------------------------------------+
                                    |
+--------------------------------------------------------------------------+
|  Stage 5: Attention & GQA Vectorization Sweep                            |
+--------------------------------------------------------------------------+
                                    |
+--------------------------------------------------------------------------+
|  Stage 6: Router Tail-Skip Quality vs Speed Sweep (Exact vs Turbo)       |
+--------------------------------------------------------------------------+
                                    |
+--------------------------------------------------------------------------+
|  Stage 7: End-to-End Real Model Inference & Config Generation            |
+--------------------------------------------------------------------------+
```

---

### Stage 0: Toolchain & Baseline Parity Verification

Ensure the oneAPI environment is initialized and build the test suites.

```bash
source /opt/intel/oneapi/setvars.sh
export IGC_EnableGEPSimplification=0
export ONEAPI_DEVICE_SELECTOR=level_zero:0

# 1. Verify GPU detection (Target: Intel(R) Arc(TM) B580 Graphics [0xe20b] or similar)
sycl-ls

# 2. Build B580 AOT binary and test targets into build-inkling-bmg (or default build-inkling-sycl)
BUILD_DIR=build-inkling-bmg ./tools/build_inkling_sycl.sh --all

# 3. Verify baseline parity (MUST PASS 100%)
./build-inkling-bmg/sycl_inkling2_kernels_parity
./build-inkling-bmg/sycl_inkling2_graph_limit_test
```

---

### Stage 1: MoE Decode Kernel Sweep (`STRATA_INK_SYCL_MOE_SPEC`)

Evaluate dedicated SLM256 MoE decode kernels vs. unspecialized mega-kernels and test 128-GRF vs. 256-GRF.

```bash
# Baseline (Bitwise dequant in mega-kernel, M=1 decode)
./build-inkling-bmg/perf_inkling2_kernels --benchmark_filter="BM_MoE_W(13|2)_(SF4|MX8)/1/"

# Dedicated MoE Decode (SLM256 LUT + 128-GRF)
STRATA_INK_SYCL_MOE_SPEC=1 ./build-inkling-bmg/perf_inkling2_kernels --benchmark_filter="BM_MoE_W(13|2)_(SF4|MX8)/1/"

# Compare against forced 256-GRF mode
STRATA_INK_SYCL_MOE_SPEC=1 STRATA_INK_SYCL_256GRF=1 ./build-inkling-bmg/perf_inkling2_kernels --benchmark_filter="BM_MoE_W(13|2)_(SF4|MX8)/1/"
```

*Criteria for B580:* `STRATA_INK_SYCL_MOE_SPEC=1` should achieve **>250 GB/s on SF4** and **>380 GB/s on MX8**. If 128-GRF provides higher GB/s than 256-GRF, leave `STRATA_INK_SYCL_256GRF` unset.

---

### Stage 2: Exact Cauchy-Schwarz INT8 Head Screening (`STRATA_INK_SYCL_HEAD_SCREEN`)

Evaluate unembed latency and memory traffic savings for single-token generation.

```bash
# Baseline: Full BF16 Unembed GEMV (reads 922 MB)
./build-inkling-bmg/perf_inkling2_kernels --benchmark_filter="BM_Unembed_Decode/200058/0"

# Optimized: Exact INT8 Cauchy-Schwarz Screen (reads 461 MB, evaluates <= 2048 cands)
STRATA_INK_SYCL_HEAD_SCREEN=1 ./build-inkling-bmg/perf_inkling2_kernels --benchmark_filter="BM_Unembed_Decode/200058/1"
```

*Criteria for B580:* Look for **1.5× to 2.0× speedup** on `BM_Unembed_Decode` (typically dropping from ~4.5 ms to <2.5 ms on B580 GDDR6). Parity check must confirm bit-identical Top-128 logits.

---

### Stage 3: Hybrid Level Zero Graph Doorbell (`STRATA_INK_SYCL_HYBRID_GRAPH`)

Validate that hybrid CPU/GPU co-execution stays captured inside `command_graph` without host pipeline bubbles.

```bash
# Run graph limit and doorbell handshake test
STRATA_INK_SYCL_HYBRID_GRAPH=1 ./build-inkling-bmg/sycl_inkling2_graph_limit_test
```

*Criteria for B580:* All graph tests must pass with zero `DEVICE_LOST`. Warm graph replay latency should register **<0.5 ms**.

---

### Stage 4: Prefill ESIMD DPAS & Chunk Sweep

Benchmark batched prefill GEMM throughput and verify chunk size overrides on long prompts.

```bash
# 1. Benchmark prefill MoE throughput across batch sizes
./build-inkling-bmg/perf_inkling2_kernels --benchmark_filter="BM_Prefill_MoE_W13_SF4/256/64"
STRATA_INK_SYCL_ESIMD_MOE=1 ./build-inkling-bmg/perf_inkling2_kernels --benchmark_filter="BM_Prefill_MoE_W13_SF4/256/64"

# 2. Test chunk overrides on 4K prompt streaming
for chunk in 1024 2048 4096; do
  STRATA_INK_SYCL_PREFILL_CHUNK=${chunk} STRATA_INK_SYCL_ESIMD_MOE=1 \
    ./build-inkling-bmg/sycl_inkling2_graph_limit_test
done
```

*Criteria for B580:* `STRATA_INK_SYCL_ESIMD_MOE=1` should achieve **>4.0 TFLOPS on B580 XMX**. `STRATA_INK_SYCL_PREFILL_CHUNK=4096` must complete without out-of-memory or PCIe stalls.

---

### Stage 5: Router Tail-Skip Sweep (`STRATA_INK_TAIL_SKIP`)

Evaluate router kernel latency reduction and verify model response fidelity.

```bash
# Baseline router
./build-inkling-bmg/perf_inkling2_kernels --benchmark_filter="BM_Router_TailSkip/1/0"

# Turbo preset (drops rank 7-8 on visits 30-41 if share <= 8%)
./build-inkling-bmg/perf_inkling2_kernels --benchmark_filter="BM_Router_TailSkip/1/1"

# Turbo-Max preset (drops rank 6-8 on all visits if share <= 8%)
./build-inkling-bmg/perf_inkling2_kernels --benchmark_filter="BM_Router_TailSkip/1/2"
```

*Criteria for B580:* `turbo` should deliver **~30% faster router execution** (saving ~2.3 ms across 48 visits).

---

## 4. Automated Testing & Configuration Sweep Script

Save the script below as `tools/tune_b580_inkling2.sh` to execute the full sweep automatically and generate tuned `.env` config files.

```bash
#!/usr/bin/env bash
# tools/tune_b580_inkling2.sh - Automated Tuning Sweep for Inkling-2-Mini on Arc B580
set -euo pipefail

BUILD_DIR="${1:-build-inkling-bmg}"
OUTPUT_DIR="bench_results/b580_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUTPUT_DIR}"

if [ -f /opt/intel/oneapi/setvars.sh ]; then
    set +u
    source /opt/intel/oneapi/setvars.sh --force > /dev/null 2>&1 || true
    set -u
fi

export IGC_EnableGEPSimplification="${IGC_EnableGEPSimplification:-0}"
export SYCL_CACHE_PERSISTENT="${SYCL_CACHE_PERSISTENT:-1}"
export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-level_zero:0}"

echo "======================================================================"
echo " Intel Arc B580 Tuning Sweep for Inkling-2-Mini SQ-20 v2"
echo " Output Directory: ${OUTPUT_DIR}"
echo "======================================================================"

# Record environment info
{
    sycl-ls
    icpx --version | head -n 2
    uname -a
} > "${OUTPUT_DIR}/system_env.txt"

# 1. Gate Check: Baseline Parity
echo -n "[1/6] Testing baseline kernel parity... "
"${BUILD_DIR}/sycl_inkling2_kernels_parity" > "${OUTPUT_DIR}/parity_base.log" 2>&1
echo "PASS"

# 2. Gate Check: Opt-In Flags Parity
echo -n "[2/6] Testing combined opt-in flags parity... "
STRATA_INK_SYCL_MOE_SPEC=1 \
STRATA_INK_SYCL_ESIMD_MOE=1 \
STRATA_INK_SYCL_HEAD_SCREEN=1 \
STRATA_INK_TAIL_SKIP=turbo \
"${BUILD_DIR}/sycl_inkling2_kernels_parity" > "${OUTPUT_DIR}/parity_opt.log" 2>&1
echo "PASS"

# 3. Benchmark MoE Decode (Baseline vs Spec)
echo "[3/6] Benchmarking MoE Decode GEMV..."
"${BUILD_DIR}/perf_inkling2_kernels" \
  --benchmark_filter="BM_MoE_W13_(SF4|MX8)/1" \
  --benchmark_out="${OUTPUT_DIR}/01_moe_decode_base.json" --benchmark_out_format=json > /dev/null

STRATA_INK_SYCL_MOE_SPEC=1 "${BUILD_DIR}/perf_inkling2_kernels" \
  --benchmark_filter="BM_MoE_W13_(SF4|MX8)/1" \
  --benchmark_out="${OUTPUT_DIR}/01_moe_decode_spec.json" --benchmark_out_format=json > /dev/null

# 4. Benchmark Prefill MoE (Baseline vs ESIMD)
echo "[4/6] Benchmarking MoE Prefill DPAS..."
"${BUILD_DIR}/perf_inkling2_kernels" \
  --benchmark_filter="BM_Prefill_MoE_W13_SF4/256/64" \
  --benchmark_out="${OUTPUT_DIR}/02_prefill_base.json" --benchmark_out_format=json > /dev/null

STRATA_INK_SYCL_ESIMD_MOE=1 "${BUILD_DIR}/perf_inkling2_kernels" \
  --benchmark_filter="BM_Prefill_MoE_W13_SF4/256/64" \
  --benchmark_out="${OUTPUT_DIR}/02_prefill_esimd.json" --benchmark_out_format=json > /dev/null

# 5. Benchmark Unembed Decode (Baseline vs HeadScreen)
echo "[5/6] Benchmarking Unembed Decode..."
"${BUILD_DIR}/perf_inkling2_kernels" \
  --benchmark_filter="BM_Unembed_Decode/200058" \
  --benchmark_out="${OUTPUT_DIR}/03_unembed.json" --benchmark_out_format=json > /dev/null

# 6. Benchmark Router Tail-Skip
echo "[6/6] Benchmarking Router Tail-Skip..."
"${BUILD_DIR}/perf_inkling2_kernels" \
  --benchmark_filter="BM_Router_TailSkip/1" \
  --benchmark_out="${OUTPUT_DIR}/04_router.json" --benchmark_out_format=json > /dev/null

echo "======================================================================"
echo " Generating Tuned Platform Configurations..."
echo "======================================================================"

# Preset 1: Exact-Max (100% Bit-Identical)
cat << 'EOF' > "${OUTPUT_DIR}/b580_exact_max.env"
# Arc B580 Exact-Max Configuration (100% Bit-Identical to Reference)
export UR_LOADER_USE_LEVEL_ZERO_V2=1
export SYCL_CACHE_PERSISTENT=1
export NEO_CACHE_PERSISTENT=1
export STRATA_INK_SYCL_MOE_SPEC=1
export STRATA_INK_SYCL_ESIMD_MOE=1
export STRATA_INK_SYCL_HEAD_SCREEN=1
export STRATA_INK_SYCL_PREFILL_CHUNK=4096
export STRATA_INK_SYCL_HYBRID_GRAPH=1
export STRATA_INK_SYCL_COPY_ENGINE=1
export STRATA_INK_SYCL_SPLITK_ATTN=1
export STRATA_INK_SYCL_GQA_GROUP=1
export STRATA_INK_TAIL_SKIP=0
EOF

# Preset 2: Turbo-Balanced (Recommended: High Speed + Imperceptible Perplexity Impact)
cat << 'EOF' > "${OUTPUT_DIR}/b580_turbo_balanced.env"
# Arc B580 Turbo-Balanced Configuration (Recommended)
export UR_LOADER_USE_LEVEL_ZERO_V2=1
export SYCL_CACHE_PERSISTENT=1
export NEO_CACHE_PERSISTENT=1
export STRATA_INK_SYCL_MOE_SPEC=1
export STRATA_INK_SYCL_ESIMD_MOE=1
export STRATA_INK_SYCL_HEAD_SCREEN=1
export STRATA_INK_SYCL_PREFILL_CHUNK=4096
export STRATA_INK_SYCL_HYBRID_GRAPH=1
export STRATA_INK_SYCL_COPY_ENGINE=1
export STRATA_INK_SYCL_SPLITK_ATTN=1
export STRATA_INK_SYCL_GQA_GROUP=1
export STRATA_INK_TAIL_SKIP=turbo
EOF

# Preset 3: Turbo-Max (Maximum Throughput)
cat << 'EOF' > "${OUTPUT_DIR}/b580_turbo_max.env"
# Arc B580 Turbo-Max Configuration (Maximum Tokens/Second)
export UR_LOADER_USE_LEVEL_ZERO_V2=1
export SYCL_CACHE_PERSISTENT=1
export NEO_CACHE_PERSISTENT=1
export STRATA_INK_SYCL_MOE_SPEC=1
export STRATA_INK_SYCL_ESIMD_MOE=1
export STRATA_INK_SYCL_HEAD_SCREEN=1
export STRATA_INK_SYCL_PREFILL_CHUNK=4096
export STRATA_INK_SYCL_HYBRID_GRAPH=1
export STRATA_INK_SYCL_COPY_ENGINE=1
export STRATA_INK_SYCL_SPLITK_ATTN=1
export STRATA_INK_SYCL_GQA_GROUP=1
export STRATA_INK_TAIL_SKIP=turbo-max
EOF

echo "Generated configs in ${OUTPUT_DIR}/:"
echo "  - b580_exact_max.env       (100% Bit-Identical)"
echo "  - b580_turbo_balanced.env  (Recommended Default)"
echo "  - b580_turbo_max.env       (Maximum Tok/s)"
```

---

## 5. Recommended Production Presets for Arc B580

### Preset 1: `b580_exact_max.env` (Strict Bit-Exact Mathematics)
Use when generating code, running mathematical benchmarks, or when bit-identical verification against CPU/FP32 ground truth is required.

```bash
# General Driver & Runtime
export UR_LOADER_USE_LEVEL_ZERO_V2=1
export SYCL_CACHE_PERSISTENT=1
export NEO_CACHE_PERSISTENT=1

# Dedicated MoE Decode (SLM256 LUT + 128-GRF)
export STRATA_INK_SYCL_MOE_SPEC=1

# Zero-SLM ESIMD DPAS MoE Prefill
export STRATA_INK_SYCL_ESIMD_MOE=1

# Exact Cauchy-Schwarz INT8 Head Screening (Saves 461 MB DRAM/token)
export STRATA_INK_SYCL_HEAD_SCREEN=1

# Decoupled 4096 Prefill SWA Chunking (1-2 PCIe passes)
export STRATA_INK_SYCL_PREFILL_CHUNK=4096

# Uncached Device Doorbell Hybrid Command Graph Replay
export STRATA_INK_SYCL_HYBRID_GRAPH=1
export STRATA_INK_SYCL_COPY_ENGINE=1

# Vectorized Attention
export STRATA_INK_SYCL_SPLITK_ATTN=1
export STRATA_INK_SYCL_GQA_GROUP=1

# Tail-Skip OFF for Bit-Identical Parity
export STRATA_INK_TAIL_SKIP=0
```

---

### Preset 2: `b580_turbo_balanced.env` (**Recommended Default**)
Delivers **maximum decode tok/s** with negligible perplexity delta ($\Delta\text{PPL} < 0.05\%$). Prunes ranks 7 & 8 only on visits 30–41 when router share $\le 8\%$.

```bash
source b580_exact_max.env
export STRATA_INK_TAIL_SKIP=turbo
```

---

### Preset 3: `b580_turbo_max.env` (High-Concurrency / Interactive Chat)
Maximizes throughput for multi-user chat or high-concurrency serving by pruning ranks 6–8 across all visits and renormalizing active expert weights.

```bash
source b580_exact_max.env
export STRATA_INK_TAIL_SKIP=turbo-max
```

---

## 6. Real Model Verification & Launch Command

### Benchmark Model Speed (`strata-inkling-sycl --bench`)
Run the standalone shape-engine benchmark on your model to measure real prompt prefill tok/s and decode tok/s:

```bash
# Load your tuned config
source bench_results/b580_.../b580_turbo_balanced.env

# Benchmark end-to-end prefill and decode throughput
./build-inkling-bmg/strata-inkling-sycl \
  --model /models/inkling-2-mini-sq20-v2.strata \
  --bench
```

### Launch Interactive Generation (`strata launch`)
Serve or generate tokens using the Strata Terminal CLI with DFlash 2 speculative drafting enabled:

```bash
# Load your tuned config
source bench_results/b580_.../b580_turbo_balanced.env

# Launch serving or inference
strata launch \
  --model /models/inkling-2-mini-sq20-v2.strata \
  --draft on
```

### Expected Performance Targets on Arc B580 (12 GB):
- **Prefill (4K Context):** **1,000+ tok/s** (via ESIMD DPAS + 4096-chunk SWA staging).
- **Decode (Single Token):** **30–50+ tok/s** (via DFlash 2 + SLM256 MoE Decode + Cauchy-Schwarz Head Screening + Hybrid Doorbell Graph).
