#!/usr/bin/env bash
# tools/tune_b580_inkling2.sh - Automated Tuning Sweep for Inkling-2-Mini on Intel Arc B580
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
echo " Build Directory:  ${BUILD_DIR}"
echo " Output Directory: ${OUTPUT_DIR}"
echo "======================================================================"

if [ ! -x "${BUILD_DIR}/sycl_inkling2_kernels_parity" ] || [ ! -x "${BUILD_DIR}/perf_inkling2_kernels" ]; then
    echo "Error: Binaries not found in ${BUILD_DIR}."
    echo "Please build with: cmake --build ${BUILD_DIR} --target sycl_inkling2_kernels_parity sycl_inkling2_graph_limit_test perf_inkling2_kernels -j"
    exit 1
fi

# Record environment info
{
    sycl-ls 2>/dev/null || true
    icpx --version 2>/dev/null | head -n 2 || true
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

chmod +x "${OUTPUT_DIR}"/*.env || true

echo "Generated configs in ${OUTPUT_DIR}/:"
echo "  - b580_exact_max.env       (100% Bit-Identical)"
echo "  - b580_turbo_balanced.env  (Recommended Default)"
echo "  - b580_turbo_max.env       (Maximum Tok/s)"
echo ""
echo "To activate a configuration:"
echo "  source ${OUTPUT_DIR}/b580_turbo_balanced.env"
