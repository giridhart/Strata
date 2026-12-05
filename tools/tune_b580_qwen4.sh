#!/usr/bin/env bash
# tools/tune_b580_qwen4.sh: End-to-end Qwen4-35B-A3B SYCL parity + kernel-tuning harness for Intel Arc B580 & Xe2
# Builds both qwen4exp (STRATA_GEOMETRY=q4_lite) and strata-q4-lite SYCL, runs parity checks and perf sweeps,
# emits ready-to-use tune tables for STRATA_XMX_GEMM_TABLE and Q4_SYCL_TRUNK_TABLE, and cleans up build dirs.
set -eo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_DIR}/bench_results/qwen4_b580_$(date +%Y%m%d_%H%M%S)}"
TARGET="${TARGET:-b580}"  # b580 (intel_gpu_bmg_g21), lnl (intel_gpu_lnl_m), or spir64 (portable JIT)
PRESET="${PRESET:-standard}"
KEEP_BUILD=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)     TARGET="$2"; shift 2 ;;
        --out-dir)    OUT_DIR="$2"; shift 2 ;;
        --preset)     PRESET="$2"; shift 2 ;;
        --keep-build) KEEP_BUILD=1; shift ;;
        -h|--help)
            echo "Usage: $(basename "$0") [--target b580|lnl|spir64] [--preset quick|standard|full] [--out-dir DIR] [--keep-build]"
            exit 0
            ;;
        *) echo "Unknown arg: $1"; exit 2 ;;
    esac
done

if [[ -f /opt/intel/oneapi/setvars.sh ]]; then
    source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
fi

export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-level_zero:0}"
export SYCL_CACHE_PERSISTENT="${SYCL_CACHE_PERSISTENT:-1}"
export SYCL_UR_USE_LEVEL_ZERO_V2="${SYCL_UR_USE_LEVEL_ZERO_V2:-1}"

mkdir -p "${OUT_DIR}"
B_Q4EXP="${REPO_DIR}/.tmp_build_q4exp_tune"
B_Q4LITE="${REPO_DIR}/.tmp_build_q4lite_tune"

cleanup() {
    if [[ "${KEEP_BUILD}" == "0" ]]; then
        rm -rf "${B_Q4EXP}" "${B_Q4LITE}"
    fi
}
trap cleanup EXIT

AOT_FLAGS=("-DSTRATA_AOT_BMG=OFF")
if [[ "${TARGET}" == "b580" ]]; then
    AOT_FLAGS=("-DSTRATA_AOT_BMG=ON" "-DSTRATA_AOT_DEVICE=bmg_g21")
elif [[ "${TARGET}" == "lnl" ]]; then
    AOT_FLAGS=("-DSTRATA_AOT_BMG=ON" "-DSTRATA_AOT_DEVICE=lnl_m")
fi

echo "=== [1/4] Building qwen4exp (STRATA_GEOMETRY=q4_lite) tests & perf ==="
cmake -S "${REPO_DIR}/engine" -B "${B_Q4EXP}" -G Ninja \
    -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_GEOMETRY=q4_lite \
    -DSTRATA_ENABLE_SYCL=ON -DSTRATA_TARGET_XE2=ON -DSTRATA_XMX_SG16=ON \
    "${AOT_FLAGS[@]}" \
    -DCMAKE_CXX_FLAGS="-DSTRATA_XMX_SG16=1" \
    -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_PERF=ON -DSTRATA_BUILD_TESTS=ON
cmake --build "${B_Q4EXP}" --target sycl_q4_lite_kernels_test perf_q4_lite_kernels perf_esimd_dense_gemm -j"$(nproc)"

echo "=== [2/4] Running qwen4exp (q4_lite) parity & kernel tuning sweeps ==="
"${B_Q4EXP}/sycl_q4_lite_kernels_test" | tee "${OUT_DIR}/q4exp_parity.log"
"${B_Q4EXP}/perf_q4_lite_kernels" 20 | tee "${OUT_DIR}/q4exp_kernels_perf.log"
"${B_Q4EXP}/perf_esimd_dense_gemm" both 10 "${PRESET}" q4_lite | tee "${OUT_DIR}/q4exp_dense_gemm.log"
python3 "${REPO_DIR}/engine/perf/sycl/analyze_esimd_select.py" \
    "${OUT_DIR}/q4exp_dense_gemm.log" \
    --emit-table "${OUT_DIR}/q4exp_xmx_gemm_table.txt" | tee "${OUT_DIR}/q4exp_dense_summary.log"

echo "=== [3/4] Building strata-q4-lite SYCL tests & perf (target=${TARGET}) ==="
BUILD_DIR="${B_Q4LITE}" bash "${REPO_DIR}/tools/build_q4lite_sycl.sh" --target "${TARGET}" --tests

echo "=== [4/4] Running strata-q4-lite SYCL parity & kernel tuning sweeps ==="
"${B_Q4LITE}/q4_sycl_kernel_test" | tee "${OUT_DIR}/q4lite_parity.log"
Q4_QUICK_FLAG=()
if [[ "${PRESET}" == "quick" ]]; then Q4_QUICK_FLAG=("--quick"); fi
"${B_Q4LITE}/q4_sycl_perf_bench" "${Q4_QUICK_FLAG[@]}" \
    --emit-table "${OUT_DIR}/q4lite_trunk_table.txt" | tee "${OUT_DIR}/q4lite_perf.log"

echo "=== DONE! Results & tune tables saved in ${OUT_DIR} ==="
echo "  qwen4exp tune table : STRATA_XMX_GEMM_TABLE=${OUT_DIR}/q4exp_xmx_gemm_table.txt"
echo "  q4lite tune table   : Q4_SYCL_TRUNK_TABLE=${OUT_DIR}/q4lite_trunk_table.txt"
