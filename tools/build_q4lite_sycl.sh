#!/usr/bin/env bash
# tools/build_q4lite_sycl.sh: Build strata-q4-lite SYCL engine + tests/perf benchmarks for Intel Xe2 (Arc B580 / LNL / B70)
set -eo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_DIR}/build_q4lite_sycl}"
TARGET_PRESET="spir64"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
BUILD_TESTS=ON
TARGETS=("strata-q4-lite")

if [[ -f /opt/intel/oneapi/setvars.sh ]]; then
    source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            TARGET_PRESET="$2"
            shift 2
            ;;
        --build-dir)
            BUILD_DIR="$2"
            shift 2
            ;;
        --tests)
            TARGETS=("strata-q4-lite" "q4_sycl_kernel_test" "q4_sycl_perf_bench")
            shift
            ;;
        --clean)
            rm -rf "${BUILD_DIR}"
            shift
            ;;
        -h|--help)
            cat <<EOF
Usage: $(basename "$0") [--target b580|lnl|b70|spir64|<icpx-target>] [--tests] [--clean] [--build-dir DIR] [targets...]
EOF
            exit 0
            ;;
        *)
            TARGETS+=("$1")
            shift
            ;;
    esac
done

case "${TARGET_PRESET}" in
    b580|BMG|bmg) SYCL_TARGETS="intel_gpu_bmg_g21" ;;
    b70)          SYCL_TARGETS="intel_gpu_bmg_g31" ;;
    lnl|LNL)      SYCL_TARGETS="intel_gpu_lnl_m" ;;
    spir64|jit)   SYCL_TARGETS="spir64" ;;
    *)            SYCL_TARGETS="${TARGET_PRESET}" ;;
esac

echo "[INFO] Configuring strata-q4-lite SYCL (targets=${SYCL_TARGETS}) in ${BUILD_DIR}..."
cmake -S "${REPO_DIR}/engine/src/q4lite/sycl/port" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DQ4LITE_SYCL=ON \
    -DQ4LITE_SYCL_TARGETS="${SYCL_TARGETS}" \
    -DQ4LITE_XMX_SG16=ON \
    -DQ4LITE_BUILD_TESTS="${BUILD_TESTS}"

echo "[INFO] Building targets: ${TARGETS[*]} (jobs=${JOBS})..."
cmake --build "${BUILD_DIR}" --target "${TARGETS[@]}" -j"${JOBS}"
echo "[OK] Built in ${BUILD_DIR}"
