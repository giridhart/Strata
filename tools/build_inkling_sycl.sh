#!/usr/bin/env bash
# tools/build_inkling_sycl.sh: Quiet build wrapper for Inkling-2-Mini Intel oneAPI SYCL targets
set -eo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_DIR}/build-inkling-sycl}"
BIN_OUT_DIR="${BIN_OUT_DIR:-${BUILD_DIR}}"
LOG_FILE="${BUILD_DIR}/build.log"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

# Source oneAPI environment if available
if [[ -f /opt/intel/oneapi/setvars.sh ]]; then
    source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
fi

# Set default runtime environment for Intel Xe2/B580 if not already configured
export IGC_EnableGEPSimplification="${IGC_EnableGEPSimplification:-0}"
export SYCL_CACHE_PERSISTENT="${SYCL_CACHE_PERSISTENT:-1}"
export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-level_zero:0}"

RECONFIGURE=false
BUILD_TYPE="${BUILD_TYPE:-Release}"
EXTRA_CXX_FLAGS=""
BUILD_BINARY=false
BUILD_CMAKE=false
TARGETS=()

print_help() {
    cat <<EOF
Usage: $(basename "$0") [options] [target_mode] [targets...]

Quiet build wrapper for Inkling-2-Mini SYCL targets (standalone strata-inkling-sycl
binary, strata-inkling CMake binary, parity tests, and Google Benchmark perf suite).

Options:
  -r, --reconfigure        Force CMake reconfiguration
  --clean                  Remove build directories before building
  -p, --profile, -g,
  --debug-info             Build with RelWithDebInfo and debug symbols (-fno-omit-frame-pointer)
                           for Intel VTune profiling
  --build-type TYPE        Specify CMake build type (Release, RelWithDebInfo, Debug)
                           (default: Release)
  --out-dir DIR            Output directory for standalone strata-inkling-sycl binary
  --binary                 Build standalone strata-inkling-sycl binary via build_inkling_sycl.sh
  --tests                  Build CMake Inkling2 SYCL parity/graph/fit test targets
  --perf                   Build perf_inkling2_kernels Google Benchmark target
  --all                    Build standalone binary + all tests + perf benchmark
  -h, --help               Show this help message and exit

Target Modes (standalone binary):
  bmg, jit, fat, acm, lnl, xe2

Examples:
  $(basename "$0")                                  # Build standalone strata-inkling-sycl binary (JIT)
  $(basename "$0") bmg                              # Build standalone binary with BMG AOT
  $(basename "$0") build-inkling-bmg bmg            # Build standalone binary into build-inkling-bmg
  $(basename "$0") --all                            # Build binary + tests + perf_inkling2_kernels
  $(basename "$0") --tests                          # Build parity, graph-limit, and fit tests
  $(basename "$0") strata-inkling                   # Build CMake strata-inkling binary
  $(basename "$0") perf_inkling2_kernels            # Build a specific CMake target
  AOT_BMG=1 AOT_DEVICE=bmg_g21 $(basename "$0")     # AOT build for Arc B580
EOF
    exit 0
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        -r|--reconfigure)
            RECONFIGURE=true
            shift
            ;;
        --clean)
            if [[ "${BIN_OUT_DIR}" == "${BUILD_DIR}" ]]; then
                echo "[INFO] Cleaning ${BUILD_DIR}..."
                rm -rf "${BUILD_DIR}"
            else
                echo "[INFO] Cleaning ${BUILD_DIR} and ${BIN_OUT_DIR}..."
                rm -rf "${BUILD_DIR}" "${BIN_OUT_DIR}"
            fi
            RECONFIGURE=true
            shift
            ;;
        -p|--profile|--debug-info|-g)
            BUILD_TYPE="RelWithDebInfo"
            RECONFIGURE=true
            shift
            ;;
        --build-type)
            BUILD_TYPE="$2"
            RECONFIGURE=true
            shift 2
            ;;
        --out-dir|--bin-out-dir)
            BIN_OUT_DIR="$2"
            shift 2
            ;;
        --binary)
            BUILD_BINARY=true
            shift
            ;;
        --tests)
            BUILD_CMAKE=true
            TARGETS+=("sycl_inkling2_kernels_parity" "sycl_inkling2_graph_limit_test" "ink_sy_fit_test")
            shift
            ;;
        --perf)
            BUILD_CMAKE=true
            TARGETS+=("perf_inkling2_kernels")
            shift
            ;;
        --all)
            BUILD_BINARY=true
            BUILD_CMAKE=true
            TARGETS+=("sycl_inkling2_kernels_parity" "sycl_inkling2_graph_limit_test" "ink_sy_fit_test" "perf_inkling2_kernels")
            shift
            ;;
        -h|--help)
            print_help
            ;;
        bmg|jit|fat|acm|lnl|xe2)
            TARGET_MODE="$1"
            BUILD_BINARY=true
            shift
            ;;
        strata-inkling-sycl)
            BUILD_BINARY=true
            shift
            ;;
        strata-inkling)
            BUILD_CMAKE=true
            TARGETS+=("strata-inkling")
            shift
            ;;
        build-*)
            BIN_OUT_DIR="$1"
            BUILD_BINARY=true
            shift
            ;;
        *)
            BUILD_CMAKE=true
            TARGETS+=("$1")
            shift
            ;;
    esac
done

if [[ "${PROFILE:-0}" == "1" ]]; then
    BUILD_TYPE="RelWithDebInfo"
fi

if [[ "${BUILD_TYPE}" == "RelWithDebInfo" ]]; then
    EXTRA_CXX_FLAGS="-fno-omit-frame-pointer"
fi

# Default: build standalone strata-inkling-sycl binary if no flags or targets were given
if [[ "${BUILD_BINARY}" == "false" && "${BUILD_CMAKE}" == "false" ]]; then
    BUILD_BINARY=true
fi

mkdir -p "${BUILD_DIR}"

# 1. Optional CMake build (parity tests, fit test, Google Benchmark perf suite)
if [[ "${BUILD_CMAKE}" == "true" ]]; then
    CMAKE_AOT_FLAG="-DSTRATA_AOT_BMG=OFF"
    if [[ "${AOT_BMG:-0}" == "1" ]]; then
        CMAKE_AOT_FLAG="-DSTRATA_AOT_BMG=ON"
        if [[ -n "${AOT_DEVICE:-}" ]]; then
            CMAKE_AOT_FLAG="${CMAKE_AOT_FLAG} -DSTRATA_AOT_DEVICE=${AOT_DEVICE}"
        fi
    fi

    if [[ ! -f "${BUILD_DIR}/Makefile" || "${RECONFIGURE}" == "true" ]]; then
        echo "[INFO] Configuring CMake in ${BUILD_DIR} (BUILD_TYPE=${BUILD_TYPE}, AOT_BMG=${AOT_BMG:-0})..."
        CXX_FLAGS="-DSTRATA_XMX_SG16=1"
        if [[ -n "${EXTRA_CXX_FLAGS}" ]]; then
            CXX_FLAGS="${CXX_FLAGS} ${EXTRA_CXX_FLAGS}"
        fi

        cmake -B "${BUILD_DIR}" -S "${REPO_DIR}/engine" \
            -DCMAKE_C_COMPILER=icx \
            -DCMAKE_CXX_COMPILER=icpx \
            -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
            -DSTRATA_ENABLE_SYCL=ON \
            -DSTRATA_TARGET_XE2=ON \
            -DSTRATA_XMX_SG16=ON \
            -DSTRATA_SYCL_TARGETS="${STRATA_SYCL_TARGETS:-spir64}" \
            -DSTRATA_SYCL_NO_ONEMKL=ON \
            -DSTRATA_BUILD_INKLING=ON \
            ${CMAKE_AOT_FLAG} \
            -DCMAKE_CXX_FLAGS="${CXX_FLAGS}" \
            -DSTRATA_BUILD_PERF=ON \
            -DSTRATA_BUILD_TESTS=ON > "${LOG_FILE}" 2>&1 || {
                echo "[FAILED] CMake configure failed. Log excerpt:"
                tail -n 15 "${LOG_FILE}"
                exit 1
            }
    fi

    echo "[INFO] Building CMake targets: ${TARGETS[*]} with ${JOBS} jobs..."
    if cmake --build "${BUILD_DIR}" --target "${TARGETS[@]}" -j"${JOBS}" >> "${LOG_FILE}" 2>&1; then
        WARN_COUNT=$(grep -ci "warning:" "${LOG_FILE}" || true)
        if [[ -f "${BUILD_DIR}/src/inkling2/strata-inkling" && "${BIN_OUT_DIR}" != "${BUILD_DIR}/src/inkling2" ]]; then
            cp -f "${BUILD_DIR}/src/inkling2/strata-inkling" "${BIN_OUT_DIR}/strata-inkling"
        fi
        echo "[OK] CMake build succeeded: '${TARGETS[*]}' (warnings: ${WARN_COUNT}, log: ${LOG_FILE})"
    else
        echo "[FAILED] CMake build failed for '${TARGETS[*]}'. Compiler error excerpt:"
        grep -E "error:|Error [0-9]+" "${LOG_FILE}" | head -n 10 || tail -n 15 "${LOG_FILE}"
        exit 1
    fi
fi

# 2. Optional standalone strata-inkling-sycl binary build
if [[ "${BUILD_BINARY}" == "true" ]]; then
    BIN_TARGET_MODE="${TARGET_MODE:-}"
    if [[ -z "${BIN_TARGET_MODE}" ]]; then
        if [[ "${AOT_BMG:-0}" == "1" || -n "${AOT_DEVICE:-}" ]]; then
            BIN_TARGET_MODE="bmg"
        else
            BIN_TARGET_MODE="jit"
        fi
    fi
    BIN_LOG="${BUILD_DIR}/build_binary.log"
    echo "[INFO] Building strata-inkling-sycl (TARGET_MODE=${BIN_TARGET_MODE}, AOT_DEVICE=${AOT_DEVICE:-auto}, OUT=${BIN_OUT_DIR})..."
    if "${REPO_DIR}/engine/src/inkling2/sycl/build_inkling_sycl.sh" "${BIN_OUT_DIR}" "${BIN_TARGET_MODE}" > "${BIN_LOG}" 2>&1; then
        WARN_COUNT=$(grep -ci "warning:" "${BIN_LOG}" || true)
        VER_LINE=$(tail -n 1 "${BIN_LOG}")
        echo "[OK] Binary build succeeded: ${BIN_OUT_DIR}/strata-inkling-sycl (${VER_LINE}, warnings: ${WARN_COUNT}, log: ${BIN_LOG})"
    else
        echo "[FAILED] Binary build failed. Compiler error excerpt:"
        grep -E "error:|Error [0-9]+" "${BIN_LOG}" | head -n 10 || tail -n 15 "${BIN_LOG}"
        exit 1
    fi
fi
