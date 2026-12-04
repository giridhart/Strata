#!/usr/bin/env bash
# engine/perf/sycl/run_b580_esimd_select.sh
# Sequential benchmark & verification runner for selecting the best dense GEMM kernel
# for Qwen3.8-Flash-Next on an Intel Arc B580 (bmg-g21) target machine.
#
# Runs strictly sequentially (one build and one GPU binary at a time) to avoid GPU/CPU contention.
# Saves full output to bench_results/b580_esimd_select_<timestamp>.log and removes temporary build
# directories automatically unless --keep-build is passed.
#
# Usage:
#   ./engine/perf/sycl/run_b580_esimd_select.sh [options]
#
# Options:
#   --mode aot|jit|both       Build modes to benchmark (default: both if ocloc is found, else jit)
#   --device <name>           AOT device name for ocloc (default: bmg-g21; try bmg if older ocloc)
#   --dtype bf16|f16|both     Data types to benchmark (default: both)
#   --iters <N>               Timed iterations per shape (default: 20)
#   --preset <P>              Token lengths: quick | standard | full | T1,T2,... (default: standard)
#                             quick    = 512,4096
#                             standard = 32,100,512,2048,4096
#                             full     = 16,32,64,100,256,512,2048,4096
#   --with-tests              Also run Inkling2 v0.2.24/v0.2.25 and Ling32 SYCL tests sequentially
#   --keep-build              Keep temporary build directories after finishing
#   --out <path>              Log output path (default: bench_results/b580_esimd_select_<ts>.log)
#   -h, --help                Show this help

set -euo pipefail

MODE="auto"
AOT_DEVICE="bmg-g21"
DTYPE="both"
ITERS="20"
PRESET="standard"
WITH_TESTS=0
KEEP_BUILD=0
OUT_LOG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)       MODE="$2"; shift 2 ;;
    --device)     AOT_DEVICE="$2"; shift 2 ;;
    --dtype)      DTYPE="$2"; shift 2 ;;
    --iters)      ITERS="$2"; shift 2 ;;
    --preset)     PRESET="$2"; shift 2 ;;
    --with-tests) WITH_TESTS=1; shift ;;
    --keep-build) KEEP_BUILD=1; shift ;;
    --out)        OUT_LOG="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown argument: $1 (use --help)" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

# Source Intel oneAPI environment if icpx is not already on PATH
if ! command -v icpx >/dev/null 2>&1; then
  ONEAPI_DIR="${ONEAPI_ROOT:-/opt/intel/oneapi}"
  if [[ -f "$ONEAPI_DIR/setvars.sh" ]]; then
    set +u
    # shellcheck disable=SC1091
    source "$ONEAPI_DIR/setvars.sh" >/dev/null 2>&1 || true
    set -u
  fi
fi

if ! command -v icpx >/dev/null 2>&1; then
  echo "ERROR: icpx not found. Install Intel oneAPI DPC++ compiler or set ONEAPI_ROOT." >&2
  exit 1
fi

HAS_OCLOC=0
if command -v ocloc >/dev/null 2>&1; then
  HAS_OCLOC=1
fi

if [[ "$MODE" == "auto" ]]; then
  if [[ "$HAS_OCLOC" -eq 1 ]]; then
    MODE="both"
  else
    MODE="jit"
    echo "NOTE: ocloc not found on PATH; running spir64 JIT mode only (install intel-ocloc for AOT)."
  fi
fi

if [[ "$MODE" == "aot" || "$MODE" == "both" ]] && [[ "$HAS_OCLOC" -eq 0 ]]; then
  echo "ERROR: --mode $MODE requires 'ocloc' on PATH (install intel-ocloc)." >&2
  exit 1
fi

TS="$(date +%Y%m%d_%H%M%S)"
if [[ -z "$OUT_LOG" ]]; then
  mkdir -p "$REPO_ROOT/bench_results"
  OUT_LOG="$REPO_ROOT/bench_results/b580_esimd_select_${TS}.log"
else
  mkdir -p "$(dirname "$OUT_LOG")"
fi
: > "$OUT_LOG"

BUILD_AOT="$REPO_ROOT/build_esimd_aot_${TS}"
BUILD_JIT="$REPO_ROOT/build_esimd_jit_${TS}"
BUILD_L32="$REPO_ROOT/build_ling32_b580_${TS}"

cleanup() {
  if [[ "$KEEP_BUILD" -eq 0 ]]; then
    rm -rf "$BUILD_AOT" "$BUILD_JIT" "$BUILD_L32"
  else
    echo "Keeping build directories (--keep-build)."
  fi
}
trap cleanup EXIT

log() {
  echo "$@" | tee -a "$OUT_LOG"
}

run_and_log() {
  "$@" 2>&1 | tee -a "$OUT_LOG"
}

log "========================================================================"
log "Strata Qwen3.8-Flash-Next ESIMD Dense GEMM Selector"
log "Timestamp : $TS"
log "Git HEAD  : $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
log "Compiler  : $(icpx --version | head -n 1)"
log "ocloc     : $(command -v ocloc 2>/dev/null || echo 'not installed')"
log "Mode      : $MODE (AOT device: $AOT_DEVICE)"
log "Benchmark : dtype=$DTYPE iters=$ITERS preset=$PRESET"
log "Log file  : $OUT_LOG"
log "========================================================================"
if command -v sycl-ls >/dev/null 2>&1; then
  log "--- sycl-ls ---"
  run_and_log sycl-ls
fi

run_mode() {
  local tag="$1"
  local bdir="$2"
  local aot_flag="$3"

  log ""
  log "########################################################################"
  log "# BUILD & RUN: $tag"
  log "########################################################################"

  cmake -S "$REPO_ROOT/engine" -B "$bdir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DSTRATA_ENABLE_SYCL=ON \
    -DSTRATA_TARGET_XE2=ON \
    -DSTRATA_XMX_SG16=ON \
    -DSTRATA_AOT_BMG="$aot_flag" \
    -DSTRATA_AOT_DEVICE="$AOT_DEVICE" \
    -DSTRATA_BUILD_TESTS=ON \
    2>&1 | tee -a "$OUT_LOG"

  cmake --build "$bdir" --target perf_esimd_dense_gemm -j 2>&1 | tee -a "$OUT_LOG"

  log ""
  log "--- Running perf_esimd_dense_gemm ($tag, idle GPU) ---"
  run_and_log "$bdir/perf_esimd_dense_gemm" "$DTYPE" "$ITERS" "$PRESET"

  if [[ "$WITH_TESTS" -eq 1 ]]; then
    log ""
    log "--- Building & running Inkling2 SYCL tests ($tag) ---"
    cmake --build "$bdir" --target ink_sy_fit_test sycl_inkling2_v0224_test sycl_inkling2_v0225_test -j 2>&1 | tee -a "$OUT_LOG"
    run_and_log ctest --test-dir "$bdir" -R "ink_sy_fit_test|sycl_inkling2_v0224_test|sycl_inkling2_v0225_test" --output-on-failure
  fi
}

if [[ "$MODE" == "aot" || "$MODE" == "both" ]]; then
  run_mode "AOT ($AOT_DEVICE)" "$BUILD_AOT" "ON"
fi

if [[ "$MODE" == "jit" || "$MODE" == "both" ]]; then
  run_mode "JIT (spir64)" "$BUILD_JIT" "OFF"
fi

if [[ "$WITH_TESTS" -eq 1 ]]; then
  log ""
  log "########################################################################"
  log "# BUILD & RUN: Ling-3.2-Air SYCL tests"
  log "########################################################################"
  L32_TARGETS="spir64"
  if [[ "$HAS_OCLOC" -eq 1 ]]; then
    L32_TARGETS="spir64,intel_gpu_${AOT_DEVICE//-/_}"
  fi
  cmake -S "$REPO_ROOT/engine/src/ling32" -B "$BUILD_L32" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DLING32_SYCL=ON \
    -DLING32_SYCL_TARGETS="$L32_TARGETS" \
    2>&1 | tee -a "$OUT_LOG"
  cmake --build "$BUILD_L32" -j 2>&1 | tee -a "$OUT_LOG"
  run_and_log ctest --test-dir "$BUILD_L32" -E "ling32_spec_test" --output-on-failure
fi

log ""
log "========================================================================"
log "SUMMARY OF 48-LAYER WEIGHTED TOTALS (from $OUT_LOG):"
log "========================================================================"
grep -E "^# BUILD & RUN:|Qwen3\.8-Flash-Next Dense GEMM Selector|48-LAYER WEIGHTED TOTAL|RESULT:" "$OUT_LOG" || true
if command -v python3 >/dev/null 2>&1 && [[ -f "$SCRIPT_DIR/analyze_esimd_select.py" ]]; then
  TUNE_TABLE="${OUT_LOG%.log}_xmx_tune.txt"
  echo ""
  python3 "$SCRIPT_DIR/analyze_esimd_select.py" "$OUT_LOG" --emit-table "$TUNE_TABLE" || true
fi
echo ""
echo "Done. Full results saved to: $OUT_LOG"
