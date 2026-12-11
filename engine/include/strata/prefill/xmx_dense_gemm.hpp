// include/strata/prefill/xmx_dense_gemm.hpp - the SYCL engine's own dense prompt GEMM on the XMX units (joint_matrix), the
// replacement for the oneMKL call (dpct::blas::gemm) where oneMKL is not there (Windows, STRATA_SYCL_NO_ONEMKL) and an opt-in
// alternative where it is.
//
//   Y[t][n] = alpha * sum_k X[t][k] * W[n][k]  +  beta * Y[t][n]        t < T, n < N, k < K
//
// the same product the engine's column-major call computes (Y^T = W^T . X, W stored K x N with leading dimension lda, X stored
// K x T with leading dimension ldx, Y stored N x ldy). Inputs are BF16 or FP16 bit patterns, accumulation is FP32 on the
// matrix units (every BF16 / FP16 product is exact in FP32, so only the summation order differs from oneMKL's).
#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include "strata/prefill/xmx_dense_gemm_table.hpp"

namespace strata::prefill::xmxd {

/// True when STRATA_XMX_GEMM_TABLE or STRATA_XMX_GEMM_MODE is set to a non-empty value.
bool has_dispatch_override();

/// Resolve STRATA_XMX_GEMM_MODE (if forced) or STRATA_XMX_GEMM_TABLE for (e, N, T, K).
/// Returns Kernel::auto_ when no override or matching table rule applies.
Kernel resolve_dispatch(Elem e, int64_t N, int64_t T, int64_t K);

/// True when `k` can legally execute this call on `dev` (arch, alignment, divisibility, 2D surface limits).
bool kernel_eligible(const sycl::device& dev, Kernel k, const uint16_t* W, int64_t lda, const uint16_t* X, int64_t ldx,
                     const float* Y, int64_t ldy, int64_t N, int64_t T, int64_t K);

/// Execute a specific XMX/ESIMD/PK/JM/plain kernel (or Kernel::auto_ for stock dispatch).
/// Falls back to Kernel::auto_ if an explicit kernel is ineligible for the shape or alignment.
bool gemm_tn_kernel(sycl::queue& q, Elem e, Kernel k, const uint16_t* W, int64_t lda, const uint16_t* X, int64_t ldx,
                    float* Y, int64_t ldy, int64_t N, int64_t T, int64_t K, float alpha, float beta);

/// true: the product was enqueued on `q`. false: the shape is not one the kernels take (nothing was enqueued).
bool gemm_tn(sycl::queue& q, Elem e, const uint16_t* W, int64_t lda, const uint16_t* X, int64_t ldx, float* Y, int64_t ldy,
             int64_t N, int64_t T, int64_t K, float alpha, float beta);

}  // namespace strata::prefill::xmxd
