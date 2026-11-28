// ink_sy_esimd.h - Zero-SLM, zero-barrier ESIMD INT8 DPAS Q8_ROW GEMM for Intel Xe2 (Battlemage / Lunar Lake)
// Ported from Qwen SYCL engine/src/prefill/sycl/esimd_moe.cpp (256-GRF, 2D grid, constant-index unroll).
// Opt-in via STRATA_INK_SYCL_ESIMD_GEMM=1.
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include "ink_sy_common.h"

#if __has_include(<sycl/ext/intel/esimd.hpp>) && !defined(STRATA_I8_NO_ESIMD)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define INK_SY_HAS_ESIMD_DPAS 1
#else
#define INK_SY_HAS_ESIMD_DPAS 0
#endif

namespace ink_sycl {

inline bool ink_sycl_esimd_gemm_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("STRATA_INK_SYCL_ESIMD_GEMM");
        return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y');
    }();
    return enabled;
}

#if INK_SY_HAS_ESIMD_DPAS

template <int MT>
struct InkEsimdQ8RowTag;

template <int MT>
inline void k_esimd_gemm_q8row_s8_mt(
    sycl::queue& q,
    const uint8_t* W, int N, int K, int N_total,
    const int8_t* X_s8, const float* xsc, float* Y_f32, int M) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;

    const int n_scales = (N_total > 0) ? N_total : N;
    const float* wsc = reinterpret_cast<const float*>(W);
    const uint32_t* W_u32 = reinterpret_cast<const uint32_t*>(W + (size_t)n_scales * 4);
    const int32_t* X_i32 = reinterpret_cast<const int32_t*>(X_s8);

    const int n_mt = (M + 8 * MT - 1) / (8 * MT);
    const int n_nt = (N + 15) / 16;
    const int K4 = K >> 2;

    auto props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};

    q.submit([&](sycl::handler& h) {
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        h.parallel_for<InkEsimdQ8RowTag<MT>>(
            sycl::range<2>((size_t)n_mt, (size_t)n_nt), props,
            [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                const int m_base = (int)id[0] * (8 * MT);
                const int n_base = (int)id[1] * 16;

                simd<uint32_t, 16> lane(0, 1);
                simd<uint32_t, 16> zero_u(0u);
                simd<uint32_t, 16> n_idx = (uint32_t)n_base + lane;
                simd_mask<16> n_mask = n_idx < (uint32_t)N;
                simd<uint32_t, 16> n_byte_off = merge(simd<uint32_t, 16>(n_idx << 2), zero_u, n_mask);
                simd<uint32_t, 16> w_row_off = merge(simd<uint32_t, 16>(n_idx * (uint32_t)K), zero_u, n_mask);

                simd<int, 128> acc[MT];
#pragma unroll
                for (int i = 0; i < MT; ++i) acc[i] = 0;

                for (int k0 = 0; k0 < K; k0 += 32) {
                    // Load B tile [32, 16] int8 in VNNI4 layout directly into GRF (zero SLM, zero barrier!)
                    simd<uint32_t, 128> b_u32;
#pragma unroll
                    for (int k4 = 0; k4 < 8; ++k4) {
                        simd<uint32_t, 16> v = gather<uint32_t, 16>(
                            W_u32, w_row_off + (uint32_t)(k0 + (k4 << 2)), n_mask);
                        b_u32.template select<16, 1>(16 * k4) = merge(v, zero_u, n_mask);
                    }
                    simd<int, 128> bi = b_u32.template bit_cast_view<int>();

                    const int k0_4 = k0 >> 2;
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        const int mi_base = m_base + 8 * i;
                        if (mi_base < M) {
                            simd<int, 64> av = 0;
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const int gm = mi_base + r;
                                if (gm < M) {
                                    av.template select<8, 1>(8 * r) =
                                        block_load<int, 8>(X_i32 + (size_t)gm * K4 + k0_4);
                                }
                            }
                            acc[i] = xmx::dpas<8, 8, int, int, int, int,
                                               xmx::dpas_argument_type::s8,
                                               xmx::dpas_argument_type::s8>(acc[i], bi, av);
                        }
                    }
                }

                // Epilogue: single int32 -> fp32 scale multiply and store
                simd<float, 16> wsc_v = gather<float, 16>(wsc, n_byte_off, n_mask);
                const bool full_n = (n_base + 16 <= N);
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const int mi_base = m_base + 8 * i;
                    if (mi_base < M) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int gm = mi_base + r;
                            if (gm < M) {
                                const float xs = xsc[gm];
                                simd<float, 16> y = simd<float, 16>(acc[i].template select<16, 1>(16 * r)) * (wsc_v * xs);
                                if (full_n) {
                                    block_store<float, 16>(Y_f32 + (size_t)gm * N + n_base, y);
                                } else {
                                    scatter<float, 16>(Y_f32 + (size_t)gm * N, n_byte_off, y, n_mask);
                                }
                            }
                        }
                    }
                }
            });
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    });
}

// Returns true if dispatched via ESIMD INT8 DPAS, false if caller should fall back.
inline bool k_esimd_gemm_q8row_s8(
    sycl::queue& q,
    const uint8_t* W, int N, int K, int N_total,
    const int8_t* X_s8, const float* xsc, float* Y_f32, int M) {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    if ((K & 31) != 0) return false;
    if (!q.get_device().has(sycl::aspect::ext_intel_matrix)) return false;
    if (M >= 32) {
        k_esimd_gemm_q8row_s8_mt<4>(q, W, N, K, N_total, X_s8, xsc, Y_f32, M);
    } else {
        k_esimd_gemm_q8row_s8_mt<2>(q, W, N, K, N_total, X_s8, xsc, Y_f32, M);
    }
    return true;
}

#else

inline bool k_esimd_gemm_q8row_s8(
    sycl::queue&, const uint8_t*, int, int, int, const int8_t*, const float*, float*, int) {
    return false;
}

#endif  // INK_SY_HAS_ESIMD_DPAS

}  // namespace ink_sycl
