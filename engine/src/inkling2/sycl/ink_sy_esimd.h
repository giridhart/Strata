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

inline bool ink_sycl_esimd_moe_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("STRATA_INK_SYCL_ESIMD_MOE");
        return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T');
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

// ----------------------------------------------------------------------------
// 2. Zero-SLM, Zero-Barrier ESIMD Native BF16 DPAS GEMM (preserves FP32 range!)
// ----------------------------------------------------------------------------

template <int MT>
struct InkEsimdBf16Tag;

SYCL_ESIMD_FUNCTION inline sycl::ext::intel::esimd::simd<uint16_t, 16> esimd_f32_to_bf16_16(
    sycl::ext::intel::esimd::simd<float, 16> x) {
    using namespace sycl::ext::intel::esimd;
    simd<uint32_t, 16> u = x.template bit_cast_view<uint32_t>();
    simd<uint32_t, 16> lsb = (u >> 16) & 1u;
    simd<uint32_t, 16> rounded = u + (0x7FFFu + lsb);
    return simd<uint16_t, 16>(rounded >> 16);
}

template <int MT>
inline void k_esimd_gemm_bf16_mt(
    sycl::queue& q,
    const uint16_t* W_bf16, int N, int K,
    const float* X_f32, float* Y_f32, int M) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;

    const uint32_t* W_u32 = reinterpret_cast<const uint32_t*>(W_bf16);
    const int n_mt = (M + 8 * MT - 1) / (8 * MT);
    const int n_nt = (N + 15) / 16;

    auto props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};

    q.submit([&](sycl::handler& h) {
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        h.parallel_for<InkEsimdBf16Tag<MT>>(
            sycl::range<2>((size_t)n_mt, (size_t)n_nt), props,
            [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                const int m_base = (int)id[0] * (8 * MT);
                const int n_base = (int)id[1] * 16;

                simd<uint32_t, 16> lane(0, 1);
                simd<uint32_t, 16> zero_u(0u);
                simd<uint32_t, 16> n_idx = (uint32_t)n_base + lane;
                simd_mask<16> n_mask = n_idx < (uint32_t)N;
                simd<uint32_t, 16> n_byte_off = merge(simd<uint32_t, 16>(n_idx << 2), zero_u, n_mask);
                simd<uint32_t, 16> w_row_off = merge(simd<uint32_t, 16>(n_idx * (uint32_t)(K * 2)), zero_u, n_mask);

                simd<float, 128> acc[MT];
#pragma unroll
                for (int i = 0; i < MT; ++i) acc[i] = 0.0f;

                for (int k0 = 0; k0 < K; k0 += 16) {
                    // Load B [16, 16] bf16 directly in VNNI2 layout (2 bf16 per uint32_t = 0 conversion!)
                    simd<uint32_t, 128> b_u32;
#pragma unroll
                    for (int k2 = 0; k2 < 8; ++k2) {
                        simd<uint32_t, 16> v = gather<uint32_t, 16>(
                            W_u32, w_row_off + (uint32_t)((k0 + (k2 << 1)) * 2), n_mask);
                        b_u32.template select<16, 1>(16 * k2) = merge(v, zero_u, n_mask);
                    }
                    simd<int, 128> bi = b_u32.template bit_cast_view<int>();

#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        const int mi_base = m_base + 8 * i;
                        if (mi_base < M) {
                            simd<uint16_t, 128> a_bf16 = 0;
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const int gm = mi_base + r;
                                if (gm < M) {
                                    simd<float, 16> xv = block_load<float, 16>(X_f32 + (size_t)gm * K + k0);
                                    a_bf16.template select<16, 1>(16 * r) = esimd_f32_to_bf16_16(xv);
                                }
                            }
                            simd<int, 64> ai = a_bf16.template bit_cast_view<int>();
                            acc[i] = xmx::dpas<8, 8, float, float, int, int,
                                               xmx::dpas_argument_type::bf16,
                                               xmx::dpas_argument_type::bf16>(acc[i], bi, ai);
                        }
                    }
                }

                const bool full_n = (n_base + 16 <= N);
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const int mi_base = m_base + 8 * i;
                    if (mi_base < M) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int gm = mi_base + r;
                            if (gm < M) {
                                simd<float, 16> y = acc[i].template select<16, 1>(16 * r);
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

inline bool k_esimd_gemm_bf16(
    sycl::queue& q,
    const uint16_t* W_bf16, int N, int K,
    const float* X_f32, float* Y_f32, int M) {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    if ((K & 15) != 0) return false;
    if (!q.get_device().has(sycl::aspect::ext_intel_matrix)) return false;
    if (M >= 32) {
        k_esimd_gemm_bf16_mt<4>(q, W_bf16, N, K, X_f32, Y_f32, M);
    } else {
        k_esimd_gemm_bf16_mt<2>(q, W_bf16, N, K, X_f32, Y_f32, M);
    }
    return true;
}

// ----------------------------------------------------------------------------
// 3. Zero-SLM, Zero-Barrier ESIMD MX8 (Exact-E4M3 FP16 DPAS + FP32 ue8m0 scale)
// ----------------------------------------------------------------------------

template <int MT>
struct InkEsimdMx8Tag;

// Exact FP8 E4M3 -> FP16 bit conversion (every E4M3 value in [-448, 448] is 100% exact in FP16!)
// Pure FP16/uint16 subnormal path: zero FP32 conversions!
SYCL_ESIMD_FUNCTION inline sycl::ext::intel::esimd::simd<uint32_t, 16> esimd_e4m3_to_h16(
    sycl::ext::intel::esimd::simd<uint32_t, 16> c) {
    using namespace sycl::ext::intel::esimd;
    simd<uint32_t, 16> mag = c & 0x7Fu;
    simd<uint32_t, 16> sgn = (c & 0x80u) << 8;
    simd<uint32_t, 16> exp = mag >> 3;
    simd<uint32_t, 16> man = mag & 7u;
    simd<uint32_t, 16> norm_h = sgn | ((exp + 8u) << 10) | (man << 7);
    // Subnormal: (0x2400 | (man << 7)) as FP16 = (8 + man)/512; subtracting 8/512 (=1/64) gives exact man/512!
    simd<uint16_t, 16> sub_bits = (uint16_t)0x2400u | simd<uint16_t, 16>(man << 7);
    simd<sycl::half, 16> sub_hv = sub_bits.template bit_cast_view<sycl::half>() - (sycl::half)(1.0f / 64.0f);
    simd<uint32_t, 16> sub_h = simd<uint32_t, 16>(sub_hv.template bit_cast_view<uint16_t>()) | sgn;
    simd<uint32_t, 16> h = merge(sub_h, norm_h, exp == 0u);
    return merge(simd<uint32_t, 16>(0u), h, mag == 0x7Fu);
}

SYCL_ESIMD_FUNCTION inline sycl::ext::intel::esimd::simd<float, 16> esimd_ue8m0_to_f32(
    sycl::ext::intel::esimd::simd<uint32_t, 16> e) {
    using namespace sycl::ext::intel::esimd;
    simd<uint32_t, 16> bits = e << 23;
    simd<float, 16> norm = bits.template bit_cast_view<float>();
    simd<float, 16> zero_v(5.877471754111438e-39f);
    simd<float, 16> res = merge(zero_v, norm, e == 0u);
    return merge(simd<float, 16>(0.0f), res, e == 255u);
}

// Exact branchless NVFP4 E2M1 -> FP16 conversion (every E2M1 value is 100% exact in FP16)
SYCL_ESIMD_FUNCTION inline sycl::ext::intel::esimd::simd<sycl::half, 16> esimd_e2m1_to_h16(
    sycl::ext::intel::esimd::simd<uint32_t, 16> nib) {
    using namespace sycl::ext::intel::esimd;
    simd<uint16_t, 16> n16 = simd<uint16_t, 16>(nib);
    simd<uint16_t, 16> m = n16 & (uint16_t)7u;
    simd<uint16_t, 16> h = (m << 9) + (uint16_t)0x3800u;
    h.merge(simd<uint16_t, 16>((uint16_t)0x3800u), m == (uint16_t)1u);
    h.merge(simd<uint16_t, 16>((uint16_t)0x0000u), m == (uint16_t)0u);
    h |= ((n16 & (uint16_t)8u) << 12);
    return h.template bit_cast_view<sycl::half>();
}

// SIMD8 SITU(4.0, 25.0): 4 * tanh(clamp(g/4, -15, 15)) * sigmoid(g) * 25 * tanh(clamp(u/25, -15, 15))
SYCL_ESIMD_FUNCTION inline sycl::ext::intel::esimd::simd<float, 8> esimd_tanh_8(
    sycl::ext::intel::esimd::simd<float, 8> x) {
    using namespace sycl::ext::intel::esimd;
    simd<float, 8> ax = abs(x);
    ax.merge(simd<float, 8>(15.0f), ax > 15.0f);
    simd<float, 8> e = exp(-2.0f * ax);
    simd<float, 8> t = (1.0f - e) / (1.0f + e);
    return merge(-t, t, x < 0.0f);
}

SYCL_ESIMD_FUNCTION inline sycl::ext::intel::esimd::simd<float, 8> esimd_situ_act_8(
    sycl::ext::intel::esimd::simd<float, 8> g,
    sycl::ext::intel::esimd::simd<float, 8> u) {
    using namespace sycl::ext::intel::esimd;
    simd<float, 8> gc = g;
    gc.merge(simd<float, 8>(80.0f), gc > 80.0f);
    gc.merge(simd<float, 8>(-80.0f), gc < -80.0f);
    simd<float, 8> sig = 1.0f / (1.0f + exp(-gc));
    simd<float, 8> g_act = 4.0f * esimd_tanh_8(g * 0.25f) * sig;
    simd<float, 8> u_act = 25.0f * esimd_tanh_8(u * 0.04f);
    return g_act * u_act;
}

template <int MT>
inline void k_esimd_gemm_mx8_mt(
    sycl::queue& q,
    const uint8_t* W_mx8, int N, int K, int N_total,
    const float* X_f32, float* Y_f32, int M) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;

    const int n_tot = (N_total > 0) ? N_total : N;
    const int n_blk = K >> 5;
    const uint32_t* W_u32 = reinterpret_cast<const uint32_t*>(W_mx8);
    const uint8_t* S_mx8 = W_mx8 + (size_t)n_tot * K;

    const int n_mt = (M + 8 * MT - 1) / (8 * MT);
    const int n_nt = (N + 15) / 16;

    auto props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};

    q.submit([&](sycl::handler& h) {
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        h.parallel_for<InkEsimdMx8Tag<MT>>(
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
                simd<uint32_t, 16> s_row_off = merge(simd<uint32_t, 16>(n_idx * (uint32_t)n_blk), zero_u, n_mask);

                simd<float, 128> acc[MT];
#pragma unroll
                for (int i = 0; i < MT; ++i) acc[i] = 0.0f;

                // Walk K in 32-element MX8 blocks (2 FP16 DPAS steps per block, 1 FP32 ue8m0 scale!)
                for (int blk = 0; blk < n_blk; ++blk) {
                    const int k_blk = blk << 5;
                    simd<uint32_t, 16> sb_off = s_row_off + (uint32_t)blk;
                    simd<uint32_t, 16> sw_dword = gather<uint32_t, 16>(
                        reinterpret_cast<const uint32_t*>(S_mx8), sb_off & ~3u, n_mask);
                    simd<uint32_t, 16> s_byte = (sw_dword >> ((sb_off & 3u) << 3)) & 0xFFu;
                    simd<float, 16> sc = merge(esimd_ue8m0_to_f32(s_byte), simd<float, 16>(0.0f), n_mask);

                    simd<float, 128> blk_acc[MT];
#pragma unroll
                    for (int i = 0; i < MT; ++i) blk_acc[i] = 0.0f;

#pragma unroll
                    for (int half_b = 0; half_b < 2; ++half_b) {
                        const int k0 = k_blk + (half_b << 4);
                        simd<uint32_t, 128> b_u32;
#pragma unroll
                        for (int k4 = 0; k4 < 4; ++k4) {
                            simd<uint32_t, 16> w4 = gather<uint32_t, 16>(
                                W_u32, w_row_off + (uint32_t)(k0 + (k4 << 2)), n_mask);
                            w4 = merge(w4, zero_u, n_mask);
                            simd<uint32_t, 16> h0 = esimd_e4m3_to_h16(w4 & 0xFFu);
                            simd<uint32_t, 16> h1 = esimd_e4m3_to_h16((w4 >> 8) & 0xFFu);
                            simd<uint32_t, 16> h2 = esimd_e4m3_to_h16((w4 >> 16) & 0xFFu);
                            simd<uint32_t, 16> h3 = esimd_e4m3_to_h16(w4 >> 24);
                            b_u32.template select<16, 1>(16 * (2 * k4 + 0)) = h0 | (h1 << 16);
                            b_u32.template select<16, 1>(16 * (2 * k4 + 1)) = h2 | (h3 << 16);
                        }
                        simd<int, 128> bi = b_u32.template bit_cast_view<int>();

#pragma unroll
                        for (int i = 0; i < MT; ++i) {
                            const int mi_base = m_base + 8 * i;
                            if (mi_base < M) {
                                simd<sycl::half, 128> a_h = 0;
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const int gm = mi_base + r;
                                    if (gm < M) {
                                        simd<float, 16> xv = block_load<float, 16>(X_f32 + (size_t)gm * K + k0);
                                        a_h.template select<16, 1>(16 * r) = simd<sycl::half, 16>(xv);
                                    }
                                }
                                simd<int, 64> ai = a_h.template bit_cast_view<int>();
                                blk_acc[i] = xmx::dpas<8, 8, float, float, int, int,
                                                       xmx::dpas_argument_type::fp16,
                                                       xmx::dpas_argument_type::fp16>(blk_acc[i], bi, ai);
                            }
                        }
                    }

#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (m_base + 8 * i < M) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                acc[i].template select<16, 1>(16 * r) += blk_acc[i].template select<16, 1>(16 * r) * sc;
                            }
                        }
                    }
                }

                const bool full_n = (n_base + 16 <= N);
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const int mi_base = m_base + 8 * i;
                    if (mi_base < M) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int gm = mi_base + r;
                            if (gm < M) {
                                simd<float, 16> y = acc[i].template select<16, 1>(16 * r);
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

inline bool k_esimd_gemm_mx8(
    sycl::queue& q,
    const uint8_t* W_mx8, int N, int K, int N_total,
    const float* X_f32, float* Y_f32, int M) {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    if ((K & 31) != 0) return false;
    if (!q.get_device().has(sycl::aspect::ext_intel_matrix)) return false;
    if (M >= 32) {
        k_esimd_gemm_mx8_mt<4>(q, W_mx8, N, K, N_total, X_f32, Y_f32, M);
    } else {
        k_esimd_gemm_mx8_mt<2>(q, W_mx8, N, K, N_total, X_f32, Y_f32, M);
    }
    return true;
}

// ============================================================================
// 4. Zero-SLM, Zero-Barrier ESIMD DPAS MoE Prefill Kernels (FMT_SF4 & FMT_MX8)
//    Opt-in via STRATA_INK_SYCL_ESIMD_MOE=1.
//    - 2D grid: [max_uniq, 144] (144 N-tiles x 16 rows = 2304 output rows)
//    - SF4: K=16 DPAS step matches 16-weight scale block EXACTLY!
//           e2m1 * e4m3 is 100% bit-exact in FP16 -> zero blk_acc, accumulate
//           directly into FP32 acc[MT], multiply by scalar outer once at end!
//    - MX8: K=32 block = 2 FP16 DPAS steps into blk_acc[MT], scaled by FP32
//           ue8m0 once per 32 weights -> full FP32 dynamic range preserved!
//    - Zero SLM, zero barriers, zero host syncs; handles arbitrary cnt >= 1.
// ============================================================================

template <int MT, int NB> struct InkEsimdMoeGuSf4Tag;
template <int MT, int NB> struct InkEsimdMoeDnSf4Tag;
template <int MT, int NB> struct InkEsimdMoeGuMx8Tag;
template <int MT, int NB> struct InkEsimdMoeDnMx8Tag;
template <int MT, int NB> struct InkEsimdMoeGuSingleSf4Tag;
template <int MT, int NB> struct InkEsimdMoeDnSingleSf4Tag;
template <int MT, int NB> struct InkEsimdMoeGuSingleMx8Tag;
template <int MT, int NB> struct InkEsimdMoeDnSingleMx8Tag;

// Helper: decode 16 SF4 weights (8 packed bytes = w0, w1) for 16 rows into VNNI2 FP16 B-operand [16, 16]
// scaled by per-row E4M3 scale sc_h (exact in FP16!).
SYCL_ESIMD_FUNCTION inline sycl::ext::intel::esimd::simd<int, 128> esimd_decode_sf4_b_tile(
    sycl::ext::intel::esimd::simd<uint32_t, 16> w0,
    sycl::ext::intel::esimd::simd<uint32_t, 16> w1,
    sycl::ext::intel::esimd::simd<sycl::half, 16> sc_h) {
    using namespace sycl::ext::intel::esimd;
    simd<sycl::half, 256> b_h;
#pragma unroll
    for (int k2 = 0; k2 < 4; ++k2) {
        simd<uint32_t, 16> byte_v = (w0 >> (k2 * 8)) & 0xFFu;
        b_h.template select<16, 2>(32 * k2 + 0) = esimd_e2m1_to_h16(byte_v & 0xFu) * sc_h;
        b_h.template select<16, 2>(32 * k2 + 1) = esimd_e2m1_to_h16(byte_v >> 4) * sc_h;
    }
#pragma unroll
    for (int k2 = 0; k2 < 4; ++k2) {
        simd<uint32_t, 16> byte_v = (w1 >> (k2 * 8)) & 0xFFu;
        b_h.template select<16, 2>(32 * (k2 + 4) + 0) = esimd_e2m1_to_h16(byte_v & 0xFu) * sc_h;
        b_h.template select<16, 2>(32 * (k2 + 4) + 1) = esimd_e2m1_to_h16(byte_v >> 4) * sc_h;
    }
    return b_h.template bit_cast_view<int>();
}

// Shared device body for FMT_SF4 w13 + SITU [2304, 2304], NB N-tiles per thread (reuses A across NB!)
template <int MT, int NB>
SYCL_ESIMD_FUNCTION inline void esimd_moe_gu_situ_sf4_body(
    const InkSyExpertDev& ed, int nt_grp, const float* x_in,
    const int* pair_list, int off, int cnt, float* h_act) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;

    const uint8_t* body = ed.body_ptr;
    const float* hdr = reinterpret_cast<const float*>(body);
    const float outer = (hdr[1] != 0.0f) ? (hdr[0] / hdr[1]) : 0.0f;
    const uint8_t* pb = body + 16;
    const uint8_t* sb = pb + 2654208;
    const uint64_t* pb_u64 = reinterpret_cast<const uint64_t*>(pb);
    const uint32_t* sb_u32 = reinterpret_cast<const uint32_t*>(sb);

    const int n_base0 = nt_grp * (16 * NB);
    const int ch_base0 = nt_grp * (8 * NB);
    simd<uint32_t, 16> lane(0, 1);
    simd<uint32_t, 16> n_idx0 = (uint32_t)n_base0 + lane;
    simd<uint32_t, 16> w_row_off0 = n_idx0 * 1152u;
    simd<uint32_t, 16> s_row_off0 = n_idx0 * 144u;

    for (int t0 = 0; t0 < cnt; t0 += 8 * MT) {
        const int mm = (cnt - t0 < 8 * MT) ? (cnt - t0) : (8 * MT);
        int pids[8 * MT];
        int toks[8 * MT];
#pragma unroll
        for (int t = 0; t < 8 * MT; ++t) {
            if (t < mm) {
                const int p = pair_list[off + t0 + t];
                pids[t] = p;
                toks[t] = p >> 3;
            } else {
                pids[t] = 0;
                toks[t] = 0;
            }
        }

        simd<float, 128> acc[MT][NB];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) acc[i][nb] = 0.0f;

        // 144 blocks of 16 weights = 36 groups of 4 blocks (4-byte aligned scale gather!)
        for (int b4 = 0; b4 < 36; ++b4) {
            simd<uint32_t, 16> s4[NB];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                s4[nb] = gather<uint32_t, 16>(sb_u32, s_row_off0 + (uint32_t)(nb * 16 * 144 + b4 * 4));
            }
#pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                const int b = b4 * 4 + sub;
                const int k0 = b << 4;
                const uint32_t b_off = (uint32_t)(b << 3);

                // Load A tile ONCE for all NB N-tiles!
                simd<int, 64> ai[MT];
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (8 * i < mm) {
                        simd<sycl::half, 128> a_h = 0;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int tr = 8 * i + r;
                            if (tr < mm) {
                                simd<float, 16> xv = block_load<float, 16>(x_in + (size_t)toks[tr] * 2304 + k0);
                                a_h.template select<16, 1>(16 * r) = simd<sycl::half, 16>(xv);
                            }
                        }
                        ai[i] = a_h.template bit_cast_view<int>();
                    }
                }

#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    simd<uint32_t, 16> s_byte = (s4[nb] >> (sub * 8)) & 0xFFu;
                    simd<uint16_t, 16> sc_u16 = simd<uint16_t, 16>(esimd_e4m3_to_h16(s_byte));
                    simd<sycl::half, 16> sc_h = sc_u16.template bit_cast_view<sycl::half>();

                    simd<uint64_t, 16> w64 = gather<uint64_t, 16>(pb_u64, w_row_off0 + (uint32_t)(nb * 16 * 1152) + b_off);
                    simd<uint32_t, 16> w0 = simd<uint32_t, 16>(w64);
                    simd<uint32_t, 16> w1 = simd<uint32_t, 16>(w64 >> 32);
                    simd<int, 128> bi = esimd_decode_sf4_b_tile(w0, w1, sc_h);

#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (8 * i < mm) {
                            acc[i][nb] = xmx::dpas<8, 8, float, float, int, int,
                                                   xmx::dpas_argument_type::fp16,
                                                   xmx::dpas_argument_type::fp16>(acc[i][nb], bi, ai[i]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (8 * i < mm) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int tr = 8 * i + r;
                    if (tr < mm) {
                        const size_t out_row = (size_t)pids[tr] * 1152 + ch_base0;
#pragma unroll
                        for (int nb = 0; nb < NB; ++nb) {
                            simd<float, 16> row = acc[i][nb].template select<16, 1>(16 * r) * outer;
                            simd<float, 8> g = row.template select<8, 2>(0);
                            simd<float, 8> u = row.template select<8, 2>(1);
                            simd<float, 8> y = esimd_situ_act_8(g, u);
                            block_store<float, 8>(h_act + out_row + nb * 8, y);
                        }
                    }
                }
            }
        }
    }
}

// Shared device body for FMT_SF4 w2 [2304, 1152] * topk_w[pid], NB N-tiles per thread
template <int MT, int NB>
SYCL_ESIMD_FUNCTION inline void esimd_moe_dn_sf4_body(
    const InkSyExpertDev& ed, int nt_grp, const float* topk_w,
    const int* pair_list, int off, int cnt, const float* h_act, float* y_pairs) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;

    const uint8_t* body = ed.body_ptr;
    const float* hdr = reinterpret_cast<const float*>(body);
    const float outer = (hdr[3] != 0.0f) ? (hdr[2] / hdr[3]) : 0.0f;
    const uint8_t* pb = body + ed.dn_off;
    const uint8_t* sb = pb + 1327104;
    const uint64_t* pb_u64 = reinterpret_cast<const uint64_t*>(pb);
    const uint32_t* sb_u32 = reinterpret_cast<const uint32_t*>(sb);

    const int n_base0 = nt_grp * (16 * NB);
    simd<uint32_t, 16> lane(0, 1);
    simd<uint32_t, 16> n_idx0 = (uint32_t)n_base0 + lane;
    simd<uint32_t, 16> w_row_off0 = n_idx0 * 576u;
    simd<uint32_t, 16> s_row_off0 = n_idx0 * 72u;

    for (int t0 = 0; t0 < cnt; t0 += 8 * MT) {
        const int mm = (cnt - t0 < 8 * MT) ? (cnt - t0) : (8 * MT);
        int pids[8 * MT];
#pragma unroll
        for (int t = 0; t < 8 * MT; ++t) {
            pids[t] = (t < mm) ? pair_list[off + t0 + t] : 0;
        }

        simd<float, 128> acc[MT][NB];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) acc[i][nb] = 0.0f;

        // 72 blocks of 16 weights = 18 groups of 4 blocks (4-byte aligned scale gather!)
        for (int b4 = 0; b4 < 18; ++b4) {
            simd<uint32_t, 16> s4[NB];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                s4[nb] = gather<uint32_t, 16>(sb_u32, s_row_off0 + (uint32_t)(nb * 16 * 72 + b4 * 4));
            }
#pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                const int b = b4 * 4 + sub;
                const int k0 = b << 4;
                const uint32_t b_off = (uint32_t)(b << 3);

                simd<int, 64> ai[MT];
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (8 * i < mm) {
                        simd<sycl::half, 128> a_h = 0;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int tr = 8 * i + r;
                            if (tr < mm) {
                                simd<float, 16> xv = block_load<float, 16>(h_act + (size_t)pids[tr] * 1152 + k0);
                                a_h.template select<16, 1>(16 * r) = simd<sycl::half, 16>(xv);
                            }
                        }
                        ai[i] = a_h.template bit_cast_view<int>();
                    }
                }

#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    simd<uint32_t, 16> s_byte = (s4[nb] >> (sub * 8)) & 0xFFu;
                    simd<uint16_t, 16> sc_u16 = simd<uint16_t, 16>(esimd_e4m3_to_h16(s_byte));
                    simd<sycl::half, 16> sc_h = sc_u16.template bit_cast_view<sycl::half>();

                    simd<uint64_t, 16> w64 = gather<uint64_t, 16>(pb_u64, w_row_off0 + (uint32_t)(nb * 16 * 576) + b_off);
                    simd<uint32_t, 16> w0 = simd<uint32_t, 16>(w64);
                    simd<uint32_t, 16> w1 = simd<uint32_t, 16>(w64 >> 32);
                    simd<int, 128> bi = esimd_decode_sf4_b_tile(w0, w1, sc_h);

#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (8 * i < mm) {
                            acc[i][nb] = xmx::dpas<8, 8, float, float, int, int,
                                                   xmx::dpas_argument_type::fp16,
                                                   xmx::dpas_argument_type::fp16>(acc[i][nb], bi, ai[i]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (8 * i < mm) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int tr = 8 * i + r;
                    if (tr < mm) {
                        const float rw = topk_w[pids[tr]] * outer;
                        const size_t out_row = (size_t)pids[tr] * 2304 + n_base0;
#pragma unroll
                        for (int nb = 0; nb < NB; ++nb) {
                            simd<float, 16> y = acc[i][nb].template select<16, 1>(16 * r) * rw;
                            block_store<float, 16>(y_pairs + out_row + nb * 16, y);
                        }
                    }
                }
            }
        }
    }
}

// Helper: decode 16 MX8 E4M3 weights (2 x uint64_t = 16 bytes) for 16 rows into VNNI2 FP16 B-operand [16, 16]
SYCL_ESIMD_FUNCTION inline sycl::ext::intel::esimd::simd<int, 128> esimd_decode_mx8_b_tile(
    const uint64_t* wb_u64,
    sycl::ext::intel::esimd::simd<uint32_t, 16> row_off,
    uint32_t k0) {
    using namespace sycl::ext::intel::esimd;
    simd<uint32_t, 128> b_u32;
#pragma unroll
    for (int k8 = 0; k8 < 2; ++k8) {
        simd<uint64_t, 16> w64 = gather<uint64_t, 16>(wb_u64, row_off + (k0 + (uint32_t)(k8 << 3)));
        simd<uint32_t, 16> wl = simd<uint32_t, 16>(w64);
        simd<uint32_t, 16> wh = simd<uint32_t, 16>(w64 >> 32);
        {
            simd<uint32_t, 16> h0 = esimd_e4m3_to_h16(wl & 0xFFu);
            simd<uint32_t, 16> h1 = esimd_e4m3_to_h16((wl >> 8) & 0xFFu);
            simd<uint32_t, 16> h2 = esimd_e4m3_to_h16((wl >> 16) & 0xFFu);
            simd<uint32_t, 16> h3 = esimd_e4m3_to_h16(wl >> 24);
            b_u32.template select<16, 1>(16 * (4 * k8 + 0)) = h0 | (h1 << 16);
            b_u32.template select<16, 1>(16 * (4 * k8 + 1)) = h2 | (h3 << 16);
        }
        {
            simd<uint32_t, 16> h0 = esimd_e4m3_to_h16(wh & 0xFFu);
            simd<uint32_t, 16> h1 = esimd_e4m3_to_h16((wh >> 8) & 0xFFu);
            simd<uint32_t, 16> h2 = esimd_e4m3_to_h16((wh >> 16) & 0xFFu);
            simd<uint32_t, 16> h3 = esimd_e4m3_to_h16(wh >> 24);
            b_u32.template select<16, 1>(16 * (4 * k8 + 2)) = h0 | (h1 << 16);
            b_u32.template select<16, 1>(16 * (4 * k8 + 3)) = h2 | (h3 << 16);
        }
    }
    return b_u32.template bit_cast_view<int>();
}

// Shared device body for FMT_MX8 w13 + SITU [2304, 2304], NB N-tiles per thread (reuses A across NB!)
template <int MT, int NB>
SYCL_ESIMD_FUNCTION inline void esimd_moe_gu_situ_mx8_body(
    const InkSyExpertDev& ed, int nt_grp, const float* x_in,
    const int* pair_list, int off, int cnt, float* h_act) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;

    const uint8_t* body = ed.body_ptr;
    const uint64_t* wb_u64 = reinterpret_cast<const uint64_t*>(body);
    const uint32_t* sb_u32 = reinterpret_cast<const uint32_t*>(body + 5308416);

    const int n_base0 = nt_grp * (16 * NB);
    const int ch_base0 = nt_grp * (8 * NB);
    simd<uint32_t, 16> lane(0, 1);
    simd<uint32_t, 16> n_idx0 = (uint32_t)n_base0 + lane;
    simd<uint32_t, 16> w_row_off0 = n_idx0 * 2304u;
    simd<uint32_t, 16> s_row_off0 = n_idx0 * 72u;

    for (int t0 = 0; t0 < cnt; t0 += 8 * MT) {
        const int mm = (cnt - t0 < 8 * MT) ? (cnt - t0) : (8 * MT);
        int pids[8 * MT];
        int toks[8 * MT];
#pragma unroll
        for (int t = 0; t < 8 * MT; ++t) {
            if (t < mm) {
                const int p = pair_list[off + t0 + t];
                pids[t] = p;
                toks[t] = p >> 3;
            } else {
                pids[t] = 0;
                toks[t] = 0;
            }
        }

        simd<float, 128> acc[MT][NB];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) acc[i][nb] = 0.0f;

        // 72 blocks of 32 weights = 18 groups of 4 blocks (4-byte aligned scale gather!)
        for (int b4 = 0; b4 < 18; ++b4) {
            simd<uint32_t, 16> s4[NB];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                s4[nb] = gather<uint32_t, 16>(sb_u32, s_row_off0 + (uint32_t)(nb * 16 * 72 + b4 * 4));
            }
#pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                const int blk = b4 * 4 + sub;
                const int k_blk = blk << 5;

                // Load both K=16 halves of A ONCE for all NB N-tiles!
                simd<int, 64> ai0[MT], ai1[MT];
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (8 * i < mm) {
                        simd<sycl::half, 128> a0 = 0, a1 = 0;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int tr = 8 * i + r;
                            if (tr < mm) {
                                const float* xp = x_in + (size_t)toks[tr] * 2304 + k_blk;
                                a0.template select<16, 1>(16 * r) = simd<sycl::half, 16>(block_load<float, 16>(xp));
                                a1.template select<16, 1>(16 * r) = simd<sycl::half, 16>(block_load<float, 16>(xp + 16));
                            }
                        }
                        ai0[i] = a0.template bit_cast_view<int>();
                        ai1[i] = a1.template bit_cast_view<int>();
                    }
                }

#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    simd<uint32_t, 16> s_byte = (s4[nb] >> (sub * 8)) & 0xFFu;
                    simd<float, 16> sc = esimd_ue8m0_to_f32(s_byte);
                    simd<uint32_t, 16> ro = w_row_off0 + (uint32_t)(nb * 16 * 2304);

                    simd<float, 128> blk_acc[MT];
#pragma unroll
                    for (int i = 0; i < MT; ++i) blk_acc[i] = 0.0f;

                    simd<int, 128> bi0 = esimd_decode_mx8_b_tile(wb_u64, ro, (uint32_t)k_blk);
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (8 * i < mm) {
                            blk_acc[i] = xmx::dpas<8, 8, float, float, int, int,
                                                   xmx::dpas_argument_type::fp16,
                                                   xmx::dpas_argument_type::fp16>(blk_acc[i], bi0, ai0[i]);
                        }
                    }

                    simd<int, 128> bi1 = esimd_decode_mx8_b_tile(wb_u64, ro, (uint32_t)(k_blk + 16));
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (8 * i < mm) {
                            blk_acc[i] = xmx::dpas<8, 8, float, float, int, int,
                                                   xmx::dpas_argument_type::fp16,
                                                   xmx::dpas_argument_type::fp16>(blk_acc[i], bi1, ai1[i]);
                        }
                    }

#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (8 * i < mm) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                acc[i][nb].template select<16, 1>(16 * r) += blk_acc[i].template select<16, 1>(16 * r) * sc;
                            }
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (8 * i < mm) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int tr = 8 * i + r;
                    if (tr < mm) {
                        const size_t out_row = (size_t)pids[tr] * 1152 + ch_base0;
#pragma unroll
                        for (int nb = 0; nb < NB; ++nb) {
                            simd<float, 16> row = acc[i][nb].template select<16, 1>(16 * r);
                            simd<float, 8> g = row.template select<8, 2>(0);
                            simd<float, 8> u = row.template select<8, 2>(1);
                            simd<float, 8> y = esimd_situ_act_8(g, u);
                            block_store<float, 8>(h_act + out_row + nb * 8, y);
                        }
                    }
                }
            }
        }
    }
}

// Shared device body for FMT_MX8 w2 [2304, 1152] * topk_w[pid], NB N-tiles per thread
template <int MT, int NB>
SYCL_ESIMD_FUNCTION inline void esimd_moe_dn_mx8_body(
    const InkSyExpertDev& ed, int nt_grp, const float* topk_w,
    const int* pair_list, int off, int cnt, const float* h_act, float* y_pairs) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;

    const uint8_t* wb = ed.body_ptr + ed.dn_off;
    const uint64_t* wb_u64 = reinterpret_cast<const uint64_t*>(wb);
    const uint32_t* sb_u32 = reinterpret_cast<const uint32_t*>(wb + 2654208);

    const int n_base0 = nt_grp * (16 * NB);
    simd<uint32_t, 16> lane(0, 1);
    simd<uint32_t, 16> n_idx0 = (uint32_t)n_base0 + lane;
    simd<uint32_t, 16> w_row_off0 = n_idx0 * 1152u;
    simd<uint32_t, 16> s_row_off0 = n_idx0 * 36u;

    for (int t0 = 0; t0 < cnt; t0 += 8 * MT) {
        const int mm = (cnt - t0 < 8 * MT) ? (cnt - t0) : (8 * MT);
        int pids[8 * MT];
#pragma unroll
        for (int t = 0; t < 8 * MT; ++t) {
            pids[t] = (t < mm) ? pair_list[off + t0 + t] : 0;
        }

        simd<float, 128> acc[MT][NB];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) acc[i][nb] = 0.0f;

        // 36 blocks of 32 weights = 9 groups of 4 blocks (4-byte aligned scale gather!)
        for (int b4 = 0; b4 < 9; ++b4) {
            simd<uint32_t, 16> s4[NB];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                s4[nb] = gather<uint32_t, 16>(sb_u32, s_row_off0 + (uint32_t)(nb * 16 * 36 + b4 * 4));
            }
#pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                const int blk = b4 * 4 + sub;
                const int k_blk = blk << 5;

                simd<int, 64> ai0[MT], ai1[MT];
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (8 * i < mm) {
                        simd<sycl::half, 128> a0 = 0, a1 = 0;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int tr = 8 * i + r;
                            if (tr < mm) {
                                const float* xp = h_act + (size_t)pids[tr] * 1152 + k_blk;
                                a0.template select<16, 1>(16 * r) = simd<sycl::half, 16>(block_load<float, 16>(xp));
                                a1.template select<16, 1>(16 * r) = simd<sycl::half, 16>(block_load<float, 16>(xp + 16));
                            }
                        }
                        ai0[i] = a0.template bit_cast_view<int>();
                        ai1[i] = a1.template bit_cast_view<int>();
                    }
                }

#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    simd<uint32_t, 16> s_byte = (s4[nb] >> (sub * 8)) & 0xFFu;
                    simd<float, 16> sc = esimd_ue8m0_to_f32(s_byte);
                    simd<uint32_t, 16> ro = w_row_off0 + (uint32_t)(nb * 16 * 1152);

                    simd<float, 128> blk_acc[MT];
#pragma unroll
                    for (int i = 0; i < MT; ++i) blk_acc[i] = 0.0f;

                    simd<int, 128> bi0 = esimd_decode_mx8_b_tile(wb_u64, ro, (uint32_t)k_blk);
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (8 * i < mm) {
                            blk_acc[i] = xmx::dpas<8, 8, float, float, int, int,
                                                   xmx::dpas_argument_type::fp16,
                                                   xmx::dpas_argument_type::fp16>(blk_acc[i], bi0, ai0[i]);
                        }
                    }

                    simd<int, 128> bi1 = esimd_decode_mx8_b_tile(wb_u64, ro, (uint32_t)(k_blk + 16));
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (8 * i < mm) {
                            blk_acc[i] = xmx::dpas<8, 8, float, float, int, int,
                                                   xmx::dpas_argument_type::fp16,
                                                   xmx::dpas_argument_type::fp16>(blk_acc[i], bi1, ai1[i]);
                        }
                    }

#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (8 * i < mm) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                acc[i][nb].template select<16, 1>(16 * r) += blk_acc[i].template select<16, 1>(16 * r) * sc;
                            }
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (8 * i < mm) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int tr = 8 * i + r;
                    if (tr < mm) {
                        const float rw = topk_w[pids[tr]];
                        const size_t out_row = (size_t)pids[tr] * 2304 + n_base0;
#pragma unroll
                        for (int nb = 0; nb < NB; ++nb) {
                            simd<float, 16> y = acc[i][nb].template select<16, 1>(16 * r) * rw;
                            block_store<float, 16>(y_pairs + out_row + nb * 16, y);
                        }
                    }
                }
            }
        }
    }
}

template <int MT, int NB>
inline void ink_esimd_moe_gu_situ_sf4_mt_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt,
    const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act) {
    auto props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};
    constexpr size_t kNGrps = 144u / (size_t)NB;
    q.submit([&](sycl::handler& h) {
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        h.parallel_for<InkEsimdMoeGuSf4Tag<MT, NB>>(
            sycl::range<2>((size_t)max_uniq, kNGrps), props,
            [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                const int y = (int)id[0];
                if (y >= n_uniq_dev[0]) return;
                const int e = uexp[y];
                const int off = uoff[y];
                const int cnt = ucnt[y];
                if (cnt <= 0) return;
                const InkSyExpertDev ed = ex_layer[e];
                if (ed.gu_code != FMT_SF4) return;
                esimd_moe_gu_situ_sf4_body<MT, NB>(ed, (int)id[1], x_in, pair_list, off, cnt, h_act);
            });
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    });
}

template <int MT, int NB>
inline void ink_esimd_moe_dn_sf4_mt_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt,
    const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs) {
    auto props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};
    constexpr size_t kNGrps = 144u / (size_t)NB;
    q.submit([&](sycl::handler& h) {
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        h.parallel_for<InkEsimdMoeDnSf4Tag<MT, NB>>(
            sycl::range<2>((size_t)max_uniq, kNGrps), props,
            [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                const int y = (int)id[0];
                if (y >= n_uniq_dev[0]) return;
                const int e = uexp[y];
                const int off = uoff[y];
                const int cnt = ucnt[y];
                if (cnt <= 0) return;
                const InkSyExpertDev ed = ex_layer[e];
                if (ed.dn_code != FMT_SF4) return;
                esimd_moe_dn_sf4_body<MT, NB>(ed, (int)id[1], topk_w, pair_list, off, cnt, h_act, y_pairs);
            });
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    });
}

template <int MT, int NB>
inline void ink_esimd_moe_gu_situ_mx8_mt_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt,
    const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act) {
    auto props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};
    constexpr size_t kNGrps = 144u / (size_t)NB;
    q.submit([&](sycl::handler& h) {
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        h.parallel_for<InkEsimdMoeGuMx8Tag<MT, NB>>(
            sycl::range<2>((size_t)max_uniq, kNGrps), props,
            [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                const int y = (int)id[0];
                if (y >= n_uniq_dev[0]) return;
                const int e = uexp[y];
                const int off = uoff[y];
                const int cnt = ucnt[y];
                if (cnt <= 0) return;
                const InkSyExpertDev ed = ex_layer[e];
                if (ed.gu_code != FMT_MX8) return;
                esimd_moe_gu_situ_mx8_body<MT, NB>(ed, (int)id[1], x_in, pair_list, off, cnt, h_act);
            });
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    });
}

template <int MT, int NB>
inline void ink_esimd_moe_dn_mx8_mt_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt,
    const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs) {
    auto props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};
    constexpr size_t kNGrps = 144u / (size_t)NB;
    q.submit([&](sycl::handler& h) {
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        h.parallel_for<InkEsimdMoeDnMx8Tag<MT, NB>>(
            sycl::range<2>((size_t)max_uniq, kNGrps), props,
            [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                const int y = (int)id[0];
                if (y >= n_uniq_dev[0]) return;
                const int e = uexp[y];
                const int off = uoff[y];
                const int cnt = ucnt[y];
                if (cnt <= 0) return;
                const InkSyExpertDev ed = ex_layer[e];
                if (ed.dn_code != FMT_MX8) return;
                esimd_moe_dn_mx8_body<MT, NB>(ed, (int)id[1], topk_w, pair_list, off, cnt, h_act, y_pairs);
            });
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    });
}

inline bool ink_esimd_moe_gu_situ_sf4_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt,
    const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int m_hint = 64) {
    if (max_uniq <= 0) return true;
    if (!q.get_device().has(sycl::aspect::ext_intel_matrix)) return false;
    if (m_hint >= 128)
        ink_esimd_moe_gu_situ_sf4_mt_q<4, 2>(q, ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act);
    else
        ink_esimd_moe_gu_situ_sf4_mt_q<2, 2>(q, ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act);
    return true;
}

inline bool ink_esimd_moe_dn_sf4_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt,
    const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs, int m_hint = 64) {
    if (max_uniq <= 0) return true;
    if (!q.get_device().has(sycl::aspect::ext_intel_matrix)) return false;
    if (m_hint >= 128)
        ink_esimd_moe_dn_sf4_mt_q<4, 2>(q, ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs);
    else
        ink_esimd_moe_dn_sf4_mt_q<2, 2>(q, ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs);
    return true;
}

inline bool ink_esimd_moe_gu_situ_mx8_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt,
    const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int m_hint = 64) {
    if (max_uniq <= 0) return true;
    if (!q.get_device().has(sycl::aspect::ext_intel_matrix)) return false;
    if (m_hint >= 128)
        ink_esimd_moe_gu_situ_mx8_mt_q<4, 2>(q, ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act);
    else
        ink_esimd_moe_gu_situ_mx8_mt_q<2, 2>(q, ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act);
    return true;
}

inline bool ink_esimd_moe_dn_mx8_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt,
    const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs, int m_hint = 64) {
    if (max_uniq <= 0) return true;
    if (!q.get_device().has(sycl::aspect::ext_intel_matrix)) return false;
    if (m_hint >= 128)
        ink_esimd_moe_dn_mx8_mt_q<4, 2>(q, ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs);
    else
        ink_esimd_moe_dn_mx8_mt_q<2, 2>(q, ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs);
    return true;
}

template <int MT, int NB>
inline sycl::event ink_esimd_moe_single_mt_q(
    sycl::queue& q,
    InkSyExpertDev ed, const float* x_in, const float* topk_w,
    const int* pair_list, int off, int cnt,
    float* h_act, float* y_pairs) {
    auto props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};
    constexpr size_t kNGrps = 144u / (size_t)NB;

    q.submit([&](sycl::handler& h) {
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        if (ed.gu_code == FMT_SF4) {
            h.parallel_for<InkEsimdMoeGuSingleSf4Tag<MT, NB>>(
                sycl::range<1>(kNGrps), props,
                [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                    esimd_moe_gu_situ_sf4_body<MT, NB>(ed, (int)id[0], x_in, pair_list, off, cnt, h_act);
                });
        } else {
            h.parallel_for<InkEsimdMoeGuSingleMx8Tag<MT, NB>>(
                sycl::range<1>(kNGrps), props,
                [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                    esimd_moe_gu_situ_mx8_body<MT, NB>(ed, (int)id[0], x_in, pair_list, off, cnt, h_act);
                });
        }
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    });

    return q.submit([&](sycl::handler& h) {
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        if (ed.dn_code == FMT_SF4) {
            h.parallel_for<InkEsimdMoeDnSingleSf4Tag<MT, NB>>(
                sycl::range<1>(kNGrps), props,
                [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                    esimd_moe_dn_sf4_body<MT, NB>(ed, (int)id[0], topk_w, pair_list, off, cnt, h_act, y_pairs);
                });
        } else {
            h.parallel_for<InkEsimdMoeDnSingleMx8Tag<MT, NB>>(
                sycl::range<1>(kNGrps), props,
                [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                    esimd_moe_dn_mx8_body<MT, NB>(ed, (int)id[0], topk_w, pair_list, off, cnt, h_act, y_pairs);
                });
        }
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    });
}

// Single-expert ESIMD DPAS MoE wrappers for hybrid ping-pong prefill streaming (returns sycl::event on w2)
inline bool ink_esimd_moe_single_q(
    sycl::queue& q,
    InkSyExpertDev ed, const float* x_in, const float* topk_w,
    const int* pair_list, int off, int cnt,
    float* h_act, float* y_pairs, sycl::event* out_ev = nullptr) {
    if (cnt <= 0) return true;
    if ((ed.gu_code != FMT_SF4 && ed.gu_code != FMT_MX8) ||
        (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8)) {
        return false;
    }
    if (!q.get_device().has(sycl::aspect::ext_intel_matrix)) return false;

    sycl::event ev = (cnt >= 24)
        ? ink_esimd_moe_single_mt_q<4, 2>(q, ed, x_in, topk_w, pair_list, off, cnt, h_act, y_pairs)
        : ink_esimd_moe_single_mt_q<2, 2>(q, ed, x_in, topk_w, pair_list, off, cnt, h_act, y_pairs);
    if (out_ev) *out_ev = ev;
    return true;
}

#else

inline bool k_esimd_gemm_q8row_s8(
    sycl::queue&, const uint8_t*, int, int, int, const int8_t*, const float*, float*, int) {
    return false;
}
inline bool k_esimd_gemm_bf16(
    sycl::queue&, const uint16_t*, int, int, const float*, float*, int) {
    return false;
}
inline bool k_esimd_gemm_mx8(
    sycl::queue&, const uint8_t*, int, int, int, const float*, float*, int) {
    return false;
}
inline bool ink_esimd_moe_gu_situ_sf4_q(
    sycl::queue&, const InkSyExpertDev*, const float*, const int*, const int*, const int*,
    const int*, const int*, int, float*, int = 64) {
    return false;
}
inline bool ink_esimd_moe_dn_sf4_q(
    sycl::queue&, const InkSyExpertDev*, const float*, const int*, const int*, const int*,
    const int*, const int*, int, const float*, float*, int = 64) {
    return false;
}
inline bool ink_esimd_moe_gu_situ_mx8_q(
    sycl::queue&, const InkSyExpertDev*, const float*, const int*, const int*, const int*,
    const int*, const int*, int, float*, int = 64) {
    return false;
}
inline bool ink_esimd_moe_dn_mx8_q(
    sycl::queue&, const InkSyExpertDev*, const float*, const int*, const int*, const int*,
    const int*, const int*, int, const float*, float*, int = 64) {
    return false;
}
inline bool ink_esimd_moe_single_q(
    sycl::queue&, InkSyExpertDev, const float*, const float*,
    const int*, int, int, float*, float*, sycl::event* = nullptr) {
    return false;
}

#endif  // INK_SY_HAS_ESIMD_DPAS

}  // namespace ink_sycl
