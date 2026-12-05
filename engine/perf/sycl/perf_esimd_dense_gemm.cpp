// engine/perf/sycl/perf_esimd_dense_gemm.cpp
// Qwen3.8-Flash-Next dense GEMM parity & throughput selector benchmark comparing:
//   1. Ours xmx_gemm    : native SYCL joint_matrix 32x64/SG, GM=2, GRF256, no SLM (src/kernels/sycl/xmx_gemm.cpp)
//   2. Upstr ESIMD16x32 : upstream v0.2.25 launch_esimd (2D block loads, transposed VNNI-2 B, 16x32 tile, PF=2, GRF256)
//   3. Cand  ESIMD32x32 : 32x32 ESIMD variant (MT=4, NT=2, PF=2, GRF256; 2x B reuse per thread)
//   4. Upstr Packed-B   : upstream v0.2.25 launch_pk (SLM-staged packed-B BM=128 joint_matrix)
//
// Covers EVERY dense GEMM shape used by Qwen3.8-Flash-Next (flash_next, 36 GDN + 12 QSA = 48 layers):
//   - QSA gated Q       (12288 x 2560)  x12
//   - GDN attn_qkv      (10240 x 2560)  x36
//   - GDN attn_gate z   ( 6144 x 2560)  x36
//   - GDN/QSA out proj  ( 2560 x 6144)  x48
//   - HC down           (  320 x 10240) x96
//   - HC up             (10240 x  320)  x96
//   - Shexp gate + up   (  640 x 2560)  x96
//   - Shexp down        ( 2560 x  640)  x48
//   - Router/QSA kv/iq  (  512 x 2560)  x84  (48 router + 24 QSA k/v + 12 QSA idx_q)
//   - QSA idx_k         (  128 x 2560)  x12
//   - GDN alpha + beta  (   48 x 2560)  x72  (narrow N)
//   - PLE value         ( 2560 x 2560)  x48
//   - PLE key           (  256 x 2560)  x48
// Plus beta=1.0 (accumulate=true) parity & speed checks (lo-plane split precision / loop adapters).
//
// Usage:
//   perf_esimd_dense_gemm [bf16|f16|both] [iters] [quick|standard|full|T1,T2,...]
// MIT License - Copyright (c) 2026 Strata contributors

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#if __has_include(<sycl/ext/intel/esimd.hpp>)
#include <sycl/ext/intel/esimd.hpp>
#define BENCH_HAS_ESIMD 1
#else
#define BENCH_HAS_ESIMD 0
#endif

#include "strata/core/geometry.hpp"
#include "strata/kernels/xmx_gemm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace jm = sycl::ext::oneapi::experimental::matrix;
using bf16 = sycl::ext::oneapi::bfloat16;

static uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static float bf2f(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static uint16_t f2h(float f) { return sycl::bit_cast<uint16_t>(sycl::half(f)); }
static float h2f(uint16_t h) { return (float)sycl::bit_cast<sycl::half>(h); }

// -----------------------------------------------------------------------------
// Upstream v0.2.25 Packed-B SLM BM=128 GEMM (from engine/sycl/src/prefill/xmx_dense_gemm.dp.cpp)
// -----------------------------------------------------------------------------
constexpr int kSbLd = 136;

template <class T, class Name>
void launch_upstream_pk(sycl::queue& q, const T* W, int lda, const T* X, int ldx,
                        float* Y, int ldy, int N, int Tn, int K, float beta) {
    constexpr int KS = 32, KP = KS / 2, NK16 = KS / 16;
    const int nbm = (Tn + 127) / 128, nbn = (N + 63) / 64;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<T, 1> sA(128 * KS, h);
        sycl::local_accessor<T, 1> sB(KP * kSbLd, h);
        sycl::local_accessor<float, 1> sC(16 * 128, h);
        h.parallel_for<Name>(sycl::nd_range<1>((size_t)nbm * nbn * 256, 256),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                const int gid = (int)it.get_group(0);
                const int bn = gid % nbn, bm = gid / nbn;
                const int tid = (int)it.get_local_id(0);
                const int sgi = tid >> 4, lane = tid & 15;
                const int m_base = bm * 128, n_base = bn * 64;
                const int sg_m = sgi >> 1, sg_n = sgi & 1;
                auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
                uint16_t* sA_u16 = reinterpret_cast<uint16_t*>(sA_mp.get());
                auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
                uint32_t* sB_u32 = reinterpret_cast<uint32_t*>(sB_mp.get());
                float* sC_f = sC.template get_multi_ptr<sycl::access::decorated::no>().get();
                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c00, c10, c01, c11;
                jm::joint_matrix<sycl::sub_group, T, jm::use::a, 8, 16, jm::layout::row_major> a0, a1;
                jm::joint_matrix<sycl::sub_group, T, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
                jm::joint_matrix_fill(sg, c00, 0.0f);
                jm::joint_matrix_fill(sg, c10, 0.0f);
                jm::joint_matrix_fill(sg, c01, 0.0f);
                jm::joint_matrix_fill(sg, c11, 0.0f);
                const int ra = tid >> 1, ka = (tid & 1) * (KS / 2);
                const int gm = m_base + ra;
                for (int k0 = 0; k0 < K; k0 += KS) {
                    sycl::vec<uint16_t, 8> xv[KS / 16];
#pragma unroll
                    for (int v = 0; v < KS / 16; ++v) xv[v] = sycl::vec<uint16_t, 8>(0);
                    if (gm < Tn) {
                        const uint16_t* xp = reinterpret_cast<const uint16_t*>(X) + (size_t)gm * ldx + k0 + ka;
#pragma unroll
                        for (int v = 0; v < KS / 16; ++v) xv[v] = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(xp + 8 * v);
                    }
#pragma unroll
                    for (int v = 0; v < KS / 16; ++v) *reinterpret_cast<sycl::vec<uint16_t, 8>*>(&sA_u16[ra * KS + ka + 8 * v]) = xv[v];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int n = p * 16 + sgi;
                        const int gn = n_base + n;
                        const uint32_t* wp = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(W) + (size_t)gn * lda + k0);
#pragma unroll
                        for (int kb = 0; kb < KS / 32; ++kb)
                            sB_u32[(lane + 16 * kb) * (kSbLd / 2) + n] = (gn < N) ? wp[lane + 16 * kb] : 0u;
                    }
                    sycl::group_barrier(it.get_group());
#pragma unroll
                    for (int ks = 0; ks < NK16; ++ks) {
                        auto pB = sB_mp + ks * 8 * kSbLd + sg_n * 64;
                        jm::joint_matrix_load(sg, b0, pB, kSbLd);
                        jm::joint_matrix_load(sg, b1, pB + 32, kSbLd);
                        jm::joint_matrix_load(sg, a0, sA_mp + (sg_m * 8) * KS + ks * 16, KS);
                        jm::joint_matrix_load(sg, a1, sA_mp + (64 + sg_m * 8) * KS + ks * 16, KS);
                        jm::joint_matrix_mad(sg, c00, a0, b0, c00);
                        jm::joint_matrix_mad(sg, c10, a0, b1, c10);
                        jm::joint_matrix_mad(sg, c01, a1, b0, c01);
                        jm::joint_matrix_mad(sg, c11, a1, b1, c11);
                    }
                    sycl::group_barrier(it.get_group());
                }
                float* pS = sC_f + sgi * 128;
                const int col0 = n_base + sg_n * 32 + lane, col1 = col0 + 16;
                auto epi = [&](auto& acc, int m_off, int col) {
                    jm::joint_matrix_store(sg, acc,
                        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(pS),
                        16, jm::layout::row_major);
                    sycl::group_barrier(sg);
                    float hv[8];
                    for (int r = 0; r < 8; ++r) hv[r] = pS[r * 16 + lane];
                    sycl::group_barrier(sg);
                    if (col < N) {
                        for (int r = 0; r < 8; ++r) {
                            const int g = m_base + m_off + sg_m * 8 + r;
                            if (g < Tn) {
                                float* y = Y + (size_t)g * ldy + col;
                                *y = (beta == 0.0f) ? hv[r] : (hv[r] + beta * *y);
                            }
                        }
                    }
                };
                epi(c00, 0, col0);
                epi(c10, 0, col1);
                epi(c01, 64, col0);
                epi(c11, 64, col1);
            });
    });
}

class BenchPkF16;
class BenchPkBf16;

// -----------------------------------------------------------------------------
// Upstream v0.2.25 ESIMD 2D-Block-Load GEMM (16x32 and 32x32 variants, PF=2, 4x4 swizzle)
// -----------------------------------------------------------------------------
#if BENCH_HAS_ESIMD
template <bool BF16, int MT, int NT, int PF>
struct EsimdGemmKernel {
    const uint32_t* Au;
    const uint32_t* Wu;
    float* Y;
    unsigned a_w, a_h, a_p;
    unsigned b_w, b_h, b_p;
    unsigned y_w, y_h, y_p;
    int gmb, ntm, ntn, K;
    float beta;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        constexpr int TM = MT * 8, TN = NT * 16;
        constexpr auto PA = BF16 ? xmx::dpas_argument_type::bf16 : xmx::dpas_argument_type::fp16;
        const int gid = (int)it.get_group(0);
        const int grp = 4, per = grp * grp;
        const int g = gid / per, r = gid % per;
        const int mt = ((g % gmb) * grp + r / grp);
        const int nt = ((g / gmb) * grp + r % grp);
        if (mt >= ntm || nt >= ntn) return;
        const int m0 = mt * TM, n0 = nt * TN;
        simd<float, 128> acc[MT][NT];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j) acc[i][j] = 0.0f;
        for (int k = 0; k < K; k += 16) {
            const int kd = k / 2;
            simd<uint32_t, TM * 8> a = load_2d<uint32_t, 8, TM, 1, false, false>(Au, a_w, a_h, a_p, kd, m0);
            simd<int, 128> b[NT];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                simd<uint32_t, 128> bw = load_2d<uint32_t, 8, 16, 1, true, false>(Wu, b_w, b_h, b_p, kd, n0 + 16 * j);
                b[j] = bw.template bit_cast_view<int>();
            }
            if constexpr (PF > 0) {
                if (k + 16 * PF < K) {
                    sycl::ext::oneapi::experimental::properties pfp{
                        cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
                    const int kp = (k + 16 * PF) / 2;
                    prefetch_2d<uint32_t, 8, TM, 1>(Au, a_w, a_h, a_p, kp, m0, pfp);
#pragma unroll
                    for (int j = 0; j < NT; ++j) prefetch_2d<uint32_t, 8, 16, 1>(Wu, b_w, b_h, b_p, kp, n0 + 16 * j, pfp);
                }
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                simd<uint32_t, 64> au = a.template select<64, 1>(64 * i);
                simd<int, 64> ai = au.template bit_cast_view<int>();
#pragma unroll
                for (int j = 0; j < NT; ++j)
                    acc[i][j] = xmx::dpas<8, 8, float, float, int, int, PA, PA>(acc[i][j], b[j], ai);
            }
        }
#pragma unroll
        for (int i = 0; i < MT; ++i) {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (beta != 0.0f) {
                    simd<float, 128> cur = load_2d<float, 16, 8>(Y, y_w, y_h, y_p, n0 + 16 * j, m0 + 8 * i);
                    acc[i][j] = acc[i][j] + beta * cur;
                }
                store_2d<float, 16, 8>(Y, y_w, y_h, y_p, n0 + 16 * j, m0 + 8 * i, acc[i][j]);
            }
        }
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};

template <bool BF16, int MT, int NT, int PF, class Name>
void launch_upstream_esimd(sycl::queue& q, const uint16_t* W, int lda, const uint16_t* X, int ldx,
                           float* Y, int ldy, int N, int Tn, int K, float beta) {
    constexpr int TM = MT * 8, TN = NT * 16;
    const int ntm = (Tn + TM - 1) / TM, ntn = (N + TN - 1) / TN;
    const int gmb = (ntm + 3) / 4, gnb = (ntn + 3) / 4;
    const uint32_t* Au = reinterpret_cast<const uint32_t*>(X);
    const uint32_t* Wu = reinterpret_cast<const uint32_t*>(W);
    const unsigned a_w = (unsigned)K * 2 - 1, a_h = (unsigned)Tn - 1, a_p = (unsigned)ldx * 2 - 1;
    const unsigned b_w = (unsigned)K * 2 - 1, b_h = (unsigned)N - 1, b_p = (unsigned)lda * 2 - 1;
    const unsigned y_w = (unsigned)N * 4 - 1, y_h = (unsigned)Tn - 1, y_p = (unsigned)ldy * 4 - 1;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<Name>(
            sycl::nd_range<1>((size_t)gmb * gnb * 16, 1),
            EsimdGemmKernel<BF16, MT, NT, PF>{Au, Wu, Y, a_w, a_h, a_p, b_w, b_h, b_p, y_w, y_h, y_p, gmb, ntm, ntn, K, beta});
    });
}

class BenchEs16x32F16;
class BenchEs16x32Bf16;
class BenchEs32x32F16;
class BenchEs32x32Bf16;
#endif

static double check_err(const std::vector<float>& y, const std::vector<uint16_t>& x, const std::vector<uint16_t>& w,
                        int T, int N, int K, bool bf, float beta, float init_y, std::mt19937& rng) {
    double maxrel = 0.0;
    for (int s = 0; s < 64; ++s) {
        const int t = (int)(rng() % (unsigned)T);
        const int n = (int)(rng() % (unsigned)N);
        double ref = (double)beta * (double)init_y;
        for (int kk = 0; kk < K; ++kk) {
            const double xv = bf ? bf2f(x[(size_t)t * K + kk]) : h2f(x[(size_t)t * K + kk]);
            const double wv = bf ? bf2f(w[(size_t)n * K + kk]) : h2f(w[(size_t)n * K + kk]);
            ref += xv * wv;
        }
        const double got = y[(size_t)t * N + n];
        maxrel = std::fmax(maxrel, std::fabs(got - ref) / (std::fabs(ref) + 1e-3 * std::sqrt((double)K)));
    }
    return maxrel;
}

struct ModelShape {
    const char* name;
    int N;
    int K;
    int calls_per_model;  // total calls across 48 layers of Qwen3.8-Flash-Next (36 GDN + 12 QSA)
};

// Complete set of xmx_gemm-eligible dense GEMM shapes for Qwen3.8-Flash-Next (flash_next)
static const ModelShape kFlashNextShapes[] = {
    {"qsa_q (gated)",  12288,  2560, 12},
    {"gdn_qkv",        10240,  2560, 36},
    {"gdn_z (gate)",    6144,  2560, 36},
    {"gdn/qsa_out",     2560,  6144, 48},
    {"hc_down",          320, 10240, 96},
    {"hc_up",          10240,   320, 96},
    {"shexp_gate/up",    640,  2560, 96},
    {"shexp_down",      2560,   640, 48},
    {"rtr/kv/idx_q",     512,  2560, 84},  // 48 moe router + 24 QSA k/v + 12 QSA idx_q
    {"qsa_idx_k",        128,  2560, 12},
    {"gdn_ab (narrow)",   48,  2560, 72},  // 36 alpha + 36 beta
    {"ple_val",         2560,  2560, 48},
    {"ple_key",          256,  2560, 48},
};

// Complete Qwen4-35B-A3B (q4_lite, 30 GDN + 10 QSA = 40 layers) dense GEMM shape mix
static const ModelShape kQ4LiteShapes[] = {
    {"qsa_q (gated)",   8192,  2048, 10},
    {"gdn_qkv",         8192,  2048, 30},
    {"gdn_z",           4096,  2048, 30},
    {"gdn/qsa_out",     2048,  4096, 40},
    {"hc_down",          256,  8192, 81},
    {"hc_up",           8192,   256, 81},
    {"shexp_gate/up",    512,  2048, 80},
    {"shexp_down",      2048,   512, 40},
    {"moe_gu (fp16)",   1024,  2048, 40},  // dequant+FP16 routed expert gate+up fallback (kFF2 x N)
    {"qsa_kv/idx_q",     512,  2048, 30},  // 20 QSA k/v + 10 QSA idx_q
    {"moe_router",       256,  2048, 40},
    {"qsa_idx_k",        128,  2048, 10},
    {"gdn_ab (narrow)",   32,  2048, 60},  // 30 alpha + 30 beta
    {"ple_val",         2048,  2048, 1},
    {"ple_key",         8192,  2048, 1},
};

struct KernelStats {
    double ms = 0.0;
    double err = 0.0;
};

int run_dtype(sycl::queue& q, bool bf, int iters, const std::vector<int>& t_list, bool q4_lite) {
    const auto xmx_t = bf ? strata::kernels::XmxType::bf16 : strata::kernels::XmxType::f16;
    const char* model_label = q4_lite ? "Qwen4-35B-A3B (q4_lite, 40L)" : "Qwen3.8-Flash-Next (48L)";
    const char* layer_col = q4_lite ? "x40L" : "x48L";
    const ModelShape* shapes_ptr = q4_lite ? kQ4LiteShapes : kFlashNextShapes;
    const size_t shapes_cnt = q4_lite ? (sizeof(kQ4LiteShapes) / sizeof(kQ4LiteShapes[0]))
                                      : (sizeof(kFlashNextShapes) / sizeof(kFlashNextShapes[0]));
    std::printf("\n========================================================================================================================================\n");
    std::printf("%s Dense GEMM Selector | Dtype: %s | native xmx_gemm path: %s | iters=%d\n",
                model_label, bf ? "BF16" : "FP16", strata::kernels::gemm_path(xmx_t), iters);
    std::printf("========================================================================================================================================\n");

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    int bad = 0;

    for (int T : t_list) {
        std::printf("\n--- Prompt / Chunk Length T = %d (beta = 0.0) ---\n", T);
        std::printf("%-16s %5s %5s %4s | %14s | %14s | %14s | %14s | %-10s | %s\n",
                    "Projection", "N", "K", layer_col,
                    "Ours xmx_gemm", "ESIMD 16x32", "ESIMD 32x32", "Packed-B 128",
                    "Winner", "MaxErr(O/16/32/P)");
        std::printf("%s\n", std::string(136, '-').c_str());

        double sum_ours = 0.0, sum_e16 = 0.0, sum_e32 = 0.0, sum_pk = 0.0, sum_oracle = 0.0;

        for (size_t si = 0; si < shapes_cnt; ++si) {
            const ModelShape& s = shapes_ptr[si];
            const size_t nw = (size_t)s.N * s.K;
            const size_t nx = (size_t)T * s.K;
            const size_t ny = (size_t)T * s.N;

            std::vector<uint16_t> hw(nw), hx(nx);
            for (auto& v : hw) { const float f = U(rng) * 0.1f; v = bf ? f2bf(f) : f2h(f); }
            for (auto& v : hx) { const float f = U(rng);        v = bf ? f2bf(f) : f2h(f); }

            uint16_t* dw = sycl::aligned_alloc_device<uint16_t>(64, nw, q);
            uint16_t* dx = sycl::aligned_alloc_device<uint16_t>(64, nx, q);
            float* dy = sycl::aligned_alloc_device<float>(64, ny, q);
            q.memcpy(dw, hw.data(), nw * 2);
            q.memcpy(dx, hx.data(), nx * 2);
            q.memset(dy, 0, ny * 4).wait();

            const double flops = 2.0 * (double)T * (double)s.N * (double)s.K;
            std::vector<float> hy(ny);

            auto bench_fn = [&](auto fn) -> KernelStats {
                for (int i = 0; i < 3; ++i) fn();
                q.wait();
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) fn();
                q.wait();
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
                q.memcpy(hy.data(), dy, ny * 4).wait();
                std::mt19937 check_rng(12345);
                const double err = check_err(hy, hx, hw, T, s.N, s.K, bf, 0.0f, 0.0f, check_rng);
                return {ms, err};
            };

            auto st_ours = bench_fn([&]() {
                strata::kernels::xmx_gemm(xmx_t, dx, dw, dy, T, s.N, s.K, s.N, &q, false);
            });

            KernelStats st_e16{0.0, 0.0}, st_e32{0.0, 0.0};
#if BENCH_HAS_ESIMD
            st_e16 = bench_fn([&]() {
                if (bf) launch_upstream_esimd<true, 2, 2, 2, BenchEs16x32Bf16>(q, dw, s.K, dx, s.K, dy, s.N, s.N, T, s.K, 0.0f);
                else    launch_upstream_esimd<false, 2, 2, 2, BenchEs16x32F16>(q, dw, s.K, dx, s.K, dy, s.N, s.N, T, s.K, 0.0f);
            });
            st_e32 = bench_fn([&]() {
                if (bf) launch_upstream_esimd<true, 4, 2, 2, BenchEs32x32Bf16>(q, dw, s.K, dx, s.K, dy, s.N, s.N, T, s.K, 0.0f);
                else    launch_upstream_esimd<false, 4, 2, 2, BenchEs32x32F16>(q, dw, s.K, dx, s.K, dy, s.N, s.N, T, s.K, 0.0f);
            });
#endif
            auto st_pk = bench_fn([&]() {
                if (bf) launch_upstream_pk<bf16, BenchPkBf16>(q, reinterpret_cast<const bf16*>(dw), s.K,
                                                              reinterpret_cast<const bf16*>(dx), s.K, dy, s.N, s.N, T, s.K, 0.0f);
                else    launch_upstream_pk<sycl::half, BenchPkF16>(q, reinterpret_cast<const sycl::half*>(dw), s.K,
                                                                    reinterpret_cast<const sycl::half*>(dx), s.K, dy, s.N, s.N, T, s.K, 0.0f);
            });

            const double tf_o   = flops / (st_ours.ms * 1e-3) / 1e12;
            const double tf_e16 = (st_e16.ms > 0.0) ? flops / (st_e16.ms * 1e-3) / 1e12 : 0.0;
            const double tf_e32 = (st_e32.ms > 0.0) ? flops / (st_e32.ms * 1e-3) / 1e12 : 0.0;
            const double tf_pk  = flops / (st_pk.ms * 1e-3) / 1e12;

            double best_ms = st_ours.ms;
            const char* winner = "Ours";
            if (st_e16.ms > 0.0 && st_e16.ms < best_ms) { best_ms = st_e16.ms; winner = "ESIMD16x32"; }
            if (st_e32.ms > 0.0 && st_e32.ms < best_ms) { best_ms = st_e32.ms; winner = "ESIMD32x32"; }
            if (st_pk.ms < best_ms)                     { best_ms = st_pk.ms;  winner = "Packed-B"; }

            sum_ours   += st_ours.ms * s.calls_per_model;
            sum_e16    += st_e16.ms * s.calls_per_model;
            sum_e32    += st_e32.ms * s.calls_per_model;
            sum_pk     += st_pk.ms * s.calls_per_model;
            sum_oracle += best_ms * s.calls_per_model;

            const bool is_bad = (st_ours.err > 2e-3 || st_e16.err > 2e-3 || st_e32.err > 2e-3 || st_pk.err > 2e-3);
            if (is_bad) ++bad;
            std::printf("%-16s %5d %5d %4d | %5.2fms %4.1fTF | %5.2fms %4.1fTF | %5.2fms %4.1fTF | %5.2fms %4.1fTF | %-10s | %.0e/%.0e/%.0e/%.0e%s\n",
                        s.name, s.N, s.K, s.calls_per_model,
                        st_ours.ms, tf_o, st_e16.ms, tf_e16, st_e32.ms, tf_e32, st_pk.ms, tf_pk,
                        winner, st_ours.err, st_e16.err, st_e32.err, st_pk.err,
                        is_bad ? " <-- ERR" : "");

            sycl::free(dw, q);
            sycl::free(dx, q);
            sycl::free(dy, q);
        }

        std::printf("%s\n", std::string(136, '-').c_str());
        std::printf("%d-LAYER WEIGHTED TOTAL (T=%d): Ours=%7.1fms | ESIMD16x32=%7.1fms (%.2fx) | ESIMD32x32=%7.1fms (%.2fx) | Packed-B=%7.1fms (%.2fx) | OracleHybrid=%7.1fms (%.2fx)\n",
                    q4_lite ? 40 : 48, T, sum_ours,
                    sum_e16, (sum_e16 > 0.0 ? sum_ours / sum_e16 : 0.0),
                    sum_e32, (sum_e32 > 0.0 ? sum_ours / sum_e32 : 0.0),
                    sum_pk,  sum_ours / sum_pk,
                    sum_oracle, sum_ours / sum_oracle);
    }

    // Also verify beta = 1.0 (accumulate = true) on representative shapes (used by lo-plane / loop_adapter)
    std::printf("\n--- Accumulate (beta = 1.0) Parity & Speed Check (T = 512) ---\n");
    const ModelShape acc_shapes_fn[] = {
        {"hc_up (acc)",       10240,  320, 1},
        {"gdn/qsa_out (acc)",  2560, 6144, 1},
        {"ple_val (acc)",      2560, 2560, 1},
    };
    const ModelShape acc_shapes_q4[] = {
        {"hc_up (acc)",        8192,  256, 1},
        {"gdn/qsa_out (acc)",  2048, 4096, 1},
        {"ple_val (acc)",      2048, 2048, 1},
    };
    const ModelShape* acc_shapes = q4_lite ? acc_shapes_q4 : acc_shapes_fn;
    const int Tacc = 512;
    const float kInitY = 1.25f;
    for (int ai = 0; ai < 3; ++ai) {
        const ModelShape& s = acc_shapes[ai];
        const size_t nw = (size_t)s.N * s.K, nx = (size_t)Tacc * s.K, ny = (size_t)Tacc * s.N;
        std::vector<uint16_t> hw(nw), hx(nx);
        for (auto& v : hw) { const float f = U(rng) * 0.1f; v = bf ? f2bf(f) : f2h(f); }
        for (auto& v : hx) { const float f = U(rng);        v = bf ? f2bf(f) : f2h(f); }
        std::vector<float> hy_init(ny, kInitY), hy(ny);

        uint16_t* dw = sycl::aligned_alloc_device<uint16_t>(64, nw, q);
        uint16_t* dx = sycl::aligned_alloc_device<uint16_t>(64, nx, q);
        float* dy = sycl::aligned_alloc_device<float>(64, ny, q);
        q.memcpy(dw, hw.data(), nw * 2);
        q.memcpy(dx, hx.data(), nx * 2).wait();

        auto check_acc = [&](auto fn) -> KernelStats {
            // Single parity run from clean kInitY
            q.memcpy(dy, hy_init.data(), ny * 4).wait();
            fn();
            q.memcpy(hy.data(), dy, ny * 4).wait();
            std::mt19937 check_rng(54321);
            const double err = check_err(hy, hx, hw, Tacc, s.N, s.K, bf, 1.0f, kInitY, check_rng);
            // Timed run
            for (int i = 0; i < 3; ++i) fn();
            q.wait();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) fn();
            q.wait();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
            return {ms, err};
        };

        auto st_o = check_acc([&]() { strata::kernels::xmx_gemm(xmx_t, dx, dw, dy, Tacc, s.N, s.K, s.N, &q, true); });
        KernelStats st_e16{0.0, 0.0}, st_e32{0.0, 0.0};
#if BENCH_HAS_ESIMD
        st_e16 = check_acc([&]() {
            if (bf) launch_upstream_esimd<true, 2, 2, 2, BenchEs16x32Bf16>(q, dw, s.K, dx, s.K, dy, s.N, s.N, Tacc, s.K, 1.0f);
            else    launch_upstream_esimd<false, 2, 2, 2, BenchEs16x32F16>(q, dw, s.K, dx, s.K, dy, s.N, s.N, Tacc, s.K, 1.0f);
        });
        st_e32 = check_acc([&]() {
            if (bf) launch_upstream_esimd<true, 4, 2, 2, BenchEs32x32Bf16>(q, dw, s.K, dx, s.K, dy, s.N, s.N, Tacc, s.K, 1.0f);
            else    launch_upstream_esimd<false, 4, 2, 2, BenchEs32x32F16>(q, dw, s.K, dx, s.K, dy, s.N, s.N, Tacc, s.K, 1.0f);
        });
#endif
        auto st_pk = check_acc([&]() {
            if (bf) launch_upstream_pk<bf16, BenchPkBf16>(q, reinterpret_cast<const bf16*>(dw), s.K,
                                                          reinterpret_cast<const bf16*>(dx), s.K, dy, s.N, s.N, Tacc, s.K, 1.0f);
            else    launch_upstream_pk<sycl::half, BenchPkF16>(q, reinterpret_cast<const sycl::half*>(dw), s.K,
                                                                reinterpret_cast<const sycl::half*>(dx), s.K, dy, s.N, s.N, Tacc, s.K, 1.0f);
        });

        const bool is_bad = (st_o.err > 2e-3 || st_e16.err > 2e-3 || st_e32.err > 2e-3 || st_pk.err > 2e-3);
        if (is_bad) ++bad;
        std::printf("%-18s %5d %5d | Ours=%5.2fms | ES16x32=%5.2fms | ES32x32=%5.2fms | PkB=%5.2fms | MaxErr=%.0e/%.0e/%.0e/%.0e%s\n",
                    s.name, s.N, s.K, st_o.ms, st_e16.ms, st_e32.ms, st_pk.ms,
                    st_o.err, st_e16.err, st_e32.err, st_pk.err, is_bad ? " <-- ERR" : "");

        sycl::free(dw, q);
        sycl::free(dx, q);
        sycl::free(dy, q);
    }

    return bad;
}

static std::vector<int> parse_t_list(const char* arg) {
    if (!arg || std::strcmp(arg, "standard") == 0) return {32, 100, 512, 2048, 4096};
    if (std::strcmp(arg, "quick") == 0)            return {512, 4096};
    if (std::strcmp(arg, "full") == 0)             return {16, 32, 64, 100, 256, 512, 2048, 4096};
    std::vector<int> out;
    std::stringstream ss(arg);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        const int v = std::atoi(tok.c_str());
        if (v > 0) out.push_back(v);
    }
    return out.empty() ? std::vector<int>{512, 4096} : out;
}

}  // namespace

int main(int argc, char** argv) {
    const char* mode = (argc > 1) ? argv[1] : "both";
    const int iters = (argc > 2) ? std::max(1, std::atoi(argv[2])) : 10;
    const char* t_arg = (argc > 3) ? argv[3] : "standard";
    const bool default_q4 = (strata::core::kCompiledGeometry.n_embd == 2048);
    bool q4_lite = default_q4;
    if (argc > 4) {
        if (std::strcmp(argv[4], "q4_lite") == 0 || std::strcmp(argv[4], "qwen4") == 0) q4_lite = true;
        else if (std::strcmp(argv[4], "flash_next") == 0) q4_lite = false;
    }
    const std::vector<int> t_list = parse_t_list(t_arg);

    sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
    std::printf("perf_esimd_dense_gemm: device = %s | preset = %s | model = %s\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(), t_arg,
                q4_lite ? "q4_lite" : "flash_next");

    int bad = 0;
    if (std::strcmp(mode, "bf16") == 0 || std::strcmp(mode, "both") == 0) {
        bad += run_dtype(q, true, iters, t_list, q4_lite);
    }
    if (std::strcmp(mode, "f16") == 0 || std::strcmp(mode, "both") == 0) {
        bad += run_dtype(q, false, iters, t_list, q4_lite);
    }
    std::printf("\nRESULT: %s (%d bad shapes)\n", bad == 0 ? "ALL OK" : "FAILED", bad);
    return bad == 0 ? 0 : 1;
}
