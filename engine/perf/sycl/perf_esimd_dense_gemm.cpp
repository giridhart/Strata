// engine/perf/sycl/perf_esimd_dense_gemm.cpp
// Head-to-head parity & throughput benchmark comparing:
//   1. Our native SYCL Qwen dense GEMM (strata::kernels::xmx_gemm: joint_matrix 32x64/SG, GM=2, GRF256, no SLM)
//   2. Upstream v0.2.25 ESIMD dense GEMM (launch_esimd from engine/sycl/src/prefill/xmx_dense_gemm.dp.cpp:
//      ESIMD 2D block loads with hardware transposed VNNI-2 B, 16x32 tile, 2-step prefetch_2d, 4x4 swizzle, GRF256)
//   3. Upstream v0.2.25 Packed-B SLM BM=128 GEMM (launch_pk from engine/sycl/src/prefill/xmx_dense_gemm.dp.cpp)
//
// Usage: perf_esimd_dense_gemm [bf16|f16|both] [iters]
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

#include "strata/kernels/xmx_gemm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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
                        float* Y, int ldy, int N, int Tn, int K) {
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
                            if (g < Tn) Y[(size_t)g * ldy + col] = hv[r];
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
// Upstream v0.2.25 ESIMD 2D-Block-Load GEMM (16x32 tile, 2-step prefetch, 4x4 swizzle)
// -----------------------------------------------------------------------------
#if BENCH_HAS_ESIMD
template <bool BF16, int MT, int NT, int PF, class Name>
void launch_upstream_esimd(sycl::queue& q, const uint16_t* W, int lda, const uint16_t* X, int ldx,
                           float* Y, int ldy, int N, int Tn, int K) {
    namespace es = sycl::ext::intel::esimd;
    constexpr int TM = MT * 8, TN = NT * 16;
    constexpr auto PA = BF16 ? es::xmx::dpas_argument_type::bf16 : es::xmx::dpas_argument_type::fp16;
    const int ntm = (Tn + TM - 1) / TM, ntn = (N + TN - 1) / TN;
    const int gmb = (ntm + 3) / 4, gnb = (ntn + 3) / 4;
    const uint32_t* Au = reinterpret_cast<const uint32_t*>(X);
    const uint32_t* Wu = reinterpret_cast<const uint32_t*>(W);
    const unsigned a_w = (unsigned)K * 2 - 1, a_h = (unsigned)Tn - 1, a_p = (unsigned)ldx * 2 - 1;
    const unsigned b_w = (unsigned)K * 2 - 1, b_h = (unsigned)N - 1, b_p = (unsigned)lda * 2 - 1;
    const unsigned y_w = (unsigned)N * 4 - 1, y_h = (unsigned)Tn - 1, y_p = (unsigned)ldy * 4 - 1;
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    q.submit([&](sycl::handler& h) {
        h.parallel_for<Name>(sycl::nd_range<1>((size_t)gmb * gnb * 16, 1), props,
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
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
                for (int i = 0; i < MT; ++i)
#pragma unroll
                    for (int j = 0; j < NT; ++j)
                        store_2d<float, 16, 8>(Y, y_w, y_h, y_p, n0 + 16 * j, m0 + 8 * i, acc[i][j]);
            });
    });
}

class BenchEs16x32F16;
class BenchEs16x32Bf16;
class BenchEs32x32F16;
class BenchEs32x32Bf16;
#endif

static double check_err(const std::vector<float>& y, const std::vector<uint16_t>& x, const std::vector<uint16_t>& w,
                        int T, int N, int K, bool bf, std::mt19937& rng) {
    double maxrel = 0.0;
    for (int s = 0; s < 64; ++s) {
        const int t = (int)(rng() % (unsigned)T);
        const int n = (int)(rng() % (unsigned)N);
        double ref = 0.0;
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

int run_dtype(sycl::queue& q, bool bf, int iters) {
    const auto xmx_t = bf ? strata::kernels::XmxType::bf16 : strata::kernels::XmxType::f16;
    std::printf("\n=== Dtype: %s | native xmx_gemm path: %s | iters=%d ===\n",
                bf ? "BF16" : "FP16", strata::kernels::gemm_path(xmx_t), iters);
    std::printf("%-16s %5s %5s %5s | %15s | %15s | %15s | %8s | %s\n",
                "Shape", "T", "N", "K",
                "Ours xmx_gemm", "Upstr ESIMD16x32", "Upstr Packed-B",
                "ES/Ours", "MaxErr(O/E/P)");
    std::printf("%s\n", std::string(118, '-').c_str());

    struct Shape { const char* name; int T, N, K; };
    const Shape shapes[] = {
        {"T=64  8192x2560",   64,  8192, 2560},
        {"T=256 8192x2560",  256,  8192, 2560},
        {"T=512 8192x2560",  512,  8192, 2560},
        {"gdn qkv-like",    2048,  8192, 2560},
        {"gdn qkv 4K",      4096,  8192, 2560},
        {"gdn z 4K",        4096,  4096, 2560},
        {"out proj 4K",     4096,  2560, 4096},
        {"hc down 4K",      4096,   320, 10240},
        {"hc up 4K",        4096, 10240,  320},
        {"square 4K",       4096,  4096, 4096},
    };

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    int bad = 0;

    for (const Shape& s : shapes) {
        const size_t nw = (size_t)s.N * s.K;
        const size_t nx = (size_t)s.T * s.K;
        const size_t ny = (size_t)s.T * s.N;
        std::vector<uint16_t> hw(nw), hx(nx);
        for (auto& v : hw) { const float f = U(rng) * 0.1f; v = bf ? f2bf(f) : f2h(f); }
        for (auto& v : hx) { const float f = U(rng);        v = bf ? f2bf(f) : f2h(f); }

        uint16_t* dw = sycl::aligned_alloc_device<uint16_t>(64, nw, q);
        uint16_t* dx = sycl::aligned_alloc_device<uint16_t>(64, nx, q);
        float* dy = sycl::aligned_alloc_device<float>(64, ny, q);
        q.memcpy(dw, hw.data(), nw * 2);
        q.memcpy(dx, hx.data(), nx * 2);
        q.memset(dy, 0, ny * 4).wait();

        const double flops = 2.0 * (double)s.T * (double)s.N * (double)s.K;
        std::vector<float> hy(ny);

        auto bench_fn = [&](auto fn) -> std::pair<double, double> {
            for (int i = 0; i < 3; ++i) fn();
            q.wait();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) fn();
            q.wait();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
            q.memcpy(hy.data(), dy, ny * 4).wait();
            std::mt19937 check_rng(12345);
            const double err = check_err(hy, hx, hw, s.T, s.N, s.K, bf, check_rng);
            return {ms, err};
        };

        auto [ms_ours, err_ours] = bench_fn([&]() {
            strata::kernels::xmx_gemm(xmx_t, dx, dw, dy, s.T, s.N, s.K, s.N, &q, false);
        });

        double ms_es = 0.0, err_es = 0.0;
#if BENCH_HAS_ESIMD
        auto es_res = bench_fn([&]() {
            if (bf) launch_upstream_esimd<true, 2, 2, 2, BenchEs16x32Bf16>(q, dw, s.K, dx, s.K, dy, s.N, s.N, s.T, s.K);
            else    launch_upstream_esimd<false, 2, 2, 2, BenchEs16x32F16>(q, dw, s.K, dx, s.K, dy, s.N, s.N, s.T, s.K);
        });
        ms_es = es_res.first;
        err_es = es_res.second;
#endif

        auto [ms_pk, err_pk] = bench_fn([&]() {
            if (bf) launch_upstream_pk<bf16, BenchPkBf16>(q, reinterpret_cast<const bf16*>(dw), s.K,
                                                          reinterpret_cast<const bf16*>(dx), s.K, dy, s.N, s.N, s.T, s.K);
            else    launch_upstream_pk<sycl::half, BenchPkF16>(q, reinterpret_cast<const sycl::half*>(dw), s.K,
                                                                reinterpret_cast<const sycl::half*>(dx), s.K, dy, s.N, s.N, s.T, s.K);
        });

        const double tf_ours = flops / (ms_ours * 1e-3) / 1e12;
        const double tf_es = (ms_es > 0.0) ? (flops / (ms_es * 1e-3) / 1e12) : 0.0;
        const double tf_pk = flops / (ms_pk * 1e-3) / 1e12;
        const double ratio = (ms_es > 0.0) ? (ms_ours / ms_es) : 0.0;

        if (err_ours > 2e-3 || err_es > 2e-3 || err_pk > 2e-3) ++bad;
        std::printf("%-16s %5d %5d %5d | %6.2fms %5.1fTF | %6.2fms %5.1fTF | %6.2fms %5.1fTF | %7.2fx | %.1e/%.1e/%.1e%s\n",
                    s.name, s.T, s.N, s.K,
                    ms_ours, tf_ours, ms_es, tf_es, ms_pk, tf_pk, ratio,
                    err_ours, err_es, err_pk,
                    (err_ours > 2e-3 || err_es > 2e-3 || err_pk > 2e-3) ? " <-- ERR" : "");

        sycl::free(dw, q);
        sycl::free(dx, q);
        sycl::free(dy, q);
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    const char* mode = (argc > 1) ? argv[1] : "both";
    const int iters = (argc > 2) ? std::max(1, std::atoi(argv[2])) : 10;

    sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
    std::printf("perf_esimd_dense_gemm: device = %s\n",
                q.get_device().get_info<sycl::info::device::name>().c_str());

    int bad = 0;
    if (std::strcmp(mode, "bf16") == 0 || std::strcmp(mode, "both") == 0) {
        bad += run_dtype(q, true, iters);
    }
    if (std::strcmp(mode, "f16") == 0 || std::strcmp(mode, "both") == 0) {
        bad += run_dtype(q, false, iters);
    }
    std::printf("\nRESULT: %s (%d bad shapes)\n", bad == 0 ? "ALL OK" : "FAILED", bad);
    return bad == 0 ? 0 : 1;
}
