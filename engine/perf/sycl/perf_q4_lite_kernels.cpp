// engine/perf/sycl/perf_q4_lite_kernels.cpp
// Kernel-tuning microbenchmark for Qwen4-35B-A3B (q4_lite) native SYCL kernels on Intel Xe2 (Arc B580 & Lunar Lake):
//   1. fused_gr_read_multi (N=2048, HC=4, LR=256): Stock SYCL vs ESIMD 2D-block-load across T=1..4 (80-block model total)
//   2. native_router_topk (256 -> top-8) and route_prior_top10 across T=1..1024
//   3. Hybrid ESIMD/JM xmx_gemm quick sweep on Qwen4-35B-A3B key dense shapes
#include <sycl/sycl.hpp>

#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/route_prior.hpp"
#include "strata/kernels/xmx_gemm.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::kernels;

namespace {

void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

template <class Fn>
double bench_us(sycl::queue& q, Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    q.wait();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    q.wait();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
           std::max(1, iters);
}

void bench_fused_gr(sycl::queue& q, int iters) {
    const auto& G = strata::core::kCompiledGeometry;
    const int N = (int)G.n_embd, HC = (int)G.hc, D = N * HC, LR = (int)G.hc_lr;
    const int n_blocks = (int)(2 * G.n_layers);
    std::printf("\n=== 1. Fused GR (N=%d, HC=%d, LR=%d): Stock SYCL vs ESIMD 2D-Block-Load ===\n", N, HC, LR);

    constexpr int MAXT = 4;
    float* d_wn = sycl::aligned_alloc_device<float>(64, D, q);
    uint16_t* d_wd = sycl::aligned_alloc_device<uint16_t>(64, (size_t)LR * D, q);
    uint16_t* d_wu = sycl::aligned_alloc_device<uint16_t>(64, (size_t)D * LR, q);
    uint16_t* d_wi = sycl::aligned_alloc_device<uint16_t>(64, (size_t)HC * D, q);
    float* d_R = sycl::aligned_alloc_device<float>(64, (size_t)MAXT * D, q);
    float* d_bo = sycl::aligned_alloc_device<float>(64, (size_t)MAXT * N, q);
    float* d_ip = sycl::aligned_alloc_device<float>(64, (size_t)MAXT * HC, q);
    float* d_Rout = sycl::aligned_alloc_device<float>(64, (size_t)MAXT * D, q);
    float* d_lo = sycl::aligned_alloc_device<float>(64, (size_t)MAXT * LR, q);
    float* d_rs = sycl::aligned_alloc_device<float>(64, (size_t)MAXT * HC, q);
    float* d_inj = sycl::aligned_alloc_device<float>(64, (size_t)MAXT * HC, q);
    float* d_mix = sycl::aligned_alloc_device<float>(64, (size_t)MAXT * N, q);
    float* d_scr = sycl::aligned_alloc_device<float>(64, (size_t)MAXT * D, q);
    q.memset(d_wn, 0x3f, D * 4);
    q.memset(d_wd, 0x3c, (size_t)LR * D * 2);
    q.memset(d_wu, 0x3c, (size_t)D * LR * 2);
    q.memset(d_wi, 0x3c, (size_t)HC * D * 2);
    q.memset(d_R, 0x3d, (size_t)MAXT * D * 4);
    q.memset(d_bo, 0x3d, (size_t)MAXT * N * 4);
    q.memset(d_ip, 0x3d, (size_t)MAXT * HC * 4).wait();

    std::printf("%-4s | %10s %10s | %7s | %10s %10s\n",
                "T", "Stock(us)", "ESIMD2D", "Speedup", "ModelStock", "ModelESIMD");
    std::printf("------------------------------------------------------------------\n");

    for (int T = 1; T <= 4; ++T) {
        FusedGrArgs a[4] = {};
        for (int t = 0; t < T; ++t) {
            a[t].R = d_R + (size_t)t * D;
            a[t].w_norm = d_wn;
            a[t].w_down = d_wd;
            a[t].w_up = d_wu;
            a[t].w_inject = d_wi;
            a[t].lo = d_lo + (size_t)t * LR;
            a[t].rs = d_rs + (size_t)t * HC;
            a[t].inject_out = d_inj + (size_t)t * HC;
            a[t].mixed = d_mix + (size_t)t * N;
            a[t].apply = true;
            a[t].bo_prev = d_bo + (size_t)t * N;
            a[t].inj_prev = d_ip + (size_t)t * HC;
            a[t].R_out = d_Rout + (size_t)t * D;
        }
        set_env_var("STRATA_GR_ESIMD_2D", "0");
        const double us_stock = bench_us(q, [&] { fused_gr_read_multi(a, T, d_scr, &q); }, 4, iters);
        set_env_var("STRATA_GR_ESIMD_2D", "1");
        const double us_esimd = bench_us(q, [&] { fused_gr_read_multi(a, T, d_scr, &q); }, 4, iters);
        std::printf("T=%-2d | %8.1fus %8.1fus | %6.2fx | %8.2fms %8.2fms\n",
                    T, us_stock, us_esimd, us_stock / std::max(1e-6, us_esimd),
                    us_stock * n_blocks / 1000.0, us_esimd * n_blocks / 1000.0);
    }
    set_env_var("STRATA_GR_ESIMD_2D", nullptr);
    sycl::free(d_wn, q); sycl::free(d_wd, q); sycl::free(d_wu, q); sycl::free(d_wi, q);
    sycl::free(d_R, q); sycl::free(d_bo, q); sycl::free(d_ip, q); sycl::free(d_Rout, q);
    sycl::free(d_lo, q); sycl::free(d_rs, q); sycl::free(d_inj, q); sycl::free(d_mix, q); sycl::free(d_scr, q);
}

void bench_router(sycl::queue& q, int iters) {
    const int NE = (int)strata::core::kCompiledGeometry.n_expert;
    const int K = (int)strata::core::kCompiledGeometry.n_expert_used;
    std::printf("\n=== 2. Router Top-K (E=%d -> K=%d) & Route Prior ===\n", NE, K);
    const int ts[] = {1, 4, 8, 64, 256, 1024};
    float* d_lg = sycl::malloc_device<float>(1024 * NE, q);
    int32_t* d_res = sycl::malloc_device<int32_t>(NE, q);
    int32_t* d_id = sycl::malloc_device<int32_t>(1024 * K, q);
    float* d_w = sycl::malloc_device<float>(1024 * K, q);
    q.memset(d_lg, 0x3e, 1024 * NE * 4);
    q.memset(d_res, 0, NE * 4).wait();

    std::printf("%-6s | %12s | %12s\n", "T", "native_topk", "route_prior");
    std::printf("-----------------------------------------\n");
    for (int T : ts) {
        const double u1 = bench_us(q, [&] { native_router_topk(d_lg, d_id, d_w, NE, K, T, &q); }, 4, iters);
        const double u2 = bench_us(q, [&] { route_prior_top10(d_lg, d_res, 0.25f, d_id, d_w, T, &q); }, 4, iters);
        std::printf("T=%-4d | %10.1fus | %10.1fus\n", T, u1, u2);
    }
    sycl::free(d_lg, q); sycl::free(d_res, q); sycl::free(d_id, q); sycl::free(d_w, q);
}

}  // namespace

int main(int argc, char** argv) {
    const int iters = (argc > 1) ? std::max(1, std::atoi(argv[1])) : 20;
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    std::printf("perf_q4_lite_kernels: device = %s | geometry = %s | iters = %d\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(),
                strata::core::kGeometryName, iters);
    bench_fused_gr(q, iters);
    bench_router(q, iters);
    return 0;
}
