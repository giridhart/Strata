// engine/perf/sycl/perf_inkling2_kernels.cpp
// Google Benchmark suite for Inkling-2-Mini SYCL kernels on Intel Xe2 (Arc B580 / Lunar Lake).
// Reports effective GB/s and us/call for:
//   - MoE w13+SITU and w2 (FMT_SF4, FMT_MX8, FMT_S4)
//   - Dense decode GEMV (Q8_ROW dp4a, MX8, S4_K)
//   - Prefill GEMM (k_gemm_q8row_sg16)
// MIT License - Copyright (c) 2026 Strata contributors

#include <benchmark/benchmark.h>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "ink_sy_codecs.h"
#include "ink_sy_esimd.h"
#include "ink_sy_intelarc_xmx.h"
#include "ink_sy_ops.h"

using namespace ink_sycl;

namespace {

constexpr int kD = 2304;
constexpr int kInter = 1152;
constexpr int kExperts = 128;
constexpr int kTopK = 8;

struct MoeFixture {
    int fmt = FMT_SF4;
    uint32_t dn_off = 0;
    size_t body_bytes = 0;
    size_t w13_bytes_per_expert = 0;
    size_t w2_bytes_per_expert = 0;
    std::vector<uint8_t*> d_pool;
    InkSyExpertDev* d_ex = nullptr;

    explicit MoeFixture(int f) : fmt(f) {
        if (fmt == FMT_SF4) {
            w13_bytes_per_expert = 16u + 2654208u + 331776u;
            w2_bytes_per_expert = 1327104u + 165888u;
            dn_off = (uint32_t)w13_bytes_per_expert;
            body_bytes = w13_bytes_per_expert + w2_bytes_per_expert;
        } else if (fmt == FMT_MX8) {
            w13_bytes_per_expert = 5308416u + 165888u;
            w2_bytes_per_expert = 2654208u + 82944u;
            dn_off = (uint32_t)w13_bytes_per_expert;
            body_bytes = w13_bytes_per_expert + w2_bytes_per_expert;
        } else {
            const int SB = sk_sb_bytes(fmt);
            w13_bytes_per_expert = 2304u + 2304ul * 9ul * (size_t)SB;
            w2_bytes_per_expert = 1152ul * 9ul * (size_t)SB;
            dn_off = (uint32_t)w13_bytes_per_expert;
            body_bytes = w13_bytes_per_expert + w2_bytes_per_expert;
        }
        // Use 16 distinct expert bodies so caches are realistically stressed without OOM
        constexpr int kPool = 16;
        std::vector<uint8_t> h_buf(body_bytes, 0x3Cu);
        if (fmt == FMT_SF4) {
            float* hdr = reinterpret_cast<float*>(h_buf.data());
            hdr[0] = 0.25f; hdr[1] = 1.0f; hdr[2] = 0.25f; hdr[3] = 1.0f;
        } else if (fmt != FMT_MX8) {
            sycl::half one(1.0f);
            uint16_t bits = 0;
            std::memcpy(&bits, &one, sizeof(bits));
            for (int r = 0; r < kInter; ++r) {
                h_buf[2 * r] = (uint8_t)(bits & 0xFF);
                h_buf[2 * r + 1] = (uint8_t)(bits >> 8);
            }
        }
        d_pool.resize(kPool);
        for (int i = 0; i < kPool; ++i) {
            d_pool[i] = sycl::malloc_device<uint8_t>(body_bytes, Q());
            Q().memcpy(d_pool[i], h_buf.data(), body_bytes);
        }
        std::vector<InkSyExpertDev> h_ex(kExperts);
        for (int e = 0; e < kExperts; ++e) {
            h_ex[e].body_ptr = d_pool[e % kPool];
            h_ex[e].dn_off = dn_off;
            h_ex[e].gu_code = (uint8_t)fmt;
            h_ex[e].dn_code = (uint8_t)fmt;
            h_ex[e].in_vram = 1;
            h_ex[e].pad = 0;
        }
        d_ex = sycl::malloc_device<InkSyExpertDev>(kExperts, Q());
        Q().memcpy(d_ex, h_ex.data(), kExperts * sizeof(InkSyExpertDev)).wait();
    }

    ~MoeFixture() {
        if (d_ex) sycl::free(d_ex, Q());
        for (auto* p : d_pool) {
            if (p) sycl::free(p, Q());
        }
    }
};

void bench_moe_kernel(benchmark::State& state, int fmt, bool is_w2) {
    const int M = (int)state.range(0);
    const int P = M * kTopK;
    const int max_uniq = std::min(P, kExperts);

    MoeFixture fix(fmt);

    std::vector<int> h_topk_idx(P);
    std::vector<float> h_topk_w(P, 0.125f);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < kTopK; ++k) {
            h_topk_idx[m * kTopK + k] = (m * 8 + k) % kExperts;
        }
    }
    int n_uniq_actual = 0;
    {
        std::vector<int> seen(kExperts, 0);
        for (int idx : h_topk_idx) seen[idx] = 1;
        for (int s : seen) n_uniq_actual += s;
    }

    float* d_X = sycl::malloc_device<float>((size_t)M * kD, Q());
    int* d_topk_idx = sycl::malloc_device<int>(P, Q());
    float* d_topk_w = sycl::malloc_device<float>(P, Q());
    int* d_uexp = sycl::malloc_device<int>(kExperts, Q());
    int* d_uoff = sycl::malloc_device<int>(kExperts, Q());
    int* d_ucnt = sycl::malloc_device<int>(kExperts, Q());
    int* d_plist = sycl::malloc_device<int>(P, Q());
    int* d_nuniq = sycl::malloc_device<int>(1, Q());
    float* d_hact = sycl::malloc_device<float>((size_t)P * kInter, Q());
    float* d_ypairs = sycl::malloc_device<float>((size_t)P * kD, Q());

    Q().fill(d_X, 0.25f, (size_t)M * kD);
    Q().fill(d_hact, 0.25f, (size_t)P * kInter);
    Q().memcpy(d_topk_idx, h_topk_idx.data(), P * sizeof(int));
    Q().memcpy(d_topk_w, h_topk_w.data(), P * sizeof(float));
    Q().wait();

    k_moe_plan_sg16(d_topk_idx, P, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq);
    Q().wait_and_throw();

    auto run_once = [&]() {
        if (!is_w2) {
            k_moe_gu_situ_sg16(fix.d_ex, d_X, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, fmt);
        } else {
            k_moe_dn_sg16(fix.d_ex, d_topk_w, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, d_ypairs, fmt);
        }
    };

    // Warmup
    for (int w = 0; w < 3; ++w) run_once();
    Q().wait_and_throw();

    const size_t bytes_per_call = (size_t)n_uniq_actual * (is_w2 ? fix.w2_bytes_per_expert : fix.w13_bytes_per_expert);
    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        run_once();
        Q().wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }

    state.SetBytesProcessed((int64_t)state.iterations() * (int64_t)bytes_per_call);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * (double)bytes_per_call / 1e9,
                                                benchmark::Counter::kIsRate);

    sycl::free(d_X, Q());
    sycl::free(d_topk_idx, Q());
    sycl::free(d_topk_w, Q());
    sycl::free(d_uexp, Q());
    sycl::free(d_uoff, Q());
    sycl::free(d_ucnt, Q());
    sycl::free(d_plist, Q());
    sycl::free(d_nuniq, Q());
    sycl::free(d_hact, Q());
    sycl::free(d_ypairs, Q());
}

void BM_MoE_W13_SF4(benchmark::State& st) { bench_moe_kernel(st, FMT_SF4, false); }
void BM_MoE_W2_SF4(benchmark::State& st)  { bench_moe_kernel(st, FMT_SF4, true); }
void BM_MoE_W13_MX8(benchmark::State& st) { bench_moe_kernel(st, FMT_MX8, false); }
void BM_MoE_W2_MX8(benchmark::State& st)  { bench_moe_kernel(st, FMT_MX8, true); }
void BM_MoE_W13_S4(benchmark::State& st)  { bench_moe_kernel(st, FMT_S4, false); }
void BM_MoE_W2_S4(benchmark::State& st)   { bench_moe_kernel(st, FMT_S4, true); }

// Prefill MoE benchmark: Args = {M, n_active_experts, mode}
//   mode: 0 = baseline generic SG16, 1 = MOE_SPEC SG16, 2 = ESIMD DPAS MoE
void bench_moe_prefill_kernel(benchmark::State& state, int fmt, bool is_w2) {
    const int M = (int)state.range(0);
    const int n_active = (int)state.range(1);
    const int mode = (int)state.range(2);
    if (mode == 2) {
#if !INK_SY_HAS_ESIMD_DPAS
        state.SkipWithMessage("INK_SY_HAS_ESIMD_DPAS=0");
        return;
#endif
        if (!Q().get_device().has(sycl::aspect::ext_intel_matrix)) {
            state.SkipWithMessage("Device lacks ext_intel_matrix");
            return;
        }
    }

    const int P = M * kTopK;
    const int max_uniq = std::min(P, kExperts);
    MoeFixture fix(fmt);

    std::vector<int> h_topk_idx(P);
    std::vector<float> h_topk_w(P, 0.125f);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < kTopK; ++k) {
            h_topk_idx[m * kTopK + k] = (m * kTopK + k) % n_active;
        }
    }
    int n_uniq_actual = 0;
    {
        std::vector<int> seen(kExperts, 0);
        for (int idx : h_topk_idx) seen[idx] = 1;
        for (int s : seen) n_uniq_actual += s;
    }

    float* d_X = sycl::malloc_device<float>((size_t)M * kD, Q());
    int* d_topk_idx = sycl::malloc_device<int>(P, Q());
    float* d_topk_w = sycl::malloc_device<float>(P, Q());
    int* d_uexp = sycl::malloc_device<int>(kExperts, Q());
    int* d_uoff = sycl::malloc_device<int>(kExperts, Q());
    int* d_ucnt = sycl::malloc_device<int>(kExperts, Q());
    int* d_plist = sycl::malloc_device<int>(P, Q());
    int* d_nuniq = sycl::malloc_device<int>(1, Q());
    float* d_hact = sycl::malloc_device<float>((size_t)P * kInter, Q());
    float* d_ypairs = sycl::malloc_device<float>((size_t)P * kD, Q());

    Q().fill(d_X, 0.25f, (size_t)M * kD);
    Q().fill(d_hact, 0.25f, (size_t)P * kInter);
    Q().memcpy(d_topk_idx, h_topk_idx.data(), P * sizeof(int));
    Q().memcpy(d_topk_w, h_topk_w.data(), P * sizeof(float));
    Q().wait();

    k_moe_plan_sg16(d_topk_idx, P, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq);
    Q().wait_and_throw();

    auto run_once = [&]() {
        if (!is_w2) {
            if (mode == 2) {
                if (fmt == FMT_SF4)
                    ink_esimd_moe_gu_situ_sf4_q(Q(), fix.d_ex, d_X, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, M);
                else
                    ink_esimd_moe_gu_situ_mx8_q(Q(), fix.d_ex, d_X, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, M);
            } else if (mode == 1) {
                if (fmt == FMT_SF4)
                    k_moe_gu_situ_sf4_sg16_q(Q(), fix.d_ex, d_X, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, -1);
                else
                    k_moe_gu_situ_mx8_sg16_q(Q(), fix.d_ex, d_X, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, -1);
            } else {
                k_moe_gu_situ_sg16(fix.d_ex, d_X, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, -1);
            }
        } else {
            if (mode == 2) {
                if (fmt == FMT_SF4)
                    ink_esimd_moe_dn_sf4_q(Q(), fix.d_ex, d_topk_w, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, d_ypairs, M);
                else
                    ink_esimd_moe_dn_mx8_q(Q(), fix.d_ex, d_topk_w, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, d_ypairs, M);
            } else if (mode == 1) {
                if (fmt == FMT_SF4)
                    k_moe_dn_sf4_sg16_q(Q(), fix.d_ex, d_topk_w, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, d_ypairs, -1);
                else
                    k_moe_dn_mx8_sg16_q(Q(), fix.d_ex, d_topk_w, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, d_ypairs, -1);
            } else {
                k_moe_dn_sg16(fix.d_ex, d_topk_w, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, d_ypairs, -1);
            }
        }
    };

    for (int w = 0; w < 3; ++w) run_once();
    Q().wait_and_throw();

    const size_t bytes_per_call = (size_t)n_uniq_actual * (is_w2 ? fix.w2_bytes_per_expert : fix.w13_bytes_per_expert);
    const double flops = 2.0 * (double)P * (double)kD * (double)(is_w2 ? kInter : kD);
    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        run_once();
        Q().wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }

    state.SetBytesProcessed((int64_t)state.iterations() * (int64_t)bytes_per_call);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * (double)bytes_per_call / 1e9,
                                                benchmark::Counter::kIsRate);
    state.counters["TFLOPS"] = benchmark::Counter((double)state.iterations() * flops / 1e12,
                                                  benchmark::Counter::kIsRate);

    sycl::free(d_X, Q());
    sycl::free(d_topk_idx, Q());
    sycl::free(d_topk_w, Q());
    sycl::free(d_uexp, Q());
    sycl::free(d_uoff, Q());
    sycl::free(d_ucnt, Q());
    sycl::free(d_plist, Q());
    sycl::free(d_nuniq, Q());
    sycl::free(d_hact, Q());
    sycl::free(d_ypairs, Q());
}

void BM_Prefill_MoE_W13_SF4(benchmark::State& st) { bench_moe_prefill_kernel(st, FMT_SF4, false); }
void BM_Prefill_MoE_W2_SF4(benchmark::State& st)  { bench_moe_prefill_kernel(st, FMT_SF4, true); }
void BM_Prefill_MoE_W13_MX8(benchmark::State& st) { bench_moe_prefill_kernel(st, FMT_MX8, false); }
void BM_Prefill_MoE_W2_MX8(benchmark::State& st)  { bench_moe_prefill_kernel(st, FMT_MX8, true); }

void BM_Dense_Q8Row_DP4A(benchmark::State& state) {
    const int N = (int)state.range(0);
    const int K = (int)state.range(1);
    const int M = (int)state.range(2);
    const size_t w_bytes = (size_t)N * 4 + (size_t)N * K;

    uint8_t* d_W = sycl::malloc_device<uint8_t>(w_bytes, Q());
    int8_t* d_xq = sycl::malloc_device<int8_t>((size_t)M * K, Q());
    float* d_xsc = sycl::malloc_device<float>(M, Q());
    float* d_Y = sycl::malloc_device<float>((size_t)M * N, Q());
    Q().memset(d_W, 0x11, w_bytes);
    Q().fill(d_xq, (int8_t)7, (size_t)M * K);
    Q().fill(d_xsc, 0.01f, M);
    Q().wait();

    for (int w = 0; w < 3; ++w) k_linear_q8row_dp4a_sg16(d_W, N, K, d_xq, d_xsc, d_Y, M);
    Q().wait_and_throw();

    const size_t bytes = w_bytes + (size_t)M * K + (size_t)M * N * sizeof(float);
    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        k_linear_q8row_dp4a_sg16(d_W, N, K, d_xq, d_xsc, d_Y, M);
        Q().wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    state.SetBytesProcessed((int64_t)state.iterations() * (int64_t)bytes);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * (double)bytes / 1e9,
                                                benchmark::Counter::kIsRate);

    sycl::free(d_W, Q());
    sycl::free(d_xq, Q());
    sycl::free(d_xsc, Q());
    sycl::free(d_Y, Q());
}

void BM_Dense_MX8(benchmark::State& state) {
    const int N = (int)state.range(0);
    const int K = (int)state.range(1);
    const int M = (int)state.range(2);
    const size_t w_bytes = (size_t)N * K + (size_t)N * (K >> 5);

    uint8_t* d_W = sycl::malloc_device<uint8_t>(w_bytes, Q());
    float* d_X = sycl::malloc_device<float>((size_t)M * K, Q());
    float* d_Y = sycl::malloc_device<float>((size_t)M * N, Q());
    Q().memset(d_W, 0x38, w_bytes);
    Q().fill(d_X, 0.25f, (size_t)M * K);
    Q().wait();

    for (int w = 0; w < 3; ++w) k_linear_mx8_sg16(d_W, N, K, d_X, d_Y, M);
    Q().wait_and_throw();

    const size_t bytes = w_bytes + (size_t)M * K * sizeof(float) + (size_t)M * N * sizeof(float);
    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        k_linear_mx8_sg16(d_W, N, K, d_X, d_Y, M);
        Q().wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    state.SetBytesProcessed((int64_t)state.iterations() * (int64_t)bytes);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * (double)bytes / 1e9,
                                                benchmark::Counter::kIsRate);

    sycl::free(d_W, Q());
    sycl::free(d_X, Q());
    sycl::free(d_Y, Q());
}

void BM_Dense_S4K(benchmark::State& state) {
    const int N = (int)state.range(0);
    const int K = (int)state.range(1);
    const int M = (int)state.range(2);
    constexpr int SB = sk_sb_bytes(FMT_S4);
    const size_t w_bytes = (size_t)N * (K >> 8) * SB;

    uint8_t* d_W = sycl::malloc_device<uint8_t>(w_bytes, Q());
    float* d_X = sycl::malloc_device<float>((size_t)M * K, Q());
    float* d_Y = sycl::malloc_device<float>((size_t)M * N, Q());
    Q().memset(d_W, 0x38, w_bytes);
    Q().fill(d_X, 0.25f, (size_t)M * K);
    Q().wait();

    for (int w = 0; w < 3; ++w) k_linear_sk_sg16<FMT_S4>(d_W, N, K, d_X, d_Y, M);
    Q().wait_and_throw();

    const size_t bytes = w_bytes + (size_t)M * K * sizeof(float) + (size_t)M * N * sizeof(float);
    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        k_linear_sk_sg16<FMT_S4>(d_W, N, K, d_X, d_Y, M);
        Q().wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    state.SetBytesProcessed((int64_t)state.iterations() * (int64_t)bytes);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * (double)bytes / 1e9,
                                                benchmark::Counter::kIsRate);

    sycl::free(d_W, Q());
    sycl::free(d_X, Q());
    sycl::free(d_Y, Q());
}

void BM_Prefill_Q8Row_GEMM(benchmark::State& state) {
    const int N = (int)state.range(0);
    const int K = (int)state.range(1);
    const int M = (int)state.range(2);
    const size_t w_bytes = (size_t)N * 4 + (size_t)N * K;

    uint8_t* d_W = sycl::malloc_device<uint8_t>(w_bytes, Q());
    float* d_X = sycl::malloc_device<float>((size_t)M * K, Q());
    float* d_Y = sycl::malloc_device<float>((size_t)M * N, Q());
    Q().memset(d_W, 0x11, w_bytes);
    Q().fill(d_X, 0.25f, (size_t)M * K);
    Q().wait();

    for (int w = 0; w < 3; ++w) k_gemm_q8row_sg16(d_W, N, K, d_X, d_Y, M);
    Q().wait_and_throw();

    const double flops = 2.0 * (double)M * (double)N * (double)K;
    const size_t bytes = w_bytes + (size_t)M * K * sizeof(float) + (size_t)M * N * sizeof(float);
    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        k_gemm_q8row_sg16(d_W, N, K, d_X, d_Y, M);
        Q().wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    state.SetBytesProcessed((int64_t)state.iterations() * (int64_t)bytes);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * (double)bytes / 1e9,
                                                benchmark::Counter::kIsRate);
    state.counters["TFLOPS"] = benchmark::Counter((double)state.iterations() * flops / 1e12,
                                                  benchmark::Counter::kIsRate);

    sycl::free(d_W, Q());
    sycl::free(d_X, Q());
    sycl::free(d_Y, Q());
}

void BM_Prefill_Q8Row_XMX_JM(benchmark::State& state) {
#if INK_SY_HAS_JOINT_MATRIX
    if (!Q().get_device().has(sycl::aspect::ext_intel_matrix)) {
        state.SkipWithMessage("Device lacks ext_intel_matrix");
        return;
    }
    const int N = (int)state.range(0);
    const int K = (int)state.range(1);
    const int M = (int)state.range(2);
    const size_t w_bytes = (size_t)N * 4 + (size_t)N * K;

    uint8_t* d_W = sycl::malloc_device<uint8_t>(w_bytes, Q());
    float* d_X = sycl::malloc_device<float>((size_t)M * K, Q());
    int8_t* d_xq = sycl::malloc_device<int8_t>((size_t)M * K, Q());
    float* d_xsc = sycl::malloc_device<float>(M, Q());
    float* d_Y = sycl::malloc_device<float>((size_t)M * N, Q());
    Q().memset(d_W, 0x11, w_bytes);
    Q().fill(d_X, 0.25f, (size_t)M * K);
    Q().wait();

    for (int w = 0; w < 3; ++w) {
        k_quantize_x_q8_sg16(d_X, M, K, d_xq, d_xsc);
        k_jm_gemm_q8row_s8_sg16(Q(), d_W, N, K, N, d_xq, d_xsc, d_Y, M);
    }
    Q().wait_and_throw();

    const double flops = 2.0 * (double)M * (double)N * (double)K;
    const size_t bytes = w_bytes + (size_t)M * K * sizeof(float) + (size_t)M * N * sizeof(float);
    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        k_quantize_x_q8_sg16(d_X, M, K, d_xq, d_xsc);
        k_jm_gemm_q8row_s8_sg16(Q(), d_W, N, K, N, d_xq, d_xsc, d_Y, M);
        Q().wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    state.SetBytesProcessed((int64_t)state.iterations() * (int64_t)bytes);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * (double)bytes / 1e9,
                                                benchmark::Counter::kIsRate);
    state.counters["TFLOPS"] = benchmark::Counter((double)state.iterations() * flops / 1e12,
                                                  benchmark::Counter::kIsRate);

    sycl::free(d_W, Q());
    sycl::free(d_X, Q());
    sycl::free(d_xq, Q());
    sycl::free(d_xsc, Q());
    sycl::free(d_Y, Q());
#else
    state.SkipWithMessage("INK_SY_HAS_JOINT_MATRIX=0");
#endif
}

void BM_Prefill_Q8Row_ESIMD_DPAS(benchmark::State& state) {
#if INK_SY_HAS_ESIMD_DPAS
    if (!Q().get_device().has(sycl::aspect::ext_intel_matrix)) {
        state.SkipWithMessage("Device lacks ext_intel_matrix");
        return;
    }
    const int N = (int)state.range(0);
    const int K = (int)state.range(1);
    const int M = (int)state.range(2);
    const size_t w_bytes = (size_t)N * 4 + (size_t)N * K;

    InkSyDeviceArena arena;
    arena.reserve<uint8_t>(w_bytes);
    arena.reserve<float>((size_t)M * K);
    arena.reserve<int8_t>((size_t)M * K);
    arena.reserve<float>((size_t)M);
    arena.reserve<float>((size_t)M * N);
    arena.allocate();
    uint8_t* d_W = arena.claim<uint8_t>(w_bytes);
    float* d_X = arena.claim<float>((size_t)M * K);
    int8_t* d_xq = arena.claim<int8_t>((size_t)M * K);
    float* d_xsc = arena.claim<float>((size_t)M);
    float* d_Y = arena.claim<float>((size_t)M * N);
    Q().memset(d_W, 0x11, w_bytes);
    Q().fill(d_X, 0.25f, (size_t)M * K);
    Q().wait();

    for (int w = 0; w < 3; ++w) {
        k_quantize_x_q8_sg16(d_X, M, K, d_xq, d_xsc);
        k_esimd_gemm_q8row_s8(Q(), d_W, N, K, N, d_xq, d_xsc, d_Y, M);
    }
    Q().wait_and_throw();

    const double flops = 2.0 * (double)M * (double)N * (double)K;
    const size_t bytes = w_bytes + (size_t)M * K * sizeof(float) + (size_t)M * N * sizeof(float);
    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        k_quantize_x_q8_sg16(d_X, M, K, d_xq, d_xsc);
        k_esimd_gemm_q8row_s8(Q(), d_W, N, K, N, d_xq, d_xsc, d_Y, M);
        Q().wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    state.SetBytesProcessed((int64_t)state.iterations() * (int64_t)bytes);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * (double)bytes / 1e9,
                                                benchmark::Counter::kIsRate);
    state.counters["TFLOPS"] = benchmark::Counter((double)state.iterations() * flops / 1e12,
                                                  benchmark::Counter::kIsRate);
    arena.free_all();
#else
    state.SkipWithMessage("INK_SY_HAS_ESIMD_DPAS=0");
#endif
}

void BM_Prefill_MX8_XMX_JM(benchmark::State& state) {
#if INK_SY_HAS_JOINT_MATRIX
    if (!Q().get_device().has(sycl::aspect::ext_intel_matrix)) {
        state.SkipWithMessage("Device lacks ext_intel_matrix");
        return;
    }
    const int N = (int)state.range(0);
    const int K = (int)state.range(1);
    const int M = (int)state.range(2);
    const int use_vnni = (int)state.range(3);
    const size_t w_bytes = (size_t)N * K + (size_t)N * (K >> 5);
    uint8_t* d_W = sycl::malloc_device<uint8_t>(w_bytes, Q());
    float* d_X = sycl::malloc_device<float>((size_t)M * K, Q());
    float* d_Y = sycl::malloc_device<float>((size_t)M * N, Q());
    Q().memset(d_W, 0x38, w_bytes);
    Q().fill(d_X, 0.25f, (size_t)M * K);
    Q().wait();

    auto run_once = [&]() {
        if (use_vnni == 2) k_esimd_gemm_mx8(Q(), d_W, N, K, N, d_X, d_Y, M);
        else if (use_vnni == 1) k_jm_gemm_mx8_vnni_sg16(Q(), d_W, N, K, N, d_X, d_Y, M);
        else k_jm_gemm_mx8_sg16(Q(), d_W, N, K, N, d_X, d_Y, M);
    };
    for (int w = 0; w < 3; ++w) run_once();
    Q().wait_and_throw();

    const double flops = 2.0 * (double)M * (double)N * (double)K;
    const size_t bytes = w_bytes + (size_t)M * K * sizeof(float) + (size_t)M * N * sizeof(float);
    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        run_once();
        Q().wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    state.SetBytesProcessed((int64_t)state.iterations() * (int64_t)bytes);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * (double)bytes / 1e9,
                                                benchmark::Counter::kIsRate);
    state.counters["TFLOPS"] = benchmark::Counter((double)state.iterations() * flops / 1e12,
                                                  benchmark::Counter::kIsRate);
    sycl::free(d_W, Q()); sycl::free(d_X, Q()); sycl::free(d_Y, Q());
#else
    state.SkipWithMessage("INK_SY_HAS_JOINT_MATRIX=0");
#endif
}

void BM_Attn_GQA_Decode(benchmark::State& state) {
    const int ctx = (int)state.range(0);
    const int grouped = (int)state.range(1);
    const int M = 1, kv_stride = ctx, swa_win = ctx, rel_extent = 1024;
    float* d_q = sycl::malloc_device<float>((size_t)M * INK_NH * INK_HD, Q());
    float* d_r = sycl::malloc_device<float>((size_t)M * INK_NH * INK_DREL, Q());
    float* d_rel = sycl::malloc_device<float>(16 * 1025, Q());
    float* d_sinks = sycl::malloc_device<float>((size_t)M * INK_NH, Q());
    float* d_gate = sycl::malloc_device<float>((size_t)M * INK_NH * INK_HD, Q());
    half* d_kc = sycl::malloc_device<half>((size_t)kv_stride * INK_NKV * INK_HD, Q());
    half* d_vc = sycl::malloc_device<half>((size_t)kv_stride * INK_NKV * INK_HD, Q());
    int* d_slots = sycl::malloc_device<int>(M, Q());
    int* d_pos = sycl::malloc_device<int>(M, Q());
    float* d_out = sycl::malloc_device<float>((size_t)M * INK_NH * INK_HD, Q());
    int h_slot = 0, h_pos = ctx - 1;
    Q().fill(d_q, 0.1f, (size_t)M * INK_NH * INK_HD);
    Q().fill(d_r, 0.1f, (size_t)M * INK_NH * INK_DREL);
    Q().fill(d_rel, 0.05f, 16 * 1025);
    Q().fill(d_sinks, 0.0f, (size_t)M * INK_NH);
    Q().fill(d_gate, 0.5f, (size_t)M * INK_NH * INK_HD);
    Q().memset(d_kc, 0x38, (size_t)kv_stride * INK_NKV * INK_HD * sizeof(half));
    Q().memset(d_vc, 0x38, (size_t)kv_stride * INK_NKV * INK_HD * sizeof(half));
    Q().memcpy(d_slots, &h_slot, sizeof(int));
    Q().memcpy(d_pos, &h_pos, sizeof(int));
    Q().wait();

    auto run_once = [&]() {
        if (grouped == 2) {
            k_relpos_sink_gqa_splitk_sg16(d_q, d_r, d_rel, d_sinks, d_gate, d_kc, d_vc,
                                          d_slots, d_pos, d_out, 0, swa_win, rel_extent, kv_stride, 8);
        } else if (grouped == 1) {
            k_relpos_sink_gqa_grouped_sg16(d_q, d_r, d_rel, d_sinks, d_gate, d_kc, d_vc,
                                           d_slots, d_pos, d_out, M, 0, swa_win, rel_extent, kv_stride);
        } else {
            k_relpos_sink_gqa_sg16(d_q, d_r, d_rel, d_sinks, d_gate, d_kc, d_vc,
                                   d_slots, d_pos, d_out, M, 0, swa_win, rel_extent, kv_stride);
        }
    };
    for (int w = 0; w < 3; ++w) run_once();
    Q().wait_and_throw();

    const size_t kv_bytes = 2ull * (size_t)ctx * INK_NKV * INK_HD * sizeof(half);
    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        run_once();
        Q().wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    state.SetBytesProcessed((int64_t)state.iterations() * (int64_t)kv_bytes);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * (double)kv_bytes / 1e9,
                                                benchmark::Counter::kIsRate);
    sycl::free(d_q, Q()); sycl::free(d_r, Q()); sycl::free(d_rel, Q());
    sycl::free(d_sinks, Q()); sycl::free(d_gate, Q()); sycl::free(d_kc, Q());
    sycl::free(d_vc, Q()); sycl::free(d_slots, Q()); sycl::free(d_pos, Q()); sycl::free(d_out, Q());
}

void BM_Prefill_BF16_XMX(benchmark::State& state) {
#if INK_SY_HAS_JOINT_MATRIX
    if (!Q().get_device().has(sycl::aspect::ext_intel_matrix)) {
        state.SkipWithMessage("Device lacks ext_intel_matrix");
        return;
    }
    const int N = (int)state.range(0);
    const int K = (int)state.range(1);
    const int M = (int)state.range(2);
    const int mode = (int)state.range(3);  // 0=scalar, 1=JM, 2=JM_VNNI2, 3=ESIMD_BF16_DPAS
    uint16_t* d_W = sycl::malloc_device<uint16_t>((size_t)N * K, Q());
    float* d_X = sycl::malloc_device<float>((size_t)M * K, Q());
    float* d_Y = sycl::malloc_device<float>((size_t)M * N, Q());
    Q().fill(d_W, (uint16_t)0x3F00u, (size_t)N * K);
    Q().fill(d_X, 0.25f, (size_t)M * K);
    Q().wait();

    auto run_once = [&]() {
        if (mode == 3) k_esimd_gemm_bf16(Q(), d_W, N, K, d_X, d_Y, M);
        else if (mode == 2) k_jm_gemm_bf16_vnni_sg16(Q(), d_W, N, K, d_X, d_Y, M);
        else if (mode == 1) k_jm_gemm_bf16_sg16(Q(), d_W, N, K, d_X, d_Y, M);
        else k_gemm_bf16_sg16(d_W, N, K, d_X, d_Y, M);
    };
    for (int w = 0; w < 3; ++w) run_once();
    Q().wait_and_throw();

    const double flops = 2.0 * (double)M * (double)N * (double)K;
    const size_t bytes = (size_t)N * K * sizeof(uint16_t) + (size_t)M * K * sizeof(float) + (size_t)M * N * sizeof(float);
    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        run_once();
        Q().wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    state.SetBytesProcessed((int64_t)state.iterations() * (int64_t)bytes);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * (double)bytes / 1e9,
                                                benchmark::Counter::kIsRate);
    state.counters["TFLOPS"] = benchmark::Counter((double)state.iterations() * flops / 1e12,
                                                  benchmark::Counter::kIsRate);
    sycl::free(d_W, Q()); sycl::free(d_X, Q()); sycl::free(d_Y, Q());
#else
    state.SkipWithMessage("INK_SY_HAS_JOINT_MATRIX=0");
#endif
}

void BM_Unembed_Decode(benchmark::State& state) {
    const int V = (int)state.range(0);    // e.g. 200058 (Qwen vocab size)
    const int mode = (int)state.range(1); // 0 = Full BF16 Unembed (linear + softcap + top128)
                                          // 1 = HeadScreen INT8 Cauchy-Schwarz top128
    const int K = kD; // 2304
    const float logit_cap = 30.0f;

    uint16_t* d_W = sycl::malloc_device<uint16_t>((size_t)V * K, Q());
    float* d_h = sycl::malloc_device<float>(K, Q());
    float* d_logits = sycl::malloc_device<float>(V, Q());
    float* d_val = sycl::malloc_device<float>(128, Q());
    int32_t* d_idx = sycl::malloc_device<int32_t>(128, Q());
    uint8_t* d_fin = sycl::malloc_device<uint8_t>(1, Q());
    int* d_argmax = sycl::malloc_device<int>(1, Q());

    Q().parallel_for(NR(((size_t)V * K + 255) / 256, 256), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i < (size_t)V * K) {
            uint32_t h = (uint32_t)i * 1664525u + 1013904223u;
            float v = (float)(int)(h & 0xFFFF) / 65536.0f - 0.5f;
            d_W[i] = f32_to_bf16(v);
        }
    });
    Q().parallel_for(NR((K + 255) / 256, 256), [=](sycl::nd_item<1> it) {
        const int i = (int)it.get_global_id(0);
        if (i < K) {
            uint32_t h = (uint32_t)i * 22695477u + 1u;
            d_h[i] = (float)(int)(h & 0xFFFF) / 65536.0f - 0.5f;
        }
    });
    Q().wait();

    HeadScreenSycl hs;
    if (mode == 1) {
        hs.ensure_index(d_W, V);
        Q().wait();
    }

    auto run_once = [&]() {
        if (mode == 1) {
            hs.screen_top128(d_W, d_h, logit_cap, V, d_val, d_idx, d_fin, d_argmax);
        } else {
            k_linear_bf16_sg16(d_W, V, K, d_h, d_logits, 1);
            k_softcap_sg16(d_logits, V, logit_cap);
            k_top128_rows_sg16(d_logits, V, 1, d_val, d_idx, d_fin);
        }
    };
    for (int w = 0; w < 3; ++w) run_once();
    Q().wait_and_throw();

    // DRAM bytes read from memory:
    // Full BF16: V * K * 2 (W) + K * 4 (h) + V * 4 (logits write + read)
    // HeadScreen: V * K * 1 (Q8) + V * 4 (sc) + V * 4 (eps) + exact candidates (~600 * K * 2)
    const size_t bytes = (mode == 1)
        ? ((size_t)V * K * sizeof(int8_t) + (size_t)V * sizeof(float) * 2 + 1024 * K * sizeof(uint16_t))
        : ((size_t)V * K * sizeof(uint16_t) + (size_t)V * sizeof(float));

    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        run_once();
        Q().wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    state.SetBytesProcessed((int64_t)state.iterations() * (int64_t)bytes);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * (double)bytes / 1e9,
                                                benchmark::Counter::kIsRate);
    if (mode == 1 && hs.calls > 0) {
        state.counters["cands"] = (double)hs.cand_sum / (double)hs.calls;
    }

    sycl::free(d_W, Q());
    sycl::free(d_h, Q());
    sycl::free(d_logits, Q());
    sycl::free(d_val, Q());
    sycl::free(d_idx, Q());
    sycl::free(d_fin, Q());
    sycl::free(d_argmax, Q());
}

void BM_Router_TailSkip(benchmark::State& state) {
    const int M = (int)state.range(0);       // 1, 16
    const int mode = (int)state.range(1);    // 0 = baseline, 1 = turbo, 2 = turbo-max
    const int E = kExperts;                  // 128
    const int K = kTopK;                     // 8

    float* d_logits = sycl::malloc_device<float>((size_t)M * E, Q());
    float* d_bias = sycl::malloc_device<float>(E, Q());
    int* d_idx = sycl::malloc_device<int>((size_t)M * K, Q());
    float* d_w = sycl::malloc_device<float>((size_t)M * K, Q());

    std::vector<float> h_logits((size_t)M * E);
    for (size_t i = 0; i < h_logits.size(); ++i) h_logits[i] = -2.0f + 0.05f * (float)(i % E);
    Q().memcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float));
    Q().fill(d_bias, 0.0f, E);
    Q().wait();

    InkTailArgs ta{};
    if (mode > 0) {
        InkTailCfg cfg;
        std::string err;
        ink_tail_parse(mode == 1 ? "turbo" : "turbo-max", cfg, err);
        ta.on = 1;
        ta.first_rank0 = cfg.first_rank - 1;
        ta.renorm = cfg.renorm;
        ta.visit = 35;
        ta.thr = cfg.thr;
        ta.cap = cfg.cap;
    }

    auto run_once = [&]() {
        k_router_topk8_sg16(d_logits, d_bias, d_idx, d_w, 1.0f, M, ta);
    };
    for (int w = 0; w < 3; ++w) run_once();
    Q().wait_and_throw();

    const size_t bytes = (size_t)M * E * sizeof(float) + (size_t)M * K * (sizeof(int) + sizeof(float));
    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        run_once();
        Q().wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    state.SetBytesProcessed((int64_t)state.iterations() * (int64_t)bytes);

    sycl::free(d_logits, Q());
    sycl::free(d_bias, Q());
    sycl::free(d_idx, Q());
    sycl::free(d_w, Q());
}

BENCHMARK(BM_MoE_W13_SF4)->Arg(1)->Arg(4)->Arg(16)->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_MoE_W2_SF4)->Arg(1)->Arg(4)->Arg(16)->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_MoE_W13_MX8)->Arg(1)->Arg(4)->Arg(16)->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_MoE_W2_MX8)->Arg(1)->Arg(4)->Arg(16)->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_MoE_W13_S4)->Arg(1)->Arg(4)->Arg(16)->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_MoE_W2_S4)->Arg(1)->Arg(4)->Arg(16)->UseManualTime()->Unit(benchmark::kMicrosecond);

// Prefill MoE: {M, n_active_experts, mode (0=base, 1=MOE_SPEC, 2=ESIMD_MOE)}
// M=64/32exp -> cnt=16/exp; M=256/64exp -> cnt=32/exp; M=256/32exp -> cnt=64/exp
BENCHMARK(BM_Prefill_MoE_W13_SF4)
    ->Args({64, 32, 0})->Args({64, 32, 1})->Args({64, 32, 2})
    ->Args({256, 64, 0})->Args({256, 64, 1})->Args({256, 64, 2})
    ->Args({256, 32, 0})->Args({256, 32, 1})->Args({256, 32, 2})
    ->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Prefill_MoE_W2_SF4)
    ->Args({64, 32, 0})->Args({64, 32, 1})->Args({64, 32, 2})
    ->Args({256, 64, 0})->Args({256, 64, 1})->Args({256, 64, 2})
    ->Args({256, 32, 0})->Args({256, 32, 1})->Args({256, 32, 2})
    ->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Prefill_MoE_W13_MX8)
    ->Args({64, 32, 0})->Args({64, 32, 1})->Args({64, 32, 2})
    ->Args({256, 64, 0})->Args({256, 64, 1})->Args({256, 64, 2})
    ->Args({256, 32, 0})->Args({256, 32, 1})->Args({256, 32, 2})
    ->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Prefill_MoE_W2_MX8)
    ->Args({64, 32, 0})->Args({64, 32, 1})->Args({64, 32, 2})
    ->Args({256, 64, 0})->Args({256, 64, 1})->Args({256, 64, 2})
    ->Args({256, 32, 0})->Args({256, 32, 1})->Args({256, 32, 2})
    ->UseManualTime()->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_Dense_Q8Row_DP4A)->Args({2304, 2304, 1})->Args({2304, 2304, 4})->Args({2304, 2304, 8})->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Dense_MX8)->Args({4096, 2304, 1})->Args({4096, 2304, 4})->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Dense_S4K)->Args({2304, 2304, 1})->Args({2304, 2304, 4})->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Prefill_Q8Row_GEMM)->Args({2304, 2304, 16})->Args({2304, 2304, 64})->Args({2304, 2304, 128})->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Prefill_Q8Row_XMX_JM)->Args({2304, 2304, 16})->Args({2304, 2304, 64})->Args({2304, 2304, 128})->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Prefill_Q8Row_ESIMD_DPAS)->Args({2304, 2304, 16})->Args({2304, 2304, 64})->Args({2304, 2304, 128})->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Prefill_MX8_XMX_JM)->Args({2304, 2304, 64, 0})->Args({2304, 2304, 64, 1})->Args({2304, 2304, 64, 2})->Args({4096, 2304, 64, 0})->Args({4096, 2304, 64, 1})->Args({4096, 2304, 64, 2})->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Prefill_BF16_XMX)->Args({2304, 2304, 64, 0})->Args({2304, 2304, 64, 1})->Args({2304, 2304, 64, 2})->Args({2304, 2304, 64, 3})->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Attn_GQA_Decode)->Args({1024, 0})->Args({1024, 1})->Args({1024, 2})->Args({4096, 0})->Args({4096, 1})->Args({4096, 2})->Args({8192, 0})->Args({8192, 1})->Args({8192, 2})->UseManualTime()->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_Unembed_Decode)->Args({200058, 0})->Args({200058, 1})->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Router_TailSkip)->Args({1, 0})->Args({1, 1})->Args({1, 2})->Args({16, 0})->Args({16, 1})->Args({16, 2})->UseManualTime()->Unit(benchmark::kMicrosecond);

}  // namespace

int main(int argc, char** argv) {
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    const auto dev = Q().get_device();
    benchmark::AddCustomContext("sycl_device", dev.get_info<sycl::info::device::name>());
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
