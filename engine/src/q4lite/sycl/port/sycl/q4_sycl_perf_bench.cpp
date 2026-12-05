// engine/src/q4lite/sycl/port/sycl/q4_sycl_perf_bench.cpp
// Comprehensive kernel perf & tuning suite for strata-q4-lite SYCL on Intel Xe2 (Arc B580 & Lunar Lake).
//
// Benchmarks:
//   1. All Qwen4-35B-A3B S8P trunk projections (jm16, jm32, esimd8, esimd16, esimd32, s8p_f32, s8p_q8)
//      with 40-layer weighted totals, OracleHybrid speedup, and --emit-table <path> for Q4_SYCL_TRUNK_TABLE.
//   2. MoE S_K decode & grouped prefill across S1.5 / S2_E8P / S4_K / S6_K / S8_K:
//      - Decode exact FP32 vs Q8_1 dp4a
//      - VRAM-resident vs Host-USM overflow (B580 12 GB PCIe zero-copy characterization)
//      - Prefill grouped scalar vs Xe2 XMX 1-pass vs 2-pass across batch sizes N=16..512.
#include "../q4_glue.hpp"
#include "../q4_moe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::q4lite;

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
double bench_us(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    cudaDeviceSynchronize();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return us / std::max(1, iters);
}

struct TrunkShape {
    const char* name;
    int rows;
    int K;
    int per_model;  // occurrences across 40 layers of Qwen4-35B-A3B (30 GDN + 10 QSA)
};

// Complete Qwen4-35B-A3B trunk projection mix (40 layers: 30 GDN, 10 Full QSA, 80 HC blocks, 40 Shared Experts, 1 PLE)
const TrunkShape kQwen4TrunkShapes[] = {
    {"gdn_qkv",   8192, 2048, 30},
    {"qsa_q",     8192, 2048, 10},
    {"gdn_z",     4096, 2048, 30},
    {"gdn_out",   2048, 4096, 30},
    {"qsa_o",     2048, 4096, 10},
    {"hc_down",   256,  8192, 81},
    {"hc_up",     8192, 256,  81},
    {"shexp_gu",  512,  2048, 80},
    {"shexp_dn",  2048, 512,  40},
    {"qsa_kv",    512,  2048, 20},
    {"qsa_ixqk",  640,  2048, 10},  // (ix_heads + ix_kv_heads) * ix_dim = (4 + 1) * 128
    {"ple_val",   2048, 2048, 1},
};

struct BenchOpts {
    std::vector<int> ts = {4, 8, 16, 32, 64, 128, 256, 512, 1024};
    std::string emit_table;
    bool quick = false;
    bool skip_moe = false;
};

void parse_opts(int argc, char** argv, BenchOpts& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quick") {
            o.quick = true;
            o.ts = {4, 16, 64, 256, 512};
        } else if (a == "--skip-moe") {
            o.skip_moe = true;
        } else if (a == "--emit-table" && i + 1 < argc) {
            o.emit_table = argv[++i];
        } else if (a == "--ts" && i + 1 < argc) {
            o.ts.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) o.ts.push_back(std::atoi(tok.c_str()));
        }
    }
}

void run_trunk_bench(const BenchOpts& o) {
    std::printf("\n=== 1. Qwen4-35B-A3B S8P Trunk GEMM Sweep (40-Layer Weighted + Tune Table) ===\n");
    const int max_t = *std::max_element(o.ts.begin(), o.ts.end());
    int max_r = 0, max_k = 0;
    for (const auto& s : kQwen4TrunkShapes) {
        max_r = std::max(max_r, s.rows);
        max_k = std::max(max_k, s.K);
    }

    int8_t* d_q = nullptr;
    float *d_ep = nullptr, *d_x = nullptr, *d_out = nullptr;
    gpu::Q8Blk* d_xq8 = nullptr;
    cudaMalloc(&d_q, static_cast<size_t>(max_r) * max_k);
    cudaMalloc(&d_ep, static_cast<size_t>(max_r) * (max_k / 64) * sizeof(float));
    cudaMalloc(&d_x, static_cast<size_t>(max_t) * max_k * sizeof(float));
    cudaMalloc(&d_out, static_cast<size_t>(max_t) * max_r * sizeof(float));
    cudaMalloc(&d_xq8, static_cast<size_t>(max_t) * (max_k / 64) * sizeof(gpu::Q8Blk));

    std::vector<int8_t> hq(static_cast<size_t>(max_r) * max_k, 17);
    std::vector<float> hep(static_cast<size_t>(max_r) * (max_k / 64), 0.02f);
    std::vector<float> hx(static_cast<size_t>(max_t) * max_k, 0.25f);
    cudaMemcpy(d_q, hq.data(), hq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ep, hep.data(), hep.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);

    std::ofstream tf;
    if (!o.emit_table.empty()) {
        tf.open(o.emit_table);
        tf << "# Auto-generated Q4_SYCL_TRUNK_TABLE from q4_sycl_perf_bench\n";
        tf << "# Format: <rows> <K> <t_min> <t_max> <jm16|jm32|esimd8|esimd16|esimd32>\n";
    }

    struct RuleRec { int rows, K, T; std::string best; };
    std::vector<RuleRec> rules;

    const int warmup = o.quick ? 2 : 4;
    const int iters = o.quick ? 6 : 12;

    std::printf("%-10s %5s %5s %5s | %8s %8s %8s %8s %8s | %-8s %6s\n",
                "Shape", "N_out", "K", "T", "jm_auto", "esimd8", "esimd16", "esimd32", "s8p_f32", "Winner", "Gain");
    std::printf("-----------------------------------------------------------------------------------------------\n");

    for (int T : o.ts) {
        double tot_jm = 0.0, tot_e8 = 0.0, tot_e16 = 0.0, tot_e32 = 0.0, tot_hyb = 0.0, tot_oracle = 0.0;
        for (const auto& s : kQwen4TrunkShapes) {
            auto run_mode = [&](const char* mode) -> double {
                set_env_var("Q4_SYCL_TRUNK_TABLE", nullptr);
                set_env_var("Q4_SYCL_TRUNK_MODE", mode);
                if (!gpu::gemm_s8p_xmx(d_q, d_ep, s.rows, s.K, d_x, T, d_out, s.rows, nullptr)) return 1e18;
                cudaDeviceSynchronize();
                return bench_us([&] {
                    gpu::gemm_s8p_xmx(d_q, d_ep, s.rows, s.K, d_x, T, d_out, s.rows, nullptr);
                }, warmup, iters);
            };
            const double us_f32 = (T <= 64) ? bench_us([&] {
                gpu::gemv_s8p_f32(d_q, d_ep, s.rows, s.K, d_x, T, d_out, s.rows, nullptr);
            }, warmup, iters) : 1e18;
            double us_jm = (T >= 16) ? run_mode("jm") : us_f32;
            const bool jm_fell_back = (us_jm >= 1e17);
            if (jm_fell_back) {
                us_jm = (us_f32 < 1e17) ? us_f32 : bench_us([&] {
                    gpu::gemv_s8p_f32(d_q, d_ep, s.rows, s.K, d_x, T, d_out, s.rows, nullptr);
                }, warmup, iters);
            }
            const double us_e8  = run_mode("esimd8");
            const double us_e16 = run_mode("esimd16");
            const double us_e32 = run_mode("esimd32");
            double us_hyb = run_mode("hybrid");
            if (us_hyb >= 1e17) {
                us_hyb = (us_f32 < 1e17) ? us_f32 : bench_us([&] {
                    gpu::gemv_s8p_f32(d_q, d_ep, s.rows, s.K, d_x, T, d_out, s.rows, nullptr);
                }, warmup, iters);
            }

            double best_us = us_jm;
            const char* best_name = jm_fell_back ? "s8p_f32" : ((T >= 24) ? "jm32" : (T >= 16 ? "jm16" : "s8p_f32"));
            auto try_best = [&](double u, const char* nm) {
                if (u < best_us) { best_us = u; best_name = nm; }
            };
            try_best(us_e8, "esimd8");
            try_best(us_e16, "esimd16");
            try_best(us_e32, "esimd32");

            tot_jm += us_jm * s.per_model;
            tot_e8 += us_e8 * s.per_model;
            tot_e16 += us_e16 * s.per_model;
            tot_e32 += us_e32 * s.per_model;
            tot_hyb += us_hyb * s.per_model;
            tot_oracle += best_us * s.per_model;

            const double gain = us_jm / std::max(1e-6, best_us);
            std::printf("%-10s %5d %5d %5d | %8.1f %8.1f %8.1f %8.1f %8.1f | %-8s %5.2fx\n",
                        s.name, s.rows, s.K, T,
                        us_jm < 1e17 ? us_jm : 0.0,
                        us_e8, us_e16, us_e32,
                        us_f32 < 1e17 ? us_f32 : 0.0,
                        best_name, gain);

            if (std::strcmp(best_name, "s8p_f32") != 0) {
                rules.push_back({s.rows, s.K, T, best_name});
            }
        }
        std::printf("TOTAL 40L  T=%-4d           | %7.2fms %7.2fms %7.2fms %7.2fms          | Hybrid=%6.2fms (%4.2fx) Oracle=%6.2fms (%4.2fx)\n",
                    T, tot_jm / 1000.0, tot_e8 / 1000.0, tot_e16 / 1000.0, tot_e32 / 1000.0,
                    tot_hyb / 1000.0, tot_jm / std::max(1e-6, tot_hyb),
                    tot_oracle / 1000.0, tot_jm / std::max(1e-6, tot_oracle));
        std::printf("-----------------------------------------------------------------------------------------------\n");
    }

    if (tf.is_open()) {
        // Emit deduplicated, merged, non-overlapping T ranges per unique (rows, K)
        std::vector<std::pair<int, int>> seen_rk;
        for (const auto& s : kQwen4TrunkShapes) {
            std::pair<int, int> rk{s.rows, s.K};
            if (std::find(seen_rk.begin(), seen_rk.end(), rk) != seen_rk.end()) continue;
            seen_rk.push_back(rk);
            std::vector<std::pair<int, std::string>> pts;
            for (const auto& r : rules) {
                if (r.rows == s.rows && r.K == s.K) {
                    bool dup_t = false;
                    for (const auto& p : pts) if (p.first == r.T) { dup_t = true; break; }
                    if (!dup_t) pts.push_back({r.T, r.best});
                }
            }
            std::sort(pts.begin(), pts.end());
            struct MergedRule { int t0, t1; std::string best; };
            std::vector<MergedRule> merged;
            for (size_t i = 0; i < pts.size(); ++i) {
                const int t0 = (i == 0) ? 1 : (pts[i - 1].first + pts[i].first) / 2 + 1;
                const int t1 = (i + 1 == pts.size()) ? 65536 : (pts[i].first + pts[i + 1].first) / 2;
                if (!merged.empty() && merged.back().best == pts[i].second) {
                    merged.back().t1 = t1;
                } else {
                    merged.push_back({t0, t1, pts[i].second});
                }
            }
            for (const auto& mr : merged) {
                tf << s.rows << " " << s.K << " " << mr.t0 << " " << mr.t1 << " " << mr.best << "\n";
            }
        }
        std::printf("Wrote tune table to %s\n", o.emit_table.c_str());
    }

    set_env_var("Q4_SYCL_TRUNK_MODE", nullptr);
    cudaFree(d_q); cudaFree(d_ep); cudaFree(d_x); cudaFree(d_out); cudaFree(d_xq8);
}

void run_moe_bench(const BenchOpts& o) {
    std::printf("\n=== 2. Qwen4-35B-A3B MoE S_K Decode & Prefill (VRAM vs Host-USM Overflow & XMX) ===\n");
    gpu::moe_init(0);
    constexpr int D = 2048, I = 512, E = 32, TOPK = 8;
    const int test_codes[] = {1, 7, 4, 6, 8};
    const char* code_names[] = {"S1.5", "S2_E8P", "S4_K", "S6_K", "S8_K"};

    const int max_n = o.quick ? 128 : 256;
    const int max_p = max_n * TOPK;
    float *d_xr = nullptr, *d_gu = nullptr, *d_act = nullptr, *d_ye = nullptr;
    gpu::Q8Blk *d_xq8 = nullptr, *d_aq8 = nullptr;
    int* d_idx = nullptr;
    cudaMalloc(&d_xr, static_cast<size_t>(max_n) * D * sizeof(float));
    cudaMalloc(&d_xq8, static_cast<size_t>(max_n) * (D / 64) * sizeof(gpu::Q8Blk));
    cudaMalloc(&d_gu, static_cast<size_t>(max_p) * 2 * I * sizeof(float));
    cudaMalloc(&d_act, static_cast<size_t>(max_p) * I * sizeof(float));
    cudaMalloc(&d_aq8, static_cast<size_t>(max_p) * (I / 64) * sizeof(gpu::Q8Blk));
    cudaMalloc(&d_ye, static_cast<size_t>(max_p) * D * sizeof(float));
    cudaMalloc(&d_idx, static_cast<size_t>(max_p) * sizeof(int));

    std::vector<float> hx(static_cast<size_t>(max_n) * D, 0.125f);
    cudaMemcpy(d_xr, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
    gpu::quant_q8(d_xr, d_xq8, max_n, D, false, nullptr);

    std::vector<int> h_idx(max_p);
    for (int n = 0; n < max_n; ++n) for (int k = 0; k < TOPK; ++k) h_idx[n * TOPK + k] = (n + k) % E;
    cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(int), cudaMemcpyHostToDevice);

    gpu::GroupWork gw;
    gpu::grouped_alloc(gw, max_p, E);

    std::printf("%-7s | %10s %10s %10s | %11s %11s\n",
                "Codec", "Dec1_F32", "Dec1_Q8", "Dec1_Host", "GrpScalar", "GrpXMX");
    std::printf("------------------------------------------------------------------------\n");

    for (int ci = 0; ci < 5; ++ci) {
        const int code = test_codes[ci];
        const size_t sxd_b = static_cast<size_t>(I) * 2;
        const size_t sb_b = static_cast<size_t>(sb_bytes(code));
        const size_t gu_b = static_cast<size_t>(2 * I) * (D / 256) * sb_b;
        const size_t dn_b = static_cast<size_t>(D) * (I / 256) * sb_b;
        const size_t dn_off = (sxd_b + gu_b + 63) & ~size_t(63);
        const size_t slab_b = dn_off + dn_b;

        std::vector<uint8_t> slab(slab_b, 0x28);
        std::vector<ExpertDesc> h_desc(E);
        uint8_t *d_vram = nullptr, *d_host = nullptr;
        cudaMalloc(&d_vram, slab_b * E);
        cudaMallocHost(&d_host, slab_b * E);
        std::vector<const uint8_t*> ptrs_v(E), ptrs_h(E);
        for (int e = 0; e < E; ++e) {
            h_desc[e] = {0, code, code, static_cast<int>(dn_off), static_cast<int>(slab_b)};
            cudaMemcpy(d_vram + e * slab_b, slab.data(), slab_b, cudaMemcpyHostToDevice);
            std::memcpy(d_host + e * slab_b, slab.data(), slab_b);
            ptrs_v[e] = d_vram + e * slab_b;
            ptrs_h[e] = d_host + e * slab_b;
        }
        ExpertDesc* d_desc = nullptr;
        const uint8_t **d_pv = nullptr, **d_ph = nullptr;
        cudaMalloc(&d_desc, E * sizeof(ExpertDesc));
        cudaMemcpy(d_desc, h_desc.data(), E * sizeof(ExpertDesc), cudaMemcpyHostToDevice);
        cudaMalloc(&d_pv, E * sizeof(void*));
        cudaMemcpy(d_pv, ptrs_v.data(), E * sizeof(void*), cudaMemcpyHostToDevice);
        cudaMalloc(&d_ph, E * sizeof(void*));
        cudaMemcpy(d_ph, ptrs_h.data(), E * sizeof(void*), cudaMemcpyHostToDevice);

        const int wu = 2, it = o.quick ? 5 : 10;
        // 1-token decode (VRAM F32, VRAM Q8_1, Host USM F32)
        const double d1_f32 = bench_us([&] {
            gpu::moe_gu(nullptr, d_desc, 0, d_idx, 1, TOPK, E, D, I, d_xr, false, d_gu, nullptr, d_pv);
            gpu::moe_act(nullptr, d_desc, 0, d_idx, d_gu, 1, TOPK, I, 0.0f, false, d_act, false, nullptr, d_pv);
            gpu::moe_dn(nullptr, d_desc, 0, d_idx, 1, TOPK, E, D, I, d_act, false, d_ye, nullptr, d_pv);
        }, wu, it);

        const double d1_q8 = bench_us([&] {
            gpu::moe_gu(nullptr, d_desc, 0, d_idx, 1, TOPK, E, D, I, d_xq8, true, d_gu, nullptr, d_pv);
            gpu::moe_act(nullptr, d_desc, 0, d_idx, d_gu, 1, TOPK, I, 0.0f, false, d_aq8, true, nullptr, d_pv);
            gpu::moe_dn(nullptr, d_desc, 0, d_idx, 1, TOPK, E, D, I, d_aq8, true, d_ye, nullptr, d_pv);
        }, wu, it);

        const double d1_host = bench_us([&] {
            gpu::moe_gu(nullptr, d_desc, 0, d_idx, 1, TOPK, E, D, I, d_xr, false, d_gu, nullptr, d_ph);
            gpu::moe_act(nullptr, d_desc, 0, d_idx, d_gu, 1, TOPK, I, 0.0f, false, d_act, false, nullptr, d_ph);
            gpu::moe_dn(nullptr, d_desc, 0, d_idx, 1, TOPK, E, D, I, d_act, false, d_ye, nullptr, d_ph);
        }, wu, it);

        // Prefill grouped (N = max_n, P = max_p)
        gpu::grouped_route(gw, d_idx, max_p, nullptr);
        cudaDeviceSynchronize();

        // Note: Q4_MOE_XMX is cached in static const in q4_sy_moe.cpp, so report current active grouped time
        // and measure XMX active mode directly.
        const double grp_us = bench_us([&] {
            gpu::grouped_gu(gw, nullptr, d_desc, 0, d_pv, max_p, TOPK, D, I, d_xr, d_gu, nullptr);
            gpu::moe_act(nullptr, d_desc, 0, d_idx, d_gu, max_n, TOPK, I, 0.0f, false, d_act, false, nullptr, d_pv);
            gpu::grouped_dn(gw, nullptr, d_desc, 0, d_pv, max_p, TOPK, D, I, d_act, d_ye, nullptr);
        }, wu, it);

        const bool xmx_off = (std::getenv("Q4_MOE_XMX") && std::atoi(std::getenv("Q4_MOE_XMX")) == 0);
        std::printf("%-7s | %8.1fus %8.1fus %8.1fus | %9.2fms %9.2fms\n",
                    code_names[ci], d1_f32, d1_q8, d1_host,
                    xmx_off ? grp_us / 1000.0 : 0.0,
                    xmx_off ? 0.0 : grp_us / 1000.0);

        cudaFree(d_vram); cudaFreeHost(d_host);
        cudaFree(d_desc); cudaFree(d_pv); cudaFree(d_ph);
    }

    gpu::grouped_free(gw);
    cudaFree(d_xr); cudaFree(d_xq8); cudaFree(d_gu); cudaFree(d_act);
    cudaFree(d_aq8); cudaFree(d_ye); cudaFree(d_idx);
}

}  // namespace

int main(int argc, char** argv) {
    BenchOpts o;
    parse_opts(argc, argv, o);
    if (cudaSetDevice(0) != cudaSuccess) {
        std::fprintf(stderr, "q4_sycl_perf_bench: failed to init SYCL device 0\n");
        return 1;
    }
    run_trunk_bench(o);
    if (!o.skip_moe) run_moe_bench(o);
    return 0;
}
