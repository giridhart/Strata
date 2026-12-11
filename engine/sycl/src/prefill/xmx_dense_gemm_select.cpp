// Standalone dense GEMM selector benchmark and STRATA_XMX_GEMM_TABLE emitter for Intel Arc (Battlemage/Alchemist).
// Benchmarks every dense GEMM shape of Qwen4-35B-A3B (q4_lite, 40L) and/or Qwen3.8-Flash-Next (flash_next, 48L)
// across mkl (when linked), esimd16, esimd32, pk, and jm, verifies FP64 numerical parity, prints 40L/48L weighted
// totals, and optionally writes a ready-to-use STRATA_XMX_GEMM_TABLE file (--emit-table PATH).
//
// Usage:
//   xmx_dense_gemm_select [--preset q4_lite|flash_next|both] [--dtype bf16|f16|both]
//                         [--T 64,128,256,512,1024,2048,4096] [--warmup 3] [--iters 10]
//                         [--margin 0.03] [--baseline auto|mkl|esimd16] [--no-mkl]
//                         [--check-beta1] [--emit-table PATH]
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef STRATA_SYCL_NO_ONEMKL
#include <dpct/dpct.hpp>
#include <dpct/blas_utils.hpp>
#endif

#include "strata/prefill/xmx_dense_gemm.hpp"

using strata::prefill::xmxd::Elem;
using strata::prefill::xmxd::Kernel;
using strata::prefill::xmxd::kernel_eligible;
using strata::prefill::xmxd::kernel_name;

namespace {

uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float bf2f(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f2h(float f) { return sycl::bit_cast<uint16_t>(sycl::half(f)); }
float h2f(uint16_t h) { return (float) sycl::bit_cast<sycl::half>(h); }

struct Shape {
    const char* name;
    int64_t N;
    int64_t K;
    int calls_per_fwd;  // weight in full-model dense GEMM total
    bool bf16_det_note; // N <= 64 bf16 goes to strata_bf16_det by default in gemm.dp.cpp
};

// Qwen4-35B-A3B (q4_lite: 40L = 30 GDN + 10 QSA, n_embd=2048, hc=4, n_expert=256)
static const Shape kQ4LiteShapes[] = {
    {"qsa_q (gated)",  8192, 2048, 10, false},
    {"gdn_qkv",        8192, 2048, 30, false},
    {"gdn_z",          4096, 2048, 30, false},
    {"gdn/qsa_out",    2048, 4096, 40, false},
    {"hc_down",         256, 8192, 81, false},
    {"hc_up",          8192,  256, 81, false},
    {"shexp_gate/up",   512, 2048, 80, false},
    {"shexp_down",     2048,  512, 40, false},
    {"moe_gu (f16)",   1024, 2048, 40, false},
    {"qsa_kv/idx_q",    512, 2048, 30, false},
    {"moe_router",      256, 2048, 40, false},
    {"qsa_idx_k",       128, 2048, 10, false},
    {"gdn_ab (narrow)",  32, 2048, 60, true},
    {"ple_val",        2048, 2048,  1, false},
    {"ple_key",        8192, 2048,  1, false},
};

// Qwen3.8-Flash-Next (flash_next: 48L = 36 GDN + 12 QSA, n_embd=2560, hc=4, n_expert=512)
static const Shape kFlashNextShapes[] = {
    {"qsa_q (gated)",  8192, 2560, 12, false},
    {"gdn_qkv",        8192, 2560, 36, false},
    {"gdn_z",          4096, 2560, 36, false},
    {"gdn/qsa_out",    2560, 4096, 48, false},
    {"hc_down",         320,10240, 97, false},
    {"hc_up",         10240,  320, 97, false},
    {"shexp_gate/up",   640, 2560, 96, false},
    {"shexp_down",     2560,  640, 48, false},
    {"moe_gu (f16)",   1280, 2560, 48, false},
    {"qsa_kv/idx_q",    512, 2560, 36, false},
    {"moe_router",      512, 2560, 48, false},
    {"qsa_idx_k",       128, 2560, 12, false},
    {"gdn_ab (narrow)",  48, 2560, 72, true},
    {"ple_val",        2560, 2560,  1, false},
    {"ple_key",       10240, 2560,  1, false},
};

struct CandResult {
    Kernel kernel = Kernel::auto_;
    bool eligible = false;
    bool ok = false;
    double ms = 0.0;
    double tflops = 0.0;
    double max_rel = 0.0;
};

struct ShapeKey {
    int dtype = 0;  // 0 = f16, 1 = bf16
    int64_t N = 0;
    int64_t K = 0;
    bool operator<(const ShapeKey& o) const {
        if (dtype != o.dtype) return dtype < o.dtype;
        if (N != o.N) return N < o.N;
        return K < o.K;
    }
};

struct BenchPoint {
    int64_t T = 0;
    Kernel winner = Kernel::auto_;
    double winner_ms = 0.0;
    double base_ms = 0.0;
    bool beats_margin = false;
};

std::vector<int64_t> parse_t_list(const char* s) {
    std::vector<int64_t> out;
    std::istringstream iss(s);
    std::string tok;
    while (std::getline(iss, tok, ',')) {
        if (tok.empty()) continue;
        const int64_t v = std::atoll(tok.c_str());
        if (v > 0) out.push_back(v);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

void usage() {
    std::fprintf(stderr,
                 "xmx_dense_gemm_select [options]\n"
                 "  --preset q4_lite|flash_next|both  shape preset (default: q4_lite)\n"
                 "  --dtype bf16|f16|both             element types to sweep (default: both)\n"
                 "  --T 64,128,256,512,1024,2048,4096 token counts (comma-separated)\n"
                 "  --warmup N                        warmup iterations (default: 3)\n"
                 "  --iters N                         timed iterations (default: 10)\n"
                 "  --margin F                        min speedup fraction over baseline to emit rule (default: 0.03)\n"
                 "  --baseline auto|mkl|esimd16       baseline kernel for margin & summary (default: auto)\n"
                 "  --no-mkl                          exclude oneMKL from candidates\n"
                 "  --check-beta1                     also verify beta=1.0 accumulation parity\n"
                 "  --emit-table PATH                 write STRATA_XMX_GEMM_TABLE file\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string preset = "q4_lite";
    std::string dtype_arg = "both";
    std::vector<int64_t> t_list = {64, 128, 256, 512, 1024, 2048, 4096};
    int warmup = 3;
    int iters = 10;
    double margin = 0.03;
    std::string baseline_arg = "auto";
    bool no_mkl = false;
    bool check_beta1 = false;
    std::string emit_table;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* f) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", f); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--preset") preset = next("--preset");
        else if (a == "--dtype") dtype_arg = next("--dtype");
        else if (a == "--T") t_list = parse_t_list(next("--T"));
        else if (a == "--warmup") warmup = std::max(1, std::atoi(next("--warmup")));
        else if (a == "--iters") iters = std::max(1, std::atoi(next("--iters")));
        else if (a == "--margin") margin = std::max(0.0, std::atof(next("--margin")));
        else if (a == "--baseline") baseline_arg = next("--baseline");
        else if (a == "--no-mkl") no_mkl = true;
        else if (a == "--check-beta1") check_beta1 = true;
        else if (a == "--emit-table") emit_table = next("--emit-table");
        else { std::fprintf(stderr, "unknown option: %s\n", a.c_str()); usage(); return 2; }
    }

    if (t_list.empty()) { std::fprintf(stderr, "empty --T list\n"); return 2; }

    std::vector<Shape> shapes;
    auto add_shapes = [&](const Shape* arr, size_t n) {
        for (size_t i = 0; i < n; ++i) shapes.push_back(arr[i]);
    };
    if (preset == "q4_lite" || preset == "both") add_shapes(kQ4LiteShapes, sizeof(kQ4LiteShapes) / sizeof(kQ4LiteShapes[0]));
    if (preset == "flash_next" || preset == "both") add_shapes(kFlashNextShapes, sizeof(kFlashNextShapes) / sizeof(kFlashNextShapes[0]));
    if (shapes.empty()) { std::fprintf(stderr, "unknown --preset %s\n", preset.c_str()); return 2; }

    std::vector<Elem> dtypes;
    if (dtype_arg == "bf16" || dtype_arg == "both") dtypes.push_back(Elem::bf16);
    if (dtype_arg == "f16" || dtype_arg == "fp16" || dtype_arg == "both") dtypes.push_back(Elem::f16);
    if (dtypes.empty()) { std::fprintf(stderr, "unknown --dtype %s\n", dtype_arg.c_str()); return 2; }

    sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
    const std::string dev_name = q.get_device().get_info<sycl::info::device::name>();

#ifndef STRATA_SYCL_NO_ONEMKL
    const bool have_mkl = !no_mkl;
    dpct::blas::descriptor_ptr mkl_h = nullptr;
    if (have_mkl) {
        mkl_h = new dpct::blas::descriptor();
        mkl_h->set_queue(&q);
    }
#else
    const bool have_mkl = false;
    (void) no_mkl;
#endif

    std::vector<Kernel> candidates;
    if (have_mkl) candidates.push_back(Kernel::mkl);
    candidates.push_back(Kernel::esimd16);
    candidates.push_back(Kernel::esimd32);
    candidates.push_back(Kernel::pk);
    candidates.push_back(Kernel::jm);

    Kernel baseline = have_mkl ? Kernel::mkl : Kernel::esimd16;
    if (baseline_arg == "mkl") {
        if (!have_mkl) { std::fprintf(stderr, "--baseline mkl requires oneMKL\n"); return 2; }
        baseline = Kernel::mkl;
    } else if (baseline_arg == "esimd16") {
        baseline = Kernel::esimd16;
    } else if (baseline_arg != "auto") {
        std::fprintf(stderr, "unknown --baseline %s\n", baseline_arg.c_str());
        return 2;
    }

    std::printf("Device   : %s\n", dev_name.c_str());
    std::printf("Preset   : %s (%zu shapes), dtype=%s, warmup=%d, iters=%d, margin=%.1f%%, baseline=%s\n",
                preset.c_str(), shapes.size(), dtype_arg.c_str(), warmup, iters, margin * 100.0, kernel_name(baseline));
    std::printf("Note     : In strata, BF16 shapes with N<=64 (e.g. gdn_ab) use strata_bf16_det unless STRATA_SYCL_BF16_DET=0.\n\n");

    auto run_kernel = [&](Elem e, Kernel k, const uint16_t* dw, const uint16_t* dx, float* dy,
                          int64_t N, int64_t T, int64_t K, float alpha, float beta) {
#ifndef STRATA_SYCL_NO_ONEMKL
        if (k == Kernel::mkl) {
            const auto lt = e == Elem::bf16 ? dpct::library_data_t::real_bfloat16 : dpct::library_data_t::real_half;
            dpct::blas::gemm(mkl_h, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                             (int) N, (int) T, (int) K, &alpha, dw, lt, (int) K, dx, lt, (int) K, &beta, dy,
                             dpct::library_data_t::real_float, (int) N, dpct::compute_type::f32);
            return;
        }
#endif
        strata::prefill::xmxd::gemm_tn_kernel(q, e, k, dw, K, dx, K, dy, N, N, T, K, alpha, beta);
    };

    // Pre-size reusable device buffers to max needed across all shapes & Ts
    int64_t max_nw = 0, max_nx = 0, max_ny = 0;
    const int64_t max_t = t_list.back();
    for (const auto& s : shapes) {
        max_nw = std::max(max_nw, s.N * s.K);
        max_nx = std::max(max_nx, max_t * s.K);
        max_ny = std::max(max_ny, max_t * s.N);
    }
    uint16_t* dw = sycl::aligned_alloc_device<uint16_t>(64, (size_t) max_nw, q);
    uint16_t* dx = sycl::aligned_alloc_device<uint16_t>(64, (size_t) max_nx, q);
    float* dy = sycl::aligned_alloc_device<float>(64, (size_t) max_ny, q);
    if (!dw || !dx || !dy) {
        std::fprintf(stderr, "device allocation failed (need %.1f MiB)\n",
                     (double) (max_nw * 2 + max_nx * 2 + max_ny * 4) / (1024.0 * 1024.0));
        return 1;
    }

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Track per-(dtype, N, K) winning kernel across Ts for table emission (deduplicated shapes)
    std::map<ShapeKey, std::vector<BenchPoint>> best_by_shape;
    int parity_failures = 0;

    for (Elem e : dtypes) {
        const bool bf = (e == Elem::bf16);
        const char* dt_str = bf ? "bf16" : "f16";
        std::printf("================ %s ================\n", dt_str);

        // Dedup unique (N, K) buffers within a dtype sweep while keeping shape weights for summary
        for (int64_t T : t_list) {
            std::printf("\n--- %s  T = %lld ---\n", dt_str, (long long) T);
            std::printf("%-16s %5s %5s %4s", "shape", "N", "K", "cnt");
            for (Kernel ck : candidates) std::printf("  %9s", kernel_name(ck));
            std::printf("   %-8s  %6s\n", "winner", "gain");

            std::map<Kernel, double> weighted_ms;
            double weighted_best_ms = 0.0;
            double weighted_base_ms = 0.0;

            // Cache results for identical (N, K) at this (dtype, T) (e.g. qsa_q & gdn_qkv & ple_key are all 8192x2048)
            std::map<std::pair<int64_t, int64_t>, std::vector<CandResult>> shape_cache;

            for (const auto& s : shapes) {
                const auto nk = std::make_pair(s.N, s.K);
                auto it = shape_cache.find(nk);
                if (it == shape_cache.end()) {
                    const size_t nw = (size_t) s.N * (size_t) s.K;
                    const size_t nx = (size_t) T * (size_t) s.K;
                    const size_t ny = (size_t) T * (size_t) s.N;
                    std::vector<uint16_t> hw(nw), hx(nx);
                    for (auto& v : hw) { const float f = dist(rng) * 0.1f; v = bf ? f2bf(f) : f2h(f); }
                    for (auto& v : hx) { const float f = dist(rng);        v = bf ? f2bf(f) : f2h(f); }
                    q.memcpy(dw, hw.data(), nw * 2);
                    q.memcpy(dx, hx.data(), nx * 2);
                    q.wait();

                    // Precompute 64 sampled FP64 reference coordinates
                    struct Sample { int64_t t, n; double ref; float init_y; };
                    std::vector<Sample> samples;
                    samples.reserve(64);
                    for (int si = 0; si < 64; ++si) {
                        const int64_t st = (int64_t) (rng() % (uint64_t) T);
                        const int64_t sn = (int64_t) (rng() % (uint64_t) s.N);
                        double ref = 0.0;
                        for (int64_t kk = 0; kk < s.K; ++kk) {
                            const double xv = bf ? bf2f(hx[(size_t) st * s.K + kk]) : h2f(hx[(size_t) st * s.K + kk]);
                            const double wv = bf ? bf2f(hw[(size_t) sn * s.K + kk]) : h2f(hw[(size_t) sn * s.K + kk]);
                            ref += xv * wv;
                        }
                        samples.push_back(Sample{st, sn, ref, 0.25f});
                    }

                    std::vector<float> hy(ny);
                    std::vector<CandResult> results;
                    for (Kernel ck : candidates) {
                        CandResult r;
                        r.kernel = ck;
                        r.eligible = (ck == Kernel::mkl)
                            ? have_mkl
                            : kernel_eligible(q.get_device(), ck, dw, s.K, dx, s.K, dy, s.N, s.N, T, s.K);
                        if (!r.eligible) {
                            results.push_back(r);
                            continue;
                        }

                        // Correctness check (beta=0)
                        q.memset(dy, 0, ny * 4).wait();
                        run_kernel(e, ck, dw, dx, dy, s.N, T, s.K, 1.0f, 0.0f);
                        q.wait();
                        q.memcpy(hy.data(), dy, ny * 4).wait();
                        double maxrel = 0.0;
                        for (const auto& sm : samples) {
                            const double got = hy[(size_t) sm.t * s.N + sm.n];
                            const double rel = std::fabs(got - sm.ref) / (std::fabs(sm.ref) + 1e-3 * std::sqrt((double) s.K));
                            if (!std::isfinite(got) || rel > maxrel) maxrel = std::isfinite(got) ? rel : 1e9;
                        }

                        // Optional beta=1.0 accumulation parity check
                        if (check_beta1) {
                            std::fill(hy.begin(), hy.end(), 0.25f);
                            q.memcpy(dy, hy.data(), ny * 4).wait();
                            run_kernel(e, ck, dw, dx, dy, s.N, T, s.K, 1.0f, 1.0f);
                            q.wait();
                            q.memcpy(hy.data(), dy, ny * 4).wait();
                            for (const auto& sm : samples) {
                                const double expected = sm.ref + (double) sm.init_y;
                                const double got = hy[(size_t) sm.t * s.N + sm.n];
                                const double rel = std::fabs(got - expected) / (std::fabs(expected) + 1e-3 * std::sqrt((double) s.K));
                                if (!std::isfinite(got) || rel > maxrel) maxrel = std::isfinite(got) ? rel : 1e9;
                            }
                        }

                        r.max_rel = maxrel;
                        r.ok = (maxrel <= 2e-3);
                        if (!r.ok) {
                            ++parity_failures;
                            std::fprintf(stderr, "PARITY FAIL: %s %s N=%lld K=%lld T=%lld max_rel=%.2e\n",
                                         dt_str, kernel_name(ck), (long long) s.N, (long long) s.K, (long long) T, maxrel);
                            results.push_back(r);
                            continue;
                        }

                        // Warmup + timed runs
                        for (int w = 0; w < warmup; ++w) run_kernel(e, ck, dw, dx, dy, s.N, T, s.K, 1.0f, 0.0f);
                        q.wait();
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int it_i = 0; it_i < iters; ++it_i) run_kernel(e, ck, dw, dx, dy, s.N, T, s.K, 1.0f, 0.0f);
                        q.wait();
                        r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
                        r.tflops = 2.0 * (double) T * (double) s.N * (double) s.K / (r.ms * 1e-3) / 1e12;
                        results.push_back(r);
                    }
                    it = shape_cache.emplace(nk, std::move(results)).first;

                    // Record once per unique (dtype, N, K) for table emission
                    double base_ms = std::numeric_limits<double>::infinity();
                    double best_ms = std::numeric_limits<double>::infinity();
                    Kernel best_k = baseline;
                    for (const auto& r : it->second) {
                        if (!r.eligible || !r.ok) continue;
                        if (r.kernel == baseline) base_ms = r.ms;
                        if (r.ms < best_ms) { best_ms = r.ms; best_k = r.kernel; }
                    }
                    const bool beats = std::isfinite(base_ms) && best_k != baseline &&
                                       (base_ms - best_ms) / base_ms >= margin;
                    const ShapeKey sk{bf ? 1 : 0, s.N, s.K};
                    best_by_shape[sk].push_back(BenchPoint{T, beats ? best_k : baseline, best_ms, base_ms, beats});
                }

                const auto& res = it->second;
                double base_ms = std::numeric_limits<double>::infinity();
                double best_ms = std::numeric_limits<double>::infinity();
                Kernel best_k = baseline;

                std::printf("%-16s %5lld %5lld %4d", s.name, (long long) s.N, (long long) s.K, s.calls_per_fwd);
                for (const auto& r : res) {
                    if (!r.eligible) {
                        std::printf("  %9s", "-");
                    } else if (!r.ok) {
                        std::printf("  %9s", "FAIL");
                    } else {
                        std::printf("  %6.3f ms", r.ms);
                        weighted_ms[r.kernel] += r.ms * s.calls_per_fwd;
                        if (r.kernel == baseline) base_ms = r.ms;
                        if (r.ms < best_ms) { best_ms = r.ms; best_k = r.kernel; }
                    }
                }
                if (std::isfinite(best_ms)) weighted_best_ms += best_ms * s.calls_per_fwd;
                if (std::isfinite(base_ms)) weighted_base_ms += base_ms * s.calls_per_fwd;
                const double gain = (std::isfinite(base_ms) && best_ms > 0.0) ? (base_ms / best_ms) : 1.0;
                std::printf("   %-8s  %5.2fx%s\n", kernel_name(best_k), gain,
                            (bf && s.bf16_det_note) ? " (det)" : "");
            }

            std::printf("WEIGHTED TOTAL (%s T=%lld): ", dt_str, (long long) T);
            for (Kernel ck : candidates) {
                if (weighted_ms.count(ck)) std::printf("%s=%.1f ms  ", kernel_name(ck), weighted_ms[ck]);
            }
            if (weighted_best_ms > 0.0 && weighted_base_ms > 0.0) {
                std::printf("=> TABLE=%.1f ms (%.2fx vs %s)\n",
                            weighted_best_ms, weighted_base_ms / weighted_best_ms, kernel_name(baseline));
            } else {
                std::printf("\n");
            }
        }
    }

    // Emit STRATA_XMX_GEMM_TABLE if requested
    if (!emit_table.empty()) {
        std::ofstream f(emit_table);
        if (!f) {
            std::fprintf(stderr, "ERROR: cannot open %s for writing\n", emit_table.c_str());
            sycl::free(dw, q); sycl::free(dx, q); sycl::free(dy, q);
            return 1;
        }
        f << "# Auto-generated by xmx_dense_gemm_select\n";
        f << "# Device: " << dev_name << "\n";
        f << "# Preset: " << preset << ", baseline=" << kernel_name(baseline)
          << ", margin=" << (margin * 100.0) << "%\n";
        if (baseline == Kernel::mkl) {
            f << "# Run with: STRATA_XMX_GEMM_TABLE=" << emit_table << "\n";
        } else {
            f << "# Run with: STRATA_DENSE_XMX=1 STRATA_XMX_GEMM_TABLE=" << emit_table << "\n";
        }
        f << "# Format: <dtype> <N> <K> <T_min> <T_max> <kernel>\n";
        size_t n_rules = 0;
        for (const auto& [sk, pts_in] : best_by_shape) {
            auto pts = pts_in;
            std::sort(pts.begin(), pts.end(), [](const BenchPoint& a, const BenchPoint& b) { return a.T < b.T; });
            // Check if any point beats baseline; if all points pick baseline, no rule needed (engine falls back to baseline)
            bool any_override = false;
            for (const auto& p : pts) if (p.winner != baseline) any_override = true;
            if (!any_override) continue;

            // Merge contiguous runs with the same winning kernel using midpoint boundaries
            size_t i = 0;
            while (i < pts.size()) {
                size_t j = i;
                while (j + 1 < pts.size() && pts[j + 1].winner == pts[i].winner) ++j;
                const int64_t t_min = (i == 0) ? 1 : ((pts[i - 1].T + pts[i].T) / 2 + 1);
                const std::string t_max_s = (j + 1 == pts.size())
                    ? std::string("*")
                    : std::to_string((pts[j].T + pts[j + 1].T) / 2);
                f << (sk.dtype == 1 ? "bf16" : "f16") << " "
                  << sk.N << " " << sk.K << " "
                  << t_min << " " << t_max_s << " "
                  << kernel_name(pts[i].winner) << "\n";
                ++n_rules;
                i = j + 1;
            }
        }
        std::printf("\nWrote %zu dispatch rules to %s\n", n_rules, emit_table.c_str());
    }

#ifndef STRATA_SYCL_NO_ONEMKL
    if (mkl_h) delete mkl_h;
#endif
    sycl::free(dw, q);
    sycl::free(dx, q);
    sycl::free(dy, q);
    if (parity_failures > 0) {
        std::fprintf(stderr, "DONE WITH %d PARITY FAILURES\n", parity_failures);
        return 1;
    }
    return 0;
}
