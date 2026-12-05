// engine/tests/sycl/q4_lite_sycl_test.cpp
// Comprehensive parity & invariant tests for native SYCL compiled with STRATA_GEOMETRY=q4_lite (Qwen4-35B-A3B)
// (also runs cleanly on flash_next geometry using strata::core::kCompiledGeometry):
//   1. Fused GatedResidual (fused_gr_read_multi): ESIMD 2D-block-load (STRATA_GR_ESIMD_2D=1) vs stock SYCL (=0)
//      for T=1..4 with apply=false and apply=true
//   2. Native router top-k (256 -> top-8 for Qwen4-35B-A3B and 512 -> top-10)
//   3. Parameterized cache-conditioned route_prior_top10 (kCompiledGeometry.n_expert -> n_expert_used)
//   4. Hybrid ESIMD/JM dense xmx_gemm on Qwen4-35B-A3B shapes across jm / esimd16 / esimd32 / hybrid
//   5. v0.2.28 loop_adapter helpers: dual-coda sticky-close & <think> span omega fill, cache key, bypass schedule.
#include <sycl/sycl.hpp>

#include "strata/core/geometry.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/route_prior.hpp"
#include "strata/kernels/xmx_gemm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::kernels;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name, const std::string& detail = "") {
    if (cond) {
        ++g_pass;
        std::printf("  [PASS] %s%s%s\n", name, detail.empty() ? "" : " - ", detail.c_str());
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s%s%s\n", name, detail.empty() ? "" : " - ", detail.c_str());
    }
}

void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float max_rel(const std::vector<float>& got, const std::vector<float>& ref, float& max_abs) {
    max_abs = 0.0f;
    float max_r = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e9f;
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        max_r = std::max(max_r, std::fabs(ref[i]));
    }
    return max_abs / std::max(1e-6f, max_r);
}

void test_fused_gr_esimd_2d(sycl::queue& q) {
    std::printf("\n=== 1. Fused GR ESIMD 2D-Block-Load vs Stock SYCL Parity ===\n");
    const auto& G = strata::core::kCompiledGeometry;
    const int N = (int)G.n_embd, HC = (int)G.hc, D = N * HC, LR = (int)G.hc_lr;
    check(fused_gr_supported(N, HC, LR), "fused_gr_supported(compiled geometry)");

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> U(-0.5f, 0.5f);
    std::uniform_real_distribution<float> W(0.5f, 1.5f);

    std::vector<float> h_wn(D);
    std::vector<uint16_t> h_wd((size_t)LR * D), h_wu((size_t)D * LR), h_wi((size_t)HC * D);
    for (float& v : h_wn) v = W(rng);
    for (uint16_t& v : h_wd) v = f2bf(U(rng) * 0.08f);
    for (uint16_t& v : h_wu) v = f2bf(U(rng) * 0.08f);
    for (uint16_t& v : h_wi) v = f2bf(U(rng) * 0.08f);

    float* d_wn = sycl::aligned_alloc_device<float>(64, D, q);
    uint16_t* d_wd = sycl::aligned_alloc_device<uint16_t>(64, h_wd.size(), q);
    uint16_t* d_wu = sycl::aligned_alloc_device<uint16_t>(64, h_wu.size(), q);
    uint16_t* d_wi = sycl::aligned_alloc_device<uint16_t>(64, h_wi.size(), q);
    q.memcpy(d_wn, h_wn.data(), h_wn.size() * 4);
    q.memcpy(d_wd, h_wd.data(), h_wd.size() * 2);
    q.memcpy(d_wu, h_wu.data(), h_wu.size() * 2);
    q.memcpy(d_wi, h_wi.data(), h_wi.size() * 2).wait();

    constexpr int MAXT = 4;
    std::vector<float> h_R((size_t)MAXT * D), h_bo((size_t)MAXT * N), h_inj_prev((size_t)MAXT * HC);
    for (float& v : h_R) v = U(rng);
    for (float& v : h_bo) v = U(rng);
    for (float& v : h_inj_prev) v = U(rng);

    float* d_R = sycl::aligned_alloc_device<float>(64, h_R.size(), q);
    float* d_bo = sycl::aligned_alloc_device<float>(64, h_bo.size(), q);
    float* d_ip = sycl::aligned_alloc_device<float>(64, h_inj_prev.size(), q);
    float* d_Rout0 = sycl::aligned_alloc_device<float>(64, h_R.size(), q);
    float* d_Rout1 = sycl::aligned_alloc_device<float>(64, h_R.size(), q);
    float* d_lo = sycl::aligned_alloc_device<float>(64, (size_t)MAXT * LR, q);
    float* d_rs = sycl::aligned_alloc_device<float>(64, (size_t)MAXT * HC, q);
    float* d_inj = sycl::aligned_alloc_device<float>(64, (size_t)MAXT * HC, q);
    float* d_mix0 = sycl::aligned_alloc_device<float>(64, (size_t)MAXT * N, q);
    float* d_mix1 = sycl::aligned_alloc_device<float>(64, (size_t)MAXT * N, q);
    float* d_scr = sycl::aligned_alloc_device<float>(64, (size_t)MAXT * D, q);

    q.memcpy(d_R, h_R.data(), h_R.size() * 4);
    q.memcpy(d_bo, h_bo.data(), h_bo.size() * 4);
    q.memcpy(d_ip, h_inj_prev.data(), h_inj_prev.size() * 4).wait();

    for (int apply_i = 0; apply_i < 2; ++apply_i) {
        const bool apply = (apply_i != 0);
        for (int T = 1; T <= 4; ++T) {
            FusedGrArgs a0[4] = {}, a1[4] = {};
            for (int t = 0; t < T; ++t) {
                a0[t].R = d_R + (size_t)t * D;
                a0[t].w_norm = d_wn;
                a0[t].w_down = d_wd;
                a0[t].w_up = d_wu;
                a0[t].w_inject = d_wi;
                a0[t].lo = d_lo + (size_t)t * LR;
                a0[t].rs = d_rs + (size_t)t * HC;
                a0[t].inject_out = d_inj + (size_t)t * HC;
                a0[t].mixed = d_mix0 + (size_t)t * N;
                a0[t].apply = apply;
                a0[t].bo_prev = apply ? (d_bo + (size_t)t * N) : nullptr;
                a0[t].inj_prev = apply ? (d_ip + (size_t)t * HC) : nullptr;
                a0[t].R_out = apply ? (d_Rout0 + (size_t)t * D) : nullptr;
                a1[t] = a0[t];
                a1[t].mixed = d_mix1 + (size_t)t * N;
                a1[t].R_out = apply ? (d_Rout1 + (size_t)t * D) : nullptr;
            }

            set_env_var("STRATA_GR_ESIMD_2D", "0");
            fused_gr_read_multi(a0, T, d_scr, &q);
            q.wait();

            set_env_var("STRATA_GR_ESIMD_2D", "1");
            fused_gr_read_multi(a1, T, d_scr, &q);
            q.wait();

            std::vector<float> m0((size_t)T * N), m1((size_t)T * N);
            q.memcpy(m0.data(), d_mix0, m0.size() * 4);
            q.memcpy(m1.data(), d_mix1, m1.size() * 4).wait();
            float ma = 0.0f;
            const float mr = max_rel(m1, m0, ma);

            float r_rel = 0.0f, r_abs = 0.0f;
            if (apply) {
                std::vector<float> r0((size_t)T * D), r1((size_t)T * D);
                q.memcpy(r0.data(), d_Rout0, r0.size() * 4);
                q.memcpy(r1.data(), d_Rout1, r1.size() * 4).wait();
                r_rel = max_rel(r1, r0, r_abs);
            }
            char name[64], detail[160];
            std::snprintf(name, sizeof name, "fused_gr_esimd2d_T%d_apply%d", T, apply_i);
            std::snprintf(detail, sizeof detail, "N=%d LR=%d mix_rel=%.2e rout_rel=%.2e", N, LR, mr, r_rel);
            check(mr < 1e-5f && r_rel < 1e-5f, name, detail);
        }
    }
    set_env_var("STRATA_GR_ESIMD_2D", nullptr);
    sycl::free(d_wn, q); sycl::free(d_wd, q); sycl::free(d_wu, q); sycl::free(d_wi, q);
    sycl::free(d_R, q); sycl::free(d_bo, q); sycl::free(d_ip, q);
    sycl::free(d_Rout0, q); sycl::free(d_Rout1, q); sycl::free(d_lo, q);
    sycl::free(d_rs, q); sycl::free(d_inj, q); sycl::free(d_mix0, q); sycl::free(d_mix1, q); sycl::free(d_scr, q);
}

void test_routers(sycl::queue& q) {
    std::printf("\n=== 2. Native Router (256->8 & 512->10) & Route Prior Parity ===\n");
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> U(-3.0f, 3.0f);

    auto run_router_case = [&](int NE, int K, const char* label) {
        check(native_router_topk_supported(NE, K), label, "supported=true");
        constexpr int T = 16;
        std::vector<float> lg((size_t)T * NE);
        for (float& v : lg) v = U(rng);
        float* d_lg = sycl::malloc_device<float>(lg.size(), q);
        int32_t* d_id = sycl::malloc_device<int32_t>((size_t)T * K, q);
        float* d_w = sycl::malloc_device<float>((size_t)T * K, q);
        q.memcpy(d_lg, lg.data(), lg.size() * 4).wait();

        native_router_topk(d_lg, d_id, d_w, NE, K, T, &q);
        q.wait();

        std::vector<int32_t> hid((size_t)T * K);
        std::vector<float> hw((size_t)T * K);
        q.memcpy(hid.data(), d_id, hid.size() * 4);
        q.memcpy(hw.data(), d_w, hw.size() * 4).wait();

        bool ok = true;
        float max_we = 0.0f;
        for (int t = 0; t < T; ++t) {
            const float* row = lg.data() + (size_t)t * NE;
            float mx = row[0];
            for (int e = 1; e < NE; ++e) mx = std::max(mx, row[e]);
            std::vector<float> pr(NE);
            double s = 0.0;
            for (int e = 0; e < NE; ++e) { pr[e] = std::exp(row[e] - mx); s += pr[e]; }
            for (int e = 0; e < NE; ++e) pr[e] = (float)(pr[e] / s);
            std::vector<int> ord(NE);
            for (int e = 0; e < NE; ++e) ord[e] = e;
            std::partial_sort(ord.begin(), ord.begin() + K, ord.end(),
                              [&](int a, int b) { return pr[a] > pr[b] || (pr[a] == pr[b] && a < b); });
            double wsum = 0.0;
            for (int k = 0; k < K; ++k) wsum += pr[ord[k]];
            for (int k = 0; k < K; ++k) {
                if (hid[(size_t)t * K + k] != ord[k]) ok = false;
                max_we = std::max(max_we, std::fabs(hw[(size_t)t * K + k] - (float)(pr[ord[k]] / wsum)));
            }
        }
        char det[96];
        std::snprintf(det, sizeof det, "max_w_err=%.2e", max_we);
        check(ok && max_we < 1e-5f, (std::string(label) + "_parity").c_str(), det);
        sycl::free(d_lg, q); sycl::free(d_id, q); sycl::free(d_w, q);
    };

    run_router_case(256, 8, "native_router_256_to_8");
    run_router_case(512, 10, "native_router_512_to_10");

    // Test parameterized route_prior_top10 on compiled geometry (256->8 for q4_lite, 512->10 for flash_next)
    const int NE = (int)strata::core::kCompiledGeometry.n_expert;
    const int K = (int)strata::core::kCompiledGeometry.n_expert_used;
    constexpr int T = 8;
    std::vector<float> lg((size_t)T * NE);
    std::vector<int32_t> res(NE, -1);
    for (float& v : lg) v = U(rng);
    for (int e = 0; e < NE; e += 3) res[e] = e;  // 1/3 resident
    float* d_lg = sycl::malloc_device<float>(lg.size(), q);
    int32_t* d_res = sycl::malloc_device<int32_t>(NE, q);
    int32_t* d_id = sycl::malloc_device<int32_t>((size_t)T * K, q);
    float* d_w = sycl::malloc_device<float>((size_t)T * K, q);
    q.memcpy(d_lg, lg.data(), lg.size() * 4);
    q.memcpy(d_res, res.data(), res.size() * 4).wait();

    route_prior_top10(d_lg, d_res, 0.5f, d_id, d_w, T, &q);
    q.wait();
    std::vector<int32_t> hid((size_t)T * K);
    std::vector<float> hw((size_t)T * K);
    q.memcpy(hid.data(), d_id, hid.size() * 4);
    q.memcpy(hw.data(), d_w, hw.size() * 4).wait();

    bool ok = true;
    for (int t = 0; t < T; ++t) {
        double wsum = 0.0;
        for (int k = 0; k < K; ++k) {
            if (hid[(size_t)t * K + k] < 0 || hid[(size_t)t * K + k] >= NE) ok = false;
            wsum += hw[(size_t)t * K + k];
        }
        if (std::fabs(wsum - 1.0) > 1e-4) ok = false;
    }
    char det[96];
    std::snprintf(det, sizeof det, "NE=%d K=%d", NE, K);
    check(ok, "route_prior_compiled_geometry", det);
    sycl::free(d_lg, q); sycl::free(d_res, q); sycl::free(d_id, q); sycl::free(d_w, q);
}

void test_q4_lite_xmx_gemm(sycl::queue& q) {
    std::printf("\n=== 3. Hybrid ESIMD/JM xmx_gemm Parity on Qwen4-35B-A3B Shapes ===\n");
    struct Shape { int T, N, K; const char* name; };
    const Shape shapes[] = {
        {17,  256, 8192, "hc_down_T17"},
        {32, 8192,  256, "hc_up_T32"},
        {64,  512, 2048, "shexp_gu_T64"},
        {64, 2048,  512, "shexp_dn_T64"},
        {128, 2048, 2048, "ple_val_T128"},
    };
    const char* modes[] = {"jm", "esimd16", "esimd32", "hybrid"};
    std::mt19937 rng(321);
    std::uniform_real_distribution<float> U(-0.5f, 0.5f);

    for (const auto& s : shapes) {
        std::vector<uint16_t> hx((size_t)s.T * s.K), hw((size_t)s.N * s.K);
        for (uint16_t& v : hx) v = f2bf(U(rng));
        for (uint16_t& v : hw) v = f2bf(U(rng) * 0.2f);
        uint16_t* dx = sycl::aligned_alloc_device<uint16_t>(64, hx.size(), q);
        uint16_t* dw = sycl::aligned_alloc_device<uint16_t>(64, hw.size(), q);
        float* dy_ref = sycl::aligned_alloc_device<float>(64, (size_t)s.T * s.N, q);
        float* dy = sycl::aligned_alloc_device<float>(64, (size_t)s.T * s.N, q);
        q.memcpy(dx, hx.data(), hx.size() * 2);
        q.memcpy(dw, hw.data(), hw.size() * 2).wait();

        set_env_var("STRATA_XMX_GEMM_MODE", "jm");
        xmx_gemm(XmxType::bf16, dx, dw, dy_ref, s.T, s.N, s.K, s.N, &q, false);
        q.wait();
        std::vector<float> href((size_t)s.T * s.N), hgot((size_t)s.T * s.N);
        q.memcpy(href.data(), dy_ref, href.size() * 4).wait();

        for (const char* m : modes) {
            set_env_var("STRATA_XMX_GEMM_MODE", m);
            xmx_gemm(XmxType::bf16, dx, dw, dy, s.T, s.N, s.K, s.N, &q, false);
            q.wait();
            q.memcpy(hgot.data(), dy, hgot.size() * 4).wait();
            float ma = 0.0f;
            const float mr = max_rel(hgot, href, ma);
            char det[96];
            std::snprintf(det, sizeof det, "mode=%s rel=%.2e abs=%.2e", m, mr, ma);
            check(mr < 2e-3f, (std::string(s.name) + "/" + m).c_str(), det);
        }
        sycl::free(dx, q); sycl::free(dw, q); sycl::free(dy_ref, q); sycl::free(dy, q);
    }
    set_env_var("STRATA_XMX_GEMM_MODE", nullptr);
}

void test_loop_v0228_helpers() {
    std::printf("\n=== 4. v0.2.28 Loop Adapter Helpers (Dual-Coda Sticky-Close, Cache Key, Bypass) ===\n");
    // Dual-coda sticky close: flag = 1 from first </think> (248069) onward
    const int32_t toks[] = {10, 248068, 20, 248069, 30, 40};
    float om[6] = {};
    const bool s1 = loop_cd_fill_omega(toks, 6, 0.5f, true, kLoopStickyClose, 248069, false, om);
    check(s1 && om[0] == 0.0f && om[2] == 0.0f && om[3] == 1.0f && om[5] == 1.0f, "loop_cd_fill_omega_sticky_close");

    // Standard <think>...</think> span gating
    float om2[6] = {};
    const bool s2 = loop_cd_fill_omega(toks, 6, 0.5f, true, 248068, 248069, false, om2);
    check(!s2 && om2[0] == 0.0f && om2[1] == 0.5f && om2[2] == 0.5f && om2[3] == 0.0f && om2[5] == 0.0f,
          "loop_cd_fill_omega_think_span");

    // Cache keys distinguish T=1 bypass vs T=2 looped vs unloaded
    const uint64_t k0 = loop_cache_key_for(false, 2, 0.0f, false, 248068, 248069);
    const uint64_t k1 = loop_cache_key_for(true, 1, 0.5f, true, 248068, 248069);
    const uint64_t k2 = loop_cache_key_for(true, 2, 0.5f, true, 248068, 248069);
    check(k0 == 0 && k1 == 1 && k2 >= 2, "loop_cache_key_for_invariants");

    // Bypass schedule always produces linear 1-pass schedule
    const auto& G = strata::core::kCompiledGeometry;
    const auto sched = build_loop_schedule(G.n_layers, G.qsa_interval, 0, G.n_layers, true);
    check((int64_t)sched.size() == G.n_layers, "build_loop_schedule_bypass_len");
}

}  // namespace

int main() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    std::printf("sycl_q4_lite_kernels_test: device = %s | geometry = %s (N=%lld, L=%lld, LR=%lld, E=%lld, K=%lld, FF=%lld)\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(),
                strata::core::kGeometryName,
                (long long)strata::core::kCompiledGeometry.n_embd,
                (long long)strata::core::kCompiledGeometry.n_layers,
                (long long)strata::core::kCompiledGeometry.hc_lr,
                (long long)strata::core::kCompiledGeometry.n_expert,
                (long long)strata::core::kCompiledGeometry.n_expert_used,
                (long long)strata::core::kCompiledGeometry.n_ff);

    test_fused_gr_esimd_2d(q);
    test_routers(q);
    test_q4_lite_xmx_gemm(q);
    test_loop_v0228_helpers();

    std::printf("\n========================================\n");
    std::printf("sycl_q4_lite_kernels_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
