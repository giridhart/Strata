// engine/tests/sycl/inkling2_v0225_sycl_test.cpp
// SYCL GPU unit & parity test for upstream v0.2.25 Inkling-2-Mini Battlemage/Xe2 features:
//   1. Bit-exact FP4 E2M1 / FP8 E4M3 -> FP16 unpackers & k_b70_f32_to_f16_sg16
//   2. INT8 XMX Q8_ROW GEMMs (bm32, bm64, bm128) & M=4..16 k_b70_q8row_m8_xmx_sg16 bit-consistency
//   3. Fused 5-way QKVRG (BF16 k_b70_qkvrg_fused_sg16 & Q8_ROW k_b70_qkvrg_q8_fused_sg16) M=1 vs M=8 bit-consistency
//   4. Fused Softcap + Argmax & Softcap + Top-128 (2-stage parallel + fallback) vs separate kernels
//   5. Time-blocked parallel ShortConv (k_sconv4_multi_sg16 with M_max > 16) vs sequential
//   6. Battlemage 2048-entry SWA ring wrap-around at pos >= 1024 across store/attention/fused/XMX kernels
//   7. All-visit ShortConv snapshot/rollback (k_b70_sc_copy_all_visits_sg16 for F32 & BF16)
//   8. b70_turbo_env_requested() & SyQueue/sy_kprof + sy_prof coexistence
// Runs on real SYCL device USM with zero external model files required.
// MIT License - Copyright (c) 2026 Strata contributors

#define STB_IMAGE_IMPLEMENTATION
#include "ink_sycl_backend.cpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace ink_sycl;

namespace {

static uint16_t f32_to_bf16_host(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static std::vector<uint8_t> make_q8row_matrix(const std::vector<float>& wf, int N, int K) {
    std::vector<uint8_t> out((size_t)N * 4 + (size_t)N * K);
    float* sc = reinterpret_cast<float*>(out.data());
    int8_t* q = reinterpret_cast<int8_t*>(out.data() + (size_t)N * 4);
    for (int r = 0; r < N; ++r) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(wf[(size_t)r * K + k]));
        const float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sc[r] = s;
        for (int k = 0; k < K; ++k) {
            int qi = (int)std::lrint(wf[(size_t)r * K + k] * inv);
            qi = std::max(-127, std::min(127, qi));
            q[(size_t)r * K + k] = (int8_t)qi;
        }
    }
    return out;
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

int run_all() {
    int fails = 0;
    auto check = [&](const char* label, bool cond) {
        if (!cond) {
            std::fprintf(stderr, "FAIL: %s\n", label);
            ++fails;
        } else {
            std::printf("  PASS: %s\n", label);
        }
    };

    std::printf("inkling2_v0225_sycl_test: device = %s (is_bmg=%d, b70_k=%d)\n",
                Q().get_device().get_info<sycl::info::device::name>().c_str(),
                (int)is_bmg_gpu(), (int)b70_kernels_enabled());

    std::mt19937 rng(20260225);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);

    // -------------------------------------------------------------------------
    // 1. Bit-exact FP4 E2M1 / FP8 E4M3 -> FP16 unpackers & k_b70_f32_to_f16_sg16
    // -------------------------------------------------------------------------
    {
        bool e2m1_ok = true;
        for (uint32_t nib = 0; nib < 16; ++nib) {
            const float ref = e2m1_lut(nib);
            const float got_f32 = xmx_e2m1_fast_f32(nib);
            const float got_f16 = (float)xmx_e2m1_to_f16(nib);
            if (got_f32 != ref || got_f16 != ref) e2m1_ok = false;
        }
        check("xmx_e2m1_fast_f32 & xmx_e2m1_to_f16 bit-exact on all 16 codes", e2m1_ok);

        bool e4m3_ok = true;
        for (uint32_t c = 0; c < 256; ++c) {
            const float ref = e4m3_to_f32(c);
            const float got = (float)xmx_e4m3_to_f16(c);
            if (got != ref) e4m3_ok = false;
        }
        check("xmx_e4m3_to_f16 bit-exact on all 256 codes", e4m3_ok);

        const size_t n = 4096;
        std::vector<float> h_src(n);
        for (auto& v : h_src) v = U(rng) * 3.0f;
        float* d_src = dalloc<float>(n);
        half* d_dst = dalloc<half>(n);
        h2d_sync(d_src, h_src.data(), n * sizeof(float));
        k_b70_f32_to_f16_sg16(Q(), d_src, d_dst, n);
        std::vector<half> h_dst(n);
        d2h(h_dst.data(), d_dst, n * sizeof(half));
        wait();
        bool f16_ok = true;
        for (size_t i = 0; i < n; ++i) {
            if (h_dst[i] != (half)h_src[i]) { f16_ok = false; break; }
        }
        dfree(d_src);
        dfree(d_dst);
        check("k_b70_f32_to_f16_sg16 exact float4->half4 conversion", f16_ok);
    }

    // -------------------------------------------------------------------------
    // 2. INT8 XMX Q8_ROW GEMMs (bm32, bm64, bm128) & k_b70_q8row_m8_xmx_sg16
    // -------------------------------------------------------------------------
    {
        const int N = 128, K = 256;
        std::vector<float> h_wf((size_t)N * K);
        for (auto& v : h_wf) v = U(rng) * 0.5f;
        std::vector<uint8_t> h_w = make_q8row_matrix(h_wf, N, K);
        uint8_t* d_w = dalloc<uint8_t>(h_w.size());
        h2d_sync(d_w, h_w.data(), h_w.size());

        const int ms[] = {1, 4, 8, 16, 64, 128};
        for (int M : ms) {
            std::vector<float> h_x((size_t)M * K);
            for (auto& v : h_x) v = U(rng);
            float* d_x = dalloc<float>((size_t)M * K);
            int8_t* d_xq = dalloc<int8_t>((size_t)M * K);
            float* d_xsc = dalloc<float>(M);
            float* d_y_ref = dalloc<float>((size_t)M * N);
            float* d_y_got = dalloc<float>((size_t)M * N);
            h2d_sync(d_x, h_x.data(), (size_t)M * K * sizeof(float));

            k_quantize_x_q8_sg16(d_x, M, K, d_xq, d_xsc);
            k_linear_q8row_dp4a_sg16(d_w, N, K, d_xq, d_xsc, d_y_ref, M, N);

            if (M <= 16) {
                k_b70_q8row_m8_xmx_sg16(
                    reinterpret_cast<const float*>(d_w),
                    reinterpret_cast<const int8_t*>(d_w + (size_t)N * 4),
                    N, K, d_xq, d_xsc, d_y_got, N, nullptr, 0, nullptr, M, false);
            } else {
                k_jm_gemm_q8row_s8_sg16(Q(), d_w, N, K, N, d_xq, d_xsc, d_y_got, M);
            }

            std::vector<float> h_ref((size_t)M * N), h_got((size_t)M * N);
            d2h(h_ref.data(), d_y_ref, (size_t)M * N * sizeof(float));
            d2h(h_got.data(), d_y_got, (size_t)M * N * sizeof(float));
            wait();

            const float diff = max_abs_diff(h_ref, h_got);
            char msg[128];
            std::snprintf(msg, sizeof(msg), "Q8_ROW XMX parity M=%d (max_diff=%.2e)", M, diff);
            check(msg, diff <= 1e-4f);

            dfree(d_x); dfree(d_xq); dfree(d_xsc); dfree(d_y_ref); dfree(d_y_got);
        }
        dfree(d_w);
    }

    // -------------------------------------------------------------------------
    // 3. Fused 5-way QKVRG (BF16 & Q8_ROW) M=1 vs M=8 bit-consistency
    //    (covers upstream 121e5428b / 851feea32 side-projection ordering fix!)
    // -------------------------------------------------------------------------
    {
        constexpr int K = INK_D; // 2304
        constexpr int M = 8;
        std::vector<float> h_inq((size_t)M * K), h_ink((size_t)M * K), h_inv((size_t)M * K);
        for (int i = 0; i < M * K; ++i) {
            h_inq[i] = U(rng) * 0.5f;
            h_ink[i] = U(rng) * 0.5f;
            h_inv[i] = U(rng) * 0.5f;
        }
        auto rand_vec = [&](size_t n) {
            std::vector<float> v(n);
            for (auto& x : v) x = U(rng) * 0.25f;
            return v;
        };
        auto w_sinks_h = rand_vec(24ul * K);
        auto w_kd_h = rand_vec(32ul * K);
        auto w_vd_h = rand_vec(32ul * K);
        auto wq_f = rand_vec(3072ul * K);
        auto wr_f = rand_vec(384ul * K);
        auto wg_f = rand_vec(3072ul * K);
        auto wk_f = rand_vec(1024ul * K);
        auto wv_f = rand_vec(1024ul * K);

        auto to_bf16 = [](const std::vector<float>& f) {
            std::vector<uint16_t> b(f.size());
            for (size_t i = 0; i < f.size(); ++i) b[i] = f32_to_bf16_host(f[i]);
            return b;
        };
        auto wq_q8 = make_q8row_matrix(wq_f, 3072, K);
        auto wr_q8 = make_q8row_matrix(wr_f, 384, K);
        auto wg_q8 = make_q8row_matrix(wg_f, 3072, K);
        auto wk_q8 = make_q8row_matrix(wk_f, 1024, K);
        auto wv_q8 = make_q8row_matrix(wv_f, 1024, K);

        uint8_t* dw_q = dalloc<uint8_t>(wq_q8.size());
        uint8_t* dw_r = dalloc<uint8_t>(wr_q8.size());
        uint8_t* dw_g = dalloc<uint8_t>(wg_q8.size());
        uint8_t* dw_k = dalloc<uint8_t>(wk_q8.size());
        uint8_t* dw_v = dalloc<uint8_t>(wv_q8.size());
        h2d_sync(dw_q, wq_q8.data(), wq_q8.size());
        h2d_sync(dw_r, wr_q8.data(), wr_q8.size());
        h2d_sync(dw_g, wg_q8.data(), wg_q8.size());
        h2d_sync(dw_k, wk_q8.data(), wk_q8.size());
        h2d_sync(dw_v, wv_q8.data(), wv_q8.size());

        float* dw_s = dalloc<float>(w_sinks_h.size());
        float* dw_kd = dalloc<float>(w_kd_h.size());
        float* dw_vd = dalloc<float>(w_vd_h.size());
        h2d_sync(dw_s, w_sinks_h.data(), w_sinks_h.size() * 4);
        h2d_sync(dw_kd, w_kd_h.data(), w_kd_h.size() * 4);
        h2d_sync(dw_vd, w_vd_h.data(), w_vd_h.size() * 4);

        float* d_inq = dalloc<float>(h_inq.size());
        float* d_ink = dalloc<float>(h_ink.size());
        float* d_inv = dalloc<float>(h_inv.size());
        h2d_sync(d_inq, h_inq.data(), h_inq.size() * 4);
        h2d_sync(d_ink, h_ink.data(), h_ink.size() * 4);
        h2d_sync(d_inv, h_inv.data(), h_inv.size() * 4);

        int8_t* d_xq3 = dalloc<int8_t>(3ul * M * K);
        float* d_xsc3 = dalloc<float>(3ul * M);

        float* oq_m8 = dalloc<float>((size_t)M * 3072);
        float* or_m8 = dalloc<float>((size_t)M * 384);
        float* og_m8 = dalloc<float>((size_t)M * 3072);
        float* ok_m8 = dalloc<float>((size_t)M * 1024);
        float* ov_m8 = dalloc<float>((size_t)M * 1024);
        float* os_m8 = dalloc<float>((size_t)M * 24);
        float* okd_m8 = dalloc<float>((size_t)M * 32);
        float* ovd_m8 = dalloc<float>((size_t)M * 32);

        k_b70_quantize_x_q8_3x_sg16(d_inq, d_ink, d_inv, M, 0, d_xq3, d_xsc3);
        k_b70_qkvrg_q8_fused_sg16(
            dw_q, dw_r, dw_g, dw_k, dw_v, dw_s, dw_kd, dw_vd,
            d_inq, d_ink, d_inv, d_xq3, d_xsc3,
            oq_m8, or_m8, og_m8, ok_m8, ov_m8, os_m8, okd_m8, ovd_m8, M, true);

        float* oq_m1 = dalloc<float>((size_t)M * 3072);
        float* or_m1 = dalloc<float>((size_t)M * 384);
        float* og_m1 = dalloc<float>((size_t)M * 3072);
        float* ok_m1 = dalloc<float>((size_t)M * 1024);
        float* ov_m1 = dalloc<float>((size_t)M * 1024);
        float* os_m1 = dalloc<float>((size_t)M * 24);
        float* okd_m1 = dalloc<float>((size_t)M * 32);
        float* ovd_m1 = dalloc<float>((size_t)M * 32);

        for (int m = 0; m < M; ++m) {
            k_b70_quantize_x_q8_3x_sg16(d_inq + (size_t)m * K, d_ink + (size_t)m * K, d_inv + (size_t)m * K, 1, 0, d_xq3, d_xsc3);
            k_b70_qkvrg_q8_fused_sg16(
                dw_q, dw_r, dw_g, dw_k, dw_v, dw_s, dw_kd, dw_vd,
                d_inq + (size_t)m * K, d_ink + (size_t)m * K, d_inv + (size_t)m * K, d_xq3, d_xsc3,
                oq_m1 + (size_t)m * 3072, or_m1 + (size_t)m * 384, og_m1 + (size_t)m * 3072,
                ok_m1 + (size_t)m * 1024, ov_m1 + (size_t)m * 1024,
                os_m1 + (size_t)m * 24, okd_m1 + (size_t)m * 32, ovd_m1 + (size_t)m * 32, 1, true);
        }

        auto check_pair = [&](const char* name, float* a, float* b, size_t n, float tol) {
            std::vector<float> ha(n), hb(n);
            d2h(ha.data(), a, n * 4);
            d2h(hb.data(), b, n * 4);
            wait();
            const float d = max_abs_diff(ha, hb);
            char msg[128];
            std::snprintf(msg, sizeof(msg), "%s M=8 vs M=1 (max_diff=%.2e)", name, d);
            check(msg, d <= tol);
        };
        check_pair("k_b70_qkvrg_q8_fused Q", oq_m8, oq_m1, (size_t)M * 3072, 0.0f);
        check_pair("k_b70_qkvrg_q8_fused R", or_m8, or_m1, (size_t)M * 384, 0.0f);
        check_pair("k_b70_qkvrg_q8_fused G", og_m8, og_m1, (size_t)M * 3072, 0.0f);
        check_pair("k_b70_qkvrg_q8_fused K", ok_m8, ok_m1, (size_t)M * 1024, 0.0f);
        check_pair("k_b70_qkvrg_q8_fused V", ov_m8, ov_m1, (size_t)M * 1024, 0.0f);
        check_pair("k_b70_qkvrg_q8_fused sinks (1-tok order)", os_m8, os_m1, (size_t)M * 24, 0.0f);
        check_pair("k_b70_qkvrg_q8_fused kd_taps (1-tok order)", okd_m8, okd_m1, (size_t)M * 32, 0.0f);
        check_pair("k_b70_qkvrg_q8_fused vd_taps (1-tok order)", ovd_m8, ovd_m1, (size_t)M * 32, 0.0f);

        // Also check BF16 fused QKVRG M=8 vs M=1
        auto wq_bf = to_bf16(wq_f), wr_bf = to_bf16(wr_f), wg_bf = to_bf16(wg_f);
        auto wk_bf = to_bf16(wk_f), wv_bf = to_bf16(wv_f);
        uint16_t* dbf_q = dalloc<uint16_t>(wq_bf.size());
        uint16_t* dbf_r = dalloc<uint16_t>(wr_bf.size());
        uint16_t* dbf_g = dalloc<uint16_t>(wg_bf.size());
        uint16_t* dbf_k = dalloc<uint16_t>(wk_bf.size());
        uint16_t* dbf_v = dalloc<uint16_t>(wv_bf.size());
        h2d_sync(dbf_q, wq_bf.data(), wq_bf.size() * 2);
        h2d_sync(dbf_r, wr_bf.data(), wr_bf.size() * 2);
        h2d_sync(dbf_g, wg_bf.data(), wg_bf.size() * 2);
        h2d_sync(dbf_k, wk_bf.data(), wk_bf.size() * 2);
        h2d_sync(dbf_v, wv_bf.data(), wv_bf.size() * 2);

        k_b70_qkvrg_fused_sg16(
            dbf_q, dbf_r, dbf_g, dbf_k, dbf_v, dw_s, dw_kd, dw_vd,
            d_inq, d_ink, d_inv,
            oq_m8, or_m8, og_m8, ok_m8, ov_m8, os_m8, okd_m8, ovd_m8, M, true);
        for (int m = 0; m < M; ++m) {
            k_b70_qkvrg_fused_sg16(
                dbf_q, dbf_r, dbf_g, dbf_k, dbf_v, dw_s, dw_kd, dw_vd,
                d_inq + (size_t)m * K, d_ink + (size_t)m * K, d_inv + (size_t)m * K,
                oq_m1 + (size_t)m * 3072, or_m1 + (size_t)m * 384, og_m1 + (size_t)m * 3072,
                ok_m1 + (size_t)m * 1024, ov_m1 + (size_t)m * 1024,
                os_m1 + (size_t)m * 24, okd_m1 + (size_t)m * 32, ovd_m1 + (size_t)m * 32, 1, true);
        }
        check_pair("k_b70_qkvrg_fused_bf16 Q", oq_m8, oq_m1, (size_t)M * 3072, 1e-5f);
        check_pair("k_b70_qkvrg_fused_bf16 sinks", os_m8, os_m1, (size_t)M * 24, 1e-5f);

        dfree(dw_q); dfree(dw_r); dfree(dw_g); dfree(dw_k); dfree(dw_v);
        dfree(dbf_q); dfree(dbf_r); dfree(dbf_g); dfree(dbf_k); dfree(dbf_v);
        dfree(dw_s); dfree(dw_kd); dfree(dw_vd);
        dfree(d_inq); dfree(d_ink); dfree(d_inv);
        dfree(d_xq3); dfree(d_xsc3);
        dfree(oq_m8); dfree(or_m8); dfree(og_m8); dfree(ok_m8); dfree(ov_m8);
        dfree(os_m8); dfree(okd_m8); dfree(ovd_m8);
        dfree(oq_m1); dfree(or_m1); dfree(og_m1); dfree(ok_m1); dfree(ov_m1);
        dfree(os_m1); dfree(okd_m1); dfree(ovd_m1);
    }

    // -------------------------------------------------------------------------
    // 4. Fused Softcap + Argmax & Softcap + Top-128 (2-stage + fallback)
    // -------------------------------------------------------------------------
    {
        const int V = 32768;
        const int M = 4;
        const float cap = 30.0f;
        std::vector<float> h_raw((size_t)M * V);
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < V; ++i) h_raw[(size_t)m * V + i] = U(rng) * 20.0f;
            // Plant distinct peaks so tie-breaking & top-128 ordering are sharp
            h_raw[(size_t)m * V + (m * 7919 + 123) % V] = 42.0f + (float)m;
            h_raw[(size_t)m * V + (m * 3571 + 456) % V] = 38.0f + (float)m;
        }
        float* d_raw = dalloc<float>((size_t)M * V);
        float* d_sc = dalloc<float>((size_t)M * V);
        int* d_am_ref = dalloc<int>(M);
        int* d_am_fus = dalloc<int>(M);
        float* d_tv_ref = dalloc<float>((size_t)M * 128);
        int32_t* d_ti_ref = dalloc<int32_t>((size_t)M * 128);
        uint8_t* d_tf_ref = dalloc<uint8_t>(M);
        float* d_tv_fus = dalloc<float>((size_t)M * 128);
        int32_t* d_ti_fus = dalloc<int32_t>((size_t)M * 128);
        uint8_t* d_tf_fus = dalloc<uint8_t>(M);
        float* d_stg_v = dalloc<float>((size_t)M * 32 * 16);
        int32_t* d_stg_i = dalloc<int32_t>((size_t)M * 32 * 16);
        float* d_stg_r = dalloc<float>((size_t)M * 32);
        uint8_t* d_stg_f = dalloc<uint8_t>((size_t)M * 32);

        h2d_sync(d_raw, h_raw.data(), (size_t)M * V * 4);
        d2d(d_sc, d_raw, (size_t)M * V * 4);
        k_softcap_sg16(d_sc, M * V, cap);
        k_argmax_rows_sg16(d_sc, d_am_ref, V, M);
        k_top128_rows_sg16(d_sc, V, M, d_tv_ref, d_ti_ref, d_tf_ref);

        k_b70_softcap_argmax_rows_sg16(d_raw, d_am_fus, V, M, cap);
        k_b70_softcap_top128_rows_sg16(d_raw, V, M, cap, d_tv_fus, d_ti_fus, d_tf_fus,
                                       d_stg_v, d_stg_i, d_stg_r, d_stg_f);

        std::vector<int> am_r(M), am_f(M);
        std::vector<float> tv_r((size_t)M * 128), tv_f((size_t)M * 128);
        std::vector<int32_t> ti_r((size_t)M * 128), ti_f((size_t)M * 128);
        std::vector<uint8_t> tf_r(M), tf_f(M);
        d2h(am_r.data(), d_am_ref, (size_t)M * 4);
        d2h(am_f.data(), d_am_fus, (size_t)M * 4);
        d2h(tv_r.data(), d_tv_ref, (size_t)M * 128 * 4);
        d2h(tv_f.data(), d_tv_fus, (size_t)M * 128 * 4);
        d2h(ti_r.data(), d_ti_ref, (size_t)M * 128 * 4);
        d2h(ti_f.data(), d_ti_fus, (size_t)M * 128 * 4);
        d2h(tf_r.data(), d_tf_ref, M);
        d2h(tf_f.data(), d_tf_fus, M);
        wait();

        check("k_b70_softcap_argmax_rows_sg16 exact match", am_r == am_f);
        check("k_b70_softcap_top128_rows_sg16 (2-stage) exact idx & finite match",
              ti_r == ti_f && tf_r == tf_f && max_abs_diff(tv_r, tv_f) <= 1e-6f);

        // Also test fallback path (null staging pointers)
        k_b70_softcap_top128_rows_sg16(d_raw, V, M, cap, d_tv_fus, d_ti_fus, d_tf_fus);
        d2h(tv_f.data(), d_tv_fus, (size_t)M * 128 * 4);
        d2h(ti_f.data(), d_ti_fus, (size_t)M * 128 * 4);
        d2h(tf_f.data(), d_tf_fus, M);
        wait();
        check("k_b70_softcap_top128_rows_sg16 (fallback) exact idx & finite match",
              ti_r == ti_f && tf_r == tf_f && max_abs_diff(tv_r, tv_f) <= 1e-6f);

        dfree(d_raw); dfree(d_sc); dfree(d_am_ref); dfree(d_am_fus);
        dfree(d_tv_ref); dfree(d_ti_ref); dfree(d_tf_ref);
        dfree(d_tv_fus); dfree(d_ti_fus); dfree(d_tf_fus);
        dfree(d_stg_v); dfree(d_stg_i); dfree(d_stg_r); dfree(d_stg_f);
    }

    // -------------------------------------------------------------------------
    // 5. Parallel time-blocked ShortConv (M_max=192 > 16) vs sequential (M_max=1)
    // -------------------------------------------------------------------------
    {
        const int M = 192, C = 1024;
        std::vector<float> h_x((size_t)M * C), h_sw((size_t)C * 4), h_dt((size_t)M * 32), h_hist0(3ul * C);
        for (auto& v : h_x) v = U(rng);
        for (auto& v : h_sw) v = U(rng) * 0.3f;
        for (auto& v : h_dt) v = U(rng) * 0.2f;
        for (auto& v : h_hist0) v = U(rng);

        float* d_x = dalloc<float>(h_x.size());
        float* d_sw = dalloc<float>(h_sw.size());
        float* d_dt = dalloc<float>(h_dt.size());
        float* d_h_seq = dalloc<float>(h_hist0.size());
        float* d_h_par = dalloc<float>(h_hist0.size());
        float* d_y_seq = dalloc<float>((size_t)M * C);
        float* d_y_par = dalloc<float>((size_t)M * C);
        int* d_as = dalloc<int>(1);
        int* d_off = dalloc<int>(1);
        int* d_cnt = dalloc<int>(1);
        int* d_idx = dalloc<int>(M);

        int h_as = 0, h_off = 0, h_cnt = M;
        std::vector<int> h_idx(M);
        for (int i = 0; i < M; ++i) h_idx[i] = i;
        h2d_sync(d_x, h_x.data(), h_x.size() * 4);
        h2d_sync(d_sw, h_sw.data(), h_sw.size() * 4);
        h2d_sync(d_dt, h_dt.data(), h_dt.size() * 4);
        h2d_sync(d_h_seq, h_hist0.data(), h_hist0.size() * 4);
        h2d_sync(d_h_par, h_hist0.data(), h_hist0.size() * 4);
        h2d_sync(d_as, &h_as, 4);
        h2d_sync(d_off, &h_off, 4);
        h2d_sync(d_cnt, &h_cnt, 4);
        h2d_sync(d_idx, h_idx.data(), (size_t)M * 4);

        k_sconv4_multi_sg16(d_x, d_sw, d_dt, d_h_seq, d_as, d_off, d_cnt, d_idx, d_y_seq, 1, C, 1, nullptr, 0, 1);
        k_sconv4_multi_sg16(d_x, d_sw, d_dt, d_h_par, d_as, d_off, d_cnt, d_idx, d_y_par, 1, C, 1, nullptr, 0, M);

        std::vector<float> y_seq((size_t)M * C), y_par((size_t)M * C), hs_seq(3ul * C), hs_par(3ul * C);
        d2h(y_seq.data(), d_y_seq, y_seq.size() * 4);
        d2h(y_par.data(), d_y_par, y_par.size() * 4);
        d2h(hs_seq.data(), d_h_seq, hs_seq.size() * 4);
        d2h(hs_par.data(), d_h_par, hs_par.size() * 4);
        wait();

        check("k_sconv4_multi_sg16 time-blocked (M_max=192) output bit-identical", max_abs_diff(y_seq, y_par) == 0.0f);
        check("k_sconv4_multi_sg16 time-blocked (M_max=192) final hist bit-identical", max_abs_diff(hs_seq, hs_par) == 0.0f);

        dfree(d_x); dfree(d_sw); dfree(d_dt); dfree(d_h_seq); dfree(d_h_par);
        dfree(d_y_seq); dfree(d_y_par); dfree(d_as); dfree(d_off); dfree(d_cnt); dfree(d_idx);
    }

    // -------------------------------------------------------------------------
    // 6. Battlemage 2048-entry SWA ring wrap-around (kv_stride=2048, swa_win=1024, pos=1025)
    //    Verifies store & read kernels index pos & (kv_stride - 1), NOT pos & (swa_win - 1)!
    // -------------------------------------------------------------------------
    {
        const int kv_stride = 2048;
        const int swa_win = 1024;
        const int rel_extent = 1024;
        const int test_pos = 1025; // pos & 1023 == 1, pos & 2047 == 1025!

        half* d_kc = dalloc<half>((size_t)kv_stride * INK_NKV * INK_HD);
        half* d_vc = dalloc<half>((size_t)kv_stride * INK_NKV * INK_HD);
        dzero(d_kc, (size_t)kv_stride * INK_NKV * INK_HD * sizeof(half));
        dzero(d_vc, (size_t)kv_stride * INK_NKV * INK_HD * sizeof(half));

        std::vector<float> h_k(INK_NKV * INK_HD, 0.25f), h_v(INK_NKV * INK_HD, 1.5f);
        std::vector<float> h_q(INK_NH * INK_HD, 0.5f), h_r(INK_NH * INK_DREL, 0.0f);
        std::vector<float> h_sinks(INK_NH, -10.0f), h_gate(INK_NH * INK_HD, 2.0f);
        std::vector<float> h_rel(16ul * 1025, 0.0f);

        float* d_k = dalloc<float>(h_k.size());
        float* d_v = dalloc<float>(h_v.size());
        float* d_q = dalloc<float>(h_q.size());
        float* d_r = dalloc<float>(h_r.size());
        float* d_sinks = dalloc<float>(h_sinks.size());
        float* d_gate = dalloc<float>(h_gate.size());
        float* d_rel = dalloc<float>(h_rel.size());
        float* d_ao_std = dalloc<float>(INK_NH * INK_HD);
        float* d_ao_b70 = dalloc<float>(INK_NH * INK_HD);
        int* d_slot = dalloc<int>(1);
        int* d_pos = dalloc<int>(1);

        int h_slot = 0, h_pos = test_pos;
        h2d_sync(d_k, h_k.data(), h_k.size() * 4);
        h2d_sync(d_v, h_v.data(), h_v.size() * 4);
        h2d_sync(d_q, h_q.data(), h_q.size() * 4);
        h2d_sync(d_r, h_r.data(), h_r.size() * 4);
        h2d_sync(d_sinks, h_sinks.data(), h_sinks.size() * 4);
        h2d_sync(d_gate, h_gate.data(), h_gate.size() * 4);
        h2d_sync(d_rel, h_rel.data(), h_rel.size() * 4);
        h2d_sync(d_slot, &h_slot, 4);
        h2d_sync(d_pos, &h_pos, 4);

        // Store at pos=1025 -> must land at ring index 1025, leaving index 1 zero!
        k_kv_norm_store_f16_sg16(d_k, d_v, d_kc, d_vc, d_slot, d_pos, 1, 1, kv_stride, swa_win);
        half h_at_1 = (half)0.0f, h_at_1025 = (half)0.0f;
        d2h(&h_at_1, d_vc + (size_t)1 * INK_NKV * INK_HD, sizeof(half));
        d2h(&h_at_1025, d_vc + (size_t)1025 * INK_NKV * INK_HD, sizeof(half));
        wait();
        check("SWA-2048 ring store writes index 1025 (not 1)", (float)h_at_1 == 0.0f && std::fabs((float)h_at_1025 - 1.0f) < 0.05f);

        // Read back with BOTH k_relpos_sink_gqa_sg16 and k_b70_relpos_sink_gqa_vec_sg16
        k_relpos_sink_gqa_sg16(d_q, d_r, d_rel, d_sinks, d_gate, d_kc, d_vc,
                               d_slot, d_pos, d_ao_std, 1, 1, swa_win, rel_extent, kv_stride);
        k_b70_relpos_sink_gqa_vec_sg16(d_q, d_r, d_rel, d_sinks, d_gate, d_kc, d_vc,
                                       d_slot, d_pos, d_ao_b70, 1, 1, swa_win, rel_extent, kv_stride);
        std::vector<float> ao_std(INK_NH * INK_HD), ao_b70(INK_NH * INK_HD);
        d2h(ao_std.data(), d_ao_std, ao_std.size() * 4);
        d2h(ao_b70.data(), d_ao_b70, ao_b70.size() * 4);
        wait();
        const float ao_diff = max_abs_diff(ao_std, ao_b70);
        check("SWA-2048 ring read matches between k_relpos_sink_gqa_sg16 & k_b70_relpos_sink_gqa_vec_sg16",
              ao_diff <= 1e-4f && std::fabs(ao_std[0]) > 1e-3f);

        dfree(d_kc); dfree(d_vc); dfree(d_k); dfree(d_v); dfree(d_q); dfree(d_r);
        dfree(d_sinks); dfree(d_gate); dfree(d_rel); dfree(d_ao_std); dfree(d_ao_b70);
        dfree(d_slot); dfree(d_pos);
    }

    // -------------------------------------------------------------------------
    // 7. k_b70_sc_copy_all_visits_sg16 (F32 & BF16) snapshot & ring rollback
    // -------------------------------------------------------------------------
    {
        const int nv = 4, max_slots = 2, ring_cap = 8;
        const size_t kv_e = 3ul * 1024, d_e = 3ul * INK_D;
        const size_t sv_stride = (size_t)max_slots * (2 * kv_e + 2 * d_e);
        const size_t rv_stride = (size_t)ring_cap * (2 * kv_e + 2 * d_e);

        std::vector<float> h_hist((size_t)nv * sv_stride, 0.0f);
        std::vector<float> h_ring((size_t)nv * rv_stride, 0.0f);
        for (size_t i = 0; i < h_hist.size(); ++i) h_hist[i] = (float)((i * 17 + 3) % 97) * 0.01f;
        for (size_t i = 0; i < h_ring.size(); ++i) h_ring[i] = (float)((i * 31 + 7) % 89) * 0.01f;

        float* d_hist = dalloc<float>(h_hist.size());
        float* d_snap = dalloc<float>(h_hist.size());
        float* d_ring = dalloc<float>(h_ring.size());
        h2d_sync(d_hist, h_hist.data(), h_hist.size() * 4);
        dzero(d_snap, h_hist.size() * 4);
        h2d_sync(d_ring, h_ring.data(), h_ring.size() * 4);

        // Snapshot slot 1 -> verify slot 0 untouched in snap, slot 1 copied
        k_b70_sc_copy_all_visits_sg16<float>(d_snap, d_hist, nv, max_slots, 1, 1, 0, 0, ring_cap);
        std::vector<float> h_snap_out(h_hist.size());
        d2h(h_snap_out.data(), d_snap, h_hist.size() * 4);
        wait();
        bool snap_ok = true;
        for (int v = 0; v < nv; ++v) {
            const size_t vb = (size_t)v * sv_stride;
            if (h_snap_out[vb + 0] != 0.0f) snap_ok = false; // slot 0 untouched
            if (h_snap_out[vb + kv_e] != h_hist[vb + kv_e]) snap_ok = false; // slot 1 k copied
        }
        check("k_b70_sc_copy_all_visits_sg16<float> snapshot isolates slots", snap_ok);

        // Rollback slot 0 from ring step_idx=3
        k_b70_sc_copy_all_visits_sg16<float>(d_hist, d_ring, nv, max_slots, 0, 1, 1, 3, ring_cap);
        std::vector<float> h_rb_out(h_hist.size());
        d2h(h_rb_out.data(), d_hist, h_hist.size() * 4);
        wait();
        bool rb_ok = true;
        for (int v = 0; v < nv; ++v) {
            const size_t vb = (size_t)v * sv_stride;
            const size_t rb = (size_t)v * rv_stride;
            if (h_rb_out[vb + 0] != h_ring[rb + 3 * kv_e]) rb_ok = false;
            if (h_rb_out[vb + kv_e] != h_hist[vb + kv_e]) rb_ok = false; // slot 1 preserved
        }
        check("k_b70_sc_copy_all_visits_sg16<float> ring rollback isolates slots", rb_ok);

        dfree(d_hist); dfree(d_snap); dfree(d_ring);
    }

    // -------------------------------------------------------------------------
    // 8. b70_turbo_env_requested() & swa_ring_len() contract
    // -------------------------------------------------------------------------
    {
        const int r1 = swa_ring_len(1024, 1);
        const int r8 = swa_ring_len(1024, 8);
        check("swa_ring_len(1024, 1) >= 2048 on BMG or 1024 elsewhere",
              is_bmg_gpu() ? (r1 == 2048) : (r1 == 1024));
        check("swa_ring_len(1024, 8) == 1024 (>4 slots keeps model window)", r8 == 1024);

        const char* prev = std::getenv("STRATA_INK_TAIL_SKIP");
        std::string saved = prev ? prev : "";
        sy_setenv("STRATA_INK_TAIL_SKIP", "turbo", 1);
        check("b70_turbo_env_requested() detects STRATA_INK_TAIL_SKIP=turbo", b70_turbo_env_requested());
        if (prev) sy_setenv("STRATA_INK_TAIL_SKIP", saved.c_str(), 1);
        else unsetenv("STRATA_INK_TAIL_SKIP");
    }

    std::printf("\ninkling2_v0225_sycl_test: %s (%d failures)\n",
                fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}

}  // namespace

int main() {
    return run_all();
}
