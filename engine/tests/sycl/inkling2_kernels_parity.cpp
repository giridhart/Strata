// engine/tests/sycl/inkling2_kernels_parity.cpp
// Standalone parity test for Inkling-2-Mini SYCL kernels on real Inkling shapes:
//   D=2304, inter=1152, n_experts=128, M=1,4,8,16,64
// Covers: FMT_SF4, FMT_MX8, FMT_S2..S8 (MoE w13/w2 + dense), Q8_ROW dp4a, and k_gemm_q8row_sg16.
// Compares GPU outputs against exact CPU FP32 reference oracles, so both default and opt-in
// optimized kernel paths (STRATA_INK_SYCL_MOE_VEC, STRATA_INK_SYCL_KREG, STRATA_INK_SYCL_256GRF,
// STRATA_INK_SYCL_XMX, STRATA_INK_SYCL_ESIMD_GEMM) are verified for accuracy and bit/FMA parity.
// MIT License - Copyright (c) 2026 Strata contributors

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

struct DiffStats {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    double l2_err = 0.0;
    double l2_ref = 0.0;
    int bad_nan = 0;
};

DiffStats compare_arrays(const float* got, const float* ref, size_t n) {
    DiffStats s;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) {
            ++s.bad_nan;
            continue;
        }
        const float d = std::fabs(got[i] - ref[i]);
        const float r = std::fabs(ref[i]);
        if (d > s.max_abs) s.max_abs = d;
        const float rel = d / std::max(r, 1e-5f);
        if (rel > s.max_rel) s.max_rel = rel;
        s.l2_err += (double)d * d;
        s.l2_ref += (double)r * r;
    }
    return s;
}

bool check_stats(const char* name, const DiffStats& s, float tol_abs, float tol_rel = 1e-3f) {
    const double rel_l2 = (s.l2_ref > 0.0) ? std::sqrt(s.l2_err / s.l2_ref) : std::sqrt(s.l2_err);
    const bool ok = (s.bad_nan == 0) && (s.max_abs <= tol_abs || rel_l2 <= tol_rel);
    std::printf("[%s] %-42s max_abs=%.3e rel_l2=%.3e nan=%d\n",
                ok ? "PASS" : "FAIL", name, s.max_abs, rel_l2, s.bad_nan);
    return ok;
}

uint16_t f32_to_fp16_bits(float v) {
    sycl::half h(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

// Fill deterministic random bytes in a valid range for scales (avoiding NaN/Inf/0)
void fill_e4m3_scales(std::vector<uint8_t>& buf, size_t off, size_t n, std::mt19937& rng) {
    // Positive E4M3 codes in [0x20..0x48] (~0.0625 .. 2.0)
    std::uniform_int_distribution<int> dist(0x20, 0x48);
    for (size_t i = 0; i < n; ++i) buf[off + i] = (uint8_t)dist(rng);
}

void fill_ue8m0_scales(std::vector<uint8_t>& buf, size_t off, size_t n, std::mt19937& rng) {
    // Exponents around 2^-6 .. 2^0 (codes 121..127)
    std::uniform_int_distribution<int> dist(121, 127);
    for (size_t i = 0; i < n; ++i) buf[off + i] = (uint8_t)dist(rng);
}

void fill_e4m3_weights(std::vector<uint8_t>& buf, size_t off, size_t n, std::mt19937& rng) {
    // Signed E4M3 avoiding NaN (0x7F, 0xFF) and huge values
    std::uniform_int_distribution<int> mag(0x00, 0x47);
    std::uniform_int_distribution<int> sgn(0, 1);
    for (size_t i = 0; i < n; ++i) buf[off + i] = (uint8_t)(mag(rng) | (sgn(rng) << 7));
}

void fill_sk_superblocks(std::vector<uint8_t>& buf, size_t off, size_t n_sbs, int F, std::mt19937& rng) {
    const int SB = sk_sb_bytes(F);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> gsc_dist(32, 220);
    const uint16_t d16 = f32_to_fp16_bits(0.05f);
    for (size_t s = 0; s < n_sbs; ++s) {
        uint8_t* blk = buf.data() + off + s * SB;
        blk[0] = (uint8_t)(d16 & 0xFF);
        blk[1] = (uint8_t)(d16 >> 8);
        for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t)gsc_dist(rng);
        for (int b = 6; b < SB; ++b) blk[b] = (uint8_t)byte_dist(rng);
    }
}

// ---- CPU Reference Oracles ----

void ref_q8row_dp4a(const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
    const float* scales = reinterpret_cast<const float*>(W);
    const int8_t* qw = reinterpret_cast<const int8_t*>(W + (size_t)N * 4);
    for (int m = 0; m < M; ++m) {
        const float* xp = X + (size_t)m * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(xp[k]));
        const float d = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        std::vector<int8_t> xq(K);
        for (int k = 0; k < K; ++k) {
            int v = (int)std::rint(xp[k] * inv);
            xq[k] = (int8_t)std::clamp(v, -127, 127);
        }
        for (int r = 0; r < N; ++r) {
            int32_t acc = 0;
            const int8_t* wp = qw + (size_t)r * K;
            for (int k = 0; k < K; ++k) acc += (int32_t)wp[k] * (int32_t)xq[k];
            Y[(size_t)m * N + r] = (float)acc * (scales[r] * d);
        }
    }
}

void ref_q8row_fp32(const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
    const float* scales = reinterpret_cast<const float*>(W);
    const int8_t* qw = reinterpret_cast<const int8_t*>(W + (size_t)N * 4);
    for (int m = 0; m < M; ++m) {
        const float* xp = X + (size_t)m * K;
        for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            const int8_t* wp = qw + (size_t)r * K;
            for (int k = 0; k < K; ++k) acc += (double)wp[k] * (double)xp[k];
            Y[(size_t)m * N + r] = (float)(acc * (double)scales[r]);
        }
    }
}

void ref_mx8_linear(const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
    const int n_blk = K >> 5;
    const uint8_t* S = W + (size_t)N * K;
    for (int m = 0; m < M; ++m) {
        const float* xp = X + (size_t)m * K;
        for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            const uint8_t* wr = W + (size_t)r * K;
            const uint8_t* sr = S + (size_t)r * n_blk;
            for (int b = 0; b < n_blk; ++b) {
                const float sc = ue8m0_to_f32(sr[b]);
                for (int j = 0; j < 32; ++j) {
                    acc += (double)(e4m3_to_f32(wr[b * 32 + j]) * sc) * (double)xp[b * 32 + j];
                }
            }
            Y[(size_t)m * N + r] = (float)acc;
        }
    }
}

template <int F>
void ref_sk_linear(const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
    constexpr int SB = sk_sb_bytes(F);
    constexpr float H = sk_half(F);
    const int nsb = K >> 8;
    const size_t rowb = (size_t)nsb * SB;
    for (int m = 0; m < M; ++m) {
        const float* xp = X + (size_t)m * K;
        for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            const uint8_t* rp = W + (size_t)r * rowb;
            for (int sbi = 0; sbi < nsb; ++sbi) {
                const uint8_t* blk = rp + (size_t)sbi * SB;
                const float d = h2f_bits(ld16(blk));
                for (int g = 0; g < 4; ++g) {
                    const float eff = d * ((float)blk[2 + g] * (1.0f / 255.0f));
                    for (int u = 0; u < 8; ++u) {
                        const int j = g * 64 + u * 8;
                        int q[8];
                        sk_q8_sy<F>(blk + 6, j, q);
                        for (int t = 0; t < 8; ++t) {
                            acc += (double)(((float)q[t] - H) * eff) * (double)xp[sbi * 256 + j + t];
                        }
                    }
                }
            }
            Y[(size_t)m * N + r] = (float)acc;
        }
    }
}

// CPU reference for MoE w13 + SITU + w2 for one format
void ref_moe_gu_dn(
    const std::vector<const uint8_t*>& bodies, uint32_t dn_off, int fmt,
    const float* x_in, const int* topk_idx, const float* topk_w, int M,
    float* h_act_ref, float* y_pairs_ref) {
    const int P = M * kTopK;
    for (int p = 0; p < P; ++p) {
        const int tk = p >> 3;
        const int e = topk_idx[p];
        const uint8_t* body = bodies[e];
        const float* xp = x_in + (size_t)tk * kD;
        const bool is_sk = (fmt != FMT_SF4 && fmt != FMT_MX8);

        // w13 + SITU
        for (int r = 0; r < kInter; ++r) {
            const float inv_sq = is_sk ? (1.0f / h2f_bits(ld16(body + 2 * r))) : 1.0f;
            double ag = 0.0, au = 0.0;
            if (fmt == FMT_SF4) {
                const float* hdr = reinterpret_cast<const float*>(body);
                const float outer = hdr[0] / hdr[1];
                const uint8_t* pb = body + 16;
                const uint8_t* sb = pb + 2654208;
                const uint8_t* pg = pb + (size_t)(2 * r) * 1152;
                const uint8_t* sg = sb + (size_t)(2 * r) * 144;
                const uint8_t* pu = pb + (size_t)(2 * r + 1) * 1152;
                const uint8_t* su = sb + (size_t)(2 * r + 1) * 144;
                for (int b = 0; b < 144; ++b) {
                    const float scg = e4m3_to_f32(sg[b]) * outer;
                    const float scu = e4m3_to_f32(su[b]) * outer;
                    double dg = 0.0, du = 0.0;
                    for (int j = 0; j < 8; ++j) {
                        dg += (double)e2m1_lut(pg[b * 8 + j] & 15u) * (double)xp[b * 16 + 2 * j];
                        dg += (double)e2m1_lut(pg[b * 8 + j] >> 4) * (double)xp[b * 16 + 2 * j + 1];
                        du += (double)e2m1_lut(pu[b * 8 + j] & 15u) * (double)xp[b * 16 + 2 * j];
                        du += (double)e2m1_lut(pu[b * 8 + j] >> 4) * (double)xp[b * 16 + 2 * j + 1];
                    }
                    ag += dg * scg;
                    au += du * scu;
                }
            } else if (fmt == FMT_MX8) {
                const uint8_t* wb = body;
                const uint8_t* sb = body + 5308416;
                const uint8_t* wg = wb + (size_t)(2 * r) * 2304;
                const uint8_t* sg = sb + (size_t)(2 * r) * 72;
                const uint8_t* wu = wb + (size_t)(2 * r + 1) * 2304;
                const uint8_t* su = sb + (size_t)(2 * r + 1) * 72;
                for (int b = 0; b < 72; ++b) {
                    const float scg = ue8m0_to_f32(sg[b]);
                    const float scu = ue8m0_to_f32(su[b]);
                    double dg = 0.0, du = 0.0;
                    for (int j = 0; j < 32; ++j) {
                        dg += (double)e4m3_to_f32(wg[b * 32 + j]) * (double)xp[b * 32 + j];
                        du += (double)e4m3_to_f32(wu[b * 32 + j]) * (double)xp[b * 32 + j];
                    }
                    ag += dg * scg;
                    au += du * scu;
                }
            } else {
                const int SB = sk_sb_bytes(fmt);
                const float H = sk_half(fmt);
                const size_t rowb = 9ul * SB;
                const uint8_t* gu = body + 2304;
                const uint8_t* rg = gu + (size_t)(2 * r) * rowb;
                const uint8_t* ru = gu + (size_t)(2 * r + 1) * rowb;
                for (int unit = 0; unit < 288; ++unit) {
                    const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
                    const uint8_t* bg = rg + (size_t)sbi * SB;
                    const uint8_t* bu = ru + (size_t)sbi * SB;
                    const float effg = h2f_bits(ld16(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
                    const float effu = h2f_bits(ld16(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
                    int qg[8], qu[8];
                    if (fmt == FMT_S2) { sk_q8_sy<FMT_S2>(bg + 6, j, qg); sk_q8_sy<FMT_S2>(bu + 6, j, qu); }
                    else if (fmt == FMT_S3) { sk_q8_sy<FMT_S3>(bg + 6, j, qg); sk_q8_sy<FMT_S3>(bu + 6, j, qu); }
                    else if (fmt == FMT_S4) { sk_q8_sy<FMT_S4>(bg + 6, j, qg); sk_q8_sy<FMT_S4>(bu + 6, j, qu); }
                    else if (fmt == FMT_S5) { sk_q8_sy<FMT_S5>(bg + 6, j, qg); sk_q8_sy<FMT_S5>(bu + 6, j, qu); }
                    else if (fmt == FMT_S6) { sk_q8_sy<FMT_S6>(bg + 6, j, qg); sk_q8_sy<FMT_S6>(bu + 6, j, qu); }
                    else { sk_q8_sy<FMT_S8>(bg + 6, j, qg); sk_q8_sy<FMT_S8>(bu + 6, j, qu); }
                    double dg = 0.0, du = 0.0;
                    for (int t = 0; t < 8; ++t) {
                        dg += (double)((float)qg[t] - H) * (double)xp[sbi * 256 + j + t];
                        du += (double)((float)qu[t] - H) * (double)xp[sbi * 256 + j + t];
                    }
                    ag += dg * effg;
                    au += du * effu;
                }
            }
            h_act_ref[(size_t)p * kInter + r] = situ_act((float)ag, (float)au) * inv_sq;
        }

        // w2
        const float* hp = h_act_ref + (size_t)p * kInter;
        const float rw = topk_w[p];
        for (int rp = 0; rp < kInter; ++rp) {
            double a0 = 0.0, a1 = 0.0;
            if (fmt == FMT_SF4) {
                const float* hdr = reinterpret_cast<const float*>(body);
                const float outer = hdr[2] / hdr[3];
                const uint8_t* pb = body + dn_off;
                const uint8_t* sb = pb + 1327104;
                const uint8_t* p0 = pb + (size_t)(2 * rp) * 576;
                const uint8_t* s0 = sb + (size_t)(2 * rp) * 72;
                const uint8_t* p1 = pb + (size_t)(2 * rp + 1) * 576;
                const uint8_t* s1 = sb + (size_t)(2 * rp + 1) * 72;
                for (int b = 0; b < 72; ++b) {
                    const float sc0 = e4m3_to_f32(s0[b]) * outer;
                    const float sc1 = e4m3_to_f32(s1[b]) * outer;
                    double d0 = 0.0, d1 = 0.0;
                    for (int j = 0; j < 8; ++j) {
                        d0 += (double)e2m1_lut(p0[b * 8 + j] & 15u) * (double)hp[b * 16 + 2 * j];
                        d0 += (double)e2m1_lut(p0[b * 8 + j] >> 4) * (double)hp[b * 16 + 2 * j + 1];
                        d1 += (double)e2m1_lut(p1[b * 8 + j] & 15u) * (double)hp[b * 16 + 2 * j];
                        d1 += (double)e2m1_lut(p1[b * 8 + j] >> 4) * (double)hp[b * 16 + 2 * j + 1];
                    }
                    a0 += d0 * sc0;
                    a1 += d1 * sc1;
                }
            } else if (fmt == FMT_MX8) {
                const uint8_t* wb = body + dn_off;
                const uint8_t* sb = wb + 2654208;
                const uint8_t* w0 = wb + (size_t)(2 * rp) * 1152;
                const uint8_t* s0 = sb + (size_t)(2 * rp) * 36;
                const uint8_t* w1 = wb + (size_t)(2 * rp + 1) * 1152;
                const uint8_t* s1 = sb + (size_t)(2 * rp + 1) * 36;
                for (int b = 0; b < 36; ++b) {
                    const float sc0 = ue8m0_to_f32(s0[b]);
                    const float sc1 = ue8m0_to_f32(s1[b]);
                    double d0 = 0.0, d1 = 0.0;
                    for (int j = 0; j < 32; ++j) {
                        d0 += (double)e4m3_to_f32(w0[b * 32 + j]) * (double)hp[b * 32 + j];
                        d1 += (double)e4m3_to_f32(w1[b * 32 + j]) * (double)hp[b * 32 + j];
                    }
                    a0 += d0 * sc0;
                    a1 += d1 * sc1;
                }
            } else {
                const int SB = sk_sb_bytes(fmt);
                const float H = sk_half(fmt);
                const uint8_t* pr = body + dn_off + (size_t)rp * 9ul * SB;
                for (int unit = 0; unit < 288; ++unit) {
                    const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
                    const uint8_t* blk = pr + (size_t)sbi * SB;
                    const float eff = h2f_bits(ld16(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
                    int q[8];
                    if (fmt == FMT_S2) sk_q8_sy<FMT_S2>(blk + 6, j, q);
                    else if (fmt == FMT_S3) sk_q8_sy<FMT_S3>(blk + 6, j, q);
                    else if (fmt == FMT_S4) sk_q8_sy<FMT_S4>(blk + 6, j, q);
                    else if (fmt == FMT_S5) sk_q8_sy<FMT_S5>(blk + 6, j, q);
                    else if (fmt == FMT_S6) sk_q8_sy<FMT_S6>(blk + 6, j, q);
                    else sk_q8_sy<FMT_S8>(blk + 6, j, q);
                    const bool is_r1 = (unit >= 144);
                    const int col = (is_r1 ? (unit - 144) : unit) << 3;
                    double s = 0.0;
                    for (int t = 0; t < 8; ++t) s += (double)((float)q[t] - H) * (double)hp[col + t];
                    if (is_r1) a1 += s * eff; else a0 += s * eff;
                }
            }
            y_pairs_ref[(size_t)p * kD + 2 * rp] = (float)a0 * rw;
            y_pairs_ref[(size_t)p * kD + 2 * rp + 1] = (float)a1 * rw;
        }
    }
}

bool test_dense_q8row(std::mt19937& rng) {
    bool all_ok = true;
    const int N = kD, K = kD;
    const size_t w_bytes = (size_t)N * 4 + (size_t)N * K;
    std::vector<uint8_t> h_W(w_bytes);
    std::uniform_real_distribution<float> sc_dist(0.005f, 0.05f);
    std::uniform_int_distribution<int> q_dist(-127, 127);
    float* scales = reinterpret_cast<float*>(h_W.data());
    int8_t* qw = reinterpret_cast<int8_t*>(h_W.data() + (size_t)N * 4);
    for (int r = 0; r < N; ++r) scales[r] = sc_dist(rng);
    for (size_t i = 0; i < (size_t)N * K; ++i) qw[i] = (int8_t)q_dist(rng);

    uint8_t* d_W = sycl::malloc_device<uint8_t>(w_bytes, Q());
    Q().memcpy(d_W, h_W.data(), w_bytes).wait();

    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    for (int M : {1, 4, 8, 16, 64}) {
        std::vector<float> h_X((size_t)M * K);
        for (auto& v : h_X) v = x_dist(rng);

        float* d_X = sycl::malloc_device<float>((size_t)M * K, Q());
        int8_t* d_xq = sycl::malloc_device<int8_t>((size_t)M * K, Q());
        float* d_xsc = sycl::malloc_device<float>(M, Q());
        float* d_Y = sycl::malloc_device<float>((size_t)M * N, Q());
        Q().memcpy(d_X, h_X.data(), h_X.size() * sizeof(float)).wait();

        // 1. Q8_ROW dp4a linear
        k_quantize_x_q8_sg16(d_X, M, K, d_xq, d_xsc);
        k_linear_q8row_dp4a_sg16(d_W, N, K, d_xq, d_xsc, d_Y, M);
        Q().wait_and_throw();

        std::vector<float> h_Y((size_t)M * N), h_ref((size_t)M * N);
        Q().memcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float)).wait();
        ref_q8row_dp4a(h_W.data(), N, K, h_X.data(), h_ref.data(), M);

        char label[96];
        std::snprintf(label, sizeof(label), "Q8_ROW dp4a N=%d K=%d M=%d", N, K, M);
        all_ok &= check_stats(label, compare_arrays(h_Y.data(), h_ref.data(), h_Y.size()), 1e-4f, 1e-4f);

        // 2. k_gemm_q8row_sg16 (prefill GEMM) & k_jm_gemm_q8row_s8_sg16 (joint_matrix INT8 XMX)
        if (M == 16 || M == 64) {
            k_gemm_q8row_sg16(d_W, N, K, d_X, d_Y, M);
            Q().wait_and_throw();
            Q().memcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float)).wait();
            ref_q8row_fp32(h_W.data(), N, K, h_X.data(), h_ref.data(), M);
            std::snprintf(label, sizeof(label), "k_gemm_q8row_sg16 N=%d K=%d M=%d", N, K, M);
            all_ok &= check_stats(label, compare_arrays(h_Y.data(), h_ref.data(), h_Y.size()), 5e-3f, 1e-4f);

#if INK_SY_HAS_JOINT_MATRIX
            if (Q().get_device().has(sycl::aspect::ext_intel_matrix)) {
                k_quantize_x_q8_sg16(d_X, M, K, d_xq, d_xsc);
                k_jm_gemm_q8row_s8_sg16(Q(), d_W, N, K, N, d_xq, d_xsc, d_Y, M);
                Q().wait_and_throw();
                Q().memcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float)).wait();
                ref_q8row_dp4a(h_W.data(), N, K, h_X.data(), h_ref.data(), M);
                std::snprintf(label, sizeof(label), "k_jm_gemm_q8row_s8 (XMX) M=%d", M);
                all_ok &= check_stats(label, compare_arrays(h_Y.data(), h_ref.data(), h_Y.size()), 1e-4f, 1e-4f);
            }
#endif
        }

        sycl::free(d_X, Q());
        sycl::free(d_xq, Q());
        sycl::free(d_xsc, Q());
        sycl::free(d_Y, Q());
    }
    sycl::free(d_W, Q());
    return all_ok;
}

bool test_dense_mx8(std::mt19937& rng) {
    bool all_ok = true;
    const int N = kD, K = kD;
    const size_t w_bytes = (size_t)N * K + (size_t)N * (K >> 5);
    std::vector<uint8_t> h_W(w_bytes);
    fill_e4m3_weights(h_W, 0, (size_t)N * K, rng);
    fill_ue8m0_scales(h_W, (size_t)N * K, (size_t)N * (K >> 5), rng);

    uint8_t* d_W = sycl::malloc_device<uint8_t>(w_bytes, Q());
    Q().memcpy(d_W, h_W.data(), w_bytes).wait();

    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    for (int M : {1, 4, 8}) {
        std::vector<float> h_X((size_t)M * K);
        for (auto& v : h_X) v = x_dist(rng);

        float* d_X = sycl::malloc_device<float>((size_t)M * K, Q());
        float* d_Y = sycl::malloc_device<float>((size_t)M * N, Q());
        Q().memcpy(d_X, h_X.data(), h_X.size() * sizeof(float)).wait();

        k_linear_mx8_sg16(d_W, N, K, d_X, d_Y, M);
        Q().wait_and_throw();

        std::vector<float> h_Y((size_t)M * N), h_ref((size_t)M * N);
        Q().memcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float)).wait();
        ref_mx8_linear(h_W.data(), N, K, h_X.data(), h_ref.data(), M);

        char label[96];
        std::snprintf(label, sizeof(label), "MX8 linear N=%d K=%d M=%d", N, K, M);
        all_ok &= check_stats(label, compare_arrays(h_Y.data(), h_ref.data(), h_Y.size()), 1e-4f, 1e-4f);

        sycl::free(d_X, Q());
        sycl::free(d_Y, Q());
    }
    sycl::free(d_W, Q());
    return all_ok;
}

template <int F>
bool test_dense_sk_fmt(const char* fname, std::mt19937& rng) {
    bool all_ok = true;
    const int N = kD, K = kD;
    constexpr int SB = sk_sb_bytes(F);
    const int nsb = K >> 8;
    const size_t w_bytes = (size_t)N * nsb * SB;
    std::vector<uint8_t> h_W(w_bytes);
    fill_sk_superblocks(h_W, 0, (size_t)N * nsb, F, rng);

    uint8_t* d_W = sycl::malloc_device<uint8_t>(w_bytes, Q());
    Q().memcpy(d_W, h_W.data(), w_bytes).wait();

    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    for (int M : {1, 4}) {
        std::vector<float> h_X((size_t)M * K);
        for (auto& v : h_X) v = x_dist(rng);

        float* d_X = sycl::malloc_device<float>((size_t)M * K, Q());
        float* d_Y = sycl::malloc_device<float>((size_t)M * N, Q());
        Q().memcpy(d_X, h_X.data(), h_X.size() * sizeof(float)).wait();

        k_linear_sk_sg16<F>(d_W, N, K, d_X, d_Y, M);
        Q().wait_and_throw();

        std::vector<float> h_Y((size_t)M * N), h_ref((size_t)M * N);
        Q().memcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float)).wait();
        ref_sk_linear<F>(h_W.data(), N, K, h_X.data(), h_ref.data(), M);

        char label[96];
        std::snprintf(label, sizeof(label), "%s linear N=%d K=%d M=%d", fname, N, K, M);
        all_ok &= check_stats(label, compare_arrays(h_Y.data(), h_ref.data(), h_Y.size()), 1e-4f, 1e-4f);

        sycl::free(d_X, Q());
        sycl::free(d_Y, Q());
    }
    sycl::free(d_W, Q());
    return all_ok;
}

bool test_moe_format(int fmt, const char* fname, std::mt19937& rng) {
    bool all_ok = true;
    constexpr int kPool = 4;  // 4 distinct expert bodies aliased across 128 experts
    uint32_t dn_off = 0;
    size_t body_bytes = 0;
    if (fmt == FMT_SF4) {
        dn_off = 16u + 2654208u + 331776u;
        body_bytes = dn_off + 1327104u + 165888u;
    } else if (fmt == FMT_MX8) {
        dn_off = 5308416u + 165888u;
        body_bytes = dn_off + 2654208u + 82944u;
    } else {
        const int SB = sk_sb_bytes(fmt);
        dn_off = 2304u + 2304u * 9u * (uint32_t)SB;
        body_bytes = dn_off + 1152u * 9u * (size_t)SB;
    }

    std::vector<std::vector<uint8_t>> h_pool(kPool, std::vector<uint8_t>(body_bytes));
    std::vector<uint8_t*> d_pool(kPool, nullptr);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (int i = 0; i < kPool; ++i) {
        auto& buf = h_pool[i];
        if (fmt == FMT_SF4) {
            float* hdr = reinterpret_cast<float*>(buf.data());
            hdr[0] = 0.25f; hdr[1] = 1.0f;
            hdr[2] = 0.20f; hdr[3] = 1.0f;
            for (size_t b = 16; b < 16 + 2654208; ++b) buf[b] = (uint8_t)byte_dist(rng);
            fill_e4m3_scales(buf, 16 + 2654208, 331776, rng);
            for (size_t b = dn_off; b < dn_off + 1327104; ++b) buf[b] = (uint8_t)byte_dist(rng);
            fill_e4m3_scales(buf, dn_off + 1327104, 165888, rng);
        } else if (fmt == FMT_MX8) {
            fill_e4m3_weights(buf, 0, 5308416, rng);
            fill_ue8m0_scales(buf, 5308416, 165888, rng);
            fill_e4m3_weights(buf, dn_off, 2654208, rng);
            fill_ue8m0_scales(buf, dn_off + 2654208, 82944, rng);
        } else {
            const uint16_t one16 = f32_to_fp16_bits(1.25f);
            for (int r = 0; r < kInter; ++r) {
                buf[2 * r] = (uint8_t)(one16 & 0xFF);
                buf[2 * r + 1] = (uint8_t)(one16 >> 8);
            }
            fill_sk_superblocks(buf, 2304, 2304ul * 9ul, fmt, rng);
            fill_sk_superblocks(buf, dn_off, 1152ul * 9ul, fmt, rng);
        }
        d_pool[i] = sycl::malloc_device<uint8_t>(body_bytes, Q());
        Q().memcpy(d_pool[i], buf.data(), body_bytes).wait();
    }

    std::vector<InkSyExpertDev> h_ex(kExperts);
    std::vector<const uint8_t*> h_bodies(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        h_ex[e].body_ptr = d_pool[e % kPool];
        h_ex[e].dn_off = dn_off;
        h_ex[e].gu_code = (uint8_t)fmt;
        h_ex[e].dn_code = (uint8_t)fmt;
        h_ex[e].in_vram = 1;
        h_ex[e].pad = 0;
        h_bodies[e] = h_pool[e % kPool].data();
    }
    InkSyExpertDev* d_ex = sycl::malloc_device<InkSyExpertDev>(kExperts, Q());
    Q().memcpy(d_ex, h_ex.data(), kExperts * sizeof(InkSyExpertDev)).wait();

    std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> w_dist(0.05f, 0.25f);

    for (int M : {1, 4, 8}) {
        const int P = M * kTopK;
        const int max_uniq = std::min(P, kExperts);
        std::vector<float> h_X((size_t)M * kD);
        for (auto& v : h_X) v = x_dist(rng);
        std::vector<int> h_topk_idx(P);
        std::vector<float> h_topk_w(P);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < kTopK; ++k) {
                // At M=8, concentrate half the tokens onto experts 0..7 so n>=4 & multi-tile paths are exercised
                h_topk_idx[m * kTopK + k] = (M == 8 && m < 5) ? k : ((m * 13 + k * 7) % kExperts);
                h_topk_w[m * kTopK + k] = w_dist(rng);
            }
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

        Q().memcpy(d_X, h_X.data(), h_X.size() * sizeof(float));
        Q().memcpy(d_topk_idx, h_topk_idx.data(), P * sizeof(int));
        Q().memcpy(d_topk_w, h_topk_w.data(), P * sizeof(float));
        Q().wait();

        k_moe_plan_sg16(d_topk_idx, P, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq);
        k_moe_gu_situ_sg16(d_ex, d_X, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, fmt);
        k_moe_dn_sg16(d_ex, d_topk_w, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, d_ypairs, fmt);
        Q().wait_and_throw();

        std::vector<float> h_hact((size_t)P * kInter), h_ypairs((size_t)P * kD);
        Q().memcpy(h_hact.data(), d_hact, h_hact.size() * sizeof(float));
        Q().memcpy(h_ypairs.data(), d_ypairs, h_ypairs.size() * sizeof(float));
        Q().wait();

        std::vector<float> h_hact_ref((size_t)P * kInter), h_ypairs_ref((size_t)P * kD);
        ref_moe_gu_dn(h_bodies, dn_off, fmt, h_X.data(), h_topk_idx.data(), h_topk_w.data(), M,
                      h_hact_ref.data(), h_ypairs_ref.data());

        char label[96];
        std::snprintf(label, sizeof(label), "MoE %s w13+SITU M=%d", fname, M);
        all_ok &= check_stats(label, compare_arrays(h_hact.data(), h_hact_ref.data(), h_hact.size()), 1e-4f, 1e-4f);
        std::snprintf(label, sizeof(label), "MoE %s w2       M=%d", fname, M);
        all_ok &= check_stats(label, compare_arrays(h_ypairs.data(), h_ypairs_ref.data(), h_ypairs.size()), 5e-4f, 1e-4f);

        // Also explicitly verify dedicated format-specialized kernels (STRATA_INK_SYCL_MOE_SPEC=1 path)
        if (fmt == FMT_SF4 || fmt == FMT_MX8) {
            Q().memset(d_hact, 0, h_hact.size() * sizeof(float));
            Q().memset(d_ypairs, 0, h_ypairs.size() * sizeof(float));
            if (fmt == FMT_SF4) {
                k_moe_gu_situ_sf4_sg16_q(Q(), d_ex, d_X, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, -1);
                k_moe_dn_sf4_sg16_q(Q(), d_ex, d_topk_w, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, d_ypairs, -1);
            } else {
                k_moe_gu_situ_mx8_sg16_q(Q(), d_ex, d_X, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, -1);
                k_moe_dn_mx8_sg16_q(Q(), d_ex, d_topk_w, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, d_ypairs, -1);
            }
            Q().wait_and_throw();
            Q().memcpy(h_hact.data(), d_hact, h_hact.size() * sizeof(float));
            Q().memcpy(h_ypairs.data(), d_ypairs, h_ypairs.size() * sizeof(float));
            Q().wait();
            std::snprintf(label, sizeof(label), "MoE %s SPEC w13+SITU M=%d", fname, M);
            all_ok &= check_stats(label, compare_arrays(h_hact.data(), h_hact_ref.data(), h_hact.size()), 1e-4f, 1e-4f);
            std::snprintf(label, sizeof(label), "MoE %s SPEC w2       M=%d", fname, M);
            all_ok &= check_stats(label, compare_arrays(h_ypairs.data(), h_ypairs_ref.data(), h_ypairs.size()), 5e-4f, 1e-4f);
        }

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

    sycl::free(d_ex, Q());
    for (auto* p : d_pool) sycl::free(p, Q());
    return all_ok;
}

bool test_esimd_moe_prefill(int fmt, const char* fname, std::mt19937& rng) {
#if INK_SY_HAS_ESIMD_DPAS
    if (!Q().get_device().has(sycl::aspect::ext_intel_matrix)) {
        std::printf("[SKIP] ESIMD MoE %s (device lacks ext_intel_matrix)\n", fname);
        return true;
    }
    bool all_ok = true;
    constexpr int kPool = 4;
    uint32_t dn_off = 0;
    size_t body_bytes = 0;
    if (fmt == FMT_SF4) {
        dn_off = 16u + 2654208u + 331776u;
        body_bytes = dn_off + 1327104u + 165888u;
    } else {
        dn_off = 5308416u + 165888u;
        body_bytes = dn_off + 2654208u + 82944u;
    }

    std::vector<std::vector<uint8_t>> h_pool(kPool, std::vector<uint8_t>(body_bytes));
    std::vector<uint8_t*> d_pool(kPool, nullptr);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (int i = 0; i < kPool; ++i) {
        auto& buf = h_pool[i];
        if (fmt == FMT_SF4) {
            float* hdr = reinterpret_cast<float*>(buf.data());
            hdr[0] = 0.25f; hdr[1] = 1.0f;
            hdr[2] = 0.20f; hdr[3] = 1.0f;
            for (size_t b = 16; b < 16 + 2654208; ++b) buf[b] = (uint8_t)byte_dist(rng);
            fill_e4m3_scales(buf, 16 + 2654208, 331776, rng);
            for (size_t b = dn_off; b < dn_off + 1327104; ++b) buf[b] = (uint8_t)byte_dist(rng);
            fill_e4m3_scales(buf, dn_off + 1327104, 165888, rng);
        } else {
            fill_e4m3_weights(buf, 0, 5308416, rng);
            fill_ue8m0_scales(buf, 5308416, 165888, rng);
            fill_e4m3_weights(buf, dn_off, 2654208, rng);
            fill_ue8m0_scales(buf, dn_off + 2654208, 82944, rng);
        }
        d_pool[i] = sycl::malloc_device<uint8_t>(body_bytes, Q());
        Q().memcpy(d_pool[i], buf.data(), body_bytes).wait();
    }

    std::vector<InkSyExpertDev> h_ex(kExperts);
    std::vector<const uint8_t*> h_bodies(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        h_ex[e].body_ptr = d_pool[e % kPool];
        h_ex[e].dn_off = dn_off;
        h_ex[e].gu_code = (uint8_t)fmt;
        h_ex[e].dn_code = (uint8_t)fmt;
        h_ex[e].in_vram = 1;
        h_ex[e].pad = 0;
        h_bodies[e] = h_pool[e % kPool].data();
    }
    InkSyExpertDev* d_ex = sycl::malloc_device<InkSyExpertDev>(kExperts, Q());
    Q().memcpy(d_ex, h_ex.data(), kExperts * sizeof(InkSyExpertDev)).wait();

    std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> w_dist(0.05f, 0.25f);

    // M=64 (P=512 pairs) with crafted routing exercising cnt = 1, 7, 8, 9, 16, 17, 24, 32, 40, 64!
    const int M = 64;
    const int P = M * kTopK;
    const int max_uniq = std::min(P, kExperts);
    std::vector<float> h_X((size_t)M * kD);
    for (auto& v : h_X) v = x_dist(rng);
    std::vector<int> h_topk_idx(P, 0);
    std::vector<float> h_topk_w(P);
    for (auto& w : h_topk_w) w = w_dist(rng);

    // Assign exact target counts to experts 0..15 so every edge case & multi-chunk tile is tested
    const int target_cnts[] = {1, 7, 8, 9, 16, 17, 24, 32, 33, 40, 48, 64, 64, 64, 64, 21};
    int cur_p = 0;
    for (int e = 0; e < 16 && cur_p < P; ++e) {
        for (int c = 0; c < target_cnts[e] && cur_p < P; ++c) {
            h_topk_idx[cur_p++] = e;
        }
    }
    while (cur_p < P) h_topk_idx[cur_p++] = 16;

    std::vector<float> h_hact_ref((size_t)P * kInter), h_ypairs_ref((size_t)P * kD);
    ref_moe_gu_dn(h_bodies, dn_off, fmt, h_X.data(), h_topk_idx.data(), h_topk_w.data(), M,
                  h_hact_ref.data(), h_ypairs_ref.data());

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

    Q().memcpy(d_X, h_X.data(), h_X.size() * sizeof(float));
    Q().memcpy(d_topk_idx, h_topk_idx.data(), P * sizeof(int));
    Q().memcpy(d_topk_w, h_topk_w.data(), P * sizeof(float));
    Q().wait();

    k_moe_plan_sg16(d_topk_idx, P, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq);
    Q().wait_and_throw();

    std::vector<float> h_hact((size_t)P * kInter), h_ypairs((size_t)P * kD);
    for (int m_hint : {16, 64}) {  // exercises both MT=2 and MT=4!
        Q().memset(d_hact, 0, h_hact.size() * sizeof(float));
        Q().memset(d_ypairs, 0, h_ypairs.size() * sizeof(float));
        if (fmt == FMT_SF4) {
            ink_esimd_moe_gu_situ_sf4_q(Q(), d_ex, d_X, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, m_hint);
            ink_esimd_moe_dn_sf4_q(Q(), d_ex, d_topk_w, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, d_ypairs, m_hint);
        } else {
            ink_esimd_moe_gu_situ_mx8_q(Q(), d_ex, d_X, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, m_hint);
            ink_esimd_moe_dn_mx8_q(Q(), d_ex, d_topk_w, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, max_uniq, d_hact, d_ypairs, m_hint);
        }
        Q().wait_and_throw();
        Q().memcpy(h_hact.data(), d_hact, h_hact.size() * sizeof(float));
        Q().memcpy(h_ypairs.data(), d_ypairs, h_ypairs.size() * sizeof(float));
        Q().wait();

        char label[96];
        std::snprintf(label, sizeof(label), "ESIMD MoE %s w13+SITU M=64 (MT=%d)", fname, m_hint >= 32 ? 4 : 2);
        all_ok &= check_stats(label, compare_arrays(h_hact.data(), h_hact_ref.data(), h_hact.size()), 5e-2f, 3e-3f);
        std::snprintf(label, sizeof(label), "ESIMD MoE %s w2       M=64 (MT=%d)", fname, m_hint >= 32 ? 4 : 2);
        all_ok &= check_stats(label, compare_arrays(h_ypairs.data(), h_ypairs_ref.data(), h_ypairs.size()), 5e-2f, 3e-3f);
    }

    // Also verify single-expert streaming wrapper (ink_esimd_moe_single_q) on expert 11 (cnt=64) & expert 1 (cnt=7)
    {
        std::vector<int> h_uexp(kExperts), h_uoff(kExperts), h_ucnt(kExperts);
        int h_nuniq = 0;
        Q().memcpy(h_uexp.data(), d_uexp, kExperts * sizeof(int));
        Q().memcpy(h_uoff.data(), d_uoff, kExperts * sizeof(int));
        Q().memcpy(h_ucnt.data(), d_ucnt, kExperts * sizeof(int));
        Q().memcpy(&h_nuniq, d_nuniq, sizeof(int));
        Q().wait();

        Q().memset(d_hact, 0, h_hact.size() * sizeof(float));
        Q().memset(d_ypairs, 0, h_ypairs.size() * sizeof(float));
        for (int u = 0; u < h_nuniq; ++u) {
            ink_esimd_moe_single_q(Q(), h_ex[h_uexp[u]], d_X, d_topk_w, d_plist, h_uoff[u], h_ucnt[u], d_hact, d_ypairs);
        }
        Q().wait_and_throw();
        Q().memcpy(h_ypairs.data(), d_ypairs, h_ypairs.size() * sizeof(float)).wait();
        char label[96];
        std::snprintf(label, sizeof(label), "ESIMD MoE %s single-expert M=64", fname);
        all_ok &= check_stats(label, compare_arrays(h_ypairs.data(), h_ypairs_ref.data(), h_ypairs.size()), 5e-2f, 3e-3f);
    }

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
    sycl::free(d_ex, Q());
    for (auto* p : d_pool) sycl::free(p, Q());
    return all_ok;
#else
    (void)fmt; (void)fname; (void)rng;
    return true;
#endif
}

static bool test_audit_fixes_and_opts(std::mt19937& rng) {
    bool all_ok = true;
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sc_dist(0.005f, 0.05f);
    std::uniform_int_distribution<int> q_dist(-127, 127);

    // 1. IQ3_XXS fallback codebook exact match against kInkIq3XxsGrid
    bool iq3_ok = true;
    for (uint32_t i = 0; i < 256; ++i) {
        if (sy_iq3_xxs_grid(i) != iq_host_tables::kInkIq3XxsGrid[i]) { iq3_ok = false; break; }
    }
    std::printf("[%s] IQ3_XXS fallback codebook matches kInkIq3XxsGrid\n", iq3_ok ? "PASS" : "FAIL");
    all_ok &= iq3_ok;

    // 2. Unaligned Q8_ROW (N = 2002 -> n_scales%4 == 2, 8B-aligned W_s8) + odd K = 70 for XMX
    {
        const int N = 2002, K = 256, M = 1;
        const size_t w_bytes = (size_t)N * 4 + (size_t)N * K;
        std::vector<uint8_t> h_W(w_bytes);
        float* scales = reinterpret_cast<float*>(h_W.data());
        int8_t* qw = reinterpret_cast<int8_t*>(h_W.data() + (size_t)N * 4);
        for (int r = 0; r < N; ++r) scales[r] = sc_dist(rng);
        for (size_t i = 0; i < (size_t)N * K; ++i) qw[i] = (int8_t)q_dist(rng);
        std::vector<float> h_X((size_t)M * K);
        for (auto& v : h_X) v = x_dist(rng);

        uint8_t* d_W = sycl::malloc_device<uint8_t>(w_bytes, Q());
        float* d_X = sycl::malloc_device<float>((size_t)M * K, Q());
        int8_t* d_xq = sycl::malloc_device<int8_t>((size_t)M * K, Q());
        float* d_xsc = sycl::malloc_device<float>(M, Q());
        float* d_Y = sycl::malloc_device<float>((size_t)M * N, Q());
        Q().memcpy(d_W, h_W.data(), w_bytes);
        Q().memcpy(d_X, h_X.data(), h_X.size() * sizeof(float));
        Q().wait();

        std::vector<float> h_Y((size_t)M * N), h_ref((size_t)M * N);
        ref_q8row_dp4a(h_W.data(), N, K, h_X.data(), h_ref.data(), M);

        k_quantize_x_q8_sg16(d_X, M, K, d_xq, d_xsc);
        k_linear_q8row_dp4a_kreg_impl<2, true>(d_W, N, K, d_xq, d_xsc, d_Y, M, N, -1);
        Q().wait_and_throw();
        Q().memcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float)).wait();
        all_ok &= check_stats("Q8_ROW KREG=2 StreamL3 unaligned N=2002 M=1",
                              compare_arrays(h_Y.data(), h_ref.data(), h_Y.size()), 1e-4f, 1e-4f);

        k_linear_q8row_vec_dp4a_sg16(d_W, N, K, d_xq, d_xsc, d_Y, M, N);
        Q().wait_and_throw();
        Q().memcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float)).wait();
        all_ok &= check_stats("Q8_ROW vec_dp4a unaligned N=2002 fallback",
                              compare_arrays(h_Y.data(), h_ref.data(), h_Y.size()), 1e-4f, 1e-4f);

#if INK_SY_HAS_JOINT_MATRIX
        if (Q().get_device().has(sycl::aspect::ext_intel_matrix)) {
            k_jm_gemm_q8row_s8_sg16(Q(), d_W, N, K, N, d_xq, d_xsc, d_Y, M);
            Q().wait_and_throw();
            Q().memcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float)).wait();
            all_ok &= check_stats("Q8_ROW XMX unaligned N=2002 M=1",
                                  compare_arrays(h_Y.data(), h_ref.data(), h_Y.size()), 1e-4f, 1e-4f);
        }
#endif
#if INK_SY_HAS_ESIMD_DPAS
        if (k_esimd_gemm_q8row_s8(Q(), d_W, N, K, N, d_xq, d_xsc, d_Y, M)) {
            Q().wait_and_throw();
            Q().memcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float)).wait();
            all_ok &= check_stats("Q8_ROW ESIMD DPAS unaligned N=2002 M=1",
                                  compare_arrays(h_Y.data(), h_ref.data(), h_Y.size()), 1e-4f, 1e-4f);
        }
#endif
        sycl::free(d_W, Q()); sycl::free(d_X, Q()); sycl::free(d_xq, Q());
        sycl::free(d_xsc, Q()); sycl::free(d_Y, Q());
    }

    // 2b. ESIMD Zero-SLM INT8 DPAS Q8_ROW GEMM on full Inkling shape (N=2304, K=2304, M=16 & M=64)
#if INK_SY_HAS_ESIMD_DPAS
    if (Q().get_device().has(sycl::aspect::ext_intel_matrix)) {
        const int N = kD, K = kD;
        const size_t w_bytes = (size_t)N * 4 + (size_t)N * K;
        std::vector<uint8_t> h_W(w_bytes);
        float* scales = reinterpret_cast<float*>(h_W.data());
        int8_t* qw = reinterpret_cast<int8_t*>(h_W.data() + (size_t)N * 4);
        for (int r = 0; r < N; ++r) scales[r] = sc_dist(rng);
        for (size_t i = 0; i < (size_t)N * K; ++i) qw[i] = (int8_t)q_dist(rng);

        InkSyDeviceArena arena;
        arena.reserve<uint8_t>(w_bytes);
        arena.reserve<float>(64ul * K);
        arena.reserve<int8_t>(64ul * K);
        arena.reserve<float>(64ul);
        arena.reserve<float>(64ul * N);
        arena.allocate();
        uint8_t* d_W = arena.claim<uint8_t>(w_bytes);
        float* d_X = arena.claim<float>(64ul * K);
        int8_t* d_xq = arena.claim<int8_t>(64ul * K);
        float* d_xsc = arena.claim<float>(64ul);
        float* d_Y = arena.claim<float>(64ul * N);
        Q().memcpy(d_W, h_W.data(), w_bytes).wait();

        for (int M : {16, 64}) {
            std::vector<float> h_X((size_t)M * K), h_Y((size_t)M * N), h_ref((size_t)M * N);
            for (auto& v : h_X) v = x_dist(rng);
            Q().memcpy(d_X, h_X.data(), h_X.size() * sizeof(float)).wait();
            k_quantize_x_q8_sg16(d_X, M, K, d_xq, d_xsc);
            k_esimd_gemm_q8row_s8(Q(), d_W, N, K, N, d_xq, d_xsc, d_Y, M);
            Q().wait_and_throw();
            Q().memcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float)).wait();
            ref_q8row_dp4a(h_W.data(), N, K, h_X.data(), h_ref.data(), M);
            char label[96];
            std::snprintf(label, sizeof(label), "Q8_ROW ESIMD DPAS (arena) N=%d K=%d M=%d", N, K, M);
            all_ok &= check_stats(label, compare_arrays(h_Y.data(), h_ref.data(), h_Y.size()), 1e-4f, 1e-4f);
        }
        arena.free_all();
    }
#endif

    // 3. Odd K % 4 != 0 in k_linear_bf16_sg16 (no OOB read!)
    {
        const int N = 128, K = 131, M = 3;
        std::vector<uint16_t> h_W((size_t)N * K);
        std::vector<float> h_X((size_t)M * K), h_Y((size_t)M * N), h_ref((size_t)M * N, 0.0f);
        for (auto& w : h_W) w = f32_to_bf16(x_dist(rng));
        for (auto& v : h_X) v = x_dist(rng);
        for (int m = 0; m < M; ++m)
            for (int r = 0; r < N; ++r) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += (double)bf16_to_f32(h_W[(size_t)r * K + k]) * (double)h_X[(size_t)m * K + k];
                h_ref[(size_t)m * N + r] = (float)s;
            }
        uint16_t* d_W = sycl::malloc_device<uint16_t>((size_t)N * K, Q());
        float* d_X = sycl::malloc_device<float>((size_t)M * K, Q());
        float* d_Y = sycl::malloc_device<float>((size_t)M * N, Q());
        Q().memcpy(d_W, h_W.data(), h_W.size() * sizeof(uint16_t));
        Q().memcpy(d_X, h_X.data(), h_X.size() * sizeof(float));
        Q().wait();
        k_linear_bf16_sg16(d_W, N, K, d_X, d_Y, M);
        Q().wait_and_throw();
        Q().memcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float)).wait();
        all_ok &= check_stats("BF16 linear odd K=131 M=3",
                              compare_arrays(h_Y.data(), h_ref.data(), h_Y.size()), 1e-4f, 1e-4f);
        sycl::free(d_W, Q()); sycl::free(d_X, Q()); sycl::free(d_Y, Q());
    }

    // 4. XMX MX8 & BF16 unconditional SLM epilogue + VNNI2 + GM=2 cache striping (odd N=2306!)
#if INK_SY_HAS_JOINT_MATRIX
    if (Q().get_device().has(sycl::aspect::ext_intel_matrix)) {
        const int N = 2306, K = 512, M = 64;
        const size_t w_bytes = (size_t)N * K + (size_t)N * (K >> 5);
        std::vector<uint8_t> h_W(w_bytes);
        fill_e4m3_weights(h_W, 0, (size_t)N * K, rng);
        fill_ue8m0_scales(h_W, (size_t)N * K, (size_t)N * (K >> 5), rng);
        std::vector<float> h_X((size_t)M * K), h_Y_base((size_t)M * N), h_Y_vnni((size_t)M * N), h_ref((size_t)M * N);
        for (auto& v : h_X) v = x_dist(rng);
        ref_mx8_linear(h_W.data(), N, K, h_X.data(), h_ref.data(), M);

        uint8_t* d_W = sycl::malloc_device<uint8_t>(w_bytes, Q());
        float* d_X = sycl::malloc_device<float>((size_t)M * K, Q());
        float* d_Y = sycl::malloc_device<float>((size_t)M * N, Q());
        Q().memcpy(d_W, h_W.data(), w_bytes);
        Q().memcpy(d_X, h_X.data(), h_X.size() * sizeof(float));
        Q().wait();

        k_jm_gemm_mx8_sg16(Q(), d_W, N, K, N, d_X, d_Y, M);
        Q().wait_and_throw();
        Q().memcpy(h_Y_base.data(), d_Y, h_Y_base.size() * sizeof(float)).wait();
        all_ok &= check_stats("XMX MX8 SLM-epilogue N=2306 M=64",
                              compare_arrays(h_Y_base.data(), h_ref.data(), h_Y_base.size()), 1e-1f, 5e-3f);

        k_jm_gemm_mx8_vnni_sg16(Q(), d_W, N, K, N, d_X, d_Y, M);
        Q().wait_and_throw();
        Q().memcpy(h_Y_vnni.data(), d_Y, h_Y_vnni.size() * sizeof(float)).wait();
        all_ok &= check_stats("XMX MX8 VNNI2+GM2 vs baseline",
                              compare_arrays(h_Y_vnni.data(), h_Y_base.data(), h_Y_vnni.size()), 1e-4f, 1e-4f);

#if INK_SY_HAS_ESIMD_DPAS
        if (k_esimd_gemm_mx8(Q(), d_W, N, K, N, d_X, d_Y, M)) {
            Q().wait_and_throw();
            Q().memcpy(h_Y_vnni.data(), d_Y, h_Y_vnni.size() * sizeof(float)).wait();
            all_ok &= check_stats("ESIMD MX8 DPAS N=2306 M=64 vs FP32 ref",
                                  compare_arrays(h_Y_vnni.data(), h_ref.data(), h_Y_vnni.size()), 1e-1f, 5e-3f);
        }
#endif

        // MX8 M==1 StreamL3 KREG=2 parity
        k_linear_mx8_kreg_impl<2, true>(d_W, N, K, d_X, d_Y, 1, N, -1);
        Q().wait_and_throw();
        std::vector<float> h_Y1(N);
        Q().memcpy(h_Y1.data(), d_Y, N * sizeof(float)).wait();
        all_ok &= check_stats("MX8 KREG=2 StreamL3 M=1 N=2306",
                              compare_arrays(h_Y1.data(), h_ref.data(), N), 1e-4f, 1e-4f);

        sycl::free(d_W, Q()); sycl::free(d_X, Q()); sycl::free(d_Y, Q());

        // 4b. ESIMD Native BF16 DPAS vs FP32 ref (odd N=2306, K=512, M=64)
#if INK_SY_HAS_ESIMD_DPAS
        {
            std::vector<uint16_t> h_Wb((size_t)N * K);
            std::vector<float> h_Xb((size_t)M * K), h_Yb((size_t)M * N), h_refb((size_t)M * N, 0.0f);
            for (auto& w : h_Wb) w = f32_to_bf16(x_dist(rng));
            for (auto& v : h_Xb) v = x_dist(rng);
            for (int m = 0; m < M; ++m)
                for (int r = 0; r < N; ++r) {
                    double s = 0.0;
                    for (int k = 0; k < K; ++k) s += (double)bf16_to_f32(h_Wb[(size_t)r * K + k]) * (double)h_Xb[(size_t)m * K + k];
                    h_refb[(size_t)m * N + r] = (float)s;
                }
            uint16_t* d_Wb = sycl::malloc_device<uint16_t>(h_Wb.size(), Q());
            float* d_Xb = sycl::malloc_device<float>(h_Xb.size(), Q());
            float* d_Yb = sycl::malloc_device<float>(h_Yb.size(), Q());
            Q().memcpy(d_Wb, h_Wb.data(), h_Wb.size() * sizeof(uint16_t));
            Q().memcpy(d_Xb, h_Xb.data(), h_Xb.size() * sizeof(float));
            Q().wait();
            if (k_esimd_gemm_bf16(Q(), d_Wb, N, K, d_Xb, d_Yb, M)) {
                Q().wait_and_throw();
                Q().memcpy(h_Yb.data(), d_Yb, h_Yb.size() * sizeof(float)).wait();
                all_ok &= check_stats("ESIMD Native BF16 DPAS N=2306 M=64 vs FP32 ref",
                                      compare_arrays(h_Yb.data(), h_refb.data(), h_Yb.size()), 2e-1f, 5e-3f);
            }
            sycl::free(d_Wb, Q()); sycl::free(d_Xb, Q()); sycl::free(d_Yb, Q());
        }
#endif
    }
#endif

    // 5. GQA 3-head-grouped + 16B vectorized KV decode attention parity vs baseline
    {
        const int M = 2, kv_stride = 1024, swa_win = 1024, rel_extent = 1024;
        std::vector<float> h_q((size_t)M * INK_NH * INK_HD), h_r((size_t)M * INK_NH * INK_DREL);
        std::vector<float> h_rel(16 * 1025), h_sinks((size_t)M * INK_NH), h_gate((size_t)M * INK_NH * INK_HD);
        std::vector<half> h_kc((size_t)kv_stride * INK_NKV * INK_HD), h_vc((size_t)kv_stride * INK_NKV * INK_HD);
        for (auto& v : h_q) v = x_dist(rng);
        for (auto& v : h_r) v = x_dist(rng) * 0.25f;
        for (auto& v : h_rel) v = x_dist(rng) * 0.25f;
        for (auto& v : h_sinks) v = x_dist(rng);
        for (auto& v : h_gate) v = x_dist(rng);
        for (auto& v : h_kc) v = (half)(x_dist(rng) * 0.5f);
        for (auto& v : h_vc) v = (half)(x_dist(rng) * 0.5f);
        int h_slots[2] = {0, 0};
        int h_pos[2] = {256, 1023};

        float* d_q = sycl::malloc_device<float>(h_q.size(), Q());
        float* d_r = sycl::malloc_device<float>(h_r.size(), Q());
        float* d_rel = sycl::malloc_device<float>(h_rel.size(), Q());
        float* d_sinks = sycl::malloc_device<float>(h_sinks.size(), Q());
        float* d_gate = sycl::malloc_device<float>(h_gate.size(), Q());
        half* d_kc = sycl::malloc_device<half>(h_kc.size(), Q());
        half* d_vc = sycl::malloc_device<half>(h_vc.size(), Q());
        int* d_slots = sycl::malloc_device<int>(M, Q());
        int* d_pos = sycl::malloc_device<int>(M, Q());
        float* d_out_base = sycl::malloc_device<float>(h_q.size(), Q());
        float* d_out_grp = sycl::malloc_device<float>(h_q.size(), Q());

        Q().memcpy(d_q, h_q.data(), h_q.size() * sizeof(float));
        Q().memcpy(d_r, h_r.data(), h_r.size() * sizeof(float));
        Q().memcpy(d_rel, h_rel.data(), h_rel.size() * sizeof(float));
        Q().memcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float));
        Q().memcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float));
        Q().memcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(half));
        Q().memcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(half));
        Q().memcpy(d_slots, h_slots, M * sizeof(int));
        Q().memcpy(d_pos, h_pos, M * sizeof(int));
        Q().wait();

        k_relpos_sink_gqa_sg16(d_q, d_r, d_rel, d_sinks, d_gate, d_kc, d_vc,
                               d_slots, d_pos, d_out_base, M, 1, swa_win, rel_extent, kv_stride);
        k_relpos_sink_gqa_grouped_sg16(d_q, d_r, d_rel, d_sinks, d_gate, d_kc, d_vc,
                                       d_slots, d_pos, d_out_grp, M, 1, swa_win, rel_extent, kv_stride);
        Q().wait_and_throw();

        std::vector<float> h_ob(h_q.size()), h_og(h_q.size());
        Q().memcpy(h_ob.data(), d_out_base, h_ob.size() * sizeof(float));
        Q().memcpy(h_og.data(), d_out_grp, h_og.size() * sizeof(float));
        Q().wait();
        all_ok &= check_stats("GQA 3-head-grouped vs baseline SWA",
                              compare_arrays(h_og.data(), h_ob.data(), h_ob.size()), 1e-5f, 1e-5f);

        // Split-K FlashDecoding M==1 parity vs baseline
        int h_pos1[1] = {1023};
        Q().memcpy(d_pos, h_pos1, sizeof(int)).wait();
        k_relpos_sink_gqa_sg16(d_q, d_r, d_rel, d_sinks, d_gate, d_kc, d_vc,
                               d_slots, d_pos, d_out_base, 1, 1, swa_win, rel_extent, kv_stride);
        k_relpos_sink_gqa_splitk_sg16(d_q, d_r, d_rel, d_sinks, d_gate, d_kc, d_vc,
                                      d_slots, d_pos, d_out_grp, 1, swa_win, rel_extent, kv_stride, 8);
        Q().wait_and_throw();
        Q().memcpy(h_ob.data(), d_out_base, (size_t)INK_NH * INK_HD * sizeof(float));
        Q().memcpy(h_og.data(), d_out_grp, (size_t)INK_NH * INK_HD * sizeof(float));
        Q().wait();
        all_ok &= check_stats("GQA Split-K (S=8) vs baseline SWA M=1",
                              compare_arrays(h_og.data(), h_ob.data(), (size_t)INK_NH * INK_HD), 1e-5f, 1e-5f);

        sycl::free(d_q, Q()); sycl::free(d_r, Q()); sycl::free(d_rel, Q());
        sycl::free(d_sinks, Q()); sycl::free(d_gate, Q()); sycl::free(d_kc, Q());
        sycl::free(d_vc, Q()); sycl::free(d_slots, Q()); sycl::free(d_pos, Q());
        sycl::free(d_out_base, Q()); sycl::free(d_out_grp, Q());
    }

    return all_ok;
}

// ----------------------------------------------------------------------------
// Issue 5: Router Tail-Skip Parity Tests
// ----------------------------------------------------------------------------
bool test_router_tail_skip(std::mt19937& rng) {
    bool ok = true;
    std::printf("\n--- Test Router Tail-Skip Parser & Kernel Masking ---\n");

    // 1. Parser verification
    {
        InkTailCfg c;
        std::string err;
        // Test preset "turbo"
        ok &= ink_tail_parse("turbo", c, err);
        ok &= (c.on && c.thr == 0.08f && c.first_rank == 7 && c.renorm == 0 && c.cap == 0.0f);
        uint64_t turbo_expected = 0;
        for (int v = 30; v <= 41; ++v) turbo_expected |= (1ull << v);
        ok &= (c.visit_mask == turbo_expected);

        // Test preset "turbo-max"
        ok &= ink_tail_parse("turbo-max", c, err);
        ok &= (c.on && c.thr == 0.08f && c.first_rank == 6 && c.renorm == 1 && c.cap == 0.0f);
        ok &= (c.visit_mask == ((1ull << kInkTailVisits) - 1));

        // Test custom config
        ok &= ink_tail_parse("thr=0.04,rank=5,visits=0-2+10,cap=0.10,renorm=1", c, err);
        ok &= (c.on && std::fabs(c.thr - 0.04f) < 1e-6f && c.first_rank == 5 && c.renorm == 1 && std::fabs(c.cap - 0.10f) < 1e-6f);
        uint64_t custom_expected = (1ull << 0) | (1ull << 1) | (1ull << 2) | (1ull << 10);
        ok &= (c.visit_mask == custom_expected);

        // Test off / empty
        ok &= ink_tail_parse("off", c, err);
        ok &= (!c.on);
        ok &= ink_tail_parse("0", c, err);
        ok &= (!c.on);

        // Test invalid inputs
        ok &= !ink_tail_parse("rank=1", c, err);
        ok &= !ink_tail_parse("rank=9", c, err);
        ok &= !ink_tail_parse("thr=0.8", c, err);
        std::printf("[%s] Tail-skip config parser and presets\n", ok ? "PASS" : "FAIL");
    }

    // 2. Kernel execution & masking & weight renormalization verification
    {
        const int M = 4;
        const float route_scale = 2.5f;
        std::uniform_real_distribution<float> l_dist(-3.0f, 3.0f);
        std::vector<float> h_logits((size_t)M * 128);
        std::vector<float> h_bias(128);
        for (auto& v : h_logits) v = l_dist(rng);
        for (auto& v : h_bias) v = l_dist(rng) * 0.5f;

        float* d_logits = sycl::malloc_device<float>(h_logits.size(), Q());
        float* d_bias = sycl::malloc_device<float>(h_bias.size(), Q());
        int* d_idx_base = sycl::malloc_device<int>(M * 8, Q());
        float* d_w_base = sycl::malloc_device<float>(M * 8, Q());
        int* d_idx_tail = sycl::malloc_device<int>(M * 8, Q());
        float* d_w_tail = sycl::malloc_device<float>(M * 8, Q());
        float* d_yp = sycl::malloc_device<float>((size_t)M * 8 * 2304, Q());

        Q().memcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float));
        Q().memcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float));
        Q().fill(d_yp, 1.0f, (size_t)M * 8 * 2304);
        Q().wait();

        // Baseline (no tail-skip)
        k_router_topk8_sg16(d_logits, d_bias, d_idx_base, d_w_base, route_scale, M);
        Q().wait();

        std::vector<int> h_idx_base(M * 8);
        std::vector<float> h_w_base(M * 8);
        Q().memcpy(h_idx_base.data(), d_idx_base, (size_t)M * 8 * sizeof(int));
        Q().memcpy(h_w_base.data(), d_w_base, (size_t)M * 8 * sizeof(float));
        Q().wait();

        // Test Modes: turbo (renorm=0, rank=7, thr=0.08) and turbo-max (renorm=1, rank=6, thr=0.08)
        for (int mode = 0; mode < 2; ++mode) {
            InkTailArgs ta;
            ta.on = 1;
            ta.thr = 0.08f;
            ta.first_rank0 = (mode == 0) ? 6 : 5;  // rank 7 vs rank 6
            ta.renorm = (mode == 0) ? 0 : 1;
            ta.cap = 0.0f;
            ta.visit = 35;
            ta.y_pair = d_yp;

            Q().fill(d_yp, 42.0f, (size_t)M * 8 * 2304).wait();
            k_router_topk8_sg16(d_logits, d_bias, d_idx_tail, d_w_tail, route_scale, M, ta);
            Q().wait();

            std::vector<int> h_idx_tail(M * 8);
            std::vector<float> h_w_tail(M * 8);
            std::vector<float> h_yp((size_t)M * 8 * 2304);
            Q().memcpy(h_idx_tail.data(), d_idx_tail, (size_t)M * 8 * sizeof(int));
            Q().memcpy(h_w_tail.data(), d_w_tail, (size_t)M * 8 * sizeof(float));
            Q().memcpy(h_yp.data(), d_yp, (size_t)M * 8 * 2304 * sizeof(float));
            Q().wait();

            // Compute CPU reference for this mode
            bool mode_ok = true;
            for (int m = 0; m < M; ++m) {
                float p_vals[8];
                float sum_p = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    const int e = h_idx_base[m * 8 + k];
                    const float l = h_logits[m * 128 + e];
                    const float p = 1.0f / (1.0f + std::exp(-l));
                    p_vals[k] = p;
                    sum_p += p;
                }

                uint32_t drop_mask = 0;
                float dropped_share = 0.0f, dropped_p = 0.0f;
                const float inv_ps = 1.0f / (sum_p + 1e-20f);
                for (int k = 7; k >= 1; --k) {
                    if (k < ta.first_rank0) continue;
                    const float s = p_vals[k] * inv_ps;
                    if (s <= ta.thr && (ta.cap <= 0.0f || dropped_share + s <= ta.cap)) {
                        drop_mask |= (1u << k);
                        dropped_share += s;
                        dropped_p += p_vals[k];
                    }
                }
                float kept_sum = (ta.renorm && drop_mask) ? (sum_p - dropped_p) : sum_p;
                const float inv = route_scale / (kept_sum + 1e-20f);

                for (int k = 0; k < 8; ++k) {
                    const int got_id = h_idx_tail[m * 8 + k];
                    const float got_w = h_w_tail[m * 8 + k];
                    if (drop_mask & (1u << k)) {
                        if (got_id != -1 || got_w != 0.0f) mode_ok = false;
                        // Verify y_pair row for dropped slot was zeroed
                        const float* row = h_yp.data() + ((size_t)m * 8 + k) * 2304;
                        for (int d = 0; d < 2304; ++d) {
                            if (row[d] != 0.0f) { mode_ok = false; break; }
                        }
                    } else {
                        const int exp_id = h_idx_base[m * 8 + k];
                        const float exp_w = p_vals[k] * inv;
                        if (got_id != exp_id || std::fabs(got_w - exp_w) > 1e-5f) mode_ok = false;
                    }
                }
            }
            std::printf("[%s] Router tail-skip mode: %s (M=%d, drop & renorm parity + y_pair zeroing)\n",
                        mode_ok ? "PASS" : "FAIL", mode == 0 ? "turbo" : "turbo-max", M);
            ok &= mode_ok;
        }

        sycl::free(d_logits, Q()); sycl::free(d_bias, Q());
        sycl::free(d_idx_base, Q()); sycl::free(d_w_base, Q());
        sycl::free(d_idx_tail, Q()); sycl::free(d_w_tail, Q());
        sycl::free(d_yp, Q());
    }

    return ok;
}

// ----------------------------------------------------------------------------
// Issue 5: Exact Cauchy-Schwarz INT8 Head Screening Parity Tests
// ----------------------------------------------------------------------------
bool test_head_screen_parity(std::mt19937& rng) {
    bool ok = true;
    std::printf("\n--- Test Exact Cauchy-Schwarz INT8 Head Screening Parity ---\n");

    const int K = 2304;
    const float logit_cap = 30.0f;
    std::normal_distribution<float> w_dist(0.0f, 0.05f);
    std::normal_distribution<float> h_dist(0.0f, 1.0f);

    const std::vector<int> test_vocabs = {4096, 16384};

    for (int V : test_vocabs) {
        std::vector<uint16_t> h_W((size_t)V * K);
        for (size_t i = 0; i < (size_t)V * K; ++i) {
            h_W[i] = f32_to_bf16(w_dist(rng));
        }

        uint16_t* d_W = sycl::malloc_device<uint16_t>(h_W.size(), Q());
        float* d_logits_base = sycl::malloc_device<float>(V, Q());
        float* d_h = sycl::malloc_device<float>(K, Q());

        float* d_ref_val = sycl::malloc_device<float>(128, Q());
        int32_t* d_ref_idx = sycl::malloc_device<int32_t>(128, Q());
        uint8_t* d_ref_fin = sycl::malloc_device<uint8_t>(1, Q());

        float* d_scr_val = sycl::malloc_device<float>(128, Q());
        int32_t* d_scr_idx = sycl::malloc_device<int32_t>(128, Q());
        uint8_t* d_scr_fin = sycl::malloc_device<uint8_t>(1, Q());
        int* d_scr_argmax = sycl::malloc_device<int>(1, Q());

        Q().memcpy(d_W, h_W.data(), h_W.size() * sizeof(uint16_t)).wait();

        HeadScreenSycl hs;
        hs.ensure_index(d_W, V);

        bool vocab_ok = true;
        for (int step = 0; step < 3; ++step) {
            std::vector<float> h_h(K);
            for (auto& v : h_h) v = h_dist(rng);
            Q().memcpy(d_h, h_h.data(), K * sizeof(float)).wait();

            // 1. Full Unembed Baseline: linear -> softcap -> top128
            k_linear_bf16_sg16(d_W, V, K, d_h, d_logits_base, 1);
            k_softcap_sg16(d_logits_base, V, logit_cap);
            k_top128_rows_sg16(d_logits_base, V, 1, d_ref_val, d_ref_idx, d_ref_fin);
            Q().wait();

            std::vector<float> ref_val(128);
            std::vector<int32_t> ref_idx(128);
            uint8_t ref_fin = 0;
            Q().memcpy(ref_val.data(), d_ref_val, 128 * sizeof(float));
            Q().memcpy(ref_idx.data(), d_ref_idx, 128 * sizeof(int32_t));
            Q().memcpy(&ref_fin, d_ref_fin, 1);
            Q().wait();

            // 2. HeadScreenSycl: screen -> candidates -> exact eval -> sort
            bool hs_succ = hs.screen_top128(d_W, d_h, logit_cap, V, d_scr_val, d_scr_idx, d_scr_fin, d_scr_argmax);
            if (!hs_succ) {
                std::printf("  [FAIL] HeadScreen failed / fell back on step %d\n", step);
                vocab_ok = false;
                break;
            }

            std::vector<float> scr_val(128);
            std::vector<int32_t> scr_idx(128);
            uint8_t scr_fin = 0;
            int scr_argmax = -1;
            Q().memcpy(scr_val.data(), d_scr_val, 128 * sizeof(float));
            Q().memcpy(scr_idx.data(), d_scr_idx, 128 * sizeof(int32_t));
            Q().memcpy(&scr_fin, d_scr_fin, 1);
            Q().memcpy(&scr_argmax, d_scr_argmax, 4);
            Q().wait();

            // Check bit-identical match
            if (ref_fin != scr_fin) {
                std::printf("  [FAIL] finite flag mismatch: ref=%d, scr=%d\n", ref_fin, scr_fin);
                vocab_ok = false;
            }
            if (ref_idx[0] != scr_argmax) {
                std::printf("  [FAIL] argmax mismatch: ref=%d, scr=%d\n", ref_idx[0], scr_argmax);
                vocab_ok = false;
            }

            int diff_keys = 0;
            for (int j = 0; j < 128; ++j) {
                if (ref_idx[j] != scr_idx[j] ||
                    sycl::bit_cast<uint32_t>(ref_val[j]) != sycl::bit_cast<uint32_t>(scr_val[j])) {
                    if (diff_keys < 5) {
                        std::printf("  [MISMATCH] rank %d: ref=(id=%d, val=%.6f / 0x%08x), scr=(id=%d, val=%.6f / 0x%08x)\n",
                                    j, ref_idx[j], ref_val[j], sycl::bit_cast<uint32_t>(ref_val[j]),
                                    scr_idx[j], scr_val[j], sycl::bit_cast<uint32_t>(scr_val[j]));
                    }
                    ++diff_keys;
                }
            }
            if (diff_keys > 0) {
                std::printf("  [FAIL] Step %d: %d of 128 keys differ\n", step, diff_keys);
                vocab_ok = false;
            }
        }

        std::printf("[%s] HeadScreenSycl bit-identical Top-128 vs Full Unembed (V=%d, calls=%ld, mean_cands=%.1f)\n",
                    vocab_ok ? "PASS" : "FAIL", V, hs.calls, (double)hs.cand_sum / (double)std::max(1L, hs.calls));
        ok &= vocab_ok;

        sycl::free(d_W, Q());
        sycl::free(d_logits_base, Q());
        sycl::free(d_h, Q());
        sycl::free(d_ref_val, Q()); sycl::free(d_ref_idx, Q()); sycl::free(d_ref_fin, Q());
        sycl::free(d_scr_val, Q()); sycl::free(d_scr_idx, Q()); sycl::free(d_scr_fin, Q());
        sycl::free(d_scr_argmax, Q());
    }

    return ok;
}

// ----------------------------------------------------------------------------
// ArcAngel-ported Optimizations Parity Tests:
//   1. Packed-XMX FlashAttention Prefill (FP16/FP8, SWA/Full, tail M=20 & M=64, intra-chunk SWA)
//   2. Split-K V2 Decode Attention (adaptive SWA/Full, share_v, CG=8 combine, FP16 & FP8)
//   3. SWAR fp4x4 + dp4a Multi-Row SF4 MoE + Fused ShortConv+Residual Tail
//   4. Per-Visit Fused Ops (mix+norm, ctrl_apply vec4, qkv_post_m1, sconv4_add_m1)
//   5. HeadScreenSycl MX8 Exact Bit-Identical Top-128 Parity
// ----------------------------------------------------------------------------
bool test_xmx_flash_attn_and_splitk_v2(std::mt19937& rng) {
    bool all_ok = true;
    std::printf("\n--- Test Packed-XMX FlashAttention & Split-K V2 Attention ---\n");
    std::uniform_real_distribution<float> x_dist(-0.6f, 0.6f);

    const int kv_stride = 2048;
    const int swa_win = 1024;
    const int rel_extent = 1024;

    std::vector<float> h_rel(16 * 1025, 0.0f);
    for (int r = 0; r < 16; ++r)
        for (int d = 0; d < 1024; ++d)
            h_rel[(size_t)r * 1025 + d] = x_dist(rng) * 0.2f;

    std::vector<half> h_kc((size_t)kv_stride * INK_NKV * INK_HD);
    std::vector<half> h_vc((size_t)kv_stride * INK_NKV * INK_HD);
    for (auto& v : h_kc) v = (half)(x_dist(rng) * 0.5f);
    for (auto& v : h_vc) v = (half)(x_dist(rng) * 0.5f);

    // Build FP8_E4M3 KV + per-head scales from h_kc/h_vc
    std::vector<uint8_t> h_kc_fp8(h_kc.size()), h_vc_fp8(h_vc.size());
    std::vector<half> h_ksc((size_t)kv_stride * INK_NKV), h_vsc((size_t)kv_stride * INK_NKV);
    for (int t = 0; t < kv_stride; ++t) {
        for (int kh = 0; kh < INK_NKV; ++kh) {
            float km = 1e-6f, vm = 1e-6f;
            const size_t base = ((size_t)t * INK_NKV + kh) * INK_HD;
            for (int d = 0; d < INK_HD; ++d) {
                km = std::max(km, std::fabs((float)h_kc[base + d]));
                vm = std::max(vm, std::fabs((float)h_vc[base + d]));
            }
            const float ks = km / 240.0f, vs = vm / 240.0f;
            h_ksc[(size_t)t * INK_NKV + kh] = (half)ks;
            h_vsc[(size_t)t * INK_NKV + kh] = (half)vs;
            const float iks = 1.0f / (float)h_ksc[(size_t)t * INK_NKV + kh];
            const float ivs = 1.0f / (float)h_vsc[(size_t)t * INK_NKV + kh];
            for (int d = 0; d < INK_HD; ++d) {
                h_kc_fp8[base + d] = f32_to_e4m3((float)h_kc[base + d] * iks);
                h_vc_fp8[base + d] = f32_to_e4m3((float)h_vc[base + d] * ivs);
            }
        }
    }

    float* d_rel = sycl::malloc_device<float>(h_rel.size(), Q());
    half* d_kc = sycl::malloc_device<half>(h_kc.size(), Q());
    half* d_vc = sycl::malloc_device<half>(h_vc.size(), Q());
    uint8_t* d_kc_fp8 = sycl::malloc_device<uint8_t>(h_kc_fp8.size(), Q());
    uint8_t* d_vc_fp8 = sycl::malloc_device<uint8_t>(h_vc_fp8.size(), Q());
    half* d_ksc = sycl::malloc_device<half>(h_ksc.size(), Q());
    half* d_vsc = sycl::malloc_device<half>(h_vsc.size(), Q());
    Q().memcpy(d_rel, h_rel.data(), h_rel.size() * sizeof(float));
    Q().memcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(half));
    Q().memcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(half));
    Q().memcpy(d_kc_fp8, h_kc_fp8.data(), h_kc_fp8.size());
    Q().memcpy(d_vc_fp8, h_vc_fp8.data(), h_vc_fp8.size());
    Q().memcpy(d_ksc, h_ksc.data(), h_ksc.size() * sizeof(half));
    Q().memcpy(d_vsc, h_vsc.data(), h_vsc.size() * sizeof(half));
    Q().wait();

    // 1. Split-K V2 Decode (M=1): SWA FP16, Full FP16 short/long, Full FP8
    {
        const int M = 1;
        std::vector<float> h_q(INK_NH * INK_HD), h_r(INK_NH * INK_DREL), h_sinks(INK_NH), h_gate(INK_NH * INK_HD);
        for (auto& v : h_q) v = x_dist(rng);
        for (auto& v : h_r) v = x_dist(rng) * 0.25f;
        for (auto& v : h_sinks) v = x_dist(rng);
        for (auto& v : h_gate) v = x_dist(rng);

        float* d_q = sycl::malloc_device<float>(h_q.size(), Q());
        float* d_r = sycl::malloc_device<float>(h_r.size(), Q());
        float* d_sinks = sycl::malloc_device<float>(h_sinks.size(), Q());
        float* d_gate = sycl::malloc_device<float>(h_gate.size(), Q());
        int* d_slots = sycl::malloc_device<int>(1, Q());
        int* d_pos = sycl::malloc_device<int>(1, Q());
        float* d_ob = sycl::malloc_device<float>(h_q.size(), Q());
        float* d_ov2 = sycl::malloc_device<float>(h_q.size(), Q());
        int slot0 = 0;
        Q().memcpy(d_q, h_q.data(), h_q.size() * sizeof(float));
        Q().memcpy(d_r, h_r.data(), h_r.size() * sizeof(float));
        Q().memcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float));
        Q().memcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float));
        Q().memcpy(d_slots, &slot0, sizeof(int));
        Q().wait();

        struct Case { const char* name; int pos; int is_swa; int use_fp8; };
        Case cases[] = {
            {"Split-K V2 SWA  FP16 pos=1023", 1023, 1, 0},
            {"Split-K V2 Full FP16 pos=64  ",   64, 0, 0},
            {"Split-K V2 Full FP16 pos=2047", 2047, 0, 0},
            {"Split-K V2 Full FP8  pos=1535", 1535, 0, 1},
            {"Split-K V2 SWA  FP8  pos=1200", 1200, 1, 1},
        };
        std::vector<float> h_ob(h_q.size()), h_ov2(h_q.size());
        for (const auto& cs : cases) {
            Q().memcpy(d_pos, &cs.pos, sizeof(int)).wait();
            if (!cs.use_fp8) {
                k_relpos_sink_gqa_sg16(d_q, d_r, d_rel, d_sinks, d_gate, d_kc, d_vc,
                                       d_slots, d_pos, d_ob, M, cs.is_swa, swa_win, rel_extent, kv_stride);
            } else {
                k_flash_relpos_gqa_sg16(d_q, d_r, d_rel, d_sinks, d_gate, d_kc, d_vc,
                                        d_kc_fp8, d_vc_fp8, d_ksc, d_vsc, nullptr, nullptr, -1,
                                        d_slots, d_pos, d_ob, M, cs.is_swa, swa_win, rel_extent, kv_stride, 1);
            }
            k_relpos_sink_gqa_splitk_v2_sg16(d_q, d_r, d_rel, d_sinks, d_gate, d_kc, d_vc,
                                             d_kc_fp8, d_vc_fp8, d_ksc, d_vsc,
                                             d_slots, d_pos, d_ov2, cs.is_swa, swa_win, rel_extent, kv_stride, cs.use_fp8,
                                             cs.pos + 1);
            Q().wait_and_throw();
            Q().memcpy(h_ob.data(), d_ob, h_ob.size() * sizeof(float));
            Q().memcpy(h_ov2.data(), d_ov2, h_ov2.size() * sizeof(float));
            Q().wait();
            all_ok &= check_stats(cs.name, compare_arrays(h_ov2.data(), h_ob.data(), h_ob.size()), 1e-5f, 1e-5f);
        }
        sycl::free(d_q, Q()); sycl::free(d_r, Q()); sycl::free(d_sinks, Q()); sycl::free(d_gate, Q());
        sycl::free(d_slots, Q()); sycl::free(d_pos, Q()); sycl::free(d_ob, Q()); sycl::free(d_ov2, Q());
    }

    // 2. Packed-XMX FlashAttention Prefill (M=20 tail & M=64, Full/SWA, FP16/FP8, unmasked interior tiles & SWA chunk)
#if INK_SY_HAS_JOINT_MATRIX
    if (Q().get_device().has(sycl::aspect::ext_intel_matrix)) {
        struct PfCase { const char* name; int M; int pos0; int is_swa; int use_fp8; bool use_chunk; };
        PfCase pcases[] = {
            {"XMX FlashAttn Full FP16 M=20 pos0=0   ", 20,    0, 0, 0, false},
            {"XMX FlashAttn Full FP16 M=64 pos0=1100", 64, 1100, 0, 0, false},
            {"XMX FlashAttn SWA  FP16 M=64 pos0=500 ", 64,  500, 1, 0, false},
            {"XMX FlashAttn Full FP8  M=64 pos0=256 ", 64,  256, 0, 1, false},
            {"XMX FlashAttn SWA Chunk M=64 pos0=1000", 64, 1000, 1, 0, true},
        };
        for (const auto& pc : pcases) {
            const int M = pc.M;
            std::vector<float> h_q((size_t)M * INK_NH * INK_HD), h_r((size_t)M * INK_NH * INK_DREL);
            std::vector<float> h_sinks((size_t)M * INK_NH), h_gate((size_t)M * INK_NH * INK_HD);
            std::vector<int> h_slots(M, 0), h_pos(M);
            for (int m = 0; m < M; ++m) h_pos[m] = pc.pos0 + m;
            for (auto& v : h_q) v = x_dist(rng);
            for (auto& v : h_r) v = x_dist(rng) * 0.25f;
            for (auto& v : h_sinks) v = x_dist(rng);
            for (auto& v : h_gate) v = x_dist(rng);

            float* d_q = sycl::malloc_device<float>(h_q.size(), Q());
            float* d_r = sycl::malloc_device<float>(h_r.size(), Q());
            float* d_sinks = sycl::malloc_device<float>(h_sinks.size(), Q());
            float* d_gate = sycl::malloc_device<float>(h_gate.size(), Q());
            int* d_slots = sycl::malloc_device<int>(M, Q());
            int* d_pos = sycl::malloc_device<int>(M, Q());
            float* d_ob = sycl::malloc_device<float>(h_q.size(), Q());
            float* d_ox = sycl::malloc_device<float>(h_q.size(), Q());
            half* d_kch = nullptr;
            half* d_vch = nullptr;
            if (pc.use_chunk) {
                std::vector<half> h_kch((size_t)M * INK_NKV * INK_HD), h_vch((size_t)M * INK_NKV * INK_HD);
                for (auto& v : h_kch) v = (half)(x_dist(rng) * 0.5f);
                for (auto& v : h_vch) v = (half)(x_dist(rng) * 0.5f);
                d_kch = sycl::malloc_device<half>(h_kch.size(), Q());
                d_vch = sycl::malloc_device<half>(h_vch.size(), Q());
                Q().memcpy(d_kch, h_kch.data(), h_kch.size() * sizeof(half));
                Q().memcpy(d_vch, h_vch.data(), h_vch.size() * sizeof(half));
                Q().wait();
            }
            Q().memcpy(d_q, h_q.data(), h_q.size() * sizeof(float));
            Q().memcpy(d_r, h_r.data(), h_r.size() * sizeof(float));
            Q().memcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float));
            Q().memcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float));
            Q().memcpy(d_slots, h_slots.data(), M * sizeof(int));
            Q().memcpy(d_pos, h_pos.data(), M * sizeof(int));
            Q().wait();

            k_flash_relpos_gqa_sg16(d_q, d_r, d_rel, d_sinks, d_gate, d_kc, d_vc,
                                    d_kc_fp8, d_vc_fp8, d_ksc, d_vsc,
                                    d_kch, d_vch, pc.use_chunk ? pc.pos0 : -1,
                                    d_slots, d_pos, d_ob, M, pc.is_swa, swa_win, rel_extent, kv_stride, pc.use_fp8);
            k_xmx_flash_relpos_gqa_sg16(d_q, d_r, d_rel, d_sinks, d_gate, d_kc, d_vc,
                                        d_kc_fp8, d_vc_fp8, d_ksc, d_vsc,
                                        d_kch, d_vch, pc.use_chunk ? pc.pos0 : -1,
                                        d_slots, d_pos, d_ox, M, pc.is_swa, swa_win, rel_extent, kv_stride, pc.use_fp8);
            Q().wait_and_throw();

            std::vector<float> h_ob(h_q.size()), h_ox(h_q.size());
            Q().memcpy(h_ob.data(), d_ob, h_ob.size() * sizeof(float));
            Q().memcpy(h_ox.data(), d_ox, h_ox.size() * sizeof(float));
            Q().wait();
            // FP16 DPAS Q/P conversion tolerance: ~1e-3 max_abs, ~2e-3 rel_l2
            all_ok &= check_stats(pc.name, compare_arrays(h_ox.data(), h_ob.data(), h_ob.size()), 1e-3f, 2e-3f);

            sycl::free(d_q, Q()); sycl::free(d_r, Q()); sycl::free(d_sinks, Q()); sycl::free(d_gate, Q());
            sycl::free(d_slots, Q()); sycl::free(d_pos, Q()); sycl::free(d_ob, Q()); sycl::free(d_ox, Q());
            if (d_kch) sycl::free(d_kch, Q());
            if (d_vch) sycl::free(d_vch, Q());
        }
    }
#endif

    sycl::free(d_rel, Q()); sycl::free(d_kc, Q()); sycl::free(d_vc, Q());
    sycl::free(d_kc_fp8, Q()); sycl::free(d_vc_fp8, Q());
    sycl::free(d_ksc, Q()); sycl::free(d_vsc, Q());
    return all_ok;
}

bool test_moe_sf4_dp4a_and_fused_tail(std::mt19937& rng) {
    bool all_ok = true;
    std::printf("\n--- Test SWAR fp4x4 + DP4A Multi-Row SF4 MoE & Fused Tail ---\n");

    // 1. Exhaustive SWAR ink_fp4x4_s8 verification across all 16 nibble values in all 4 byte lanes
    bool swar_ok = true;
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t b = (a + 3) & 15, c = (a + 7) & 15, d = (a + 11) & 15;
        const uint32_t packed = a | (b << 8) | (c << 16) | (d << 24);
        const uint32_t got = (uint32_t)ink_fp4x4_s8(packed);
        const int8_t g[4] = {
            (int8_t)((got >> 0) & 0xFF), (int8_t)((got >> 8) & 0xFF),
            (int8_t)((got >> 16) & 0xFF), (int8_t)((got >> 24) & 0xFF)
        };
        const uint32_t nibs[4] = {a, b, c, d};
        for (int i = 0; i < 4; ++i) {
            const int exp_v = (int)std::lrint(2.0f * e2m1_lut(nibs[i]));
            if ((int)g[i] != exp_v) swar_ok = false;
        }
    }
    std::printf("[%s] SWAR ink_fp4x4_s8 exact 2*E2M1 match across all 16 nibbles x 4 lanes\n", swar_ok ? "PASS" : "FAIL");
    all_ok &= swar_ok;

    // 2. End-to-end SF4 MoE w13 + w2 + reduce8 + ShortConv + Residual (including a -1 tail-skipped slot!)
    constexpr int kPool = 4;
    const uint32_t dn_off = 16u + 2654208u + 331776u;
    const size_t body_bytes = dn_off + 1327104u + 165888u;
    std::vector<std::vector<uint8_t>> h_pool(kPool, std::vector<uint8_t>(body_bytes));
    std::vector<uint8_t*> d_pool(kPool, nullptr);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (int i = 0; i < kPool; ++i) {
        auto& buf = h_pool[i];
        float* hdr = reinterpret_cast<float*>(buf.data());
        hdr[0] = 0.25f; hdr[1] = 1.0f;
        hdr[2] = 0.20f; hdr[3] = 1.0f;
        for (size_t b = 16; b < 16 + 2654208; ++b) buf[b] = (uint8_t)byte_dist(rng);
        fill_e4m3_scales(buf, 16 + 2654208, 331776, rng);
        for (size_t b = dn_off; b < dn_off + 1327104; ++b) buf[b] = (uint8_t)byte_dist(rng);
        fill_e4m3_scales(buf, dn_off + 1327104, 165888, rng);
        d_pool[i] = sycl::malloc_device<uint8_t>(body_bytes, Q());
        Q().memcpy(d_pool[i], buf.data(), body_bytes).wait();
    }
    std::vector<InkSyExpertDev> h_ex(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        h_ex[e].body_ptr = d_pool[e % kPool];
        h_ex[e].dn_off = dn_off;
        h_ex[e].gu_code = FMT_SF4;
        h_ex[e].dn_code = FMT_SF4;
        h_ex[e].in_vram = 1;
    }
    InkSyExpertDev* d_ex = sycl::malloc_device<InkSyExpertDev>(kExperts, Q());
    Q().memcpy(d_ex, h_ex.data(), kExperts * sizeof(InkSyExpertDev)).wait();

    std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> w_dist(0.05f, 0.25f);
    std::vector<float> h_X(kD), h_res(kD), h_sw(kD * 4), h_hist(3 * kD), h_topk_w(8);
    for (auto& v : h_X) v = x_dist(rng);
    for (auto& v : h_res) v = x_dist(rng);
    for (auto& v : h_sw) v = x_dist(rng) * 0.25f;
    for (auto& v : h_hist) v = x_dist(rng) * 0.5f;
    int h_topk_idx[8] = {0, 5, 11, 23, 42, 77, 103, -1};  // slot 7 tail-skipped (-1)
    for (int k = 0; k < 7; ++k) h_topk_w[k] = w_dist(rng);
    h_topk_w[7] = 0.0f;

    float* d_X = sycl::malloc_device<float>(kD, Q());
    float* d_res = sycl::malloc_device<float>(kD, Q());
    float* d_sw = sycl::malloc_device<float>(kD * 4, Q());
    float* d_hist_ref = sycl::malloc_device<float>(3 * kD, Q());
    float* d_hist_dp4a = sycl::malloc_device<float>(3 * kD, Q());
    int* d_idx = sycl::malloc_device<int>(8, Q());
    float* d_w = sycl::malloc_device<float>(8, Q());
    int* d_uexp = sycl::malloc_device<int>(kExperts, Q());
    int* d_uoff = sycl::malloc_device<int>(kExperts, Q());
    int* d_ucnt = sycl::malloc_device<int>(kExperts, Q());
    int* d_plist = sycl::malloc_device<int>(8, Q());
    int* d_nuniq = sycl::malloc_device<int>(1, Q());
    float* d_h_ref = sycl::malloc_device<float>(8 * kInter, Q());
    float* d_h_dp4a = sycl::malloc_device<float>(8 * kInter, Q());
    float* d_yp_ref = sycl::malloc_device<float>(8 * kD, Q());
    float* d_raw_ref = sycl::malloc_device<float>(kD, Q());
    float* d_raw_dp4a = sycl::malloc_device<float>(kD, Q());
    float* d_sc_ref = sycl::malloc_device<float>(kD, Q());
    float* d_out_ref = sycl::malloc_device<float>(kD, Q());
    float* d_out_dp4a = sycl::malloc_device<float>(kD, Q());
    int* d_slot = sycl::malloc_device<int>(1, Q());
    int* d_off = sycl::malloc_device<int>(1, Q());
    int* d_cnt = sycl::malloc_device<int>(1, Q());
    int* d_tidx = sycl::malloc_device<int>(1, Q());
    int zero = 0, one = 1;

    Q().memcpy(d_X, h_X.data(), kD * sizeof(float));
    Q().memcpy(d_res, h_res.data(), kD * sizeof(float));
    Q().memcpy(d_sw, h_sw.data(), kD * 4 * sizeof(float));
    Q().memcpy(d_hist_ref, h_hist.data(), 3 * kD * sizeof(float));
    Q().memcpy(d_hist_dp4a, h_hist.data(), 3 * kD * sizeof(float));
    Q().memcpy(d_idx, h_topk_idx, 8 * sizeof(int));
    Q().memcpy(d_w, h_topk_w.data(), 8 * sizeof(float));
    Q().memcpy(d_slot, &zero, sizeof(int));
    Q().memcpy(d_off, &zero, sizeof(int));
    Q().memcpy(d_cnt, &one, sizeof(int));
    Q().memcpy(d_tidx, &zero, sizeof(int));
    Q().memset(d_h_ref, 0, 8 * kInter * sizeof(float));
    Q().memset(d_h_dp4a, 0, 8 * kInter * sizeof(float));
    Q().memset(d_yp_ref, 0, 8 * kD * sizeof(float));
    Q().wait();

    // Baseline FP32-activation SF4 path
    k_moe_plan_sg16(d_idx, 8, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq);
    k_moe_gu_situ_sf4_sg16_q(Q(), d_ex, d_X, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, 8, d_h_ref, -1);
    k_moe_dn_sf4_sg16_q(Q(), d_ex, d_w, d_uexp, d_uoff, d_ucnt, d_plist, d_nuniq, 8, d_h_ref, d_yp_ref, -1);
    k_moe_reduce8_sg16(d_yp_ref, d_raw_ref, 1, d_idx);
    k_sconv4_multi_sg16(d_raw_ref, d_sw, nullptr, d_hist_ref, d_slot, d_off, d_cnt, d_tidx, d_sc_ref, 1, kD, 0);
    k_add_sg16(d_res, d_sc_ref, d_out_ref, kD);

    // DP4A multi-row SF4 path (both unfused reduce8 and fused ShortConv+Residual)
    auto& sc = moe_dp4a_scratch();
    k_quant_x_q8_1_eo_sg16_q(Q(), d_X, kD, sc.xq, sc.xd);
    k_moe_gu_situ_sf4_dp4a_sg16_q(Q(), d_ex, d_idx, sc.xq, sc.xd, d_h_dp4a);
    k_quant_x_q8_1_eo_sg16_q(Q(), d_h_dp4a, 8 * kInter, sc.hq, sc.hd);
    k_moe_dn_sf4_dp4a_fused_sg16_q(Q(), d_ex, d_idx, d_w, sc.hq, sc.hd, d_raw_dp4a);
    k_moe_dn_sf4_dp4a_fused_sg16_q(Q(), d_ex, d_idx, d_w, sc.hq, sc.hd, d_out_dp4a,
                                   d_sw, d_hist_dp4a, nullptr, d_slot, d_res);
    Q().wait_and_throw();

    std::vector<float> h_hr(8 * kInter), h_hd(8 * kInter), h_rr(kD), h_rd(kD), h_or(kD), h_od(kD);
    std::vector<float> h_histr(3 * kD), h_histd(3 * kD);
    Q().memcpy(h_hr.data(), d_h_ref, h_hr.size() * sizeof(float));
    Q().memcpy(h_hd.data(), d_h_dp4a, h_hd.size() * sizeof(float));
    Q().memcpy(h_rr.data(), d_raw_ref, kD * sizeof(float));
    Q().memcpy(h_rd.data(), d_raw_dp4a, kD * sizeof(float));
    Q().memcpy(h_or.data(), d_out_ref, kD * sizeof(float));
    Q().memcpy(h_od.data(), d_out_dp4a, kD * sizeof(float));
    Q().memcpy(h_histr.data(), d_hist_ref, 3 * kD * sizeof(float));
    Q().memcpy(h_histd.data(), d_hist_dp4a, 3 * kD * sizeof(float));
    Q().wait();

    // Q8_1 block-32 activation quantization induces ~0.3% rel_l2 error (standard Q8_1 accuracy)
    all_ok &= check_stats("MoE SF4 DP4A GR=4 w13+SITU vs FP32 SF4", compare_arrays(h_hd.data(), h_hr.data(), h_hr.size()), 0.15f, 1.5e-2f);
    all_ok &= check_stats("MoE SF4 DP4A DR=2 w2+red8  vs FP32 SF4", compare_arrays(h_rd.data(), h_rr.data(), kD), 0.15f, 1.5e-2f);
    all_ok &= check_stats("MoE SF4 DP4A Fused Tail    vs FP32 SF4", compare_arrays(h_od.data(), h_or.data(), kD), 0.15f, 1.5e-2f);
    all_ok &= check_stats("MoE SF4 DP4A ShortConv Hist update    ", compare_arrays(h_histd.data(), h_histr.data(), 3 * kD), 0.15f, 1.5e-2f);

    sycl::free(d_X, Q()); sycl::free(d_res, Q()); sycl::free(d_sw, Q());
    sycl::free(d_hist_ref, Q()); sycl::free(d_hist_dp4a, Q());
    sycl::free(d_idx, Q()); sycl::free(d_w, Q());
    sycl::free(d_uexp, Q()); sycl::free(d_uoff, Q()); sycl::free(d_ucnt, Q());
    sycl::free(d_plist, Q()); sycl::free(d_nuniq, Q());
    sycl::free(d_h_ref, Q()); sycl::free(d_h_dp4a, Q()); sycl::free(d_yp_ref, Q());
    sycl::free(d_raw_ref, Q()); sycl::free(d_raw_dp4a, Q()); sycl::free(d_sc_ref, Q());
    sycl::free(d_out_ref, Q()); sycl::free(d_out_dp4a, Q());
    sycl::free(d_slot, Q()); sycl::free(d_off, Q()); sycl::free(d_cnt, Q()); sycl::free(d_tidx, Q());
    sycl::free(d_ex, Q());
    for (auto* p : d_pool) sycl::free(p, Q());
    return all_ok;
}

bool test_fused_visit_ops(std::mt19937& rng) {
    bool all_ok = true;
    std::printf("\n--- Test Per-Visit Fused Decode Kernels (STRATA_INK_SYCL_FUSED_VISIT=1) ---\n");
    std::uniform_real_distribution<float> x_dist(-0.7f, 0.7f);

    // 1. k_attn_res_mix_norm_sg16 vs k_attn_res_mix_sg16 + k_rms_norm_sg16 (nq=3, M=2)
    {
        const int M = 2, n_blocks = 3, block_stride = M * kD, nq = 3;
        std::vector<float> h_blks((size_t)n_blocks * block_stride), h_cur((size_t)M * kD);
        std::vector<float> h_q((size_t)nq * kD), h_nw0(kD), h_nw1(kD), h_nw2(kD);
        for (auto& v : h_blks) v = x_dist(rng);
        for (auto& v : h_cur) v = x_dist(rng);
        for (auto& v : h_q) v = x_dist(rng);
        for (auto& v : h_nw0) v = 0.5f + x_dist(rng);
        for (auto& v : h_nw1) v = 0.5f + x_dist(rng);
        for (auto& v : h_nw2) v = 0.5f + x_dist(rng);

        float* d_blks = sycl::malloc_device<float>(h_blks.size(), Q());
        float* d_cur = sycl::malloc_device<float>(h_cur.size(), Q());
        float* d_q = sycl::malloc_device<float>(h_q.size(), Q());
        float* d_nw0 = sycl::malloc_device<float>(kD, Q());
        float* d_nw1 = sycl::malloc_device<float>(kD, Q());
        float* d_nw2 = sycl::malloc_device<float>(kD, Q());
        float* d_ob = sycl::malloc_device<float>((size_t)nq * M * kD, Q());
        float* d_of = sycl::malloc_device<float>((size_t)nq * M * kD, Q());
        float* d_rb = sycl::malloc_device<float>((size_t)M * kD, Q());
        float* d_rf = sycl::malloc_device<float>((size_t)M * kD, Q());
        Q().memcpy(d_blks, h_blks.data(), h_blks.size() * sizeof(float));
        Q().memcpy(d_cur, h_cur.data(), h_cur.size() * sizeof(float));
        Q().memcpy(d_q, h_q.data(), h_q.size() * sizeof(float));
        Q().memcpy(d_nw0, h_nw0.data(), kD * sizeof(float));
        Q().memcpy(d_nw1, h_nw1.data(), kD * sizeof(float));
        Q().memcpy(d_nw2, h_nw2.data(), kD * sizeof(float));
        Q().wait();

        k_attn_res_mix_sg16(d_blks, d_cur, d_q, d_ob, n_blocks, block_stride, M, nq, d_rb);
        k_rms_norm_sg16(d_ob + 0 * M * kD, d_nw0, d_ob + 0 * M * kD, kD, M);
        k_rms_norm_sg16(d_ob + 1 * M * kD, d_nw1, d_ob + 1 * M * kD, kD, M);
        k_rms_norm_sg16(d_ob + 2 * M * kD, d_nw2, d_ob + 2 * M * kD, kD, M);
        k_attn_res_mix_norm_sg16(d_blks, d_cur, d_q, d_nw0, d_nw1, d_nw2, d_of, n_blocks, block_stride, M, nq, d_rf);
        Q().wait_and_throw();

        std::vector<float> h_ob((size_t)nq * M * kD), h_of((size_t)nq * M * kD), h_rb((size_t)M * kD), h_rf((size_t)M * kD);
        Q().memcpy(h_ob.data(), d_ob, h_ob.size() * sizeof(float));
        Q().memcpy(h_of.data(), d_of, h_of.size() * sizeof(float));
        Q().memcpy(h_rb.data(), d_rb, h_rb.size() * sizeof(float));
        Q().memcpy(h_rf.data(), d_rf, h_rf.size() * sizeof(float));
        Q().wait();
        all_ok &= check_stats("Fused k_attn_res_mix_norm (nq=3, M=2)", compare_arrays(h_of.data(), h_ob.data(), h_ob.size()), 1e-5f, 1e-5f);
        all_ok &= check_stats("Fused k_attn_res_mix_norm copy_cur   ", compare_arrays(h_rf.data(), h_rb.data(), h_rb.size()), 1e-6f, 1e-6f);

        sycl::free(d_blks, Q()); sycl::free(d_cur, Q()); sycl::free(d_q, Q());
        sycl::free(d_nw0, Q()); sycl::free(d_nw1, Q()); sycl::free(d_nw2, Q());
        sycl::free(d_ob, Q()); sycl::free(d_of, Q()); sycl::free(d_rb, Q()); sycl::free(d_rf, Q());
    }

    // 2. k_ctrl_apply_norm_vec4_sg16 vs k_ctrl_apply_norm_sg16
    {
        const int M = 4;
        std::vector<float> h_cur(M * kD), h_msg(M * kD), h_gate(M * 64), h_wg(kD * 64), h_wf(kD * 64), h_nw(kD);
        for (auto& v : h_cur) v = x_dist(rng);
        for (auto& v : h_msg) v = x_dist(rng);
        for (auto& v : h_gate) v = x_dist(rng);
        for (auto& v : h_wg) v = x_dist(rng) * 0.25f;
        for (auto& v : h_wf) v = x_dist(rng) * 0.25f;
        for (auto& v : h_nw) v = 0.5f + x_dist(rng);

        float* d_cur = sycl::malloc_device<float>(h_cur.size(), Q());
        float* d_msg = sycl::malloc_device<float>(h_msg.size(), Q());
        float* d_gate = sycl::malloc_device<float>(h_gate.size(), Q());
        float* d_wg = sycl::malloc_device<float>(h_wg.size(), Q());
        float* d_wf = sycl::malloc_device<float>(h_wf.size(), Q());
        float* d_nw = sycl::malloc_device<float>(kD, Q());
        float* d_ob = sycl::malloc_device<float>(h_cur.size(), Q());
        float* d_ov = sycl::malloc_device<float>(h_cur.size(), Q());
        Q().memcpy(d_cur, h_cur.data(), h_cur.size() * sizeof(float));
        Q().memcpy(d_msg, h_msg.data(), h_msg.size() * sizeof(float));
        Q().memcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float));
        Q().memcpy(d_wg, h_wg.data(), h_wg.size() * sizeof(float));
        Q().memcpy(d_wf, h_wf.data(), h_wf.size() * sizeof(float));
        Q().memcpy(d_nw, h_nw.data(), kD * sizeof(float));
        Q().wait();

        k_ctrl_apply_norm_sg16(d_cur, d_msg, d_gate, d_wg, d_wf, d_nw, d_ob, M, 1);
        k_ctrl_apply_norm_vec4_sg16(d_cur, d_msg, d_gate, d_wg, d_wf, d_nw, d_ov, M, 1);
        Q().wait_and_throw();

        std::vector<float> h_ob(h_cur.size()), h_ov(h_cur.size());
        Q().memcpy(h_ob.data(), d_ob, h_ob.size() * sizeof(float));
        Q().memcpy(h_ov.data(), d_ov, h_ov.size() * sizeof(float));
        Q().wait();
        all_ok &= check_stats("Vectorized k_ctrl_apply_norm_vec4 M=4", compare_arrays(h_ov.data(), h_ob.data(), h_ob.size()), 1e-5f, 1e-5f);

        sycl::free(d_cur, Q()); sycl::free(d_msg, Q()); sycl::free(d_gate, Q());
        sycl::free(d_wg, Q()); sycl::free(d_wf, Q()); sycl::free(d_nw, Q());
        sycl::free(d_ob, Q()); sycl::free(d_ov, Q());
    }

    // 3. k_qkv_post_m1_sg16 vs 4-kernel baseline (both Full has_dyn=1 and SWA has_dyn=0)
    for (int is_swa : {0, 1}) {
        const int kv_stride = 1024;
        std::vector<float> h_q(INK_NH * INK_HD), h_qs(INK_NH * INK_HD), h_r(INK_NH * INK_DREL), h_rs(INK_NH * INK_DREL);
        std::vector<float> h_kr(1024), h_vr(1024), h_swk(1024 * 4), h_swv(1024 * 4), h_kdt(32), h_vdt(32);
        std::vector<float> h_hk(3 * 1024), h_hv(3 * 1024);
        for (auto& v : h_q) v = x_dist(rng) * 3.0f;
        for (auto& v : h_qs) v = 0.5f + std::fabs(x_dist(rng));
        for (auto& v : h_r) v = x_dist(rng) * 3.0f;
        for (auto& v : h_rs) v = 0.5f + std::fabs(x_dist(rng));
        for (auto& v : h_kr) v = x_dist(rng) * 3.0f;
        for (auto& v : h_vr) v = x_dist(rng) * 3.0f;
        for (auto& v : h_swk) v = x_dist(rng) * 0.25f;
        for (auto& v : h_swv) v = x_dist(rng) * 0.25f;
        for (auto& v : h_kdt) v = x_dist(rng) * 0.25f;
        for (auto& v : h_vdt) v = x_dist(rng) * 0.25f;
        for (auto& v : h_hk) v = x_dist(rng);
        for (auto& v : h_hv) v = x_dist(rng);

        float* d_qb = sycl::malloc_device<float>(h_q.size(), Q());
        float* d_qf = sycl::malloc_device<float>(h_q.size(), Q());
        float* d_qs = sycl::malloc_device<float>(h_qs.size(), Q());
        float* d_rb = sycl::malloc_device<float>(h_r.size(), Q());
        float* d_rf = sycl::malloc_device<float>(h_r.size(), Q());
        float* d_rs = sycl::malloc_device<float>(h_rs.size(), Q());
        float* d_kr = sycl::malloc_device<float>(1024, Q());
        float* d_vr = sycl::malloc_device<float>(1024, Q());
        float* d_kb = sycl::malloc_device<float>(1024, Q());
        float* d_vb = sycl::malloc_device<float>(1024, Q());
        float* d_swk = sycl::malloc_device<float>(1024 * 4, Q());
        float* d_swv = sycl::malloc_device<float>(1024 * 4, Q());
        float* d_kdt = sycl::malloc_device<float>(32, Q());
        float* d_vdt = sycl::malloc_device<float>(32, Q());
        float* d_hkb = sycl::malloc_device<float>(3 * 1024, Q());
        float* d_hvb = sycl::malloc_device<float>(3 * 1024, Q());
        float* d_hkf = sycl::malloc_device<float>(3 * 1024, Q());
        float* d_hvf = sycl::malloc_device<float>(3 * 1024, Q());
        half* d_kcb = sycl::malloc_device<half>((size_t)kv_stride * 1024, Q());
        half* d_vcb = sycl::malloc_device<half>((size_t)kv_stride * 1024, Q());
        half* d_kcf = sycl::malloc_device<half>((size_t)kv_stride * 1024, Q());
        half* d_vcf = sycl::malloc_device<half>((size_t)kv_stride * 1024, Q());
        int* d_slot = sycl::malloc_device<int>(1, Q());
        int* d_pos = sycl::malloc_device<int>(1, Q());
        int* d_off = sycl::malloc_device<int>(1, Q());
        int* d_cnt = sycl::malloc_device<int>(1, Q());
        int* d_tidx = sycl::malloc_device<int>(1, Q());
        int zero = 0, one = 1, pos = 42;
        Q().memcpy(d_qb, h_q.data(), h_q.size() * sizeof(float));
        Q().memcpy(d_qf, h_q.data(), h_q.size() * sizeof(float));
        Q().memcpy(d_qs, h_qs.data(), h_qs.size() * sizeof(float));
        Q().memcpy(d_rb, h_r.data(), h_r.size() * sizeof(float));
        Q().memcpy(d_rf, h_r.data(), h_r.size() * sizeof(float));
        Q().memcpy(d_rs, h_rs.data(), h_rs.size() * sizeof(float));
        Q().memcpy(d_kr, h_kr.data(), 1024 * sizeof(float));
        Q().memcpy(d_vr, h_vr.data(), 1024 * sizeof(float));
        Q().memcpy(d_swk, h_swk.data(), 1024 * 4 * sizeof(float));
        Q().memcpy(d_swv, h_swv.data(), 1024 * 4 * sizeof(float));
        Q().memcpy(d_kdt, h_kdt.data(), 32 * sizeof(float));
        Q().memcpy(d_vdt, h_vdt.data(), 32 * sizeof(float));
        Q().memcpy(d_hkb, h_hk.data(), 3 * 1024 * sizeof(float));
        Q().memcpy(d_hvb, h_hv.data(), 3 * 1024 * sizeof(float));
        Q().memcpy(d_hkf, h_hk.data(), 3 * 1024 * sizeof(float));
        Q().memcpy(d_hvf, h_hv.data(), 3 * 1024 * sizeof(float));
        Q().memset(d_kcb, 0, (size_t)kv_stride * 1024 * sizeof(half));
        Q().memset(d_vcb, 0, (size_t)kv_stride * 1024 * sizeof(half));
        Q().memset(d_kcf, 0, (size_t)kv_stride * 1024 * sizeof(half));
        Q().memset(d_vcf, 0, (size_t)kv_stride * 1024 * sizeof(half));
        Q().memcpy(d_slot, &zero, 4); Q().memcpy(d_pos, &pos, 4);
        Q().memcpy(d_off, &zero, 4); Q().memcpy(d_cnt, &one, 4); Q().memcpy(d_tidx, &zero, 4);
        Q().wait();

        const int has_dyn = is_swa ? 0 : 1;
        k_sconv4_multi_sg16(d_kr, d_swk, d_kdt, d_hkb, d_slot, d_off, d_cnt, d_tidx, d_kb, 1, 1024, has_dyn);
        k_sconv4_multi_sg16(d_vr, d_swv, d_vdt, d_hvb, d_slot, d_off, d_cnt, d_tidx, d_vb, 1, 1024, has_dyn);
        k_qr_clip_tau_sg16(d_qb, d_qs, d_rb, d_rs, d_pos, 1, is_swa);
        k_kv_norm_store_f16_sg16(d_kb, d_vb, d_kcb, d_vcb, d_slot, d_pos, 1, is_swa, kv_stride, 1024);

        k_qkv_post_m1_sg16(d_qf, d_qs, d_rf, d_rs, d_kr, d_vr, d_swk, d_swv, d_kdt, d_vdt,
                           d_hkf, d_hvf, nullptr, nullptr, d_kcf, d_vcf, d_slot, d_pos, is_swa, kv_stride, 1024);
        Q().wait_and_throw();

        std::vector<float> qb(h_q.size()), qf(h_q.size()), rb(h_r.size()), rf(h_r.size());
        std::vector<half> kcb(1024), kcf(1024), vcb(1024), vcf(1024);
        Q().memcpy(qb.data(), d_qb, qb.size() * 4); Q().memcpy(qf.data(), d_qf, qf.size() * 4);
        Q().memcpy(rb.data(), d_rb, rb.size() * 4); Q().memcpy(rf.data(), d_rf, rf.size() * 4);
        Q().memcpy(kcb.data(), d_kcb + pos * 1024, 1024 * 2); Q().memcpy(kcf.data(), d_kcf + pos * 1024, 1024 * 2);
        Q().memcpy(vcb.data(), d_vcb + pos * 1024, 1024 * 2); Q().memcpy(vcf.data(), d_vcf + pos * 1024, 1024 * 2);
        Q().wait();
        std::vector<float> fkcb(1024), fkcf(1024), fvcb(1024), fvcf(1024);
        for (int i = 0; i < 1024; ++i) {
            fkcb[i] = (float)kcb[i]; fkcf[i] = (float)kcf[i];
            fvcb[i] = (float)vcb[i]; fvcf[i] = (float)vcf[i];
        }
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "Fused k_qkv_post_m1 Q/R (is_swa=%d)", is_swa);
        all_ok &= check_stats(lbl, compare_arrays(qf.data(), qb.data(), qb.size()), 1e-6f, 1e-6f);
        all_ok &= check_stats(lbl, compare_arrays(rf.data(), rb.data(), rb.size()), 1e-6f, 1e-6f);
        std::snprintf(lbl, sizeof(lbl), "Fused k_qkv_post_m1 K/V (is_swa=%d)", is_swa);
        all_ok &= check_stats(lbl, compare_arrays(fkcf.data(), fkcb.data(), 1024), 1e-5f, 1e-5f);
        all_ok &= check_stats(lbl, compare_arrays(fvcf.data(), fvcb.data(), 1024), 1e-5f, 1e-5f);

        sycl::free(d_qb, Q()); sycl::free(d_qf, Q()); sycl::free(d_qs, Q());
        sycl::free(d_rb, Q()); sycl::free(d_rf, Q()); sycl::free(d_rs, Q());
        sycl::free(d_kr, Q()); sycl::free(d_vr, Q()); sycl::free(d_kb, Q()); sycl::free(d_vb, Q());
        sycl::free(d_swk, Q()); sycl::free(d_swv, Q()); sycl::free(d_kdt, Q()); sycl::free(d_vdt, Q());
        sycl::free(d_hkb, Q()); sycl::free(d_hvb, Q()); sycl::free(d_hkf, Q()); sycl::free(d_hvf, Q());
        sycl::free(d_kcb, Q()); sycl::free(d_vcb, Q()); sycl::free(d_kcf, Q()); sycl::free(d_vcf, Q());
        sycl::free(d_slot, Q()); sycl::free(d_pos, Q()); sycl::free(d_off, Q()); sycl::free(d_cnt, Q()); sycl::free(d_tidx, Q());
    }

    // 4. k_sconv4_add_m1_sg16 (both residual-add mode and block-boundary push mode)
    {
        std::vector<float> h_x(kD), h_res(kD), h_sw(kD * 4), h_h(3 * kD);
        for (auto& v : h_x) v = x_dist(rng);
        for (auto& v : h_res) v = x_dist(rng);
        for (auto& v : h_sw) v = x_dist(rng) * 0.25f;
        for (auto& v : h_h) v = x_dist(rng);

        float* d_x = sycl::malloc_device<float>(kD, Q());
        float* d_res = sycl::malloc_device<float>(kD, Q());
        float* d_sw = sycl::malloc_device<float>(kD * 4, Q());
        float* d_hb = sycl::malloc_device<float>(3 * kD, Q());
        float* d_hf = sycl::malloc_device<float>(3 * kD, Q());
        float* d_yb = sycl::malloc_device<float>(kD, Q());
        float* d_ob = sycl::malloc_device<float>(kD, Q());
        float* d_of = sycl::malloc_device<float>(kD, Q());
        float* d_blk = sycl::malloc_device<float>(kD, Q());
        int* d_slot = sycl::malloc_device<int>(1, Q());
        int* d_off = sycl::malloc_device<int>(1, Q());
        int* d_cnt = sycl::malloc_device<int>(1, Q());
        int* d_tidx = sycl::malloc_device<int>(1, Q());
        int zero = 0, one = 1;
        Q().memcpy(d_x, h_x.data(), kD * 4); Q().memcpy(d_res, h_res.data(), kD * 4);
        Q().memcpy(d_sw, h_sw.data(), kD * 4 * 4);
        Q().memcpy(d_hb, h_h.data(), 3 * kD * 4); Q().memcpy(d_hf, h_h.data(), 3 * kD * 4);
        Q().memcpy(d_slot, &zero, 4); Q().memcpy(d_off, &zero, 4); Q().memcpy(d_cnt, &one, 4); Q().memcpy(d_tidx, &zero, 4);
        Q().wait();

        k_sconv4_multi_sg16(d_x, d_sw, nullptr, d_hb, d_slot, d_off, d_cnt, d_tidx, d_yb, 1, kD, 0);
        k_add_sg16(d_res, d_yb, d_ob, kD);
        k_sconv4_add_m1_sg16(d_x, d_sw, d_hf, nullptr, d_slot, d_res, d_of, nullptr);
        Q().wait_and_throw();

        std::vector<float> ob(kD), of(kD);
        Q().memcpy(ob.data(), d_ob, kD * 4); Q().memcpy(of.data(), d_of, kD * 4);
        Q().wait();
        all_ok &= check_stats("Fused k_sconv4_add_m1 (residual add)", compare_arrays(of.data(), ob.data(), kD), 1e-6f, 1e-6f);

        // Block-boundary push mode
        Q().memcpy(d_hf, h_h.data(), 3 * kD * 4).wait();
        k_sconv4_add_m1_sg16(d_x, d_sw, d_hf, nullptr, d_slot, d_res, d_of, d_blk);
        Q().wait_and_throw();
        std::vector<float> yb(kD), blk(kD);
        Q().memcpy(yb.data(), d_yb, kD * 4); Q().memcpy(of.data(), d_of, kD * 4); Q().memcpy(blk.data(), d_blk, kD * 4);
        Q().wait();
        all_ok &= check_stats("Fused k_sconv4_add_m1 (push cur)    ", compare_arrays(of.data(), yb.data(), kD), 1e-6f, 1e-6f);
        all_ok &= check_stats("Fused k_sconv4_add_m1 (push blk)    ", compare_arrays(blk.data(), h_res.data(), kD), 1e-6f, 1e-6f);

        sycl::free(d_x, Q()); sycl::free(d_res, Q()); sycl::free(d_sw, Q());
        sycl::free(d_hb, Q()); sycl::free(d_hf, Q()); sycl::free(d_yb, Q());
        sycl::free(d_ob, Q()); sycl::free(d_of, Q()); sycl::free(d_blk, Q());
        sycl::free(d_slot, Q()); sycl::free(d_off, Q()); sycl::free(d_cnt, Q()); sycl::free(d_tidx, Q());
    }

    return all_ok;
}

bool test_head_screen_mx8_parity(std::mt19937& rng) {
    bool ok = true;
    std::printf("\n--- Test Exact Cauchy-Schwarz INT8 Head Screening MX8 Parity ---\n");

    const int K = kD;
    const float logit_cap = 30.0f;
    std::normal_distribution<float> w_dist(0.0f, 0.05f);
    std::normal_distribution<float> h_dist(0.0f, 1.0f);

    for (int V : {4096, 16384}) {
        const int N_total = V + 64;  // padded rows > vocab_unpadded (just like Inkling2!)
        const size_t w_bytes = (size_t)N_total * K + (size_t)N_total * (K >> 5);
        std::vector<uint8_t> h_W(w_bytes, 0);
        uint8_t* S_ptr = h_W.data() + (size_t)N_total * K;
        // Encode realistic Gaussian N(0, 0.05) unembed rows into MX8 (block-32 UE8M0 + E4M3)
        float blk_v[32];
        for (int r = 0; r < N_total; ++r) {
            for (int b = 0; b < (K >> 5); ++b) {
                float am = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    blk_v[j] = w_dist(rng);
                    am = std::max(am, std::fabs(blk_v[j]));
                }
                const float req = am / 448.0f;
                int e = (req > 0.0f) ? (int)std::ceil(std::log2(req)) + 127 : 115;
                e = std::clamp(e, 1, 254);
                S_ptr[(size_t)r * (K >> 5) + b] = (uint8_t)e;
                const float inv_sc = 1.0f / ue8m0_to_f32((uint32_t)e);
                for (int j = 0; j < 32; ++j) {
                    h_W[(size_t)r * K + b * 32 + j] = f32_to_e4m3(blk_v[j] * inv_sc);
                }
            }
        }

        uint8_t* d_W = sycl::malloc_device<uint8_t>(w_bytes, Q());
        float* d_logits = sycl::malloc_device<float>(V, Q());
        float* d_h = sycl::malloc_device<float>(K, Q());
        float* d_rv = sycl::malloc_device<float>(128, Q());
        int32_t* d_ri = sycl::malloc_device<int32_t>(128, Q());
        uint8_t* d_rf = sycl::malloc_device<uint8_t>(1, Q());
        float* d_sv = sycl::malloc_device<float>(128, Q());
        int32_t* d_si = sycl::malloc_device<int32_t>(128, Q());
        uint8_t* d_sf = sycl::malloc_device<uint8_t>(1, Q());
        int* d_sa = sycl::malloc_device<int>(1, Q());
        Q().memcpy(d_W, h_W.data(), w_bytes).wait();

        HeadScreenSycl hs;
        hs.ensure_index_mx8(d_W, V, N_total);

        bool vocab_ok = true;
        for (int step = 0; step < 3; ++step) {
            std::vector<float> h_h(K);
            for (auto& v : h_h) v = h_dist(rng);
            Q().memcpy(d_h, h_h.data(), K * sizeof(float)).wait();

            k_linear_mx8_sg16(d_W, V, K, d_h, d_logits, 1, N_total);
            k_softcap_sg16(d_logits, V, logit_cap);
            k_top128_rows_sg16(d_logits, V, 1, d_rv, d_ri, d_rf);
            Q().wait();

            std::vector<float> rv(128), sv(128);
            std::vector<int32_t> ri(128), si(128);
            uint8_t rf = 0, sf = 0;
            int sa = -1;
            Q().memcpy(rv.data(), d_rv, 128 * 4);
            Q().memcpy(ri.data(), d_ri, 128 * 4);
            Q().memcpy(&rf, d_rf, 1);
            Q().wait();

            if (!hs.screen_top128_mx8(d_W, N_total, d_h, logit_cap, V, d_sv, d_si, d_sf, d_sa)) {
                std::printf("  [FAIL] HeadScreen MX8 fell back on step %d\n", step);
                vocab_ok = false;
                break;
            }
            Q().memcpy(sv.data(), d_sv, 128 * 4);
            Q().memcpy(si.data(), d_si, 128 * 4);
            Q().memcpy(&sf, d_sf, 1);
            Q().memcpy(&sa, d_sa, 4);
            Q().wait();

            if (rf != sf || ri[0] != sa) vocab_ok = false;
            for (int j = 0; j < 128; ++j) {
                if (ri[j] != si[j] || sycl::bit_cast<uint32_t>(rv[j]) != sycl::bit_cast<uint32_t>(sv[j])) {
                    vocab_ok = false;
                    break;
                }
            }
        }
        std::printf("[%s] HeadScreenSycl MX8 bit-identical Top-128 vs Full MX8 Unembed (V=%d, mean_cands=%.1f)\n",
                    vocab_ok ? "PASS" : "FAIL", V, (double)hs.cand_sum / (double)std::max(1L, hs.calls));
        ok &= vocab_ok;

        sycl::free(d_W, Q()); sycl::free(d_logits, Q()); sycl::free(d_h, Q());
        sycl::free(d_rv, Q()); sycl::free(d_ri, Q()); sycl::free(d_rf, Q());
        sycl::free(d_sv, Q()); sycl::free(d_si, Q()); sycl::free(d_sf, Q()); sycl::free(d_sa, Q());
    }
    return ok;
}

}  // namespace

int main() {
    const auto dev = Q().get_device();
    std::printf("=== inkling2_kernels_parity on %s ===\n",
                dev.get_info<sycl::info::device::name>().c_str());

    std::mt19937 rng(20261128u);
    bool ok = true;

    ok &= test_audit_fixes_and_opts(rng);
    ok &= test_xmx_flash_attn_and_splitk_v2(rng);
    ok &= test_moe_sf4_dp4a_and_fused_tail(rng);
    ok &= test_fused_visit_ops(rng);
    ok &= test_head_screen_mx8_parity(rng);

    ok &= test_router_tail_skip(rng);
    ok &= test_head_screen_parity(rng);

    ok &= test_dense_q8row(rng);
    ok &= test_dense_mx8(rng);
    ok &= test_dense_sk_fmt<FMT_S2>("S2_K", rng);
    ok &= test_dense_sk_fmt<FMT_S3>("S3_K", rng);
    ok &= test_dense_sk_fmt<FMT_S4>("S4_K", rng);
    ok &= test_dense_sk_fmt<FMT_S5>("S5_K", rng);
    ok &= test_dense_sk_fmt<FMT_S6>("S6_K", rng);
    ok &= test_dense_sk_fmt<FMT_S8>("S8_K", rng);

    ok &= test_moe_format(FMT_SF4, "SF4", rng);
    ok &= test_moe_format(FMT_MX8, "MX8", rng);
    ok &= test_esimd_moe_prefill(FMT_SF4, "SF4", rng);
    ok &= test_esimd_moe_prefill(FMT_MX8, "MX8", rng);
    ok &= test_moe_format(FMT_S2,  "S2_K", rng);
    ok &= test_moe_format(FMT_S3,  "S3_K", rng);
    ok &= test_moe_format(FMT_S4,  "S4_K", rng);
    ok &= test_moe_format(FMT_S5,  "S5_K", rng);
    ok &= test_moe_format(FMT_S6,  "S6_K", rng);
    ok &= test_moe_format(FMT_S8,  "S8_K", rng);

    std::printf("\n=== inkling2_kernels_parity: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
