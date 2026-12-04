// ink_sy_codecs.h - Intel Arc SYCL SG16 Linear & MoE Kernels for Inkling-2-Mini (.strata v1.1)
// CRITICAL BATTLEMAGE B70 RULE: ZERO reqd_sub_group_size(8)! Every kernel strictly uses INK_REQD_SG16!
// Features:
//   - Deterministic dp4a (`sycl::ext::oneapi::dot_acc`) Q8_ROW linear + Q8_1 activation quantization
//   - Register-LUT SF4 (lossless NVFP4) + MX8 (lossless MXFP8) + S_K (S2_K..S8_K + paired 2-row w2 SB_0..SB_8)
//   - SG16 FP16 tiled GEMM + optional oneMKL XMX GEMM for prefill & c=32/64 batching
//   - GPU-side MoE binning (ink_sy_moe_plan) + fused w13 SITU(4.0, 25.0) + w2 + reduce8
// 100% MIT clean-room implementation.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define INK_SY_HAS_GRF_PROP 1
#else
#define INK_SY_HAS_GRF_PROP 0
#endif

#ifdef INK_SYCL_USE_ONEMKL
#include <oneapi/mkl/blas.hpp>
#endif

#include "ink_sy_common.h"

namespace ink_sycl {

// Opt-in Xe2 / Arc B580 kernel optimization flags (all OFF by default so default path stays byte-identical)
inline bool ink_sycl_moe_vec_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("STRATA_INK_SYCL_MOE_VEC");
        return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T');
    }();
    return enabled;
}

inline bool ink_sycl_moe_spec_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("STRATA_INK_SYCL_MOE_SPEC");
        return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T');
    }();
    return enabled;
}

inline int ink_layer_uniform_gu_fmt(const InkSyExpertDev* h_ed_layer, int n_experts) noexcept {
    if (!h_ed_layer || n_experts <= 0) return -1;
    const int f = (int)h_ed_layer[0].gu_code;
    for (int e = 1; e < n_experts; ++e) {
        if ((int)h_ed_layer[e].gu_code != f) return -1;
    }
    return f;
}

inline int ink_layer_uniform_dn_fmt(const InkSyExpertDev* h_ed_layer, int n_experts) noexcept {
    if (!h_ed_layer || n_experts <= 0) return -1;
    const int f = (int)h_ed_layer[0].dn_code;
    for (int e = 1; e < n_experts; ++e) {
        if ((int)h_ed_layer[e].dn_code != f) return -1;
    }
    return f;
}

inline int ink_sycl_kreg_mode() noexcept {
    static const int mode = []() {
        const char* e = std::getenv("STRATA_INK_SYCL_KREG");
        if (!e || !e[0]) return 1;
        const int v = std::atoi(e);
        if (v == 2 || v == 4) return v;
        return 1;
    }();
    return mode;
}

// -1 = unset (compiler default), 0 = force 128 GRF, 1 = force 256 GRF
inline int ink_sycl_256grf_mode() noexcept {
    static const int mode = []() {
        const char* e = std::getenv("STRATA_INK_SYCL_256GRF");
        if (!e || !e[0]) return -1;
        return (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T') ? 1 : 0;
    }();
    return mode;
}

// Opt-in L3 streaming cache hint for weight loads (ported from Qwen bf16_gemv.cpp / native_mmvq.cpp).
// Keeps single-use decode weights from evicting reusable activations & KV from Xe2 L3 cache.
inline bool ink_sycl_stream_l3_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("STRATA_INK_SYCL_STREAM_L3");
        return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T');
    }();
    return enabled;
}

#if defined(SYCL_EXT_INTEL_CACHE_CONTROLS) && defined(SYCL_EXT_ONEAPI_ANNOTATED_PTR)
template <bool STREAM_L3, typename T>
inline T ink_ld_weight(const T* ptr) {
    if constexpr (STREAM_L3) {
        namespace ext_oneapi = sycl::ext::oneapi::experimental;
        namespace ext_intel = sycl::ext::intel::experimental;
        ext_oneapi::annotated_ptr<const T, decltype(ext_oneapi::properties{
            ext_intel::read_hint<ext_intel::cache_control<ext_intel::cache_mode::streaming, ext_intel::cache_level::L3>>
        })> ap(ptr);
        return *ap;
    } else {
        return *ptr;
    }
}
#else
template <bool STREAM_L3, typename T>
inline T ink_ld_weight(const T* ptr) {
    (void)STREAM_L3;
    return *ptr;
}
#endif

#if INK_SY_HAS_GRF_PROP
template <unsigned int Grf, int Dims, typename KernelFn>
struct InkGrfFunctor {
    KernelFn fn;
    void operator()(sycl::nd_item<Dims> it) const { fn(it); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<Grf>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};
#endif

template <int Dims, typename KernelFn>
inline void ink_parallel_for_grf(sycl::queue& q, const sycl::nd_range<Dims>& r, int grf_mode, KernelFn fn) {
#if INK_SY_HAS_GRF_PROP
    if (grf_mode == 1) {
        q.parallel_for(r, InkGrfFunctor<256, Dims, KernelFn>{fn});
        return;
    }
    if (grf_mode == 0) {
        q.parallel_for(r, InkGrfFunctor<128, Dims, KernelFn>{fn});
        return;
    }
#else
    (void)grf_mode;
#endif
    q.parallel_for(r, [=](sycl::nd_item<Dims> it) INK_REQD_SG16 { fn(it); });
}

template <int Dims, typename KernelFn>
inline void ink_cgh_parallel_for_grf(sycl::handler& cgh, const sycl::nd_range<Dims>& r, int grf_mode, KernelFn fn) {
#if INK_SY_HAS_GRF_PROP
    if (grf_mode == 1) {
        cgh.parallel_for(r, InkGrfFunctor<256, Dims, KernelFn>{fn});
        return;
    }
    if (grf_mode == 0) {
        cgh.parallel_for(r, InkGrfFunctor<128, Dims, KernelFn>{fn});
        return;
    }
#else
    (void)grf_mode;
#endif
    cgh.parallel_for(r, [=](sycl::nd_item<Dims> it) INK_REQD_SG16 { fn(it); });
}

// Branchless bit-exact E2M1 (NVFP4) decoder: zero LUT array, zero register shuffle
inline float e2m1_fast(uint32_t nib) {
    const uint32_t m = nib & 7u;
    const uint32_t bits = (m < 2u) ? (m ? 0x3F000000u : 0u)
                                   : ((((m >> 1) + 126u) << 23) | ((m & 1u) << 22));
    return sycl::bit_cast<float>(bits | ((nib & 8u) << 28));
}

// Branchless bit-exact E4M3 (FP8) decoder: zero branches, zero LUT
inline float e4m3_to_f32_fast(uint32_t c) {
    const uint32_t mag = c & 0x7Fu;
    const uint32_t sign = (c & 0x80u) << 24;
    const float norm = sycl::bit_cast<float>((mag << 20) + (120u << 23));
    const float sub = sycl::bit_cast<float>(0x3C800000u | ((mag & 7u) << 20)) - (1.0f / 64.0f);
    const float v = (mag < 8u) ? sub : ((mag == 0x7Fu) ? 0.0f : norm);
    return sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(v) | sign);
}

template <int F>
inline void sk_q8_sy(const uint8_t* pl, int j, int* q) {
    if constexpr (F == FMT_S2) {
        const uint8_t b0 = pl[j >> 2], b1 = pl[(j >> 2) + 1];
        q[0] = b0 & 3; q[1] = (b0 >> 2) & 3; q[2] = (b0 >> 4) & 3; q[3] = (b0 >> 6) & 3;
        q[4] = b1 & 3; q[5] = (b1 >> 2) & 3; q[6] = (b1 >> 4) & 3; q[7] = (b1 >> 6) & 3;
    } else if constexpr (F == FMT_S3) {
        const uint8_t b0 = pl[j >> 2], b1 = pl[(j >> 2) + 1], h = pl[64 + (j >> 3)];
        q[0] = (b0 & 3) | (((h >> 0) & 1) << 2); q[1] = ((b0 >> 2) & 3) | (((h >> 1) & 1) << 2);
        q[2] = ((b0 >> 4) & 3) | (((h >> 2) & 1) << 2); q[3] = ((b0 >> 6) & 3) | (((h >> 3) & 1) << 2);
        q[4] = (b1 & 3) | (((h >> 4) & 1) << 2); q[5] = ((b1 >> 2) & 3) | (((h >> 5) & 1) << 2);
        q[6] = ((b1 >> 4) & 3) | (((h >> 6) & 1) << 2); q[7] = ((b1 >> 6) & 3) | (((h >> 7) & 1) << 2);
    } else if constexpr (F == FMT_S4) {
        const uint8_t b0 = pl[(j >> 1) + 0], b1 = pl[(j >> 1) + 1], b2 = pl[(j >> 1) + 2], b3 = pl[(j >> 1) + 3];
        q[0] = b0 & 15; q[1] = b0 >> 4; q[2] = b1 & 15; q[3] = b1 >> 4;
        q[4] = b2 & 15; q[5] = b2 >> 4; q[6] = b3 & 15; q[7] = b3 >> 4;
    } else if constexpr (F == FMT_S5) {
        const uint8_t b0 = pl[(j >> 1) + 0], b1 = pl[(j >> 1) + 1], b2 = pl[(j >> 1) + 2], b3 = pl[(j >> 1) + 3];
        const uint8_t h = pl[128 + (j >> 3)];
        q[0] = (b0 & 15) | (((h >> 0) & 1) << 4); q[1] = (b0 >> 4) | (((h >> 1) & 1) << 4);
        q[2] = (b1 & 15) | (((h >> 2) & 1) << 4); q[3] = (b1 >> 4) | (((h >> 3) & 1) << 4);
        q[4] = (b2 & 15) | (((h >> 4) & 1) << 4); q[5] = (b2 >> 4) | (((h >> 5) & 1) << 4);
        q[6] = (b3 & 15) | (((h >> 6) & 1) << 4); q[7] = (b3 >> 4) | (((h >> 7) & 1) << 4);
    } else if constexpr (F == FMT_S6) {
        const uint8_t b0 = pl[(j >> 1) + 0], b1 = pl[(j >> 1) + 1], b2 = pl[(j >> 1) + 2], b3 = pl[(j >> 1) + 3];
        const uint8_t h0 = pl[128 + (j >> 2)], h1 = pl[128 + (j >> 2) + 1];
        q[0] = (b0 & 15) | (((h0 >> 0) & 3) << 4); q[1] = (b0 >> 4) | (((h0 >> 2) & 3) << 4);
        q[2] = (b1 & 15) | (((h0 >> 4) & 3) << 4); q[3] = (b1 >> 4) | (((h0 >> 6) & 3) << 4);
        q[4] = (b2 & 15) | (((h1 >> 0) & 3) << 4); q[5] = (b2 >> 4) | (((h1 >> 2) & 3) << 4);
        q[6] = (b3 & 15) | (((h1 >> 4) & 3) << 4); q[7] = (b3 >> 4) | (((h1 >> 6) & 3) << 4);
    } else {
        const int8_t* qp = reinterpret_cast<const int8_t*>(pl + j);
        for (int i = 0; i < 8; ++i) q[i] = (int)qp[i];
    }
}

// ============================================================================
// 0B. Native Lossless Unsloth GGUF_RAW (code 20) SG16 Decoders (All 14 GGML Types)
//     Priority: Q4_K(12), Q5_K(13), Q6_K(14), Q8_0(8), IQ4_XS(23), IQ3_XXS(18)
//     Plus: IQ4_NL(20), Q4_0(2), Q3_K(11), Q2_K(10), MXFP4(39), BF16(30), F16(1), F32(0)
// ============================================================================
struct InkSyGgufExpertHeader {
    uint32_t magic;      // 0x47475546 ('GGUF')
    uint32_t gu_type;
    uint32_t dn_type;
    uint32_t flags;      // bit 0 = interleaved (2j=gate, 2j+1=up)
    float gate_scale;
    float up_scale;
    float dn_scale;
    uint32_t reserved;
};

inline size_t sy_gguf_row_bytes(uint32_t t, int K) {
    switch (t) {
        case 0:  return (size_t)K * 4u;
        case 1:  return (size_t)K * 2u;
        case 2:  return (size_t)(K >> 5) * 18u;
        case 8:  return (size_t)(K >> 5) * 34u;
        case 10: return (size_t)(K >> 8) * 84u;
        case 11: return (size_t)(K >> 8) * 110u;
        case 12: return (size_t)(K >> 8) * 144u;
        case 13: return (size_t)(K >> 8) * 176u;
        case 14: return (size_t)(K >> 8) * 210u;
        case 16: return (size_t)(K >> 8) * 66u;   // IQ2_XXS
        case 17: return (size_t)(K >> 8) * 74u;   // IQ2_XS
        case 18: return (size_t)(K >> 8) * 98u;   // IQ3_XXS
        case 19: return (size_t)(K >> 8) * 50u;   // IQ1_S
        case 20: return (size_t)(K >> 5) * 18u;   // IQ4_NL
        case 21: return (size_t)(K >> 8) * 110u;  // IQ3_S
        case 22: return (size_t)(K >> 8) * 82u;   // IQ2_S
        case 23: return (size_t)(K >> 8) * 136u;  // IQ4_XS
        case 30: return (size_t)K * 2u;
        case 39: return (size_t)(K >> 5) * 17u;
        case 42: return (size_t)(K >> 6) * 18u;   // Q2_0
        default: return 0u;
    }
}

inline uint32_t sy_ld32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

inline float sy_iq4_nl(uint32_t i) {
    constexpr float kLut[16] = {
        -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
           1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
    };
    return kLut[i & 15u];
}

inline uint8_t sy_iq3_xxs_sign(uint32_t i) {
    constexpr uint8_t kSigns[128] = {
          0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
        144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
        160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
         48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
        192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
         80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
         96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
        240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255
    };
    return kSigns[i & 127u];
}

inline uint32_t sy_iq3_xxs_grid(uint32_t i) {
    return iq_host_tables::kInkIq3XxsGrid[i & 255u];
}

inline int sy_gguf_q3k_scale(const uint8_t* sc, int is) {
    const uint32_t a0 = sy_ld32(sc + 0);
    const uint32_t a1 = sy_ld32(sc + 4);
    const uint32_t a2 = sy_ld32(sc + 8);
    constexpr uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
    const uint32_t u0 = (a0 & km2) | (((a2 >> 0) & km1) << 4);
    const uint32_t u1 = (a1 & km2) | (((a2 >> 2) & km1) << 4);
    const uint32_t u2 = ((a0 >> 4) & km2) | (((a2 >> 4) & km1) << 4);
    const uint32_t u3 = ((a1 >> 4) & km2) | (((a2 >> 6) & km1) << 4);
    const uint32_t w = (is < 4) ? u0 : (is < 8) ? u1 : (is < 12) ? u2 : u3;
    return (int)((w >> ((is & 3) * 8)) & 0xFFu) - 32;
}

inline void sy_gguf_decode_8(uint32_t t, const uint8_t* row, int col, float ext_sc, float* out,
                             const InkSyIqGridTable* iq_grids = nullptr) {
    if (t == 12u) {  // Q4_K (144 B / 256)
        const uint8_t* b = row + (size_t)(col >> 8) * 144u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const float dmin = h2f_bits(ld16(b + 2)) * ext_sc;
        const int j = col & 255, g = j >> 6, is_hi = (j >> 5) & 1, is = g * 2 + is_hi;
        const uint8_t* sc = b + 4;
        uint32_t s, m;
        if (is < 4) { s = sc[is] & 63u; m = sc[is + 4] & 63u; }
        else { s = (sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4); m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
        const float d1 = d * (float)s, m1 = dmin * (float)m;
        const uint8_t* qs = b + 16 + g * 32 + (j & 31);
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = is_hi ? (qs[i] >> 4) : (qs[i] & 0xFu);
            out[i] = d1 * (float)q - m1;
        }
    } else if (t == 13u) {  // Q5_K (176 B / 256)
        const uint8_t* b = row + (size_t)(col >> 8) * 176u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const float dmin = h2f_bits(ld16(b + 2)) * ext_sc;
        const int j = col & 255, g = j >> 6, is_hi = (j >> 5) & 1, is = g * 2 + is_hi;
        const uint8_t* sc = b + 4;
        uint32_t s, m;
        if (is < 4) { s = sc[is] & 63u; m = sc[is + 4] & 63u; }
        else { s = (sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4); m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
        const float d1 = d * (float)s, m1 = dmin * (float)m;
        const uint8_t* qh = b + 16 + (j & 31);
        const uint8_t* qs = b + 48 + g * 32 + (j & 31);
        const uint32_t hmask = 1u << is;
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = (is_hi ? (qs[i] >> 4) : (qs[i] & 0xFu)) | ((qh[i] & hmask) ? 16u : 0u);
            out[i] = d1 * (float)q - m1;
        }
    } else if (t == 14u) {  // Q6_K (210 B / 256)
        const uint8_t* b = row + (size_t)(col >> 8) * 210u;
        const float d = h2f_bits(ld16(b + 208)) * ext_sc;
        const int j = col & 255, h = j >> 7, q4 = (j >> 5) & 3, l0 = j & 31;
        const uint8_t* ql = b + h * 64 + ((q4 & 1) ? 32 : 0) + l0;
        const uint8_t* qh = b + 128 + h * 32 + l0;
        const float sc = d * (float)((int8_t)b[192 + h * 8 + q4 * 2 + (l0 >> 4)]);
        const int sh_ql = (q4 >= 2) ? 4 : 0;
        const int sh_qh = q4 * 2;
        for (int i = 0; i < 8; ++i) {
            const int q = (int)(((ql[i] >> sh_ql) & 0xFu) | (((qh[i] >> sh_qh) & 3u) << 4)) - 32;
            out[i] = sc * (float)q;
        }
    } else if (t == 8u) {  // Q8_0 (34 B / 32)
        const uint8_t* b = row + (size_t)(col >> 5) * 34u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2 + (col & 31));
        for (int i = 0; i < 8; ++i) out[i] = d * (float)qs[i];
    } else if (t == 23u) {  // IQ4_XS (136 B / 256)
        const uint8_t* b = row + (size_t)(col >> 8) * 136u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const uint16_t sh = ld16(b + 2);
        const int j = col & 255, ib = j >> 5, l = j & 31;
        const int ls = (int)(((b[4 + (ib >> 1)] >> ((ib & 1) * 4)) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const float dl = d * (float)ls;
        const uint8_t* qs = b + 8 + ib * 16 + (l & 15);
        const int is_hi = (l >= 16);
        for (int i = 0; i < 8; ++i) {
            out[i] = dl * sy_iq4_nl(is_hi ? (qs[i] >> 4) : (qs[i] & 0xFu));
        }
    } else if (t == 18u) {  // IQ3_XXS (98 B / 256) — uses true strata-quant-common.h iq3xxs_grid!
        const uint8_t* b = row + (size_t)(col >> 8) * 98u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j = col & 255, ib = j >> 5, l = (j & 31) >> 3;
        const uint32_t aux = sy_ld32(b + 66 + ib * 4);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint8_t signs = iq_grids ? iq_grids->ksigns_iq2[(aux >> (7 * l)) & 127u]
                                       : sy_iq3_xxs_sign((aux >> (7 * l)) & 127u);
        const uint32_t g0 = iq_grids ? iq_grids->iq3xxs_grid[b[2 + ib * 8 + l * 2 + 0]]
                                     : sy_iq3_xxs_grid(b[2 + ib * 8 + l * 2 + 0]);
        const uint32_t g1 = iq_grids ? iq_grids->iq3xxs_grid[b[2 + ib * 8 + l * 2 + 1]]
                                     : sy_iq3_xxs_grid(b[2 + ib * 8 + l * 2 + 1]);
        for (int i = 0; i < 4; ++i) {
            const float v0 = (float)((g0 >> (i * 8)) & 0xFFu) * db;
            const float v1 = (float)((g1 >> (i * 8)) & 0xFFu) * db;
            out[i]     = (signs & (1u << i)) ? -v0 : v0;
            out[i + 4] = (signs & (1u << (i + 4))) ? -v1 : v1;
        }
    } else if (t == 16u) {  // IQ2_XXS (66 B / 256, GSQ-RCO)
        const uint8_t* b = row + (size_t)(col >> 8) * 66u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j = col & 255, sub = j >> 5, l4 = (j & 31) >> 3;
        const uint8_t* q = b + 2 + sub * 8;
        const uint32_t gi = sy_ld32(q);
        const uint32_t sw = sy_ld32(q + 4);
        const float dl = d * (0.5f + (float)(sw >> 28)) * 0.25f;
        const uint8_t sg = iq_grids ? iq_grids->ksigns_iq2[(sw >> (7 * l4)) & 127u] : 0u;
        const uint64_t g = iq_grids ? iq_grids->iq2xxs_grid[(gi >> (8 * l4)) & 0xFFu] : 0ull;
        for (int i = 0; i < 8; ++i) {
            const float v = (float)((g >> (i * 8)) & 0xFFu) * dl;
            out[i] = (sg & (1u << i)) ? -v : v;
        }
    } else if (t == 17u) {  // IQ2_XS (74 B / 256, GSQ-RCO)
        const uint8_t* b = row + (size_t)(col >> 8) * 74u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j = col & 255, sub = j >> 5, l4 = (j & 31) >> 3;
        const uint16_t qv = ld16(b + 2 + sub * 8 + l4 * 2);
        const uint8_t sc = b[66 + sub];
        const float dl = d * (0.5f + (float)((sc >> (4 * (l4 >> 1))) & 0xFu)) * 0.25f;
        const uint8_t sg = iq_grids ? iq_grids->ksigns_iq2[qv >> 9] : 0u;
        const uint64_t g = iq_grids ? iq_grids->iq2xs_grid[qv & 511u] : 0ull;
        for (int i = 0; i < 8; ++i) {
            const float v = (float)((g >> (i * 8)) & 0xFFu) * dl;
            out[i] = (sg & (1u << i)) ? -v : v;
        }
    } else if (t == 22u) {  // IQ2_S (82 B / 256, GSQ-RCO)
        const uint8_t* b = row + (size_t)(col >> 8) * 82u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j = col & 255, sub = j >> 5, l4 = (j & 31) >> 3;
        const uint8_t qh = b[66 + sub];
        const uint8_t sc = b[74 + sub];
        const uint32_t gi = (uint32_t)b[2 + sub * 4 + l4] | (((uint32_t)qh << (8 - 2 * l4)) & 0x300u);
        const uint8_t sg = b[34 + sub * 4 + l4];  // raw 8-bit sign mask
        const float dl = d * (0.5f + (float)((sc >> (4 * (l4 >> 1))) & 0xFu)) * 0.25f;
        const uint64_t g = iq_grids ? iq_grids->iq2s_grid[gi] : 0ull;
        for (int i = 0; i < 8; ++i) {
            const float v = (float)((g >> (i * 8)) & 0xFFu) * dl;
            out[i] = (sg & (1u << i)) ? -v : v;
        }
    } else if (t == 21u) {  // IQ3_S (110 B / 256, GSQ-RCO)
        const uint8_t* b = row + (size_t)(col >> 8) * 110u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j = col & 255, sub = j >> 5, l4 = (j & 31) >> 3;
        const uint8_t qh = b[66 + sub];
        const uint8_t* qs = b + 2 + sub * 8;
        const uint32_t i1 = (uint32_t)qs[2 * l4]     | (((uint32_t)qh << (8 - 2 * l4)) & 256u);
        const uint32_t i2 = (uint32_t)qs[2 * l4 + 1] | (((uint32_t)qh << (7 - 2 * l4)) & 256u);
        const uint8_t sg = b[74 + sub * 4 + l4];  // raw 8-bit sign mask
        const uint8_t scb = b[106 + (sub >> 1)];
        const float dl = d * (float)(1 + 2 * (int)((scb >> (4 * (sub & 1))) & 0xFu));
        const uint32_t w0 = iq_grids ? iq_grids->iq3s_grid[i1] : 0u;
        const uint32_t w1 = iq_grids ? iq_grids->iq3s_grid[i2] : 0u;
        for (int i = 0; i < 4; ++i) {
            const float v0 = (float)((w0 >> (i * 8)) & 0xFFu) * dl;
            const float v1 = (float)((w1 >> (i * 8)) & 0xFFu) * dl;
            out[i]     = (sg & (1u << i)) ? -v0 : v0;
            out[i + 4] = (sg & (1u << (i + 4))) ? -v1 : v1;
        }
    } else if (t == 19u) {  // IQ1_S (50 B / 256, GSQ-RCO)
        const uint8_t* b = row + (size_t)(col >> 8) * 50u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j = col & 255, sub = j >> 5, l4 = (j & 31) >> 3;
        const uint16_t qh = ld16(b + 34 + sub * 2);
        const float dl = d * (float)(2 * (int)((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t gi = (uint32_t)b[2 + sub * 4 + l4] | (((uint32_t)(qh >> (3 * l4)) & 7u) << 8);
        const uint64_t g = iq_grids ? iq_grids->iq1s_grid[gi] : 0ull;
        for (int i = 0; i < 8; ++i) {
            const int8_t qv = (int8_t)((g >> (i * 8)) & 0xFFu);
            out[i] = dl * ((float)qv + delta);
        }
    } else if (t == 42u) {  // Q2_0 (18 B / 64, GSQ-RCO)
        const uint8_t* b = row + (size_t)(col >> 6) * 18u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j0 = col & 63;
        for (int i = 0; i < 8; ++i) {
            const int jj = j0 + i;
            const int q = (int)((b[2 + (jj >> 2)] >> ((jj & 3) * 2)) & 3u) - 1;
            out[i] = d * (float)q;
        }
    } else if (t == 20u) {  // IQ4_NL (18 B / 32)
        const uint8_t* b = row + (size_t)(col >> 5) * 18u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int l = col & 31, is_hi = (l >= 16);
        const uint8_t* qs = b + 2 + (l & 15);
        for (int i = 0; i < 8; ++i) out[i] = d * sy_iq4_nl(is_hi ? (qs[i] >> 4) : (qs[i] & 0xFu));
    } else if (t == 2u) {  // Q4_0 (18 B / 32)
        const uint8_t* b = row + (size_t)(col >> 5) * 18u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int l = col & 31, is_hi = (l >= 16);
        const uint8_t* qs = b + 2 + (l & 15);
        for (int i = 0; i < 8; ++i) {
            const int q = (int)(is_hi ? (qs[i] >> 4) : (qs[i] & 0xFu)) - 8;
            out[i] = d * (float)q;
        }
    } else if (t == 11u) {  // Q3_K (110 B / 256)
        const uint8_t* b = row + (size_t)(col >> 8) * 110u;
        const float d_all = h2f_bits(ld16(b + 108)) * ext_sc;
        const int j = col & 255, h = j >> 7, q4 = (j >> 5) & 3, l0 = j & 31;
        const float dl = d_all * (float)sy_gguf_q3k_scale(b + 96, h * 8 + q4 * 2 + (l0 >> 4));
        const uint8_t* qs = b + 32 + h * 32 + l0;
        const uint8_t* hm = b + l0;
        const int shift = q4 * 2;
        const uint32_t mbit = 1u << (h * 4 + q4);
        for (int i = 0; i < 8; ++i) {
            const int q = (int)((qs[i] >> shift) & 3u) - ((hm[i] & mbit) ? 0 : 4);
            out[i] = dl * (float)q;
        }
    } else if (t == 10u) {  // Q2_K (84 B / 256)
        const uint8_t* b = row + (size_t)(col >> 8) * 84u;
        const float d = h2f_bits(ld16(b + 80)) * ext_sc;
        const float dmin = h2f_bits(ld16(b + 82)) * ext_sc;
        const int j = col & 255, h = j >> 7, q4 = (j >> 5) & 3, l0 = j & 31;
        const uint8_t scb = b[h * 8 + q4 * 2 + (l0 >> 4)];
        const float dl = d * (float)(scb & 0xFu), ml = dmin * (float)(scb >> 4);
        const uint8_t* qs = b + 16 + h * 32 + l0;
        const int shift = q4 * 2;
        for (int i = 0; i < 8; ++i) out[i] = dl * (float)((qs[i] >> shift) & 3u) - ml;
    } else if (t == 39u) {  // MXFP4 (17 B / 32)
        const uint8_t* b = row + (size_t)(col >> 5) * 17u;
        const float d = ue8m0_to_f32(b[0]) * 2.0f * ext_sc;
        const int l = col & 31, is_hi = (l >= 16);
        const uint8_t* qs = b + 1 + (l & 15);
        for (int i = 0; i < 8; ++i) out[i] = d * e2m1_lut(is_hi ? (qs[i] >> 4) : (qs[i] & 0xFu));
    } else if (t == 30u) {  // BF16
        const uint8_t* p = row + (size_t)col * 2u;
        for (int i = 0; i < 8; ++i) out[i] = bf16_to_f32(ld16(p + i * 2)) * ext_sc;
    } else if (t == 1u) {   // F16
        const uint8_t* p = row + (size_t)col * 2u;
        for (int i = 0; i < 8; ++i) out[i] = h2f_bits(ld16(p + i * 2)) * ext_sc;
    } else {                // F32
        const float* p = reinterpret_cast<const float*>(row) + col;
        for (int i = 0; i < 8; ++i) out[i] = p[i] * ext_sc;
    }
}

// ============================================================================
// 1. Dense Trunk & DSpark Linear Kernels (SG16: BF16, Q8_ROW w/ dp4a, F32, S_K)
// ============================================================================

// BF16 SG16 GEMV (16 SGs = 256 threads/WG -> 16 rows/WG)
inline void k_linear_bf16_sg16(const uint16_t* W, int N, int K, const float* X, float* Y, int M) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    Q().parallel_for(NR((N + 15) / 16, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int sg = (int)it.get_local_id(0) >> 4;
        const int lane = (int)it.get_local_id(0) & 15;
        const int row = (int)it.get_group(0) * 16 + sg;
        if (row >= N) return;
        const uint16_t* wp = W + (size_t)row * K;
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mm = sycl::min(4, M - m0);
            float a[4] = {0, 0, 0, 0};
            for (int k = lane * 4; k < K; k += 64) {
                if (k + 4 <= K) {
                    const float w0 = bf16_to_f32(wp[k + 0]), w1 = bf16_to_f32(wp[k + 1]);
                    const float w2 = bf16_to_f32(wp[k + 2]), w3 = bf16_to_f32(wp[k + 3]);
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = X + (size_t)(m0 + i) * K + k;
                        a[i] += w0 * xp[0] + w1 * xp[1] + w2 * xp[2] + w3 * xp[3];
                    }
                } else {
                    for (int j = 0; k + j < K; ++j) {
                        const float wj = bf16_to_f32(wp[k + j]);
                        for (int i = 0; i < mm; ++i) a[i] += wj * X[(size_t)(m0 + i) * K + k + j];
                    }
                }
            }
            for (int i = 0; i < mm; ++i) {
                const float v = sg_sum(it, a[i]);
                if (lane == 0) Y[(size_t)(m0 + i) * N + row] = v;
            }
        }
    });
}

// BF16 SG16 Tiled GEMM for M >= 16 (BM=32, BN=64, BK=16, 128 threads = 8 SG16)
inline void k_gemm_bf16_sg16(const uint16_t* W, int N, int K, const float* X, float* Y, int M) {
    const int nbm = (M + 31) / 32, nbn = (N + 63) / 64;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sA(32 * 17, h);
        sycl::local_accessor<float, 1> sB(64 * 17, h);
        h.parallel_for(NR((size_t)nbm * nbn, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int gid = (int)it.get_group(0);
            const int bn = gid % nbn, bm = gid / nbn;
            const int tid = (int)it.get_local_id(0);
            const int tm = (tid >> 4) * 4, tn = (tid & 15) * 4;
            float c[4][4] = {};
            for (int k0 = 0; k0 < K; k0 += 16) {
                for (int idx = tid; idx < 32 * 16; idx += 128) {
                    const int r = idx >> 4, k = idx & 15, gm = bm * 32 + r;
                    sA[r * 17 + k] = (gm < M && k0 + k < K) ? X[(size_t)gm * K + k0 + k] : 0.f;
                }
                for (int idx = tid; idx < 64 * 16; idx += 128) {
                    const int r = idx >> 4, k = idx & 15, gn = bn * 64 + r;
                    sB[r * 17 + k] = (gn < N && k0 + k < K) ? bf16_to_f32(W[(size_t)gn * K + k0 + k]) : 0.f;
                }
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float a0 = sA[(tm + 0) * 17 + k], a1 = sA[(tm + 1) * 17 + k];
                    const float a2 = sA[(tm + 2) * 17 + k], a3 = sA[(tm + 3) * 17 + k];
                    const float b0 = sB[(tn + 0) * 17 + k], b1 = sB[(tn + 1) * 17 + k];
                    const float b2 = sB[(tn + 2) * 17 + k], b3 = sB[(tn + 3) * 17 + k];
                    c[0][0] += a0 * b0; c[0][1] += a0 * b1; c[0][2] += a0 * b2; c[0][3] += a0 * b3;
                    c[1][0] += a1 * b0; c[1][1] += a1 * b1; c[1][2] += a1 * b2; c[1][3] += a1 * b3;
                    c[2][0] += a2 * b0; c[2][1] += a2 * b1; c[2][2] += a2 * b2; c[2][3] += a2 * b3;
                    c[3][0] += a3 * b0; c[3][1] += a3 * b1; c[3][2] += a3 * b2; c[3][3] += a3 * b3;
                }
                sycl::group_barrier(it.get_group());
            }
            for (int r = 0; r < 4; ++r) {
                const int gm = bm * 32 + tm + r;
                if (gm < M) {
                    for (int j = 0; j < 4; ++j) {
                        const int gn = bn * 64 + tn + j;
                        if (gn < N) Y[(size_t)gm * N + gn] = c[r][j];
                    }
                }
            }
        });
    });
}

// Quantize X [M, K] -> Q8_ROW [M*K int8] + [M float scales] for deterministic dp4a dot_acc!
inline void k_quantize_x_q8_sg16(const float* X, int M, int K, int8_t* xq, float* xsc) {
    Q().parallel_for(NR(M, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        float* sh = lmem<float, 16>(it);
        const int m = (int)it.get_group(0), tid = (int)it.get_local_id(0);
        const float* xp = X + (size_t)m * K;
        float amax = 0.0f;
        for (int k = tid; k < K; k += 256) amax = sycl::fmax(amax, sycl::fabs(xp[k]));
        auto sg = it.get_sub_group();
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        const int w = (int)sg.get_group_linear_id(), l = (int)sg.get_local_linear_id();
        sycl::group_barrier(it.get_group());
        if (l == 0) sh[w] = amax;
        sycl::group_barrier(it.get_group());
        float gmax = (l < 16) ? sh[l] : 0.0f;
        gmax = sycl::reduce_over_group(sg, gmax, sycl::maximum<float>());
        const float d = gmax * (1.0f / 127.0f);
        const float inv = gmax > 0.0f ? (127.0f / gmax) : 0.0f;
        if (tid == 0) xsc[m] = d;
        int8_t* dst = xq + (size_t)m * K;
        for (int k = tid; k < K; k += 256) dst[k] = (int8_t)sycl::clamp((int)sycl::rint(xp[k] * inv), -127, 127);
    });
}

// Opt-in multi-row (KREG=1|2|4) + 16B int4 LSC Q8_ROW SG16 dp4a GEMV (bit-exact to default)
// Includes M==1 decode specialization (zero dynamic-index IGC spills) and optional L3 streaming hint.
template <int R, bool STREAM_L3 = false>
inline void k_linear_q8row_dp4a_kreg_impl(const uint8_t* W, int N, int K, const int8_t* xq, const float* xsc,
                                          float* Y, int M, int N_total, int grf_mode) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int n_scales = (N_total > 0) ? N_total : N;
    const float* scales = reinterpret_cast<const float*>(W);
    const int32_t* qw4 = reinterpret_cast<const int32_t*>(W + (size_t)n_scales * 4);
    const int32_t* xq4 = reinterpret_cast<const int32_t*>(xq);
    const int K4 = K >> 2;
    const int n_groups = (N + 16 * R - 1) / (16 * R);
    // Must check 16B pointer alignment on BOTH qw4 and xq4 (e.g. V_un=200058 has n_scales%4==2 -> 8B aligned!)
    const bool vec16 = ((K4 & 3) == 0) && (((uintptr_t)qw4 & 15u) == 0u) && (((uintptr_t)xq4 & 15u) == 0u);
    if (M == 1) {
        ink_parallel_for_grf(Q(), NR((size_t)n_groups, 256), grf_mode, [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int sg = (int)it.get_local_id(0) >> 4, lane = (int)it.get_local_id(0) & 15;
            const int row0 = ((int)it.get_group(0) * 16 + sg) * R;
            if (row0 >= N) return;
            const int nr = sycl::min(R, N - row0);
            float wsc[R];
            const int32_t* wp[R];
            int32_t acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < nr) ? (row0 + r) : (N - 1);
                wsc[r] = scales[rr];
                wp[r] = qw4 + (size_t)rr * K4;
                acc[r] = 0;
            }
            if (vec16) {
                const int K16 = K4 >> 2;
                for (int k16 = lane; k16 < K16; k16 += 16) {
                    const sycl::int4 xv = *reinterpret_cast<const sycl::int4*>(xq4 + (k16 << 2));
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const sycl::int4 wv = ink_ld_weight<STREAM_L3>(
                            reinterpret_cast<const sycl::int4*>(wp[r] + (k16 << 2)));
                        int32_t a = acc[r];
                        a = dp4a_s8(wv.x(), xv.x(), a);
                        a = dp4a_s8(wv.y(), xv.y(), a);
                        a = dp4a_s8(wv.z(), xv.z(), a);
                        a = dp4a_s8(wv.w(), xv.w(), a);
                        acc[r] = a;
                    }
                }
            } else {
                for (int k = lane; k < K4; k += 16) {
                    const int32_t xv = xq4[k];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r] = dp4a_s8(ink_ld_weight<STREAM_L3>(wp[r] + k), xv, acc[r]);
                    }
                }
            }
            auto subg = it.get_sub_group();
            const float xs = xsc[0];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int32_t s = sycl::reduce_over_group(subg, acc[r], sycl::plus<int32_t>());
                if (lane == 0 && r < nr) Y[row0 + r] = (float)s * (wsc[r] * xs);
            }
        });
        return;
    }
    ink_parallel_for_grf(Q(), NR((size_t)n_groups, 256), grf_mode, [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int sg = (int)it.get_local_id(0) >> 4, lane = (int)it.get_local_id(0) & 15;
        const int row0 = ((int)it.get_group(0) * 16 + sg) * R;
        if (row0 >= N) return;
        const int nr = sycl::min(R, N - row0);
        float wsc[R];
        const int32_t* wp[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (r < nr) ? (row0 + r) : (N - 1);
            wsc[r] = scales[rr];
            wp[r] = qw4 + (size_t)rr * K4;
        }
        auto subg = it.get_sub_group();
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mm = sycl::min(4, M - m0);
            int32_t acc[R][4];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[r][i] = 0;

            if (vec16) {
                const int K16 = K4 >> 2;
                for (int k16 = lane; k16 < K16; k16 += 16) {
                    sycl::int4 wv[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        wv[r] = ink_ld_weight<STREAM_L3>(reinterpret_cast<const sycl::int4*>(wp[r] + (k16 << 2)));
                    }
                    for (int i = 0; i < mm; ++i) {
                        const sycl::int4 xv = *reinterpret_cast<const sycl::int4*>(xq4 + (size_t)(m0 + i) * K4 + (k16 << 2));
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            int32_t a = acc[r][i];
                            a = dp4a_s8(wv[r].x(), xv.x(), a);
                            a = dp4a_s8(wv[r].y(), xv.y(), a);
                            a = dp4a_s8(wv[r].z(), xv.z(), a);
                            a = dp4a_s8(wv[r].w(), xv.w(), a);
                            acc[r][i] = a;
                        }
                    }
                }
            } else {
                for (int k = lane; k < K4; k += 16) {
                    int32_t wv[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) wv[r] = ink_ld_weight<STREAM_L3>(wp[r] + k);
                    for (int i = 0; i < mm; ++i) {
                        const int32_t xv = xq4[(size_t)(m0 + i) * K4 + k];
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[r][i] = dp4a_s8(wv[r], xv, acc[r][i]);
                    }
                }
            }
            for (int i = 0; i < mm; ++i) {
                const float xs = xsc[m0 + i];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int32_t s = sycl::reduce_over_group(subg, acc[r][i], sycl::plus<int32_t>());
                    if (lane == 0 && r < nr) Y[(size_t)(m0 + i) * N + row0 + r] = (float)s * (wsc[r] * xs);
                }
            }
        }
    });
}

template <int R>
inline void k_linear_q8row_dp4a_kreg_sg16(const uint8_t* W, int N, int K, const int8_t* xq, const float* xsc,
                                          float* Y, int M, int N_total, int grf_mode) {
    if (ink_sycl_stream_l3_enabled()) {
        k_linear_q8row_dp4a_kreg_impl<R, true>(W, N, K, xq, xsc, Y, M, N_total, grf_mode);
    } else {
        k_linear_q8row_dp4a_kreg_impl<R, false>(W, N, K, xq, xsc, Y, M, N_total, grf_mode);
    }
}

// Q8_ROW SG16 dp4a GEMV (deterministic dot_acc on int8x4!)
inline void k_linear_q8row_dp4a_sg16(const uint8_t* W, int N, int K, const int8_t* xq, const float* xsc, float* Y, int M, int N_total = -1) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int kreg = ink_sycl_kreg_mode();
    const int grf = ink_sycl_256grf_mode();
    const bool stream_l3 = ink_sycl_stream_l3_enabled();
    if (kreg == 4) { k_linear_q8row_dp4a_kreg_sg16<4>(W, N, K, xq, xsc, Y, M, N_total, grf); return; }
    if (kreg == 2) { k_linear_q8row_dp4a_kreg_sg16<2>(W, N, K, xq, xsc, Y, M, N_total, grf); return; }
    if (grf >= 0 || stream_l3) { k_linear_q8row_dp4a_kreg_sg16<1>(W, N, K, xq, xsc, Y, M, N_total, grf); return; }
    const int n_scales = (N_total > 0) ? N_total : N;
    const float* scales = reinterpret_cast<const float*>(W);
    const int32_t* qw4 = reinterpret_cast<const int32_t*>(W + (size_t)n_scales * 4);
    const int32_t* xq4 = reinterpret_cast<const int32_t*>(xq);
    const int K4 = K >> 2;
    Q().parallel_for(NR((N + 15) / 16, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int sg = (int)it.get_local_id(0) >> 4, lane = (int)it.get_local_id(0) & 15;
        const int row = (int)it.get_group(0) * 16 + sg;
        if (row >= N) return;
        const float wsc = scales[row];
        const int32_t* wp = qw4 + (size_t)row * K4;
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mm = sycl::min(4, M - m0);
            int32_t acc[4] = {0, 0, 0, 0};
            for (int k = lane; k < K4; k += 16) {
                const int32_t wv = wp[k];
                for (int i = 0; i < mm; ++i) {
                    acc[i] = dp4a_s8(wv, xq4[(size_t)(m0 + i) * K4 + k], acc[i]);
                }
            }
            for (int i = 0; i < mm; ++i) {
                const int32_t s = sycl::reduce_over_group(it.get_sub_group(), acc[i], sycl::plus<int32_t>());
                if (lane == 0) Y[(size_t)(m0 + i) * N + row] = (float)s * (wsc * xsc[m0 + i]);
            }
        }
    });
}

// Q8_ROW SG16 exact FP32-act fallback & tiled GEMM for M >= 16
inline void k_gemm_q8row_sg16(const uint8_t* W, int N, int K, const float* X, float* Y, int M, int N_total = -1) {
    const int nbm = (M + 31) / 32, nbn = (N + 63) / 64;
    const int n_scales = (N_total > 0) ? N_total : N;
    const float* scales = reinterpret_cast<const float*>(W);
    const int8_t* qw = reinterpret_cast<const int8_t*>(W + (size_t)n_scales * 4);
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sA(32 * 17, h);
        sycl::local_accessor<float, 1> sB(64 * 17, h);
        h.parallel_for(NR((size_t)nbm * nbn, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int gid = (int)it.get_group(0), bn = gid % nbn, bm = gid / nbn, tid = (int)it.get_local_id(0);
            const int tm = (tid >> 4) * 4, tn = (tid & 15) * 4;
            float c[4][4] = {};
            for (int k0 = 0; k0 < K; k0 += 16) {
                for (int idx = tid; idx < 32 * 16; idx += 128) {
                    const int r = idx >> 4, k = idx & 15, gm = bm * 32 + r;
                    sA[r * 17 + k] = (gm < M && k0 + k < K) ? X[(size_t)gm * K + k0 + k] : 0.f;
                }
                for (int idx = tid; idx < 64 * 16; idx += 128) {
                    const int r = idx >> 4, k = idx & 15, gn = bn * 64 + r;
                    sB[r * 17 + k] = (gn < N && k0 + k < K) ? (float)qw[(size_t)gn * K + k0 + k] : 0.f;
                }
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float a0 = sA[(tm + 0) * 17 + k], a1 = sA[(tm + 1) * 17 + k];
                    const float a2 = sA[(tm + 2) * 17 + k], a3 = sA[(tm + 3) * 17 + k];
                    const float b0 = sB[(tn + 0) * 17 + k], b1 = sB[(tn + 1) * 17 + k];
                    const float b2 = sB[(tn + 2) * 17 + k], b3 = sB[(tn + 3) * 17 + k];
                    c[0][0] += a0 * b0; c[0][1] += a0 * b1; c[0][2] += a0 * b2; c[0][3] += a0 * b3;
                    c[1][0] += a1 * b0; c[1][1] += a1 * b1; c[1][2] += a1 * b2; c[1][3] += a1 * b3;
                    c[2][0] += a2 * b0; c[2][1] += a2 * b1; c[2][2] += a2 * b2; c[2][3] += a2 * b3;
                    c[3][0] += a3 * b0; c[3][1] += a3 * b1; c[3][2] += a3 * b2; c[3][3] += a3 * b3;
                }
                sycl::group_barrier(it.get_group());
            }
            for (int r = 0; r < 4; ++r) {
                const int gm = bm * 32 + tm + r;
                if (gm < M) {
                    for (int j = 0; j < 4; ++j) {
                        const int gn = bn * 64 + tn + j;
                        if (gn < N) Y[(size_t)gm * N + gn] = c[r][j] * scales[gn];
                    }
                }
            }
        });
    });
}

// One output row of an F32 linear by one sub-group (16 lanes, lane l sums the products of k = l, l + 16, ... in ascending k, then sg_sum). The loads of U
// consecutive products of a lane are issued together before the U multiply-adds, which run in the same order as before, so the value is bit for bit
// the one of the plain loop; what changes is that a row no longer waits for one memory round trip per product.
template <int U>
inline void f32_row_dot_sg16(const sycl::nd_item<1>& it, const float* wp, const float* X, float* Y, int N, int K, int M, int row, int lane) {
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mm = sycl::min(4, M - m0);
        float a[4] = {0, 0, 0, 0};
        for (int k0 = lane; k0 < K; k0 += 16 * U) {
            float w[U], x[4][U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int k = k0 + 16 * u;
                if (k < K) {
                    w[u] = wp[k];
                    for (int i = 0; i < mm; ++i) x[i][u] = X[(size_t)(m0 + i) * K + k];
                }
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int k = k0 + 16 * u;
                if (k < K) {
                    for (int i = 0; i < mm; ++i) a[i] += w[u] * x[i][u];
                }
            }
        }
        for (int i = 0; i < mm; ++i) {
            const float v = sg_sum(it, a[i]);
            if (lane == 0) Y[(size_t)(m0 + i) * N + row] = v;
        }
    }
}

// Three independent F32 linears of the same shape in one launch (the attn / k / v loop controllers of a visit): 3 * N work-groups instead of three
// launches of N.
inline void k_linear_f32x3_sg16(const float* W0, const float* W1, const float* W2, int N, int K,
                                const float* X0, const float* X1, const float* X2, float* Y0, float* Y1, float* Y2, int M) {
    Q().parallel_for(NR((size_t)N * 3, 16), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int g = (int)it.get_group(0), lane = (int)it.get_local_id(0);
        const int mat = g / N, row = g % N;
        const float* W = (mat == 0) ? W0 : (mat == 1 ? W1 : W2);
        const float* X = (mat == 0) ? X0 : (mat == 1 ? X1 : X2);
        float* Y = (mat == 0) ? Y0 : (mat == 1 ? Y1 : Y2);
        f32_row_dot_sg16<8>(it, W + (size_t)row * K, X, Y, N, K, M, row, lane);
    });
}

// F32 SG16 Linear (exact FP32 for routers, controllers, dynamic sconv weight_proj, attn_sink_proj)
inline void k_linear_f32_sg16(const float* W, int N, int K, const float* X, float* Y, int M) {
    if (N <= 1024) {
        // Few rows (the loop controllers, the router, the dynamic conv taps): one sub-group per row and one row per work-group, so the rows
        // spread over the whole GPU instead of N/16 work-groups; the arithmetic of a row is the code below, bit for bit.
        Q().parallel_for(NR((size_t)N, 16), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int row = (int)it.get_group(0), lane = (int)it.get_local_id(0);
            f32_row_dot_sg16<8>(it, W + (size_t)row * K, X, Y, N, K, M, row, lane);
        });
        return;
    }
    Q().parallel_for(NR((N + 15) / 16, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int sg = (int)it.get_local_id(0) >> 4, lane = (int)it.get_local_id(0) & 15;
        const int row = (int)it.get_group(0) * 16 + sg;
        if (row >= N) return;
        const float* wp = W + (size_t)row * K;
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mm = sycl::min(4, M - m0);
            float a[4] = {0, 0, 0, 0};
            for (int k = lane; k < K; k += 16) {
                const float w = wp[k];
                for (int i = 0; i < mm; ++i) a[i] += w * X[(size_t)(m0 + i) * K + k];
            }
            for (int i = 0; i < mm; ++i) {
                const float v = sg_sum(it, a[i]);
                if (lane == 0) Y[(size_t)(m0 + i) * N + row] = v;
            }
        }
    });
}

// Opt-in multi-row (KREG=1|2|4) MX8 SG16 Linear with float4 X reuse across rows.
// Specializes M==1 to eliminate 64-float x0..x3[4] dynamic-indexed stack arrays (prevents IGC GRF spills).
template <int R, bool STREAM_L3 = false>
inline void k_linear_mx8_kreg_impl(const uint8_t* W, int N, int K, const float* X, float* Y, int M,
                                   int N_total, int grf_mode) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int n_tot = (N_total > 0) ? N_total : N;
    const int n_blk = K >> 5;
    const uint8_t* S = W + (size_t)n_tot * (size_t)K;
    const int n_groups = (N + 16 * R - 1) / (16 * R);
    if (M == 1) {
        ink_parallel_for_grf(Q(), NR((size_t)n_groups, 256), grf_mode, [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int sg = (int)it.get_local_id(0) >> 4, lane = (int)it.get_local_id(0) & 15;
            const int row0 = ((int)it.get_group(0) * 16 + sg) * R;
            if (row0 >= N) return;
            const int nr = sycl::min(R, N - row0);
            const uint8_t* wr[R];
            const uint8_t* sr[R];
            float acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < nr) ? (row0 + r) : (N - 1);
                wr[r] = W + (size_t)rr * (size_t)K;
                sr[r] = S + (size_t)rr * (size_t)n_blk;
                acc[r] = 0.0f;
            }
            for (int blk0 = 0; blk0 < n_blk; blk0 += 8) {
                const int blk = blk0 + (lane >> 1);
                if (blk < n_blk) {
                    const int col0 = (blk << 5) + ((lane & 1) << 4);
                    const float* xp = X + col0;
                    const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp + 0);
                    const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4);
                    const sycl::float4 x2 = *reinterpret_cast<const sycl::float4*>(xp + 8);
                    const sycl::float4 x3 = *reinterpret_cast<const sycl::float4*>(xp + 12);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float sc = ue8m0_to_f32(sr[r][blk]);
                        const sycl::uchar16 w16 = ink_ld_weight<STREAM_L3>(
                            reinterpret_cast<const sycl::uchar16*>(wr[r] + col0));
                        float p = 0.0f;
                        p = sycl::fma(e4m3_to_f32(w16[0]),  x0.x(), p); p = sycl::fma(e4m3_to_f32(w16[1]),  x0.y(), p);
                        p = sycl::fma(e4m3_to_f32(w16[2]),  x0.z(), p); p = sycl::fma(e4m3_to_f32(w16[3]),  x0.w(), p);
                        p = sycl::fma(e4m3_to_f32(w16[4]),  x1.x(), p); p = sycl::fma(e4m3_to_f32(w16[5]),  x1.y(), p);
                        p = sycl::fma(e4m3_to_f32(w16[6]),  x1.z(), p); p = sycl::fma(e4m3_to_f32(w16[7]),  x1.w(), p);
                        p = sycl::fma(e4m3_to_f32(w16[8]),  x2.x(), p); p = sycl::fma(e4m3_to_f32(w16[9]),  x2.y(), p);
                        p = sycl::fma(e4m3_to_f32(w16[10]), x2.z(), p); p = sycl::fma(e4m3_to_f32(w16[11]), x2.w(), p);
                        p = sycl::fma(e4m3_to_f32(w16[12]), x3.x(), p); p = sycl::fma(e4m3_to_f32(w16[13]), x3.y(), p);
                        p = sycl::fma(e4m3_to_f32(w16[14]), x3.z(), p); p = sycl::fma(e4m3_to_f32(w16[15]), x3.w(), p);
                        acc[r] = sycl::fma(p, sc, acc[r]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float v = sg_sum(it, acc[r]);
                if (lane == 0 && r < nr) Y[row0 + r] = v;
            }
        });
        return;
    }
    ink_parallel_for_grf(Q(), NR((size_t)n_groups, 256), grf_mode, [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int sg = (int)it.get_local_id(0) >> 4, lane = (int)it.get_local_id(0) & 15;
        const int row0 = ((int)it.get_group(0) * 16 + sg) * R;
        if (row0 >= N) return;
        const int nr = sycl::min(R, N - row0);
        const uint8_t* wr[R];
        const uint8_t* sr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (r < nr) ? (row0 + r) : (N - 1);
            wr[r] = W + (size_t)rr * (size_t)K;
            sr[r] = S + (size_t)rr * (size_t)n_blk;
        }
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mm = sycl::min(4, M - m0);
            float acc[R][4];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[r][i] = 0.0f;

            for (int blk0 = 0; blk0 < n_blk; blk0 += 8) {
                const int blk = blk0 + (lane >> 1);
                if (blk < n_blk) {
                    const int col0 = (blk << 5) + ((lane & 1) << 4);
                    sycl::float4 x0[4], x1[4], x2[4], x3[4];
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = X + (size_t)(m0 + i) * K + col0;
                        x0[i] = *reinterpret_cast<const sycl::float4*>(xp + 0);
                        x1[i] = *reinterpret_cast<const sycl::float4*>(xp + 4);
                        x2[i] = *reinterpret_cast<const sycl::float4*>(xp + 8);
                        x3[i] = *reinterpret_cast<const sycl::float4*>(xp + 12);
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float sc = ue8m0_to_f32(sr[r][blk]);
                        const sycl::uchar16 w16 = ink_ld_weight<STREAM_L3>(
                            reinterpret_cast<const sycl::uchar16*>(wr[r] + col0));
                        const sycl::float4 w0(e4m3_to_f32(w16[0]),  e4m3_to_f32(w16[1]),  e4m3_to_f32(w16[2]),  e4m3_to_f32(w16[3]));
                        const sycl::float4 w1(e4m3_to_f32(w16[4]),  e4m3_to_f32(w16[5]),  e4m3_to_f32(w16[6]),  e4m3_to_f32(w16[7]));
                        const sycl::float4 w2(e4m3_to_f32(w16[8]),  e4m3_to_f32(w16[9]),  e4m3_to_f32(w16[10]), e4m3_to_f32(w16[11]));
                        const sycl::float4 w3(e4m3_to_f32(w16[12]), e4m3_to_f32(w16[13]), e4m3_to_f32(w16[14]), e4m3_to_f32(w16[15]));
                        for (int i = 0; i < mm; ++i) {
                            float p = 0.0f;
                            p = sycl::fma(w0.x(), x0[i].x(), p); p = sycl::fma(w0.y(), x0[i].y(), p);
                            p = sycl::fma(w0.z(), x0[i].z(), p); p = sycl::fma(w0.w(), x0[i].w(), p);
                            p = sycl::fma(w1.x(), x1[i].x(), p); p = sycl::fma(w1.y(), x1[i].y(), p);
                            p = sycl::fma(w1.z(), x1[i].z(), p); p = sycl::fma(w1.w(), x1[i].w(), p);
                            p = sycl::fma(w2.x(), x2[i].x(), p); p = sycl::fma(w2.y(), x2[i].y(), p);
                            p = sycl::fma(w2.z(), x2[i].z(), p); p = sycl::fma(w2.w(), x2[i].w(), p);
                            p = sycl::fma(w3.x(), x3[i].x(), p); p = sycl::fma(w3.y(), x3[i].y(), p);
                            p = sycl::fma(w3.z(), x3[i].z(), p); p = sycl::fma(w3.w(), x3[i].w(), p);
                            acc[r][i] = sycl::fma(p, sc, acc[r][i]);
                        }
                    }
                }
            }
            for (int i = 0; i < mm; ++i) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float v = sg_sum(it, acc[r][i]);
                    if (lane == 0 && r < nr) Y[(size_t)(m0 + i) * N + row0 + r] = v;
                }
            }
        }
    });
}

template <int R>
inline void k_linear_mx8_kreg_sg16(const uint8_t* W, int N, int K, const float* X, float* Y, int M,
                                   int N_total, int grf_mode) {
    if (ink_sycl_stream_l3_enabled()) {
        k_linear_mx8_kreg_impl<R, true>(W, N, K, X, Y, M, N_total, grf_mode);
    } else {
        k_linear_mx8_kreg_impl<R, false>(W, N, K, X, Y, M, N_total, grf_mode);
    }
}

// MX8 SG16 Linear (P0 fix for SQv2-20 model.llm.unembed.weight [201024, 2304], fmt == FMT_MX8!)
// Layout: [N_total, K] FP8_E4M3 bytes followed by [N_total, K/32] UE8M0 shared exponents at W + N_total * K.
// Uses 16-byte uchar16 coalesced LSC loads (2 lanes per 32-weight block -> 8 blocks = 256 cols per step!).
inline void k_linear_mx8_sg16(const uint8_t* W, int N, int K, const float* X, float* Y, int M, int N_total = -1) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int kreg = ink_sycl_kreg_mode();
    const int grf = ink_sycl_256grf_mode();
    const bool stream_l3 = ink_sycl_stream_l3_enabled();
    if (kreg == 4) { k_linear_mx8_kreg_sg16<4>(W, N, K, X, Y, M, N_total, grf); return; }
    if (kreg == 2) { k_linear_mx8_kreg_sg16<2>(W, N, K, X, Y, M, N_total, grf); return; }
    if (grf >= 0 || stream_l3) { k_linear_mx8_kreg_sg16<1>(W, N, K, X, Y, M, N_total, grf); return; }
    const int n_tot = (N_total > 0) ? N_total : N;
    const int n_blk = K >> 5;
    const uint8_t* S = W + (size_t)n_tot * (size_t)K;
    Q().parallel_for(NR((N + 15) / 16, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int sg = (int)it.get_local_id(0) >> 4, lane = (int)it.get_local_id(0) & 15;
        const int row = (int)it.get_group(0) * 16 + sg;
        if (row >= N) return;
        const uint8_t* wr = W + (size_t)row * (size_t)K;
        const uint8_t* sr = S + (size_t)row * (size_t)n_blk;
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mm = sycl::min(4, M - m0);
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int blk0 = 0; blk0 < n_blk; blk0 += 8) {
                const int blk = blk0 + (lane >> 1);
                if (blk < n_blk) {
                    const int col0 = (blk << 5) + ((lane & 1) << 4);
                    const float sc = ue8m0_to_f32(sr[blk]);
                    const sycl::uchar16 w16 = *reinterpret_cast<const sycl::uchar16*>(wr + col0);
                    float wf[16];
#pragma unroll
                    for (int j = 0; j < 16; ++j) wf[j] = e4m3_to_f32(w16[j]) * sc;
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = X + (size_t)(m0 + i) * K + col0;
                        float p = 0.0f;
#pragma unroll
                        for (int j = 0; j < 16; ++j) p = sycl::fma(wf[j], xp[j], p);
                        acc[i] += p;
                    }
                }
            }
            for (int i = 0; i < mm; ++i) {
                const float v = sg_sum(it, acc[i]);
                if (lane == 0) Y[(size_t)(m0 + i) * N + row] = v;
            }
        }
    });
}

// Opt-in multi-row (KREG=1|2|4) S_K SG16 Linear with float4 X reuse across rows
template <int F, int R>
inline void k_linear_sk_kreg_sg16(const uint8_t* W, int N, int K, const float* X, float* Y, int M, int grf_mode) {
    constexpr int SB = sk_sb_bytes(F);
    constexpr float H = sk_half(F);
    const int nsb = K >> 8;
    const size_t rowb = (size_t)nsb * SB;
    const int n_groups = (N + 16 * R - 1) / (16 * R);
    ink_parallel_for_grf(Q(), NR((size_t)n_groups, 256), grf_mode, [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int sg = (int)it.get_local_id(0) >> 4, lane = (int)it.get_local_id(0) & 15;
        const int row0 = ((int)it.get_group(0) * 16 + sg) * R;
        if (row0 >= N) return;
        const int nr = sycl::min(R, N - row0);
        const uint8_t* rp[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (r < nr) ? (row0 + r) : (N - 1);
            rp[r] = W + (size_t)rr * rowb;
        }
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mm = sycl::min(4, M - m0);
            float acc[R][4];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[r][i] = 0.0f;

            for (int unit = lane; unit < nsb * 32; unit += 16) {
                const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
                const int col = sbi * 256 + j;
                sycl::float4 x0[4], x1[4];
                for (int i = 0; i < mm; ++i) {
                    const float* xp = X + (size_t)(m0 + i) * K + col;
                    x0[i] = *reinterpret_cast<const sycl::float4*>(xp + 0);
                    x1[i] = *reinterpret_cast<const sycl::float4*>(xp + 4);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* blk = rp[r] + (size_t)sbi * SB;
                    const float eff = h2f_bits(ld16(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
                    int q[8];
                    sk_q8_sy<F>(blk + 6, j, q);
                    const float w0 = (float)q[0] - H, w1 = (float)q[1] - H, w2 = (float)q[2] - H, w3 = (float)q[3] - H;
                    const float w4 = (float)q[4] - H, w5 = (float)q[5] - H, w6 = (float)q[6] - H, w7 = (float)q[7] - H;
                    for (int i = 0; i < mm; ++i) {
                        float s = 0.0f;
                        s = sycl::fma(w0, x0[i].x(), s); s = sycl::fma(w1, x0[i].y(), s);
                        s = sycl::fma(w2, x0[i].z(), s); s = sycl::fma(w3, x0[i].w(), s);
                        s = sycl::fma(w4, x1[i].x(), s); s = sycl::fma(w5, x1[i].y(), s);
                        s = sycl::fma(w6, x1[i].z(), s); s = sycl::fma(w7, x1[i].w(), s);
                        acc[r][i] = sycl::fma(s, eff, acc[r][i]);
                    }
                }
            }
            for (int i = 0; i < mm; ++i) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float v = sg_sum(it, acc[r][i]);
                    if (lane == 0 && r < nr) Y[(size_t)(m0 + i) * N + row0 + r] = v;
                }
            }
        }
    });
}

// S_K SG16 Linear (S5_K DSpark, S6_K unembed)
template <int F>
inline void k_linear_sk_sg16(const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
    const int kreg = ink_sycl_kreg_mode();
    const int grf = ink_sycl_256grf_mode();
    if (kreg == 4) { k_linear_sk_kreg_sg16<F, 4>(W, N, K, X, Y, M, grf); return; }
    if (kreg == 2) { k_linear_sk_kreg_sg16<F, 2>(W, N, K, X, Y, M, grf); return; }
    if (grf >= 0)  { k_linear_sk_kreg_sg16<F, 1>(W, N, K, X, Y, M, grf); return; }
    constexpr int SB = sk_sb_bytes(F);
    constexpr float H = sk_half(F);
    const int nsb = K >> 8;
    const size_t rowb = (size_t)nsb * SB;
    Q().parallel_for(NR((N + 15) / 16, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int sg = (int)it.get_local_id(0) >> 4, lane = (int)it.get_local_id(0) & 15;
        const int row = (int)it.get_group(0) * 16 + sg;
        if (row >= N) return;
        const uint8_t* rp = W + (size_t)row * rowb;
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mm = sycl::min(4, M - m0);
            float acc[4] = {0, 0, 0, 0};
            for (int unit = lane; unit < nsb * 32; unit += 16) {
                const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
                const uint8_t* blk = rp + (size_t)sbi * SB;
                const float eff = h2f_bits(ld16(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
                int q[8];
                sk_q8_sy<F>(blk + 6, j, q);
                float w[8];
                for (int t = 0; t < 8; ++t) w[t] = ((float)q[t] - H) * eff;
                for (int i = 0; i < mm; ++i) {
                    const float* xp = X + (size_t)(m0 + i) * K + sbi * 256 + j;
                    float s = 0.0f;
                    for (int t = 0; t < 8; ++t) s += w[t] * xp[t];
                    acc[i] += s;
                }
            }
            for (int i = 0; i < mm; ++i) {
                const float v = sg_sum(it, acc[i]);
                if (lane == 0) Y[(size_t)(m0 + i) * N + row] = v;
            }
        }
    });
}

// ============================================================================
// 2. Inkling-2-Mini MoE Kernels (SG16: SF4, MX8, S2_K..S8_K + Paired 2-Row w2)
// ============================================================================

// GPU-side expert binning (1 WG of 128 threads = 8 SG16, 1 thread per expert e in 0..127)
// When ex_layer != nullptr, only bins experts owned by this GPU (ex_layer[e].body_ptr != nullptr && ex_layer[e].in_vram == 1) for Dual-GPU EP and Hybrid!
template <class QT>
inline void k_moe_plan_sg16_q(QT& q, const int* topk_idx, int P, int* uexp, int* uoff, int* ucnt, int* pair_list, int* n_uniq_dev,
                              const InkSyExpertDev* ex_layer = nullptr) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> sg_u(8, h);
        sycl::local_accessor<int, 1> sg_p(8, h);
        h.parallel_for(NR(1, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int e = (int)it.get_local_id(0);
            auto sg = it.get_sub_group();
            const int sgi = (int)sg.get_group_linear_id(), lane = (int)sg.get_local_linear_id();
            const bool owned = (ex_layer == nullptr) || (ex_layer[e].body_ptr != nullptr && ex_layer[e].in_vram == 1);
            int c = 0;
            if (owned) {
                for (int i = 0; i < P; ++i) if (topk_idx[i] == e) ++c;
            }
            const int has = c > 0 ? 1 : 0;
            const int ex_u = sycl::exclusive_scan_over_group(sg, has, sycl::plus<int>());
            const int ex_p = sycl::exclusive_scan_over_group(sg, c, sycl::plus<int>());
            if (lane == 15) { sg_u[sgi] = ex_u + has; sg_p[sgi] = ex_p + c; }
            sycl::group_barrier(it.get_group());
            int bu = 0, bp = 0;
            for (int w = 0; w < sgi; ++w) { bu += sg_u[w]; bp += sg_p[w]; }
            const int pu = bu + ex_u, pp = bp + ex_p;
            if (has) {
                uexp[pu] = e; uoff[pu] = pp; ucnt[pu] = c;
                int k = 0;
                for (int i = 0; i < P; ++i) if (topk_idx[i] == e) pair_list[pp + k++] = i;
            }
            if (e == 127) n_uniq_dev[0] = pu + has;
        });
    });
}

inline void k_moe_plan_sg16(const int* topk_idx, int P, int* uexp, int* uoff, int* ucnt, int* pair_list, int* n_uniq_dev) {
    k_moe_plan_sg16_q(Q(), topk_idx, P, uexp, uoff, ucnt, pair_list, n_uniq_dev, nullptr);
}

// Templated S_K inner loops for vectorized MoE path (eliminates inner-loop format dispatch)
template <int F>
inline void moe_gu_sk_loop_vec(const uint8_t* body, int r, int lane, const float* x_in,
                               const int* tk, int mm, float* ag, float* au) {
    constexpr int SB = sk_sb_bytes(F);
    constexpr float H = sk_half(F);
    constexpr size_t rowb = 9ul * SB;
    const uint8_t* gu = body + 2304;
    const uint8_t* rg = gu + (size_t)(2 * r) * rowb;
    const uint8_t* ru = gu + (size_t)(2 * r + 1) * rowb;
    for (int unit = lane; unit < 288; unit += 16) {
        const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
        const uint8_t* bg = rg + (size_t)sbi * SB;
        const uint8_t* bu = ru + (size_t)sbi * SB;
        const float effg = h2f_bits(ld16(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
        const float effu = h2f_bits(ld16(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
        int qg[8], qu[8];
        sk_q8_sy<F>(bg + 6, j, qg);
        sk_q8_sy<F>(bu + 6, j, qu);
        const sycl::float4 wg0((float)qg[0] - H, (float)qg[1] - H, (float)qg[2] - H, (float)qg[3] - H);
        const sycl::float4 wg1((float)qg[4] - H, (float)qg[5] - H, (float)qg[6] - H, (float)qg[7] - H);
        const sycl::float4 wu0((float)qu[0] - H, (float)qu[1] - H, (float)qu[2] - H, (float)qu[3] - H);
        const sycl::float4 wu1((float)qu[4] - H, (float)qu[5] - H, (float)qu[6] - H, (float)qu[7] - H);
        const int col = sbi * 256 + j;
        for (int i = 0; i < mm; ++i) {
            const float* xp = x_in + (size_t)tk[i] * 2304 + col;
            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp + 0);
            const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4);
            float dg = 0.0f, du = 0.0f;
            dg = sycl::fma(wg0.x(), x0.x(), dg); dg = sycl::fma(wg0.y(), x0.y(), dg);
            dg = sycl::fma(wg0.z(), x0.z(), dg); dg = sycl::fma(wg0.w(), x0.w(), dg);
            dg = sycl::fma(wg1.x(), x1.x(), dg); dg = sycl::fma(wg1.y(), x1.y(), dg);
            dg = sycl::fma(wg1.z(), x1.z(), dg); dg = sycl::fma(wg1.w(), x1.w(), dg);
            du = sycl::fma(wu0.x(), x0.x(), du); du = sycl::fma(wu0.y(), x0.y(), du);
            du = sycl::fma(wu0.z(), x0.z(), du); du = sycl::fma(wu0.w(), x0.w(), du);
            du = sycl::fma(wu1.x(), x1.x(), du); du = sycl::fma(wu1.y(), x1.y(), du);
            du = sycl::fma(wu1.z(), x1.z(), du); du = sycl::fma(wu1.w(), x1.w(), du);
            ag[i] = sycl::fma(dg, effg, ag[i]);
            au[i] = sycl::fma(du, effu, au[i]);
        }
    }
}

template <int F>
inline void moe_dn_sk_loop_vec(const uint8_t* body, uint32_t dn_off, int rp, int lane, const float* h_act,
                               const int* pid, int mm, float* a0, float* a1) {
    constexpr int SB = sk_sb_bytes(F);
    constexpr float H = sk_half(F);
    const uint8_t* pr = body + dn_off + (size_t)rp * 9ul * SB;
    for (int unit = lane; unit < 288; unit += 16) {
        const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
        const uint8_t* blk = pr + (size_t)sbi * SB;
        const float eff = h2f_bits(ld16(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
        int q[8];
        sk_q8_sy<F>(blk + 6, j, q);
        const sycl::float4 w0((float)q[0] - H, (float)q[1] - H, (float)q[2] - H, (float)q[3] - H);
        const sycl::float4 w1((float)q[4] - H, (float)q[5] - H, (float)q[6] - H, (float)q[7] - H);
        const bool is_r1 = (unit >= 144);
        const int col = (is_r1 ? (unit - 144) : unit) << 3;
        for (int i = 0; i < mm; ++i) {
            const float* xp = h_act + (size_t)pid[i] * 1152 + col;
            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp + 0);
            const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4);
            float s = 0.0f;
            s = sycl::fma(w0.x(), x0.x(), s); s = sycl::fma(w0.y(), x0.y(), s);
            s = sycl::fma(w0.z(), x0.z(), s); s = sycl::fma(w0.w(), x0.w(), s);
            s = sycl::fma(w1.x(), x1.x(), s); s = sycl::fma(w1.y(), x1.y(), s);
            s = sycl::fma(w1.z(), x1.z(), s); s = sycl::fma(w1.w(), x1.w(), s);
            if (is_r1) a1[i] = sycl::fma(s, eff, a1[i]);
            else a0[i] = sycl::fma(s, eff, a0[i]);
        }
    }
}

// Opt-in vectorized MoE w13 + SITU (STRATA_INK_SYCL_MOE_VEC=1)
inline void k_moe_gu_situ_sg16_vec_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int grf_mode) {
    if (max_uniq <= 0) return;
    const InkSyIqGridTable* iq_grids = iq_grid_table_dev_q(q);
    ink_parallel_for_grf(q, NR2(72, (size_t)max_uniq, 256), grf_mode, [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int y = (int)it.get_group(0);
        if (y >= n_uniq_dev[0]) return;
        const int sg = (int)it.get_local_id(1) >> 4, lane = (int)it.get_local_id(1) & 15;
        const int r = (int)it.get_group(1) * 16 + sg;
        if (r >= 1152) return;

        const int e = uexp[y], off = uoff[y], n = ucnt[y];
        const InkSyExpertDev ed = ex_layer[e];
        const uint8_t* body = ed.body_ptr;
        const bool is_sk_dn = (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8 && ed.dn_code != FMT_GGUF_RAW);
        const float sq_val = is_sk_dn ? h2f_bits(ld16(body + 2 * r)) : 1.0f;
        const float inv_sq = (is_sk_dn && sq_val != 0.0f) ? (1.0f / sq_val) : 1.0f;

        for (int t0 = 0; t0 < n; t0 += 4) {
            const int mm = sycl::min(4, n - t0);
            int pid[4], tk[4];
            for (int i = 0; i < mm; ++i) { pid[i] = pair_list[off + t0 + i]; tk[i] = pid[i] >> 3; }
            float ag[4] = {0, 0, 0, 0}, au[4] = {0, 0, 0, 0};

            if (ed.gu_code == FMT_SF4) {
                const float* hdr = reinterpret_cast<const float*>(body);
                const float outer = (hdr[1] != 0.0f) ? (hdr[0] / hdr[1]) : 0.0f;
                const uint8_t* pb = body + 16;
                const uint8_t* sb = pb + 2654208;
                const uint8_t* pg = pb + (size_t)(2 * r) * 1152;
                const uint8_t* sg_p = sb + (size_t)(2 * r) * 144;
                const uint8_t* pu = pb + (size_t)(2 * r + 1) * 1152;
                const uint8_t* su_p = sb + (size_t)(2 * r + 1) * 144;
                for (int b = lane; b < 144; b += 16) {
                    const float scg = e4m3_to_f32(sg_p[b]) * outer;
                    const float scu = e4m3_to_f32(su_p[b]) * outer;
                    const sycl::uint2 bg2 = *reinterpret_cast<const sycl::uint2*>(pg + b * 8);
                    const sycl::uint2 bu2 = *reinterpret_cast<const sycl::uint2*>(pu + b * 8);
                    const uint32_t g0 = bg2.x(), g1 = bg2.y(), u0 = bu2.x(), u1 = bu2.y();
                    const sycl::float4 wg0(e2m1_fast((g0 >> 0) & 15u),  e2m1_fast((g0 >> 4) & 15u),  e2m1_fast((g0 >> 8) & 15u),  e2m1_fast((g0 >> 12) & 15u));
                    const sycl::float4 wg1(e2m1_fast((g0 >> 16) & 15u), e2m1_fast((g0 >> 20) & 15u), e2m1_fast((g0 >> 24) & 15u), e2m1_fast((g0 >> 28) & 15u));
                    const sycl::float4 wg2(e2m1_fast((g1 >> 0) & 15u),  e2m1_fast((g1 >> 4) & 15u),  e2m1_fast((g1 >> 8) & 15u),  e2m1_fast((g1 >> 12) & 15u));
                    const sycl::float4 wg3(e2m1_fast((g1 >> 16) & 15u), e2m1_fast((g1 >> 20) & 15u), e2m1_fast((g1 >> 24) & 15u), e2m1_fast((g1 >> 28) & 15u));
                    const sycl::float4 wu0(e2m1_fast((u0 >> 0) & 15u),  e2m1_fast((u0 >> 4) & 15u),  e2m1_fast((u0 >> 8) & 15u),  e2m1_fast((u0 >> 12) & 15u));
                    const sycl::float4 wu1(e2m1_fast((u0 >> 16) & 15u), e2m1_fast((u0 >> 20) & 15u), e2m1_fast((u0 >> 24) & 15u), e2m1_fast((u0 >> 28) & 15u));
                    const sycl::float4 wu2(e2m1_fast((u1 >> 0) & 15u),  e2m1_fast((u1 >> 4) & 15u),  e2m1_fast((u1 >> 8) & 15u),  e2m1_fast((u1 >> 12) & 15u));
                    const sycl::float4 wu3(e2m1_fast((u1 >> 16) & 15u), e2m1_fast((u1 >> 20) & 15u), e2m1_fast((u1 >> 24) & 15u), e2m1_fast((u1 >> 28) & 15u));
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = x_in + (size_t)tk[i] * 2304 + b * 16;
                        const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp + 0);
                        const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4);
                        const sycl::float4 x2 = *reinterpret_cast<const sycl::float4*>(xp + 8);
                        const sycl::float4 x3 = *reinterpret_cast<const sycl::float4*>(xp + 12);
                        float dg = 0.0f, du = 0.0f;
                        dg = sycl::fma(wg0.x(), x0.x(), dg); dg = sycl::fma(wg0.y(), x0.y(), dg); dg = sycl::fma(wg0.z(), x0.z(), dg); dg = sycl::fma(wg0.w(), x0.w(), dg);
                        dg = sycl::fma(wg1.x(), x1.x(), dg); dg = sycl::fma(wg1.y(), x1.y(), dg); dg = sycl::fma(wg1.z(), x1.z(), dg); dg = sycl::fma(wg1.w(), x1.w(), dg);
                        dg = sycl::fma(wg2.x(), x2.x(), dg); dg = sycl::fma(wg2.y(), x2.y(), dg); dg = sycl::fma(wg2.z(), x2.z(), dg); dg = sycl::fma(wg2.w(), x2.w(), dg);
                        dg = sycl::fma(wg3.x(), x3.x(), dg); dg = sycl::fma(wg3.y(), x3.y(), dg); dg = sycl::fma(wg3.z(), x3.z(), dg); dg = sycl::fma(wg3.w(), x3.w(), dg);
                        du = sycl::fma(wu0.x(), x0.x(), du); du = sycl::fma(wu0.y(), x0.y(), du); du = sycl::fma(wu0.z(), x0.z(), du); du = sycl::fma(wu0.w(), x0.w(), du);
                        du = sycl::fma(wu1.x(), x1.x(), du); du = sycl::fma(wu1.y(), x1.y(), du); du = sycl::fma(wu1.z(), x1.z(), du); du = sycl::fma(wu1.w(), x1.w(), du);
                        du = sycl::fma(wu2.x(), x2.x(), du); du = sycl::fma(wu2.y(), x2.y(), du); du = sycl::fma(wu2.z(), x2.z(), du); du = sycl::fma(wu2.w(), x2.w(), du);
                        du = sycl::fma(wu3.x(), x3.x(), du); du = sycl::fma(wu3.y(), x3.y(), du); du = sycl::fma(wu3.z(), x3.z(), du); du = sycl::fma(wu3.w(), x3.w(), du);
                        ag[i] = sycl::fma(dg, scg, ag[i]);
                        au[i] = sycl::fma(du, scu, au[i]);
                    }
                }
            } else if (ed.gu_code == FMT_MX8) {
                const uint8_t* wb = body;
                const uint8_t* sb = body + 5308416;
                const uint8_t* wg = wb + (size_t)(2 * r) * 2304;
                const uint8_t* sg_p = sb + (size_t)(2 * r) * 72;
                const uint8_t* wu = wb + (size_t)(2 * r + 1) * 2304;
                const uint8_t* su_p = sb + (size_t)(2 * r + 1) * 72;
                // 2 lanes per 32-weight block -> 8 blocks = 256 cols per step (coalesced 16B uchar16 LSC loads!)
                // Hoist FP8->FP32 conversion outside the mm loop (avoids up to 4x redundant dequant ALU).
                for (int blk0 = 0; blk0 < 72; blk0 += 8) {
                    const int blk = blk0 + (lane >> 1);
                    const int col0 = (blk << 5) + ((lane & 1) << 4);
                    const float scg = ue8m0_to_f32(sg_p[blk]);
                    const float scu = ue8m0_to_f32(su_p[blk]);
                    const sycl::uchar16 wg16 = *reinterpret_cast<const sycl::uchar16*>(wg + col0);
                    const sycl::uchar16 wu16 = *reinterpret_cast<const sycl::uchar16*>(wu + col0);
                    const sycl::float4 wg0(e4m3_to_f32(wg16[0]),  e4m3_to_f32(wg16[1]),  e4m3_to_f32(wg16[2]),  e4m3_to_f32(wg16[3]));
                    const sycl::float4 wg1(e4m3_to_f32(wg16[4]),  e4m3_to_f32(wg16[5]),  e4m3_to_f32(wg16[6]),  e4m3_to_f32(wg16[7]));
                    const sycl::float4 wg2(e4m3_to_f32(wg16[8]),  e4m3_to_f32(wg16[9]),  e4m3_to_f32(wg16[10]), e4m3_to_f32(wg16[11]));
                    const sycl::float4 wg3(e4m3_to_f32(wg16[12]), e4m3_to_f32(wg16[13]), e4m3_to_f32(wg16[14]), e4m3_to_f32(wg16[15]));
                    const sycl::float4 wu0(e4m3_to_f32(wu16[0]),  e4m3_to_f32(wu16[1]),  e4m3_to_f32(wu16[2]),  e4m3_to_f32(wu16[3]));
                    const sycl::float4 wu1(e4m3_to_f32(wu16[4]),  e4m3_to_f32(wu16[5]),  e4m3_to_f32(wu16[6]),  e4m3_to_f32(wu16[7]));
                    const sycl::float4 wu2(e4m3_to_f32(wu16[8]),  e4m3_to_f32(wu16[9]),  e4m3_to_f32(wu16[10]), e4m3_to_f32(wu16[11]));
                    const sycl::float4 wu3(e4m3_to_f32(wu16[12]), e4m3_to_f32(wu16[13]), e4m3_to_f32(wu16[14]), e4m3_to_f32(wu16[15]));
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = x_in + (size_t)tk[i] * 2304 + col0;
                        const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp + 0);
                        const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4);
                        const sycl::float4 x2 = *reinterpret_cast<const sycl::float4*>(xp + 8);
                        const sycl::float4 x3 = *reinterpret_cast<const sycl::float4*>(xp + 12);
                        float dg = 0.0f, du = 0.0f;
                        dg = sycl::fma(wg0.x(), x0.x(), dg); du = sycl::fma(wu0.x(), x0.x(), du);
                        dg = sycl::fma(wg0.y(), x0.y(), dg); du = sycl::fma(wu0.y(), x0.y(), du);
                        dg = sycl::fma(wg0.z(), x0.z(), dg); du = sycl::fma(wu0.z(), x0.z(), du);
                        dg = sycl::fma(wg0.w(), x0.w(), dg); du = sycl::fma(wu0.w(), x0.w(), du);
                        dg = sycl::fma(wg1.x(), x1.x(), dg); du = sycl::fma(wu1.x(), x1.x(), du);
                        dg = sycl::fma(wg1.y(), x1.y(), dg); du = sycl::fma(wu1.y(), x1.y(), du);
                        dg = sycl::fma(wg1.z(), x1.z(), dg); du = sycl::fma(wu1.z(), x1.z(), du);
                        dg = sycl::fma(wg1.w(), x1.w(), dg); du = sycl::fma(wu1.w(), x1.w(), du);
                        dg = sycl::fma(wg2.x(), x2.x(), dg); du = sycl::fma(wu2.x(), x2.x(), du);
                        dg = sycl::fma(wg2.y(), x2.y(), dg); du = sycl::fma(wu2.y(), x2.y(), du);
                        dg = sycl::fma(wg2.z(), x2.z(), dg); du = sycl::fma(wu2.z(), x2.z(), du);
                        dg = sycl::fma(wg2.w(), x2.w(), dg); du = sycl::fma(wu2.w(), x2.w(), du);
                        dg = sycl::fma(wg3.x(), x3.x(), dg); du = sycl::fma(wu3.x(), x3.x(), du);
                        dg = sycl::fma(wg3.y(), x3.y(), dg); du = sycl::fma(wu3.y(), x3.y(), du);
                        dg = sycl::fma(wg3.z(), x3.z(), dg); du = sycl::fma(wu3.z(), x3.z(), du);
                        dg = sycl::fma(wg3.w(), x3.w(), dg); du = sycl::fma(wu3.w(), x3.w(), du);
                        ag[i] = sycl::fma(dg, scg, ag[i]);
                        au[i] = sycl::fma(du, scu, au[i]);
                    }
                }
            } else if (ed.gu_code == FMT_GGUF_RAW) {
                const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
                const uint32_t gt = hdr->gu_type;
                const size_t rb = sy_gguf_row_bytes(gt, 2304);
                const bool ilv = (hdr->flags & 1u) != 0;
                const uint8_t* rg = body + 32 + (size_t)(ilv ? (2 * r) : r) * rb;
                const uint8_t* ru = body + 32 + (size_t)(ilv ? (2 * r + 1) : (1152 + r)) * rb;
                for (int unit = lane; unit < 288; unit += 16) {
                    const int col = unit << 3;
                    float wg[8], wu[8];
                    sy_gguf_decode_8(gt, rg, col, hdr->gate_scale, wg, iq_grids);
                    sy_gguf_decode_8(gt, ru, col, hdr->up_scale, wu, iq_grids);
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = x_in + (size_t)tk[i] * 2304 + col;
                        float dg = 0.0f, du = 0.0f;
                        for (int t = 0; t < 8; ++t) { dg += wg[t] * xp[t]; du += wu[t] * xp[t]; }
                        ag[i] += dg; au[i] += du;
                    }
                }
            } else {
                switch (ed.gu_code) {
                    case FMT_S2: moe_gu_sk_loop_vec<FMT_S2>(body, r, lane, x_in, tk, mm, ag, au); break;
                    case FMT_S3: moe_gu_sk_loop_vec<FMT_S3>(body, r, lane, x_in, tk, mm, ag, au); break;
                    case FMT_S4: moe_gu_sk_loop_vec<FMT_S4>(body, r, lane, x_in, tk, mm, ag, au); break;
                    case FMT_S5: moe_gu_sk_loop_vec<FMT_S5>(body, r, lane, x_in, tk, mm, ag, au); break;
                    case FMT_S6: moe_gu_sk_loop_vec<FMT_S6>(body, r, lane, x_in, tk, mm, ag, au); break;
                    default:     moe_gu_sk_loop_vec<FMT_S8>(body, r, lane, x_in, tk, mm, ag, au); break;
                }
            }

            for (int i = 0; i < mm; ++i) {
                const float g = sg_sum(it, ag[i]), u = sg_sum(it, au[i]);
                if (lane == 0) h_act[(size_t)pid[i] * 1152 + r] = situ_act(g, u) * inv_sq;
            }
        }
    });
}

// Opt-in vectorized MoE w2 (STRATA_INK_SYCL_MOE_VEC=1)
inline void k_moe_dn_sg16_vec_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs, int grf_mode) {
    const InkSyIqGridTable* iq_grids = iq_grid_table_dev_q(q);
    ink_parallel_for_grf(q, NR2(72, (size_t)max_uniq, 256), grf_mode, [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int yy = (int)it.get_group(0);
        if (yy >= n_uniq_dev[0]) return;
        const int sg = (int)it.get_local_id(1) >> 4, lane = (int)it.get_local_id(1) & 15;
        const int rp = (int)it.get_group(1) * 16 + sg;
        if (rp >= 1152) return;

        const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
        const InkSyExpertDev ed = ex_layer[e];
        const uint8_t* body = ed.body_ptr;

        for (int t0 = 0; t0 < n; t0 += 4) {
            const int mm = sycl::min(4, n - t0);
            int pid[4];
            for (int i = 0; i < mm; ++i) pid[i] = pair_list[off + t0 + i];
            float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};

            if (ed.dn_code == FMT_SF4) {
                const float* hdr = reinterpret_cast<const float*>(body);
                const float outer = (hdr[3] != 0.0f) ? (hdr[2] / hdr[3]) : 0.0f;
                const uint8_t* pb = body + ed.dn_off;
                const uint8_t* sb = pb + 1327104;
                const uint8_t* p0 = pb + (size_t)(2 * rp) * 576;
                const uint8_t* s0 = sb + (size_t)(2 * rp) * 72;
                const uint8_t* p1 = pb + (size_t)(2 * rp + 1) * 576;
                const uint8_t* s1 = sb + (size_t)(2 * rp + 1) * 72;
                for (int b = lane; b < 72; b += 16) {
                    const float sc0 = e4m3_to_f32(s0[b]) * outer;
                    const float sc1 = e4m3_to_f32(s1[b]) * outer;
                    const sycl::uint2 b0_2 = *reinterpret_cast<const sycl::uint2*>(p0 + b * 8);
                    const sycl::uint2 b1_2 = *reinterpret_cast<const sycl::uint2*>(p1 + b * 8);
                    const uint32_t g0 = b0_2.x(), g1 = b0_2.y(), u0 = b1_2.x(), u1 = b1_2.y();
                    const sycl::float4 w0_0(e2m1_fast((g0 >> 0) & 15u),  e2m1_fast((g0 >> 4) & 15u),  e2m1_fast((g0 >> 8) & 15u),  e2m1_fast((g0 >> 12) & 15u));
                    const sycl::float4 w0_1(e2m1_fast((g0 >> 16) & 15u), e2m1_fast((g0 >> 20) & 15u), e2m1_fast((g0 >> 24) & 15u), e2m1_fast((g0 >> 28) & 15u));
                    const sycl::float4 w0_2(e2m1_fast((g1 >> 0) & 15u),  e2m1_fast((g1 >> 4) & 15u),  e2m1_fast((g1 >> 8) & 15u),  e2m1_fast((g1 >> 12) & 15u));
                    const sycl::float4 w0_3(e2m1_fast((g1 >> 16) & 15u), e2m1_fast((g1 >> 20) & 15u), e2m1_fast((g1 >> 24) & 15u), e2m1_fast((g1 >> 28) & 15u));
                    const sycl::float4 w1_0(e2m1_fast((u0 >> 0) & 15u),  e2m1_fast((u0 >> 4) & 15u),  e2m1_fast((u0 >> 8) & 15u),  e2m1_fast((u0 >> 12) & 15u));
                    const sycl::float4 w1_1(e2m1_fast((u0 >> 16) & 15u), e2m1_fast((u0 >> 20) & 15u), e2m1_fast((u0 >> 24) & 15u), e2m1_fast((u0 >> 28) & 15u));
                    const sycl::float4 w1_2(e2m1_fast((u1 >> 0) & 15u),  e2m1_fast((u1 >> 4) & 15u),  e2m1_fast((u1 >> 8) & 15u),  e2m1_fast((u1 >> 12) & 15u));
                    const sycl::float4 w1_3(e2m1_fast((u1 >> 16) & 15u), e2m1_fast((u1 >> 20) & 15u), e2m1_fast((u1 >> 24) & 15u), e2m1_fast((u1 >> 28) & 15u));
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = h_act + (size_t)pid[i] * 1152 + b * 16;
                        const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp + 0);
                        const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4);
                        const sycl::float4 x2 = *reinterpret_cast<const sycl::float4*>(xp + 8);
                        const sycl::float4 x3 = *reinterpret_cast<const sycl::float4*>(xp + 12);
                        float d0 = 0.0f, d1 = 0.0f;
                        d0 = sycl::fma(w0_0.x(), x0.x(), d0); d0 = sycl::fma(w0_0.y(), x0.y(), d0); d0 = sycl::fma(w0_0.z(), x0.z(), d0); d0 = sycl::fma(w0_0.w(), x0.w(), d0);
                        d0 = sycl::fma(w0_1.x(), x1.x(), d0); d0 = sycl::fma(w0_1.y(), x1.y(), d0); d0 = sycl::fma(w0_1.z(), x1.z(), d0); d0 = sycl::fma(w0_1.w(), x1.w(), d0);
                        d0 = sycl::fma(w0_2.x(), x2.x(), d0); d0 = sycl::fma(w0_2.y(), x2.y(), d0); d0 = sycl::fma(w0_2.z(), x2.z(), d0); d0 = sycl::fma(w0_2.w(), x2.w(), d0);
                        d0 = sycl::fma(w0_3.x(), x3.x(), d0); d0 = sycl::fma(w0_3.y(), x3.y(), d0); d0 = sycl::fma(w0_3.z(), x3.z(), d0); d0 = sycl::fma(w0_3.w(), x3.w(), d0);
                        d1 = sycl::fma(w1_0.x(), x0.x(), d1); d1 = sycl::fma(w1_0.y(), x0.y(), d1); d1 = sycl::fma(w1_0.z(), x0.z(), d1); d1 = sycl::fma(w1_0.w(), x0.w(), d1);
                        d1 = sycl::fma(w1_1.x(), x1.x(), d1); d1 = sycl::fma(w1_1.y(), x1.y(), d1); d1 = sycl::fma(w1_1.z(), x1.z(), d1); d1 = sycl::fma(w1_1.w(), x1.w(), d1);
                        d1 = sycl::fma(w1_2.x(), x2.x(), d1); d1 = sycl::fma(w1_2.y(), x2.y(), d1); d1 = sycl::fma(w1_2.z(), x2.z(), d1); d1 = sycl::fma(w1_2.w(), x2.w(), d1);
                        d1 = sycl::fma(w1_3.x(), x3.x(), d1); d1 = sycl::fma(w1_3.y(), x3.y(), d1); d1 = sycl::fma(w1_3.z(), x3.z(), d1); d1 = sycl::fma(w1_3.w(), x3.w(), d1);
                        a0[i] = sycl::fma(d0, sc0, a0[i]);
                        a1[i] = sycl::fma(d1, sc1, a1[i]);
                    }
                }
            } else if (ed.dn_code == FMT_MX8) {
                const uint8_t* wb = body + ed.dn_off;
                const uint8_t* sb = wb + 2654208;
                const uint8_t* w0 = wb + (size_t)(2 * rp) * 1152;
                const uint8_t* s0 = sb + (size_t)(2 * rp) * 36;
                const uint8_t* w1 = wb + (size_t)(2 * rp + 1) * 1152;
                const uint8_t* s1 = sb + (size_t)(2 * rp + 1) * 36;
                for (int blk0 = 0; blk0 < 36; blk0 += 8) {
                    const int blk = blk0 + (lane >> 1);
                    if (blk < 36) {
                        const int col0 = (blk << 5) + ((lane & 1) << 4);
                        const float sc0 = ue8m0_to_f32(s0[blk]);
                        const float sc1 = ue8m0_to_f32(s1[blk]);
                        const sycl::uchar16 w0_16 = *reinterpret_cast<const sycl::uchar16*>(w0 + col0);
                        const sycl::uchar16 w1_16 = *reinterpret_cast<const sycl::uchar16*>(w1 + col0);
                        const sycl::float4 w0_0(e4m3_to_f32(w0_16[0]),  e4m3_to_f32(w0_16[1]),  e4m3_to_f32(w0_16[2]),  e4m3_to_f32(w0_16[3]));
                        const sycl::float4 w0_1(e4m3_to_f32(w0_16[4]),  e4m3_to_f32(w0_16[5]),  e4m3_to_f32(w0_16[6]),  e4m3_to_f32(w0_16[7]));
                        const sycl::float4 w0_2(e4m3_to_f32(w0_16[8]),  e4m3_to_f32(w0_16[9]),  e4m3_to_f32(w0_16[10]), e4m3_to_f32(w0_16[11]));
                        const sycl::float4 w0_3(e4m3_to_f32(w0_16[12]), e4m3_to_f32(w0_16[13]), e4m3_to_f32(w0_16[14]), e4m3_to_f32(w0_16[15]));
                        const sycl::float4 w1_0(e4m3_to_f32(w1_16[0]),  e4m3_to_f32(w1_16[1]),  e4m3_to_f32(w1_16[2]),  e4m3_to_f32(w1_16[3]));
                        const sycl::float4 w1_1(e4m3_to_f32(w1_16[4]),  e4m3_to_f32(w1_16[5]),  e4m3_to_f32(w1_16[6]),  e4m3_to_f32(w1_16[7]));
                        const sycl::float4 w1_2(e4m3_to_f32(w1_16[8]),  e4m3_to_f32(w1_16[9]),  e4m3_to_f32(w1_16[10]), e4m3_to_f32(w1_16[11]));
                        const sycl::float4 w1_3(e4m3_to_f32(w1_16[12]), e4m3_to_f32(w1_16[13]), e4m3_to_f32(w1_16[14]), e4m3_to_f32(w1_16[15]));
                        for (int i = 0; i < mm; ++i) {
                            const float* xp = h_act + (size_t)pid[i] * 1152 + col0;
                            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp + 0);
                            const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4);
                            const sycl::float4 x2 = *reinterpret_cast<const sycl::float4*>(xp + 8);
                            const sycl::float4 x3 = *reinterpret_cast<const sycl::float4*>(xp + 12);
                            float d0 = 0.0f, d1 = 0.0f;
                            d0 = sycl::fma(w0_0.x(), x0.x(), d0); d1 = sycl::fma(w1_0.x(), x0.x(), d1);
                            d0 = sycl::fma(w0_0.y(), x0.y(), d0); d1 = sycl::fma(w1_0.y(), x0.y(), d1);
                            d0 = sycl::fma(w0_0.z(), x0.z(), d0); d1 = sycl::fma(w1_0.z(), x0.z(), d1);
                            d0 = sycl::fma(w0_0.w(), x0.w(), d0); d1 = sycl::fma(w1_0.w(), x0.w(), d1);
                            d0 = sycl::fma(w0_1.x(), x1.x(), d0); d1 = sycl::fma(w1_1.x(), x1.x(), d1);
                            d0 = sycl::fma(w0_1.y(), x1.y(), d0); d1 = sycl::fma(w1_1.y(), x1.y(), d1);
                            d0 = sycl::fma(w0_1.z(), x1.z(), d0); d1 = sycl::fma(w1_1.z(), x1.z(), d1);
                            d0 = sycl::fma(w0_1.w(), x1.w(), d0); d1 = sycl::fma(w1_1.w(), x1.w(), d1);
                            d0 = sycl::fma(w0_2.x(), x2.x(), d0); d1 = sycl::fma(w1_2.x(), x2.x(), d1);
                            d0 = sycl::fma(w0_2.y(), x2.y(), d0); d1 = sycl::fma(w1_2.y(), x2.y(), d1);
                            d0 = sycl::fma(w0_2.z(), x2.z(), d0); d1 = sycl::fma(w1_2.z(), x2.z(), d1);
                            d0 = sycl::fma(w0_2.w(), x2.w(), d0); d1 = sycl::fma(w1_2.w(), x2.w(), d1);
                            d0 = sycl::fma(w0_3.x(), x3.x(), d0); d1 = sycl::fma(w1_3.x(), x3.x(), d1);
                            d0 = sycl::fma(w0_3.y(), x3.y(), d0); d1 = sycl::fma(w1_3.y(), x3.y(), d1);
                            d0 = sycl::fma(w0_3.z(), x3.z(), d0); d1 = sycl::fma(w1_3.z(), x3.z(), d1);
                            d0 = sycl::fma(w0_3.w(), x3.w(), d0); d1 = sycl::fma(w1_3.w(), x3.w(), d1);
                            a0[i] = sycl::fma(d0, sc0, a0[i]);
                            a1[i] = sycl::fma(d1, sc1, a1[i]);
                        }
                    }
                }
            } else if (ed.dn_code == FMT_GGUF_RAW) {
                const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
                const uint32_t dt = hdr->dn_type;
                const size_t rb = sy_gguf_row_bytes(dt, 1152);
                const uint8_t* r0 = body + ed.dn_off + (size_t)(2 * rp) * rb;
                const uint8_t* r1 = body + ed.dn_off + (size_t)(2 * rp + 1) * rb;
                for (int unit = lane; unit < 144; unit += 16) {
                    const int col = unit << 3;
                    float w0[8], w1[8];
                    sy_gguf_decode_8(dt, r0, col, hdr->dn_scale, w0, iq_grids);
                    sy_gguf_decode_8(dt, r1, col, hdr->dn_scale, w1, iq_grids);
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = h_act + (size_t)pid[i] * 1152 + col;
                        float d0 = 0.0f, d1 = 0.0f;
                        for (int t = 0; t < 8; ++t) { d0 += w0[t] * xp[t]; d1 += w1[t] * xp[t]; }
                        a0[i] += d0; a1[i] += d1;
                    }
                }
            } else {
                switch (ed.dn_code) {
                    case FMT_S2: moe_dn_sk_loop_vec<FMT_S2>(body, ed.dn_off, rp, lane, h_act, pid, mm, a0, a1); break;
                    case FMT_S3: moe_dn_sk_loop_vec<FMT_S3>(body, ed.dn_off, rp, lane, h_act, pid, mm, a0, a1); break;
                    case FMT_S4: moe_dn_sk_loop_vec<FMT_S4>(body, ed.dn_off, rp, lane, h_act, pid, mm, a0, a1); break;
                    case FMT_S5: moe_dn_sk_loop_vec<FMT_S5>(body, ed.dn_off, rp, lane, h_act, pid, mm, a0, a1); break;
                    case FMT_S6: moe_dn_sk_loop_vec<FMT_S6>(body, ed.dn_off, rp, lane, h_act, pid, mm, a0, a1); break;
                    default:     moe_dn_sk_loop_vec<FMT_S8>(body, ed.dn_off, rp, lane, h_act, pid, mm, a0, a1); break;
                }
            }

            for (int i = 0; i < mm; ++i) {
                const float v0 = sg_sum(it, a0[i]), v1 = sg_sum(it, a1[i]);
                if (lane == 0) {
                    const float rw = topk_w[pid[i]];
                    y_pairs[(size_t)pid[i] * 2304 + 2 * rp] = v0 * rw;
                    y_pairs[(size_t)pid[i] * 2304 + 2 * rp + 1] = v1 * rw;
                }
            }
        }
    });
}

// ============================================================================
// Opt-in Format-Specialized SG16 MoE Kernels (STRATA_INK_SYCL_MOE_SPEC=1)
// Dedicated SF4-only & MX8-only kernels with SLM activation staging,
// 8-lanes/row (128 threads/WG = 8 SG16, 16 rows/WG) for exact 128B coalescing
// and zero tail divergence, plus register-lean streaming decode.
// ============================================================================

inline float sg8_sum(sycl::nd_item<2> it, float v) {
    auto sg = it.get_sub_group();
    v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}

inline void k_moe_gu_situ_sf4_sg16_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int grf_mode) {
    if (max_uniq <= 0) return;
    const int effective_grf = (grf_mode == 1) ? 1 : 0;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::float2, 1> lut256(sycl::range<1>(256), cgh);
        ink_cgh_parallel_for_grf(cgh, NR2(72, (size_t)max_uniq, 256), effective_grf, [=](sycl::nd_item<2> it) {
            const int y = (int)it.get_group(0);
            if (y >= n_uniq_dev[0]) return;
            const int e = uexp[y];
            const InkSyExpertDev ed = ex_layer[e];
            if (ed.gu_code != FMT_SF4) return;

            const int tid = (int)it.get_local_id(1);
            lut256[tid] = sycl::float2(e2m1_lut((uint32_t)(tid & 15)),
                                       e2m1_lut((uint32_t)(tid >> 4)));
            sycl::group_barrier(it.get_group());

            const int sg = tid >> 4, lane = tid & 15;
            const int r = (int)it.get_group(1) * 16 + sg;
            const int off = uoff[y], n = ucnt[y];
            const uint8_t* body = ed.body_ptr;

            const float* hdr = reinterpret_cast<const float*>(body);
            const float outer = (hdr[1] != 0.0f) ? (hdr[0] / hdr[1]) : 0.0f;
            const uint8_t* pb = body + 16;
            const uint8_t* sb = pb + 2654208;
            // 1152 B/row = 144 uint2s (8B); 16 lanes x 8B = 128B coalesced, 9 exact iterations!
            const sycl::uint2* pg = reinterpret_cast<const sycl::uint2*>(pb + (size_t)(2 * r) * 1152);
            const uint8_t* sg_p = sb + (size_t)(2 * r) * 144;
            const sycl::uint2* pu = reinterpret_cast<const sycl::uint2*>(pb + (size_t)(2 * r + 1) * 1152);
            const uint8_t* su_p = sb + (size_t)(2 * r + 1) * 144;

            for (int t0 = 0; t0 < n; t0 += 2) {
                const int mm = sycl::min(2, n - t0);
                const int pid0 = pair_list[off + t0];
                const int tk0 = pid0 >> 3;
                const sycl::float4* x_row0 = reinterpret_cast<const sycl::float4*>(x_in + (size_t)tk0 * 2304);

                if (mm == 1) {
                    float ag = 0.0f, au = 0.0f;
                    for (int b = lane; b < 144; b += 16) {
                        const float scg = e4m3_to_f32_fast(sg_p[b]);
                        const float scu = e4m3_to_f32_fast(su_p[b]);
                        const sycl::uint2 bg2 = pg[b];
                        const sycl::uint2 bu2 = pu[b];
                        const uint32_t g0 = bg2.x(), g1 = bg2.y(), u0 = bu2.x(), u1 = bu2.y();
                        float dg = 0.0f, du = 0.0f;
                        const int xb = b << 2;
                        auto accum4_1 = [&](uint32_t gw, uint32_t uw, int off4) {
                            const sycl::float4 xv = x_row0[xb + off4];
                            const sycl::float2 wg0 = lut256[(gw >> 0) & 0xFFu];
                            const sycl::float2 wu0 = lut256[(uw >> 0) & 0xFFu];
                            const sycl::float2 wg1 = lut256[(gw >> 8) & 0xFFu];
                            const sycl::float2 wu1 = lut256[(uw >> 8) & 0xFFu];
                            dg = sycl::fma(wg0.x(), xv.x(), dg); du = sycl::fma(wu0.x(), xv.x(), du);
                            dg = sycl::fma(wg0.y(), xv.y(), dg); du = sycl::fma(wu0.y(), xv.y(), du);
                            dg = sycl::fma(wg1.x(), xv.z(), dg); du = sycl::fma(wu1.x(), xv.z(), du);
                            dg = sycl::fma(wg1.y(), xv.w(), dg); du = sycl::fma(wu1.y(), xv.w(), du);
                        };
                        accum4_1(g0,       u0,       0);
                        accum4_1(g0 >> 16, u0 >> 16, 1);
                        accum4_1(g1,       u1,       2);
                        accum4_1(g1 >> 16, u1 >> 16, 3);
                        ag = sycl::fma(dg, scg, ag);
                        au = sycl::fma(du, scu, au);
                    }
                    const float g = sg_sum(it, ag * outer);
                    const float u = sg_sum(it, au * outer);
                    if (lane == 0) h_act[(size_t)pid0 * 1152 + r] = situ_act(g, u);
                } else {
                    const int pid1 = pair_list[off + t0 + 1];
                    const int tk1 = pid1 >> 3;
                    const sycl::float4* x_row1 = reinterpret_cast<const sycl::float4*>(x_in + (size_t)tk1 * 2304);
                    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                    for (int b = lane; b < 144; b += 16) {
                        const float scg = e4m3_to_f32_fast(sg_p[b]);
                        const float scu = e4m3_to_f32_fast(su_p[b]);
                        const sycl::uint2 bg2 = pg[b];
                        const sycl::uint2 bu2 = pu[b];
                        const uint32_t g0 = bg2.x(), g1 = bg2.y(), u0 = bu2.x(), u1 = bu2.y();
                        float dg0 = 0.0f, du0 = 0.0f, dg1 = 0.0f, du1 = 0.0f;
                        const int xb = b << 2;
                        auto accum4 = [&](uint32_t gw, uint32_t uw, int off4) {
                            const sycl::float2 wg0 = lut256[(gw >> 0) & 0xFFu];
                            const sycl::float2 wg1 = lut256[(gw >> 8) & 0xFFu];
                            const sycl::float2 wu0 = lut256[(uw >> 0) & 0xFFu];
                            const sycl::float2 wu1 = lut256[(uw >> 8) & 0xFFu];
                            const sycl::float4 x0 = x_row0[xb + off4];
                            dg0 = sycl::fma(wg0.x(), x0.x(), dg0); du0 = sycl::fma(wu0.x(), x0.x(), du0);
                            dg0 = sycl::fma(wg0.y(), x0.y(), dg0); du0 = sycl::fma(wu0.y(), x0.y(), du0);
                            dg0 = sycl::fma(wg1.x(), x0.z(), dg0); du0 = sycl::fma(wu1.x(), x0.z(), du0);
                            dg0 = sycl::fma(wg1.y(), x0.w(), dg0); du0 = sycl::fma(wu1.y(), x0.w(), du0);
                            const sycl::float4 x1 = x_row1[xb + off4];
                            dg1 = sycl::fma(wg0.x(), x1.x(), dg1); du1 = sycl::fma(wu0.x(), x1.x(), du1);
                            dg1 = sycl::fma(wg0.y(), x1.y(), dg1); du1 = sycl::fma(wu0.y(), x1.y(), du1);
                            dg1 = sycl::fma(wg1.x(), x1.z(), dg1); du1 = sycl::fma(wu1.x(), x1.z(), du1);
                            dg1 = sycl::fma(wg1.y(), x1.w(), dg1); du1 = sycl::fma(wu1.y(), x1.w(), du1);
                        };
                        accum4(g0,       u0,       0);
                        accum4(g0 >> 16, u0 >> 16, 1);
                        accum4(g1,       u1,       2);
                        accum4(g1 >> 16, u1 >> 16, 3);
                        ag0 = sycl::fma(dg0, scg, ag0); au0 = sycl::fma(du0, scu, au0);
                        ag1 = sycl::fma(dg1, scg, ag1); au1 = sycl::fma(du1, scu, au1);
                    }
                    const float g0v = sg_sum(it, ag0 * outer), u0v = sg_sum(it, au0 * outer);
                    const float g1v = sg_sum(it, ag1 * outer), u1v = sg_sum(it, au1 * outer);
                    if (lane == 0) {
                        h_act[(size_t)pid0 * 1152 + r] = situ_act(g0v, u0v);
                        h_act[(size_t)pid1 * 1152 + r] = situ_act(g1v, u1v);
                    }
                }
            }
        });
    });
}

inline void k_moe_dn_sf4_sg16_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs, int grf_mode) {
    if (max_uniq <= 0) return;
    const int effective_grf = (grf_mode == 1) ? 1 : 0;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::float2, 1> lut256(sycl::range<1>(256), cgh);
        ink_cgh_parallel_for_grf(cgh, NR2(72, (size_t)max_uniq, 128), effective_grf, [=](sycl::nd_item<2> it) {
            const int yy = (int)it.get_group(0);
            if (yy >= n_uniq_dev[0]) return;
            const int e = uexp[yy];
            const InkSyExpertDev ed = ex_layer[e];
            if (ed.dn_code != FMT_SF4) return;

            const int tid = (int)it.get_local_id(1);
            lut256[tid] = sycl::float2(e2m1_lut((uint32_t)(tid & 15)),
                                       e2m1_lut((uint32_t)(tid >> 4)));
            const int tid2 = tid + 128;
            lut256[tid2] = sycl::float2(e2m1_lut((uint32_t)(tid2 & 15)),
                                        e2m1_lut((uint32_t)(tid2 >> 4)));
            sycl::group_barrier(it.get_group());

            const int sub = tid >> 3, lg = tid & 7;
            const int rp = (int)it.get_group(1) * 16 + sub;
            const int off = uoff[yy], n = ucnt[yy];
            const uint8_t* body = ed.body_ptr;

            const float* hdr = reinterpret_cast<const float*>(body);
            const float outer = (hdr[3] != 0.0f) ? (hdr[2] / hdr[3]) : 0.0f;
            const uint8_t* pb = body + ed.dn_off;
            const uint8_t* sb = pb + 1327104;
            const sycl::uint2* p0 = reinterpret_cast<const sycl::uint2*>(pb + (size_t)(2 * rp) * 576);
            const uint8_t* s0 = sb + (size_t)(2 * rp) * 72;
            const sycl::uint2* p1 = reinterpret_cast<const sycl::uint2*>(pb + (size_t)(2 * rp + 1) * 576);
            const uint8_t* s1 = sb + (size_t)(2 * rp + 1) * 72;

            for (int t0 = 0; t0 < n; t0 += 4) {
                const int mm = sycl::min(4, n - t0);
                int pid[4];
                for (int i = 0; i < mm; ++i) pid[i] = pair_list[off + t0 + i];

                if (mm == 1) {
                    const sycl::float4* h_row = reinterpret_cast<const sycl::float4*>(h_act + (size_t)pid[0] * 1152);
                    float a0 = 0.0f, a1 = 0.0f;
                    for (int b = lg; b < 72; b += 8) {
                        const float sc0 = e4m3_to_f32_fast(s0[b]);
                        const float sc1 = e4m3_to_f32_fast(s1[b]);
                        const sycl::uint2 b0_2 = p0[b];
                        const sycl::uint2 b1_2 = p1[b];
                        const uint32_t g0 = b0_2.x(), g1 = b0_2.y(), u0 = b1_2.x(), u1 = b1_2.y();
                        float d0 = 0.0f, d1 = 0.0f;
                        const int hb = b << 2;
                        auto accum4_1 = [&](uint32_t gw, uint32_t uw, int off4) {
                            const sycl::float4 xv = h_row[hb + off4];
                            const sycl::float2 w0_0 = lut256[(gw >> 0) & 0xFFu];
                            const sycl::float2 w1_0 = lut256[(uw >> 0) & 0xFFu];
                            const sycl::float2 w0_1 = lut256[(gw >> 8) & 0xFFu];
                            const sycl::float2 w1_1 = lut256[(uw >> 8) & 0xFFu];
                            d0 = sycl::fma(w0_0.x(), xv.x(), d0); d1 = sycl::fma(w1_0.x(), xv.x(), d1);
                            d0 = sycl::fma(w0_0.y(), xv.y(), d0); d1 = sycl::fma(w1_0.y(), xv.y(), d1);
                            d0 = sycl::fma(w0_1.x(), xv.z(), d0); d1 = sycl::fma(w1_1.x(), xv.z(), d1);
                            d0 = sycl::fma(w0_1.y(), xv.w(), d0); d1 = sycl::fma(w1_1.y(), xv.w(), d1);
                        };
                        accum4_1(g0,       u0,       0);
                        accum4_1(g0 >> 16, u0 >> 16, 1);
                        accum4_1(g1,       u1,       2);
                        accum4_1(g1 >> 16, u1 >> 16, 3);
                        a0 = sycl::fma(d0, sc0, a0);
                        a1 = sycl::fma(d1, sc1, a1);
                    }
                    const float v0 = sg8_sum(it, a0 * outer);
                    const float v1 = sg8_sum(it, a1 * outer);
                    if (lg == 0) {
                        const float rw = topk_w[pid[0]];
                        y_pairs[(size_t)pid[0] * 2304 + 2 * rp] = v0 * rw;
                        y_pairs[(size_t)pid[0] * 2304 + 2 * rp + 1] = v1 * rw;
                    }
                } else {
                    float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
                    for (int b = lg; b < 72; b += 8) {
                        const float sc0 = e4m3_to_f32_fast(s0[b]);
                        const float sc1 = e4m3_to_f32_fast(s1[b]);
                        const sycl::uint2 b0_2 = p0[b];
                        const sycl::uint2 b1_2 = p1[b];
                        const uint32_t g0 = b0_2.x(), g1 = b0_2.y(), u0 = b1_2.x(), u1 = b1_2.y();
                        float d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
                        const int hb = b << 2;
                        auto accum4 = [&](uint32_t gw, uint32_t uw, int off4) {
                            const sycl::float2 w0_0 = lut256[(gw >> 0) & 0xFFu];
                            const sycl::float2 w0_1 = lut256[(gw >> 8) & 0xFFu];
                            const sycl::float2 w1_0 = lut256[(uw >> 0) & 0xFFu];
                            const sycl::float2 w1_1 = lut256[(uw >> 8) & 0xFFu];
                            for (int i = 0; i < mm; ++i) {
                                const sycl::float4 x = reinterpret_cast<const sycl::float4*>(h_act + (size_t)pid[i] * 1152)[hb + off4];
                                d0[i] = sycl::fma(w0_0.x(), x.x(), d0[i]); d1[i] = sycl::fma(w1_0.x(), x.x(), d1[i]);
                                d0[i] = sycl::fma(w0_0.y(), x.y(), d0[i]); d1[i] = sycl::fma(w1_0.y(), x.y(), d1[i]);
                                d0[i] = sycl::fma(w0_1.x(), x.z(), d0[i]); d1[i] = sycl::fma(w1_1.x(), x.z(), d1[i]);
                                d0[i] = sycl::fma(w0_1.y(), x.w(), d0[i]); d1[i] = sycl::fma(w1_1.y(), x.w(), d1[i]);
                            }
                        };
                        accum4(g0,       u0,       0);
                        accum4(g0 >> 16, u0 >> 16, 1);
                        accum4(g1,       u1,       2);
                        accum4(g1 >> 16, u1 >> 16, 3);
                        for (int i = 0; i < mm; ++i) {
                            a0[i] = sycl::fma(d0[i], sc0, a0[i]);
                            a1[i] = sycl::fma(d1[i], sc1, a1[i]);
                        }
                    }
                    for (int i = 0; i < mm; ++i) {
                        const float v0 = sg8_sum(it, a0[i] * outer);
                        const float v1 = sg8_sum(it, a1[i] * outer);
                        if (lg == 0) {
                            const float rw = topk_w[pid[i]];
                            y_pairs[(size_t)pid[i] * 2304 + 2 * rp] = v0 * rw;
                            y_pairs[(size_t)pid[i] * 2304 + 2 * rp + 1] = v1 * rw;
                        }
                    }
                }
            }
        });
    });
}

inline void k_moe_gu_situ_mx8_sg16_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int grf_mode) {
    if (max_uniq <= 0) return;
    const int effective_grf = (grf_mode == 1) ? 1 : 0;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> lut(sycl::range<1>(256), cgh);
        ink_cgh_parallel_for_grf(cgh, NR2(72, (size_t)max_uniq, 256), effective_grf, [=](sycl::nd_item<2> it) {
            const int y = (int)it.get_group(0);
            if (y >= n_uniq_dev[0]) return;
            const int e = uexp[y];
            const InkSyExpertDev ed = ex_layer[e];
            if (ed.gu_code != FMT_MX8) return;

            const int tid = (int)it.get_local_id(1);
            lut[tid] = e4m3_to_f32_fast((uint32_t)tid);
            sycl::group_barrier(it.get_group());

            const int sg = tid >> 4, lane = tid & 15;
            const int r = (int)it.get_group(1) * 16 + sg;
            const int off = uoff[y], n = ucnt[y];
            const uint8_t* body = ed.body_ptr;

            const uint8_t* wb = body;
            const uint8_t* sb = body + 5308416;
            const sycl::uint4* wg = reinterpret_cast<const sycl::uint4*>(wb + (size_t)(2 * r) * 2304);
            const uint8_t* sg_p = sb + (size_t)(2 * r) * 72;
            const sycl::uint4* wu = reinterpret_cast<const sycl::uint4*>(wb + (size_t)(2 * r + 1) * 2304);
            const uint8_t* su_p = sb + (size_t)(2 * r + 1) * 72;

            for (int t0 = 0; t0 < n; t0 += 2) {
                const int mm = sycl::min(2, n - t0);
                const int pid0 = pair_list[off + t0];
                const int tk0 = pid0 >> 3;
                const sycl::float4* x_row0 = reinterpret_cast<const sycl::float4*>(x_in + (size_t)tk0 * 2304);

                if (mm == 1) {
                    float ag = 0.0f, au = 0.0f;
                    // 2304 bytes = 144 uint4s -> 9 exact steps of 16 lanes x 16B (256B coalesced!)
                    for (int step = 0; step < 144; step += 16) {
                        const int c16 = step + lane;
                        const int blk = c16 >> 1;
                        const float scg = ue8m0_to_f32(sg_p[blk]);
                        const float scu = ue8m0_to_f32(su_p[blk]);
                        const sycl::uint4 wg4 = wg[c16];
                        const sycl::uint4 wu4 = wu[c16];
                        float dg = 0.0f, du = 0.0f;
                        const int xb = c16 << 2;
                        auto step4 = [&](uint32_t gw, uint32_t uw, int off4) {
                            const sycl::float4 x = x_row0[xb + off4];
                            dg = sycl::fma(lut[(gw >>  0) & 255u], x.x(), dg);
                            du = sycl::fma(lut[(uw >>  0) & 255u], x.x(), du);
                            dg = sycl::fma(lut[(gw >>  8) & 255u], x.y(), dg);
                            du = sycl::fma(lut[(uw >>  8) & 255u], x.y(), du);
                            dg = sycl::fma(lut[(gw >> 16) & 255u], x.z(), dg);
                            du = sycl::fma(lut[(uw >> 16) & 255u], x.z(), du);
                            dg = sycl::fma(lut[(gw >> 24) & 255u], x.w(), dg);
                            du = sycl::fma(lut[(uw >> 24) & 255u], x.w(), du);
                        };
                        step4(wg4.x(), wu4.x(), 0);
                        step4(wg4.y(), wu4.y(), 1);
                        step4(wg4.z(), wu4.z(), 2);
                        step4(wg4.w(), wu4.w(), 3);
                        ag = sycl::fma(dg, scg, ag);
                        au = sycl::fma(du, scu, au);
                    }
                    const float g = sg_sum(it, ag);
                    const float u = sg_sum(it, au);
                    if (lane == 0) h_act[(size_t)pid0 * 1152 + r] = situ_act(g, u);
                } else {
                    const int pid1 = pair_list[off + t0 + 1];
                    const int tk1 = pid1 >> 3;
                    const sycl::float4* x_row1 = reinterpret_cast<const sycl::float4*>(x_in + (size_t)tk1 * 2304);
                    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                    for (int step = 0; step < 144; step += 16) {
                        const int c16 = step + lane;
                        const int blk = c16 >> 1;
                        const float scg = ue8m0_to_f32(sg_p[blk]);
                        const float scu = ue8m0_to_f32(su_p[blk]);
                        const sycl::uint4 wg4 = wg[c16];
                        const sycl::uint4 wu4 = wu[c16];
                        float dg0 = 0.0f, du0 = 0.0f, dg1 = 0.0f, du1 = 0.0f;
                        const int xb = c16 << 2;
                        auto step4 = [&](uint32_t gw, uint32_t uw, int off4) {
                            const float g0 = lut[(gw >>  0) & 255u], g1 = lut[(gw >>  8) & 255u];
                            const float g2 = lut[(gw >> 16) & 255u], g3 = lut[(gw >> 24) & 255u];
                            const float u0 = lut[(uw >>  0) & 255u], u1 = lut[(uw >>  8) & 255u];
                            const float u2 = lut[(uw >> 16) & 255u], u3 = lut[(uw >> 24) & 255u];
                            const sycl::float4 x0 = x_row0[xb + off4];
                            dg0 = sycl::fma(g0, x0.x(), dg0); du0 = sycl::fma(u0, x0.x(), du0);
                            dg0 = sycl::fma(g1, x0.y(), dg0); du0 = sycl::fma(u1, x0.y(), du0);
                            dg0 = sycl::fma(g2, x0.z(), dg0); du0 = sycl::fma(u2, x0.z(), du0);
                            dg0 = sycl::fma(g3, x0.w(), dg0); du0 = sycl::fma(u3, x0.w(), du0);
                            const sycl::float4 x1 = x_row1[xb + off4];
                            dg1 = sycl::fma(g0, x1.x(), dg1); du1 = sycl::fma(u0, x1.x(), du1);
                            dg1 = sycl::fma(g1, x1.y(), dg1); du1 = sycl::fma(u1, x1.y(), du1);
                            dg1 = sycl::fma(g2, x1.z(), dg1); du1 = sycl::fma(u2, x1.z(), du1);
                            dg1 = sycl::fma(g3, x1.w(), dg1); du1 = sycl::fma(u3, x1.w(), du1);
                        };
                        step4(wg4.x(), wu4.x(), 0);
                        step4(wg4.y(), wu4.y(), 1);
                        step4(wg4.z(), wu4.z(), 2);
                        step4(wg4.w(), wu4.w(), 3);
                        ag0 = sycl::fma(dg0, scg, ag0); au0 = sycl::fma(du0, scu, au0);
                        ag1 = sycl::fma(dg1, scg, ag1); au1 = sycl::fma(du1, scu, au1);
                    }
                    const float g0v = sg_sum(it, ag0), u0v = sg_sum(it, au0);
                    const float g1v = sg_sum(it, ag1), u1v = sg_sum(it, au1);
                    if (lane == 0) {
                        h_act[(size_t)pid0 * 1152 + r] = situ_act(g0v, u0v);
                        h_act[(size_t)pid1 * 1152 + r] = situ_act(g1v, u1v);
                    }
                }
            }
        });
    });
}

inline void k_moe_dn_mx8_sg16_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs, int grf_mode) {
    if (max_uniq <= 0) return;
    const int effective_grf = (grf_mode == 1) ? 1 : 0;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> lut(sycl::range<1>(256), cgh);
        ink_cgh_parallel_for_grf(cgh, NR2(72, (size_t)max_uniq, 128), effective_grf, [=](sycl::nd_item<2> it) {
            const int yy = (int)it.get_group(0);
            if (yy >= n_uniq_dev[0]) return;
            const int e = uexp[yy];
            const InkSyExpertDev ed = ex_layer[e];
            if (ed.dn_code != FMT_MX8) return;

            const int tid = (int)it.get_local_id(1);
            lut[tid] = e4m3_to_f32_fast((uint32_t)tid);
            lut[tid + 128] = e4m3_to_f32_fast((uint32_t)(tid + 128));
            sycl::group_barrier(it.get_group());

            const int sub = tid >> 3, lg = tid & 7;
            const int rp = (int)it.get_group(1) * 16 + sub;
            const int off = uoff[yy], n = ucnt[yy];
            const uint8_t* body = ed.body_ptr;

            const uint8_t* wb = body + ed.dn_off;
            const uint8_t* sb = wb + 2654208;
            // 1152 B/row = 72 uint4s (16B); 8 lanes x 16B = 128B coalesced, 9 exact iterations!
            const sycl::uint4* w0 = reinterpret_cast<const sycl::uint4*>(wb + (size_t)(2 * rp) * 1152);
            const uint8_t* s0 = sb + (size_t)(2 * rp) * 36;
            const sycl::uint4* w1 = reinterpret_cast<const sycl::uint4*>(wb + (size_t)(2 * rp + 1) * 1152);
            const uint8_t* s1 = sb + (size_t)(2 * rp + 1) * 36;

            for (int t0 = 0; t0 < n; t0 += 4) {
                const int mm = sycl::min(4, n - t0);
                int pid[4];
                for (int i = 0; i < mm; ++i) pid[i] = pair_list[off + t0 + i];

                if (mm == 1) {
                    const sycl::float4* h_row = reinterpret_cast<const sycl::float4*>(h_act + (size_t)pid[0] * 1152);
                    float a0 = 0.0f, a1 = 0.0f;
                    for (int c16 = lg; c16 < 72; c16 += 8) {
                        const int blk = c16 >> 1;
                        const float sc0 = ue8m0_to_f32(s0[blk]);
                        const float sc1 = ue8m0_to_f32(s1[blk]);
                        const sycl::uint4 w0_4 = w0[c16];
                        const sycl::uint4 w1_4 = w1[c16];
                        float d0 = 0.0f, d1 = 0.0f;
                        const int hb = c16 << 2;
                        auto step4 = [&](uint32_t gw, uint32_t uw, int off4) {
                            const sycl::float4 x = h_row[hb + off4];
                            d0 = sycl::fma(lut[(gw >>  0) & 255u], x.x(), d0);
                            d1 = sycl::fma(lut[(uw >>  0) & 255u], x.x(), d1);
                            d0 = sycl::fma(lut[(gw >>  8) & 255u], x.y(), d0);
                            d1 = sycl::fma(lut[(uw >>  8) & 255u], x.y(), d1);
                            d0 = sycl::fma(lut[(gw >> 16) & 255u], x.z(), d0);
                            d1 = sycl::fma(lut[(uw >> 16) & 255u], x.z(), d1);
                            d0 = sycl::fma(lut[(gw >> 24) & 255u], x.w(), d0);
                            d1 = sycl::fma(lut[(uw >> 24) & 255u], x.w(), d1);
                        };
                        step4(w0_4.x(), w1_4.x(), 0);
                        step4(w0_4.y(), w1_4.y(), 1);
                        step4(w0_4.z(), w1_4.z(), 2);
                        step4(w0_4.w(), w1_4.w(), 3);
                        a0 = sycl::fma(d0, sc0, a0);
                        a1 = sycl::fma(d1, sc1, a1);
                    }
                    const float v0 = sg8_sum(it, a0);
                    const float v1 = sg8_sum(it, a1);
                    if (lg == 0) {
                        const float rw = topk_w[pid[0]];
                        y_pairs[(size_t)pid[0] * 2304 + 2 * rp] = v0 * rw;
                        y_pairs[(size_t)pid[0] * 2304 + 2 * rp + 1] = v1 * rw;
                    }
                } else {
                    float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
                    for (int c16 = lg; c16 < 72; c16 += 8) {
                        const int blk = c16 >> 1;
                        const float sc0 = ue8m0_to_f32(s0[blk]);
                        const float sc1 = ue8m0_to_f32(s1[blk]);
                        const sycl::uint4 w0_4 = w0[c16];
                        const sycl::uint4 w1_4 = w1[c16];
                        float d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
                        const int hb = c16 << 2;
                        auto step4 = [&](uint32_t gw, uint32_t uw, int off4) {
                            const float g0 = lut[(gw >>  0) & 255u], g1 = lut[(gw >>  8) & 255u];
                            const float g2 = lut[(gw >> 16) & 255u], g3 = lut[(gw >> 24) & 255u];
                            const float u0 = lut[(uw >>  0) & 255u], u1 = lut[(uw >>  8) & 255u];
                            const float u2 = lut[(uw >> 16) & 255u], u3 = lut[(uw >> 24) & 255u];
                            for (int i = 0; i < mm; ++i) {
                                const sycl::float4 x = reinterpret_cast<const sycl::float4*>(h_act + (size_t)pid[i] * 1152)[hb + off4];
                                d0[i] = sycl::fma(g0, x.x(), d0[i]); d1[i] = sycl::fma(u0, x.x(), d1[i]);
                                d0[i] = sycl::fma(g1, x.y(), d0[i]); d1[i] = sycl::fma(u1, x.y(), d1[i]);
                                d0[i] = sycl::fma(g2, x.z(), d0[i]); d1[i] = sycl::fma(u2, x.z(), d1[i]);
                                d0[i] = sycl::fma(g3, x.w(), d0[i]); d1[i] = sycl::fma(u3, x.w(), d1[i]);
                            }
                        };
                        step4(w0_4.x(), w1_4.x(), 0);
                        step4(w0_4.y(), w1_4.y(), 1);
                        step4(w0_4.z(), w1_4.z(), 2);
                        step4(w0_4.w(), w1_4.w(), 3);
                        for (int i = 0; i < mm; ++i) {
                            a0[i] = sycl::fma(d0[i], sc0, a0[i]);
                            a1[i] = sycl::fma(d1[i], sc1, a1[i]);
                        }
                    }
                    for (int i = 0; i < mm; ++i) {
                        const float v0 = sg8_sum(it, a0[i]);
                        const float v1 = sg8_sum(it, a1[i]);
                        if (lg == 0) {
                            const float rw = topk_w[pid[i]];
                            y_pairs[(size_t)pid[i] * 2304 + 2 * rp] = v0 * rw;
                            y_pairs[(size_t)pid[i] * 2304 + 2 * rp + 1] = v1 * rw;
                        }
                    }
                }
            }
        });
    });
}

// Fused w13 + SITU(4.0, 25.0) + 1/sq_xd_dn (grid: 72 x max_uniq, 256 threads = 16 SG16 -> 16 inter channels/WG)
template <class QT>
inline void k_moe_gu_situ_sg16_q(
    QT& q,
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int fmt_hint = -1) {
    if (ink_sycl_moe_spec_enabled()) {
        if (fmt_hint == FMT_SF4) {
            k_moe_gu_situ_sf4_sg16_q(q, ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act,
                                     ink_sycl_256grf_mode());
            return;
        }
        if (fmt_hint == FMT_MX8) {
            k_moe_gu_situ_mx8_sg16_q(q, ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act,
                                     ink_sycl_256grf_mode());
            return;
        }
    }
    if (ink_sycl_moe_vec_enabled()) {
        k_moe_gu_situ_sg16_vec_q(q, ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act,
                                 ink_sycl_256grf_mode());
        return;
    }
    const InkSyIqGridTable* iq_grids = iq_grid_table_dev_q(q);
    // 1152 / 16 = 72 WGs along X, max_uniq along Y
    q.parallel_for(NR2(72, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int y = (int)it.get_group(0);
        if (y >= n_uniq_dev[0]) return;
        const int sg = (int)it.get_local_id(1) >> 4, lane = (int)it.get_local_id(1) & 15;
        const int r = (int)it.get_group(1) * 16 + sg;
        if (r >= 1152) return;

        const int e = uexp[y], off = uoff[y], n = ucnt[y];
        const InkSyExpertDev ed = ex_layer[e];
        const uint8_t* body = ed.body_ptr;
        const bool is_sk_dn = (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8 && ed.dn_code != FMT_GGUF_RAW);
        const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16(body + 2 * r))) : 1.0f;

        for (int t0 = 0; t0 < n; t0 += 4) {
            const int mm = sycl::min(4, n - t0);
            int pid[4], tk[4];
            for (int i = 0; i < mm; ++i) { pid[i] = pair_list[off + t0 + i]; tk[i] = pid[i] >> 3; }
            float ag[4] = {0, 0, 0, 0}, au[4] = {0, 0, 0, 0};

            if (ed.gu_code == FMT_SF4) {
                const float* hdr = reinterpret_cast<const float*>(body);
                const float outer = hdr[0] / hdr[1];
                const uint8_t* pb = body + 16;
                const uint8_t* sb = pb + 2654208;
                const uint8_t* pg = pb + (size_t)(2 * r) * 1152;
                const uint8_t* sg_p = sb + (size_t)(2 * r) * 144;
                const uint8_t* pu = pb + (size_t)(2 * r + 1) * 1152;
                const uint8_t* su_p = sb + (size_t)(2 * r + 1) * 144;
                for (int b = lane; b < 144; b += 16) {
                    const float scg = e4m3_to_f32(sg_p[b]) * outer;
                    const float scu = e4m3_to_f32(su_p[b]) * outer;
                    const uint8_t* bg = pg + b * 8;
                    const uint8_t* bu = pu + b * 8;
                    float wg[16], wu[16];
                    for (int j = 0; j < 8; ++j) {
                        wg[2*j] = e2m1_lut(bg[j] & 15u); wg[2*j+1] = e2m1_lut(bg[j] >> 4);
                        wu[2*j] = e2m1_lut(bu[j] & 15u); wu[2*j+1] = e2m1_lut(bu[j] >> 4);
                    }
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = x_in + (size_t)tk[i] * 2304 + b * 16;
                        float dg = 0.0f, du = 0.0f;
                        for (int j = 0; j < 16; ++j) { dg += wg[j] * xp[j]; du += wu[j] * xp[j]; }
                        ag[i] += dg * scg; au[i] += du * scu;
                    }
                }
            } else if (ed.gu_code == FMT_MX8) {
                const uint8_t* wb = body;
                const uint8_t* sb = body + 5308416;
                const uint8_t* wg = wb + (size_t)(2 * r) * 2304;
                const uint8_t* sg_p = sb + (size_t)(2 * r) * 72;
                const uint8_t* wu = wb + (size_t)(2 * r + 1) * 2304;
                const uint8_t* su_p = sb + (size_t)(2 * r + 1) * 72;
                for (int b = lane; b < 72; b += 16) {
                    const float scg = ue8m0_to_f32(sg_p[b]);
                    const float scu = ue8m0_to_f32(su_p[b]);
                    const uint8_t* bg = wg + b * 32;
                    const uint8_t* bu = wu + b * 32;
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = x_in + (size_t)tk[i] * 2304 + b * 32;
                        float dg = 0.0f, du = 0.0f;
                        for (int j = 0; j < 32; ++j) { dg += e4m3_to_f32(bg[j]) * xp[j]; du += e4m3_to_f32(bu[j]) * xp[j]; }
                        ag[i] += dg * scg; au[i] += du * scu;
                    }
                }
            } else if (ed.gu_code == FMT_GGUF_RAW) {
                const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
                const uint32_t gt = hdr->gu_type;
                const size_t rb = sy_gguf_row_bytes(gt, 2304);
                const bool ilv = (hdr->flags & 1u) != 0;
                const uint8_t* rg = body + 32 + (size_t)(ilv ? (2 * r) : r) * rb;
                const uint8_t* ru = body + 32 + (size_t)(ilv ? (2 * r + 1) : (1152 + r)) * rb;
                for (int unit = lane; unit < 288; unit += 16) {
                    const int col = unit << 3;
                    float wg[8], wu[8];
                    sy_gguf_decode_8(gt, rg, col, hdr->gate_scale, wg, iq_grids);
                    sy_gguf_decode_8(gt, ru, col, hdr->up_scale, wu, iq_grids);
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = x_in + (size_t)tk[i] * 2304 + col;
                        float dg = 0.0f, du = 0.0f;
                        for (int t = 0; t < 8; ++t) { dg += wg[t] * xp[t]; du += wu[t] * xp[t]; }
                        ag[i] += dg; au[i] += du;
                    }
                }
            } else {
                const int F = ed.gu_code;
                const int SB = sk_sb_bytes(F);
                const float H = sk_half(F);
                const size_t rowb = 9ul * SB;
                const uint8_t* gu = body + 2304;
                const uint8_t* rg = gu + (size_t)(2 * r) * rowb;
                const uint8_t* ru = gu + (size_t)(2 * r + 1) * rowb;
                for (int unit = lane; unit < 288; unit += 16) {
                    const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
                    const uint8_t* bg = rg + (size_t)sbi * SB;
                    const uint8_t* bu = ru + (size_t)sbi * SB;
                    const float effg = h2f_bits(ld16(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
                    const float effu = h2f_bits(ld16(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
                    int qg[8], qu[8];
                    if (F == FMT_S2) { sk_q8_sy<FMT_S2>(bg + 6, j, qg); sk_q8_sy<FMT_S2>(bu + 6, j, qu); }
                    else if (F == FMT_S3) { sk_q8_sy<FMT_S3>(bg + 6, j, qg); sk_q8_sy<FMT_S3>(bu + 6, j, qu); }
                    else if (F == FMT_S4) { sk_q8_sy<FMT_S4>(bg + 6, j, qg); sk_q8_sy<FMT_S4>(bu + 6, j, qu); }
                    else if (F == FMT_S5) { sk_q8_sy<FMT_S5>(bg + 6, j, qg); sk_q8_sy<FMT_S5>(bu + 6, j, qu); }
                    else if (F == FMT_S6) { sk_q8_sy<FMT_S6>(bg + 6, j, qg); sk_q8_sy<FMT_S6>(bu + 6, j, qu); }
                    else { sk_q8_sy<FMT_S8>(bg + 6, j, qg); sk_q8_sy<FMT_S8>(bu + 6, j, qu); }
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = x_in + (size_t)tk[i] * 2304 + sbi * 256 + j;
                        float dg = 0.0f, du = 0.0f;
                        for (int t = 0; t < 8; ++t) { dg += ((float)qg[t] - H) * xp[t]; du += ((float)qu[t] - H) * xp[t]; }
                        ag[i] += dg * effg; au[i] += du * effu;
                    }
                }
            }

            for (int i = 0; i < mm; ++i) {
                const float g = sg_sum(it, ag[i]), u = sg_sum(it, au[i]);
                if (lane == 0) h_act[(size_t)pid[i] * 1152 + r] = situ_act(g, u) * inv_sq;
            }
        }
    });
}

// Down projection w2 (SF4 / MX8 / paired 2-row S_K SB_0..SB_8) * router weight -> y_pairs [P, 2304]
// Grid: 72 x max_uniq, 256 threads = 16 SG16 (each SG handles 1 row-pair = 2 output rows!)
template <class QT>
inline void k_moe_dn_sg16_q(
    QT& q,
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs, int fmt_hint = -1) {
    if (ink_sycl_moe_spec_enabled()) {
        if (fmt_hint == FMT_SF4) {
            k_moe_dn_sf4_sg16_q(q, ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs,
                                ink_sycl_256grf_mode());
            return;
        }
        if (fmt_hint == FMT_MX8) {
            k_moe_dn_mx8_sg16_q(q, ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs,
                                ink_sycl_256grf_mode());
            return;
        }
    }
    if (ink_sycl_moe_vec_enabled()) {
        k_moe_dn_sg16_vec_q(q, ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs,
                            ink_sycl_256grf_mode());
        return;
    }
    const InkSyIqGridTable* iq_grids = iq_grid_table_dev_q(q);
    q.parallel_for(NR2(72, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int yy = (int)it.get_group(0);
        if (yy >= n_uniq_dev[0]) return;
        const int sg = (int)it.get_local_id(1) >> 4, lane = (int)it.get_local_id(1) & 15;
        const int rp = (int)it.get_group(1) * 16 + sg;
        if (rp >= 1152) return;

        const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
        const InkSyExpertDev ed = ex_layer[e];
        const uint8_t* body = ed.body_ptr;

        for (int t0 = 0; t0 < n; t0 += 4) {
            const int mm = sycl::min(4, n - t0);
            int pid[4];
            for (int i = 0; i < mm; ++i) pid[i] = pair_list[off + t0 + i];
            float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};

            if (ed.dn_code == FMT_SF4) {
                const float* hdr = reinterpret_cast<const float*>(body);
                const float outer = hdr[2] / hdr[3];
                const uint8_t* pb = body + ed.dn_off;
                const uint8_t* sb = pb + 1327104;
                const uint8_t* p0 = pb + (size_t)(2 * rp) * 576;
                const uint8_t* s0 = sb + (size_t)(2 * rp) * 72;
                const uint8_t* p1 = pb + (size_t)(2 * rp + 1) * 576;
                const uint8_t* s1 = sb + (size_t)(2 * rp + 1) * 72;
                for (int b = lane; b < 72; b += 16) {
                    const float sc0 = e4m3_to_f32(s0[b]) * outer;
                    const float sc1 = e4m3_to_f32(s1[b]) * outer;
                    const uint8_t* b0 = p0 + b * 8;
                    const uint8_t* b1 = p1 + b * 8;
                    float w0[16], w1[16];
                    for (int j = 0; j < 8; ++j) {
                        w0[2*j] = e2m1_lut(b0[j] & 15u); w0[2*j+1] = e2m1_lut(b0[j] >> 4);
                        w1[2*j] = e2m1_lut(b1[j] & 15u); w1[2*j+1] = e2m1_lut(b1[j] >> 4);
                    }
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = h_act + (size_t)pid[i] * 1152 + b * 16;
                        float d0 = 0.0f, d1 = 0.0f;
                        for (int j = 0; j < 16; ++j) { d0 += w0[j] * xp[j]; d1 += w1[j] * xp[j]; }
                        a0[i] += d0 * sc0; a1[i] += d1 * sc1;
                    }
                }
            } else if (ed.dn_code == FMT_MX8) {
                const uint8_t* wb = body + ed.dn_off;
                const uint8_t* sb = wb + 2654208;
                const uint8_t* w0 = wb + (size_t)(2 * rp) * 1152;
                const uint8_t* s0 = sb + (size_t)(2 * rp) * 36;
                const uint8_t* w1 = wb + (size_t)(2 * rp + 1) * 1152;
                const uint8_t* s1 = sb + (size_t)(2 * rp + 1) * 36;
                for (int b = lane; b < 36; b += 16) {
                    const float sc0 = ue8m0_to_f32(s0[b]);
                    const float sc1 = ue8m0_to_f32(s1[b]);
                    const uint8_t* b0 = w0 + b * 32;
                    const uint8_t* b1 = w1 + b * 32;
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = h_act + (size_t)pid[i] * 1152 + b * 32;
                        float d0 = 0.0f, d1 = 0.0f;
                        for (int j = 0; j < 32; ++j) { d0 += e4m3_to_f32(b0[j]) * xp[j]; d1 += e4m3_to_f32(b1[j]) * xp[j]; }
                        a0[i] += d0 * sc0; a1[i] += d1 * sc1;
                    }
                }
            } else if (ed.dn_code == FMT_GGUF_RAW) {
                const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
                const uint32_t dt = hdr->dn_type;
                const size_t rb = sy_gguf_row_bytes(dt, 1152);
                const uint8_t* r0 = body + ed.dn_off + (size_t)(2 * rp) * rb;
                const uint8_t* r1 = body + ed.dn_off + (size_t)(2 * rp + 1) * rb;
                for (int unit = lane; unit < 144; unit += 16) {
                    const int col = unit << 3;
                    float w0[8], w1[8];
                    sy_gguf_decode_8(dt, r0, col, hdr->dn_scale, w0, iq_grids);
                    sy_gguf_decode_8(dt, r1, col, hdr->dn_scale, w1, iq_grids);
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = h_act + (size_t)pid[i] * 1152 + col;
                        float d0 = 0.0f, d1 = 0.0f;
                        for (int t = 0; t < 8; ++t) { d0 += w0[t] * xp[t]; d1 += w1[t] * xp[t]; }
                        a0[i] += d0; a1[i] += d1;
                    }
                }
            } else {
                const int F = ed.dn_code;
                const int SB = sk_sb_bytes(F);
                const float H = sk_half(F);
                const uint8_t* pr = body + ed.dn_off + (size_t)rp * 9ul * SB;
                for (int unit = lane; unit < 288; unit += 16) {
                    const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
                    const uint8_t* blk = pr + (size_t)sbi * SB;
                    const float eff = h2f_bits(ld16(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
                    int q[8];
                    if (F == FMT_S2) sk_q8_sy<FMT_S2>(blk + 6, j, q);
                    else if (F == FMT_S3) sk_q8_sy<FMT_S3>(blk + 6, j, q);
                    else if (F == FMT_S4) sk_q8_sy<FMT_S4>(blk + 6, j, q);
                    else if (F == FMT_S5) sk_q8_sy<FMT_S5>(blk + 6, j, q);
                    else if (F == FMT_S6) sk_q8_sy<FMT_S6>(blk + 6, j, q);
                    else sk_q8_sy<FMT_S8>(blk + 6, j, q);
                    const bool is_r1 = (unit >= 144);
                    const int col = (is_r1 ? (unit - 144) : unit) << 3;
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = h_act + (size_t)pid[i] * 1152 + col;
                        float s = 0.0f;
                        for (int t = 0; t < 8; ++t) s += ((float)q[t] - H) * xp[t];
                        if (is_r1) a1[i] += s * eff; else a0[i] += s * eff;
                    }
                }
            }

            for (int i = 0; i < mm; ++i) {
                const float v0 = sg_sum(it, a0[i]), v1 = sg_sum(it, a1[i]);
                if (lane == 0) {
                    const float rw = topk_w[pid[i]];
                    y_pairs[(size_t)pid[i] * 2304 + 2 * rp] = v0 * rw;
                    y_pairs[(size_t)pid[i] * 2304 + 2 * rp + 1] = v1 * rw;
                }
            }
        }
    });
}

inline void k_moe_gu_situ_sg16(
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int fmt_hint = -1) {
    k_moe_gu_situ_sg16_q(Q(), ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, fmt_hint);
}

inline void k_moe_dn_sg16(
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs, int fmt_hint = -1) {
    k_moe_dn_sg16_q(Q(), ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs, fmt_hint);
}

template <class QT>
inline void k_moe_reduce8_sg16_q(QT& q, const float* y_pairs, float* moe_out, int M,
                                 const InkSyExpertDev* ex_layer = nullptr, const int* topk_idx = nullptr) {
    q.parallel_for(NR2(9, (size_t)M, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int m = (int)it.get_group(0);
        const int d = (int)it.get_group(1) * 256 + (int)it.get_local_id(1);
        if (d >= 2304) return;
        float s = 0.0f;
        for (int k = 0; k < 8; ++k) {
            if (topk_idx) {
                const int e = topk_idx[m * 8 + k];
                if (e < 0 || e >= 128 || (ex_layer && ex_layer[e].body_ptr == nullptr)) continue;
            }
            s += y_pairs[((size_t)m * 8 + k) * 2304 + d];
        }
        moe_out[(size_t)m * 2304 + d] = s;
    });
}

inline void k_moe_reduce8_sg16(const float* y_pairs, float* moe_out, int M, const int* topk_idx = nullptr) {
    k_moe_reduce8_sg16_q(Q(), y_pairs, moe_out, M, nullptr, topk_idx);
}

// ============================================================================
// Opt-in Multi-Row Subgroup-Shared SWAR fp4x4 + dp4a SF4 MoE Decode + Fused Tail
// (STRATA_INK_SYCL_MOE_DP4A=1, ported from ArcAngel fast.cpp / kernels.h, adapted
//  to Strata's interleaved even/odd SF4 nibble layout and [3, C] ShortConv history).
// ============================================================================
inline bool ink_sycl_moe_dp4a_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("STRATA_INK_SYCL_MOE_DP4A");
        return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T');
    }();
    return enabled;
}

// Branchless SWAR decode: 4 NVFP4 nibbles (low 4 bits of each byte) -> 4 int8 values = 2 * E2M1 in [-12, 12]
inline int32_t ink_fp4x4_s8(uint32_t n) {
    const uint32_t m = n & 0x07070707u;
    const uint32_t gt4 = ((m + 0x03030303u) >> 3) & 0x01010101u;
    const uint32_t eq7 = ((m + 0x01010101u) >> 3) & 0x01010101u;
    const uint32_t mask = gt4 * 0xFFu;
    const uint32_t v = m + ((m & mask) - (0x04040404u & mask)) + 2u * eq7;
    const uint32_t neg = (0x80808080u - v) ^ 0x80808080u;
    const uint32_t smask = ((n >> 3) & 0x01010101u) * 0xFFu;
    return (int32_t)(v ^ ((v ^ neg) & smask));
}

// 32-element block dot of SF4 row against even/odd-permuted int8 activations (x0, x1) using dp4a_s8
inline float ink_sf4_q8_dot32(const uint8_t* p_row, const uint8_t* sc_row, int ib,
                              const sycl::int4 x0, const sycl::int4 x1) {
    const sycl::uint4 w = reinterpret_cast<const sycl::uint4*>(p_row)[ib];
    int32_t is0 = dp4a_s8(ink_fp4x4_s8(w.x()),      x0.x(), 0);
    is0         = dp4a_s8(ink_fp4x4_s8(w.x() >> 4), x0.y(), is0);
    is0         = dp4a_s8(ink_fp4x4_s8(w.y()),      x0.z(), is0);
    is0         = dp4a_s8(ink_fp4x4_s8(w.y() >> 4), x0.w(), is0);
    int32_t is1 = dp4a_s8(ink_fp4x4_s8(w.z()),      x1.x(), 0);
    is1         = dp4a_s8(ink_fp4x4_s8(w.z() >> 4), x1.y(), is1);
    is1         = dp4a_s8(ink_fp4x4_s8(w.w()),      x1.z(), is1);
    is1         = dp4a_s8(ink_fp4x4_s8(w.w() >> 4), x1.w(), is1);
    const float sc0 = e4m3_to_f32_fast(sc_row[2 * ib]);
    const float sc1 = e4m3_to_f32_fast(sc_row[2 * ib + 1]);
    return sc0 * (float)is0 + sc1 * (float)is1;
}

// Quantize n_elems (multiple of 32) float activations into block-32 int8 with even/odd packing matching Strata SF4 nibbles.
// Pre-folds 0.5f into xd[b] to cancel the 2x factor in ink_fp4x4_s8!
inline void k_quant_x_q8_1_eo_sg16_q(sycl::queue& q, const float* x, int n_elems, int8_t* xq, float* xd) {
    const int nblk = n_elems >> 5;
    if (nblk <= 0) return;
    constexpr int RPG = 16;  // 256 / 16
    const int nwg = (nblk + RPG - 1) / RPG;
    q.parallel_for(NR(nwg, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const auto sg = it.get_sub_group();
        const int b = (int)it.get_group(0) * RPG + (int)sg.get_group_linear_id();
        if (b >= nblk) return;
        const int lane = (int)sg.get_local_linear_id();
        const float v0 = x[32 * b + 2 * lane];
        const float v1 = x[32 * b + 2 * lane + 1];
        const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
        const float d = amax * (1.0f / 127.0f);
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = sycl::clamp((int)sycl::rint(v0 * id), -127, 127);
        const int q1 = sycl::clamp((int)sycl::rint(v1 * id), -127, 127);
        const int grp4 = lane >> 2;
        const int sub4 = lane & 3;
        xq[32 * b + grp4 * 8 + sub4] = (int8_t)q0;
        xq[32 * b + grp4 * 8 + 4 + sub4] = (int8_t)q1;
        if (lane == 0) xd[b] = d * 0.5f;
    });
}

struct InkMoeDp4aScratch {
    int8_t* xq = nullptr;  // [2304]
    float* xd = nullptr;   // [72]
    int8_t* hq = nullptr;  // [8 * 1152]
    float* hd = nullptr;   // [8 * 36]
    InkSyDeviceArena arena;
    void ensure() {
        if (xq) return;
        arena.reserve<int8_t>(2304);
        arena.reserve<float>(72);
        arena.reserve<int8_t>(8 * 1152);
        arena.reserve<float>(8 * 36);
        arena.allocate();
        xq = arena.claim<int8_t>(2304);
        xd = arena.claim<float>(72);
        hq = arena.claim<int8_t>(8 * 1152);
        hd = arena.claim<float>(8 * 36);
    }
};

inline InkMoeDp4aScratch& moe_dp4a_scratch() {
    static InkMoeDp4aScratch s;
    s.ensure();
    return s;
}

// Multi-row SG16 SF4 Gate+Up+SITU for M==1 (8 chosen experts):
// GR=4 rows/SG, lanes 0..7 = gate rows r0..r0+3, lanes 8..15 = up rows r0..r0+3.
// Each 32-value Q8_1 activation block is loaded once and reused across 8 weight rows (4 gate + 4 up).
inline void k_moe_gu_situ_sf4_dp4a_sg16_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const int* topk_idx,
    const int8_t* xq, const float* xd, float* h_act) {
    constexpr int GR = 4;
    constexpr int kInter = 1152;
    constexpr int nsg_tot = 8 * (kInter / GR);  // 2304 SGs
    constexpr int RPG = 16;                     // 256 threads / 16
    constexpr int nwg = nsg_tot / RPG;          // 144 WGs
    q.parallel_for(NR(nwg, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const auto sg = it.get_sub_group();
        const int gid = (int)it.get_group(0) * RPG + (int)sg.get_group_linear_id();
        const int lane = (int)sg.get_local_linear_id();
        const int half_id = lane >> 3;  // 0 = gate, 1 = up
        const int l8 = lane & 7;
        const int k = gid / (kInter / GR);
        const int r0 = (gid % (kInter / GR)) * GR;
        const int e = topk_idx[k];
        if (e < 0 || e >= 128) {
            if (lane < GR) h_act[(size_t)k * kInter + r0 + lane] = 0.0f;
            return;
        }
        const InkSyExpertDev ed = ex_layer[e];
        const uint8_t* body = ed.body_ptr;
        const float* hdr = reinterpret_cast<const float*>(body);
        const float outer = (hdr[1] != 0.0f) ? (hdr[0] / hdr[1]) : 0.0f;
        const uint8_t* pb = body + 16;
        const uint8_t* sb = pb + 2654208;

        const uint8_t* pr[GR];
        const uint8_t* sr[GR];
#pragma unroll
        for (int r = 0; r < GR; ++r) {
            const size_t row = (size_t)(2 * (r0 + r) + half_id);
            pr[r] = pb + row * 1152;
            sr[r] = sb + row * 144;
        }

        float acc[GR] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int ib = l8; ib < 72; ib += 8) {
            const sycl::int4* xv = reinterpret_cast<const sycl::int4*>(xq + 32 * ib);
            const sycl::int4 x0 = xv[0], x1 = xv[1];
            const float xdb = xd[ib];
#pragma unroll
            for (int r = 0; r < GR; ++r) {
                acc[r] = sycl::fma(ink_sf4_q8_dot32(pr[r], sr[r], ib, x0, x1), xdb, acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < GR; ++r) {
            acc[r] += sycl::permute_group_by_xor(sg, acc[r], 4);
            acc[r] += sycl::permute_group_by_xor(sg, acc[r], 2);
            acc[r] += sycl::permute_group_by_xor(sg, acc[r], 1);
            const float gg = sycl::select_from_group(sg, acc[r], 0) * outer;
            const float uu = sycl::select_from_group(sg, acc[r], 8) * outer;
            if (lane == r) h_act[(size_t)k * kInter + r0 + r] = situ_act(gg, uu);
        }
    });
}

// Multi-row SG16 SF4 Down + 8-Expert Reduce + Optional Fused 4-tap ShortConv + Residual Add for M==1:
// DR=2 output rows/SG, one balanced run over all 8*36 = 288 blocks (exact 18 iterations/lane).
// If sc_static_w != nullptr: fuses 4-tap ShortConv (updating sc_hist_f32 or sc_hist_bf16) + residual add into out_buf!
// Otherwise: writes reduced MoE output directly to out_buf (fusing w2 + reduce8).
inline void k_moe_dn_sf4_dp4a_fused_sg16_q(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const int* topk_idx, const float* topk_w,
    const int8_t* hq, const float* hd, float* out_buf,
    const float* sc_static_w = nullptr, float* sc_hist_f32 = nullptr, uint16_t* sc_hist_bf16 = nullptr,
    const int* slot_ids = nullptr, const float* res_in = nullptr) {
    constexpr int DR = 2;
    constexpr int D = 2304;
    constexpr int kNB = 36;           // 1152 / 32
    constexpr int nsg_tot = D / DR;   // 1152 SGs
    constexpr int RPG = 16;           // 256 / 16
    constexpr int nwg = nsg_tot / RPG;  // 72 WGs
    const bool fuse_tail = (sc_static_w != nullptr && slot_ids != nullptr && res_in != nullptr);
    q.parallel_for(NR(nwg, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const auto sg = it.get_sub_group();
        const int i0 = ((int)it.get_group(0) * RPG + (int)sg.get_group_linear_id()) * DR;
        const int lane = (int)sg.get_local_linear_id();

        float y[DR] = {0.0f, 0.0f};
        for (int u = lane; u < 8 * kNB; u += 16) {
            const int k = u / kNB;
            const int ub = u % kNB;
            const int e = topk_idx[k];
            if (e < 0 || e >= 128) continue;
            const InkSyExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;
            if (!body) continue;
            const float* hdr = reinterpret_cast<const float*>(body);
            const float outer = (hdr[3] != 0.0f) ? (hdr[2] / hdr[3]) : 0.0f;
            const float f = hd[u] * topk_w[k] * outer;
            const uint8_t* pb = body + ed.dn_off;
            const uint8_t* sb = pb + 1327104;
            const sycl::int4* xv = reinterpret_cast<const sycl::int4*>(hq + (size_t)u * 32);
            const sycl::int4 x0 = xv[0], x1 = xv[1];
#pragma unroll
            for (int r = 0; r < DR; ++r) {
                const size_t row = (size_t)(i0 + r);
                y[r] = sycl::fma(ink_sf4_q8_dot32(pb + row * 576, sb + row * 72, ub, x0, x1), f, y[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < DR; ++r) {
            const float yy = sycl::reduce_over_group(sg, y[r], sycl::plus<float>());
            if (lane == r) {
                const int c = i0 + r;
                if (fuse_tail) {
                    const int slot = slot_ids[0];
                    const float* sw = sc_static_w + (size_t)c * 4;
                    float h0, h1, h2;
                    if (sc_hist_bf16 != nullptr) {
                        uint16_t* h = sc_hist_bf16 + (size_t)slot * 3 * D;
                        h0 = bf16_to_f32(h[0 * D + c]);
                        h1 = bf16_to_f32(h[1 * D + c]);
                        h2 = bf16_to_f32(h[2 * D + c]);
                        const uint32_t cb = sycl::bit_cast<uint32_t>(yy);
                        const uint16_t yy16 = (uint16_t)((cb + 0x7FFFu + ((cb >> 16) & 1u)) >> 16);
                        h[0 * D + c] = h[1 * D + c];
                        h[1 * D + c] = h[2 * D + c];
                        h[2 * D + c] = yy16;
                    } else {
                        float* h = sc_hist_f32 + (size_t)slot * 3 * D;
                        h0 = h[0 * D + c];
                        h1 = h[1 * D + c];
                        h2 = h[2 * D + c];
                        h[0 * D + c] = h1;
                        h[1 * D + c] = h2;
                        h[2 * D + c] = yy;
                    }
                    const float acc = h0 * sw[0] + h1 * sw[1] + h2 * sw[2] + yy * sw[3];
                    out_buf[c] = res_in[c] + (yy + acc) * 0.4472135954999579f;
                } else {
                    out_buf[c] = yy;
                }
            }
        }
    });
}

}  // namespace ink_sycl
