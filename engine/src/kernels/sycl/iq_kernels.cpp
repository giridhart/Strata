// src/kernels/cuda/iq_kernels.cu - see include/strata/kernels/iq_kernels.hpp.
//
// The dot products (vec_dot_*_q8_1), the dequantizers and the q8_1 quantizer are transcribed from llama.cpp
// (ggml/src/ggml-cuda/vecdotq.cuh, dequantize.cuh, quantize.cu at the commit in third_party/ggml/VERSION.txt;
// MIT license, third_party/ggml/LICENSE).  The block structs and codebook grids come from its ggml-common.h,
// included unchanged.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include "strata/core/sycl_arch.hpp"
#include "strata/core/sycl_doorbell.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/iq4_lut.hpp"

#define GGML_COMMON_DECL_SYCL
#define GGML_COMMON_IMPL_SYCL
#include "ggml-common.h"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <type_traits>

namespace strata::kernels {
namespace {

inline int dp4a(int a, int b, int c) {
    auto va = sycl::vec<int, 1>(a).as<sycl::vec<int8_t, 4>>().convert<int>();
    auto vb = sycl::vec<int, 1>(b).as<sycl::vec<int8_t, 4>>().convert<int>();
    return c + va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
}

inline unsigned int byte_permute(unsigned int a, unsigned int b, unsigned int s) {
    const uint64_t v = ((uint64_t)b << 32) | a;
    return (unsigned int)((((v >> ((s & 0x7) * 8)) & 0xff)) | ((((v >> (((s >> 4) & 0x7) * 8)) & 0xff) << 8)) |
                          ((((v >> (((s >> 8) & 0x7) * 8)) & 0xff) << 16)) |
                          ((((v >> (((s >> 12) & 0x7) * 8)) & 0xff) << 24)));
}

template <typename VecT, class BinaryOperation>
inline unsigned int vectorized_binary(unsigned int a, unsigned int b, const BinaryOperation binary_op) {
    sycl::vec<unsigned int, 1> v0{a}, v1{b};
    auto v2 = v0.as<VecT>();
    auto v3 = v1.as<VecT>();
    auto res = binary_op(v2, v3);
    return res.template as<VecT>().template as<sycl::vec<unsigned int, 1>>()[0];
}

inline int swar_ne4(unsigned x) {
    x = (x | (x >> 4)) & 0x0F0F0F0Fu;
    x = (x | (x >> 2)) & 0x03030303u;
    x = (x | (x >> 1)) & 0x01010101u;
    return (int)(x * 0xFFu);
}
inline uint32_t sgn01(uint32_t n) { return (n * 0x00204081u) & 0x01010101u; }
inline int swar_sub4(unsigned a, unsigned s) {
    return (int)(((a & 0x7F7F7F7Fu) + (s & 0x01010101u)) ^ (a & 0x80808080u));
}
inline sycl::int2 load8_a2(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    const uint32_t w0 = q[0], w1 = q[1];
    if (!(a & 2)) return sycl::int2((int)w0, (int)w1);
    const uint32_t w2 = q[2];
    return sycl::int2((int)((w0 >> 16) | (w1 << 16)), (int)((w1 >> 16) | (w2 << 16)));
}
inline int load4_a2(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    const uint32_t w0 = q[0];
    if (!(a & 2)) return (int)w0;
    return (int)((w0 >> 16) | (q[1] << 16));
}

static sycl::queue default_queue{sycl::property::queue::in_order()};

void check(const char* /*what*/) {}

// ---------------------------------------------------------------- llama.cpp helpers (vecdotq.cuh)
inline int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*)x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
inline int get_int_b4(const void* x, const int& i32) { return ((const int*)x)[i32]; }
inline uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = sycl::popcount(v) & 1;
    const uint32_t s = v ^ p << 7;
    return s * 0x01010101;
}
inline sycl::int2 get_int_from_table_16(const int& q4, const int8_t* table) {
    const uint32_t* table32 = (const uint32_t*)table;
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = byte_permute(table32[0], table32[1], q4 >> shift);
        const uint32_t high = byte_permute(table32[2], table32[3], q4 >> shift);
        tmp[i] = byte_permute(low, high, low_high_selection_indices >> shift);
    }
    return sycl::int2(byte_permute(tmp[0], tmp[1], 0x6420), byte_permute(tmp[0], tmp[1], 0x7531));
}
#define ggml_cuda_dp4a(a, b, c) dp4a((a), (b), (c))

#ifndef STRATA_Q2_WORD_FAST
#define STRATA_Q2_WORD_FAST 1
#endif
inline sycl::int2 q2_decode8(uint16_t q) {
#if STRATA_Q2_WORD_FAST
    const auto decode4 = [](uint32_t c) {
        c &= 0xFFu;
        c = (c | (c << 12)) & 0x000F000Fu;
        c = (c | (c << 6)) & 0x03030303u;
        return (int) ((c + 0x7F7F7F7Fu) ^ 0x80808080u);
    };
    return sycl::int2(decode4(q), decode4(q >> 8));
#else
    const int qe = byte_permute(0x020100FF, 0x020100FF, q);
    const int qo = byte_permute(0x020100FF, 0x020100FF, q >> 2);
    return sycl::int2(byte_permute(qe, qo, 0x5140),
                      byte_permute(qe, qo, 0x7362));
#endif
}

#ifndef STRATA_IQ3S_SIGN_FAST
#define STRATA_IQ3S_SIGN_FAST 1
#endif
#ifndef STRATA_IQ3S_SIGN_APPLY_FAST
#define STRATA_IQ3S_SIGN_APPLY_FAST 1
#endif
inline int iq3s_sign_mask(unsigned nibble) {
#if STRATA_IQ3S_SIGN_FAST
    const unsigned bits = (nibble & 0x0Fu) * 0x00204081u & 0x01010101u;
    return (int) ((bits << 8) - bits);
#else
    return swar_ne4((nibble & 1u) | ((nibble & 2u) << 8) |
                    ((nibble & 4u) << 16) | ((nibble & 8u) << 24));
#endif
}
inline int iq3s_apply_sign(unsigned grid, unsigned sign) {
#if STRATA_IQ3S_SIGN_APPLY_FAST
    return (int) ((grid ^ sign) + (sign & 0x01010101u));
#else
    return swar_sub4(grid ^ sign, sign);
#endif
}

#ifndef STRATA_IQ4NL_LUT_SWAR
#define STRATA_IQ4NL_LUT_SWAR 1
#endif
[[maybe_unused]] inline uint32_t iq4nl_lut4(uint32_t q4) {
#if STRATA_IQ4NL_LUT_SWAR
    return iq4_lut4_swar(q4);
#else
    constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    uint32_t r = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t n = (q4 >> (8 * i)) & 0xF;
        const uint32_t t = n < 4 ? t0 : n < 8 ? t1 : n < 12 ? t2 : t3;
        r |= ((t >> (8 * (n & 3))) & 0xFF) << (8 * i);
    }
    return r;
#endif
}

// ---------------------------------------------------------------- the dot products (vecdotq.cuh)
inline float vec_dot_q2_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                               const int& iqs) {
    const block_q2_0* bq2_0 = (const block_q2_0*)vbq + kbx;
    const float d2 = bq2_0->d;
    const int16_t* qs = (const int16_t*)bq2_0->qs + iqs * 4;
    const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
        const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
        const sycl::int2 w = q2_decode8((uint16_t) q);
        sumi = ggml_cuda_dp4a(u, w.x(), sumi);
        sumi = ggml_cuda_dp4a(v, w.y(), sumi);
    }
    const float d8 = (bq8_1_chunk->ds)[0];
    return d2 * d8 * sumi;
}

#ifndef STRATA_IQ_XXS_SGNMUL
#define STRATA_IQ_XXS_SGNMUL 1
#endif

inline float vec_dot_iq2_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                                  const int& iqs) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*)vbq + kbx;
    const sycl::int2 qq = load8_a2((const uint8_t*)bq2->qs + 4 * iqs);
    const uint32_t q2 = (uint32_t)qq.x(), aux32 = (uint32_t)qq.y();
    int sumi = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t gi = (q2 >> (8 * k)) & 0xFF;
        const sycl::uint2 grid_pos = ((const sycl::uint2*)iq2xxs_grid)[gi];
#if STRATA_IQ_XXS_SGNMUL
        const uint32_t c7 = (aux32 >> (7 * k)) & 0x7F;
        const uint32_t sb = c7 | ((sycl::popcount(c7) & 1u) << 7);
        const uint32_t t0 = sgn01(sb & 0x0F), t1 = sgn01(sb >> 4);
        const int grid0 = (int)((grid_pos.x() ^ (t0 * 0xFFu)) + t0);
        const int grid1 = (int)((grid_pos.y() ^ (t1 * 0xFFu)) + t1);
#else
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k));
#if STRATA_IQ3S_SIGN_FAST
        const int signs0 = iq3s_sign_mask(signs);
        const int signs1 = iq3s_sign_mask(signs >> 4);
#else
        const int signs0 = vectorized_binary<sycl::uchar4>(signs & 0x08040201, 0, std::not_equal_to<>());
        const int signs1 = vectorized_binary<sycl::uchar4>(signs & 0x80402010, 0, std::not_equal_to<>());
#endif
        const int grid0 = iq3s_apply_sign(grid_pos.x(), signs0);
        const int grid1 = iq3s_apply_sign(grid_pos.y(), signs1);
#endif
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, 2 * k + 0);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, 2 * k + 1);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d =
        sycl::vec<sycl::half, 1>(bq2->d).convert<float, sycl::rounding_mode::automatic>()[0] * (bq8_1[iqs / 2].ds)[0];
    return d * sumi;
}

inline float vec_dot_iq2_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                                 const int& iqs) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*)vbq + kbx;
    const uint16_t* q2 = (const uint16_t*)bq2->qs + 2 * iqs;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const sycl::uint2 grid_pos = ((const sycl::uint2*)iq2xs_grid)[q2[l0 / 2] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
#if STRATA_IQ3S_SIGN_FAST
        const int signs0 = iq3s_sign_mask(signs);
        const int signs1 = iq3s_sign_mask(signs >> 4);
#else
        const int signs0 = vectorized_binary<sycl::uchar4>(signs & 0x08040201, 0, std::not_equal_to<>());
        const int signs1 = vectorized_binary<sycl::uchar4>(signs & 0x80402010, 0, std::not_equal_to<>());
#endif
        const int grid_l = iq3s_apply_sign(grid_pos.x(), signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int grid_h = iq3s_apply_sign(grid_pos.y(), signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d =
        sycl::vec<sycl::half, 1>(bq2->d).convert<float, sycl::rounding_mode::automatic>()[0] * (bq8_1[iqs / 2].ds)[0];
    return d * sumi;
}

inline float vec_dot_iq2_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                                const int& iqs) {
    const block_iq2_s* bq2 = (const block_iq2_s*)vbq + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*)&qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*)&signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int* grid_pos = (const int*)(iq2s_grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
#if STRATA_IQ3S_SIGN_FAST
        const int signs0 = iq3s_sign_mask(signs_packed_8[l0 / 2]);
        const int signs1 = iq3s_sign_mask(signs_packed_8[l0 / 2] >> 4);
#else
        const int signs0 = vectorized_binary<sycl::uchar4>(((signs_packed_8[l0 / 2] & 0x03) << 7) |
                                                               ((signs_packed_8[l0 / 2] & 0x0C) << 21),
                                                           0x00000000, std::not_equal_to<>());
        const int signs1 = vectorized_binary<sycl::uchar4>(((signs_packed_8[l0 / 2] & 0x30) << 3) |
                                                               ((signs_packed_8[l0 / 2] & 0xC0) << 17),
                                                           0x00000000, std::not_equal_to<>());
#endif
        const int grid_l = iq3s_apply_sign(grid_pos[0], signs0);
        const int grid_h = iq3s_apply_sign(grid_pos[1], signs1);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d =
        sycl::vec<sycl::half, 1>(bq2->d).convert<float, sycl::rounding_mode::automatic>()[0] * (bq8_1[iqs / 2].ds)[0];
    return d * sumi;
}

inline float vec_dot_iq3_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                                  const int& iqs) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*)vbq + kbx;
    const sycl::int2 q3_packed = sycl::int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*)&q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const sycl::int2 grid_pos = sycl::int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
#if STRATA_IQ3S_SIGN_FAST
        const int signs0 = iq3s_sign_mask(signs);
        const int signs1 = iq3s_sign_mask(signs >> 4);
#else
        const int signs0 = vectorized_binary<sycl::uchar4>(signs & 0x08040201, 0, std::not_equal_to<>());
        const int signs1 = vectorized_binary<sycl::uchar4>(signs & 0x80402010, 0, std::not_equal_to<>());
#endif
        const int grid_l = iq3s_apply_sign(grid_pos.x(), signs0);
        const int grid_h = iq3s_apply_sign(grid_pos.y(), signs1);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d =
        sycl::vec<sycl::half, 1>(bq3->d).convert<float, sycl::rounding_mode::automatic>()[0] * (bq8_1[iqs / 2].ds)[0];
    return d * sumi;
}

inline float vec_dot_iq3_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                                const int& iqs) {
    const block_iq3_s* bq3 = (const block_iq3_s*)vbq + kbx;
    const sycl::int2 qs_packed = sycl::int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*)&qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*)&signs_packed_32;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const sycl::int2 grid_pos = sycl::int2(iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                               iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
#if STRATA_IQ3S_SIGN_FAST
        const int signs0 = iq3s_sign_mask(signs_packed_8[l0 / 2]);
        const int signs1 = iq3s_sign_mask(signs_packed_8[l0 / 2] >> 4);
#else
        const int signs0 = vectorized_binary<sycl::uchar4>(((signs_packed_8[l0 / 2] & 0x03) << 7) |
                                                               ((signs_packed_8[l0 / 2] & 0x0C) << 21),
                                                           0x00000000, std::not_equal_to<>());
        const int signs1 = vectorized_binary<sycl::uchar4>(((signs_packed_8[l0 / 2] & 0x30) << 3) |
                                                               ((signs_packed_8[l0 / 2] & 0xC0) << 17),
                                                           0x00000000, std::not_equal_to<>());
#endif
        const int grid_l = iq3s_apply_sign(grid_pos.x(), signs0);
        const int grid_h = iq3s_apply_sign(grid_pos.y(), signs1);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    const float d =
        sycl::vec<sycl::half, 1>(bq3->d).convert<float, sycl::rounding_mode::automatic>()[0] * (bq8_1[iqs / 2].ds)[0];
    return d * sumi;
}

inline float vec_dot_iq1_m_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                                const int& iqs) {
    const block_iq1_m* bq1 = (const block_iq1_m*)vbq + kbx;
    const int qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*)&qs_packed;
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | ((qhl & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi[l0 / 4] = ggml_cuda_dp4a(grid0, u0, sumi[l0 / 4]);
        sumi[l0 / 4] = ggml_cuda_dp4a(grid1, u1, sumi[l0 / 4]);
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        int sumy = 0;
        sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
        sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
        sumf[l0 / 4] += delta * sumy;
    }
    const uint16_t* sc = (const uint16_t*)bq1->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d =
        sycl::vec<sycl::half, 1>(scale.f16).convert<float, sycl::rounding_mode::automatic>()[0] * (bq8_1[iqs].ds)[0];
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

inline float vec_dot_iq4_nl_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                                 const int& iqs) {
    const block_iq4_nl* bq4 = (const block_iq4_nl*)vbq + kbx;
    const int* q8 = (const int*)bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int aux_q4 = get_int_b2(bq4->qs, iqs + l);
        const sycl::int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        sumi = ggml_cuda_dp4a(v.x(), q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y(), q8[l + 4], sumi);
    }
    const float d =
        sycl::vec<sycl::half, 1>(bq4->d).convert<float, sycl::rounding_mode::automatic>()[0] * (bq8_1->ds)[0];
    return d * sumi;
}

// IQ4_XS: 256 values as 8 sub-blocks of 32 (6-bit scale each); one call covers one sub-block (iqs = 4 * sub-block),
// and `bq8_1` is the super-block's first q8_1 block, so the call's activation is bq8_1[iqs / 4].  The GSQ-RCO IQ3_S
// file keeps one layer's routed gate/up experts in this format.
inline float vec_dot_iq4_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                                 const int& iqs) {
    const block_iq4_xs* bq4 = (const block_iq4_xs*)vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const sycl::int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
        sumi = ggml_cuda_dp4a(v.x(), u0, sumi);
        sumi = ggml_cuda_dp4a(v.y(), u1, sumi);
    }
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d =
        sycl::vec<sycl::half, 1>(bq4->d).convert<float, sycl::rounding_mode::automatic>()[0] * (bq8_1[iqs / 4].ds)[0];
    return d * sumi;
}

// ---------------------------------------------------------------- Unsloth's UD-Q4_K_XL experts
// Q4_K / Q5_K gate/up and Q5_1 / Q8_0 down: llama.cpp's vec_dot_*_q8_1 (vecdotq.cuh, VDR 2 each), transcribed; the
// Q5_1 min term is the one departure (below).  Via eddoursul/Strata 8029fa9 (iq_dot.cuh) and #255 (Q8_0,
// gopinath87607), which agree with llama.cpp and with each other.
constexpr int VDR_Q4_K = 2, VDR_Q5_K = 2, VDR_Q5_1 = 2, VDR_Q5_0 = 2, VDR_Q4_1 = 2, VDR_Q4_0 = 2, VDR_Q8_0 = 2, VDR_Q6_K = 1;

inline float vec_dot_q4_K_q8_1_impl_vmmq(const int* __restrict__ v, const int* __restrict__ u,
                                         const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m,
                                         const sycl::half2& dm4, const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        /*
        DPCT1064:322: Migrated __dp4a call is used in a macro/template
        definition and may not be valid for all macro/template uses. Adjust the
        code.
        */
        const int dot1 = ggml_cuda_dp4a(v1i, u[2 * i + 1], ggml_cuda_dp4a(v0i, u[2 * i + 0], 0));
        /*
        DPCT1064:323: Migrated __dp4a call is used in a macro/template
        definition and may not be valid for all macro/template uses. Adjust the
        code.
        */
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * i + 1], ggml_cuda_dp4a(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);  // the min times the sum of the QUANTIZED activations
    }
    const sycl::float2 dm4f = dm4.template convert<float, sycl::rounding_mode::automatic>();
    return dm4f.x() * sumf_d - dm4f.y() * sumf_m;
}
inline float vec_dot_q5_K_q8_1_impl_vmmq(const int* __restrict__ vl, const int* __restrict__ vh,
                                         const int* __restrict__ u, const uint8_t* __restrict__ sc,
                                         const uint8_t* __restrict__ m, const sycl::half2& dm5,
                                         const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        /*
        DPCT1064:324: Migrated __dp4a call is used in a macro/template
        definition and may not be valid for all macro/template uses. Adjust the
        code.
        */
        const int dot1 = ggml_cuda_dp4a(v0i, u[2 * i + 0], ggml_cuda_dp4a(v1i, u[2 * i + 1], 0));
        /*
        DPCT1064:325: Migrated __dp4a call is used in a macro/template
        definition and may not be valid for all macro/template uses. Adjust the
        code.
        */
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * i + 0], ggml_cuda_dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const sycl::float2 dm5f = dm5.template convert<float, sycl::rounding_mode::automatic>();
    return dm5f.x() * sumf_d - dm5f.y() * sumf_m;
}
// the 6-bit scales and mins of the 32-value group pair bq8_offset / 2, branchless (llama.cpp; shared by Q4_K, Q5_K)
inline void k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = (const uint16_t*)scales8;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
    aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}
inline float vec_dot_q4_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                               const int& iqs) {
    const block_q4_K* bq4_K = (const block_q4_K*)vbq + kbx;
    int v[2];
    int u[2 * QR4_K];
    float d8[QR4_K];
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int* q4 = (const int*)(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = q4[0];
    v[1] = q4[4];
    uint16_t aux[2];
    k_scale_min(bq4_K->scales, bq8_offset, aux);
    const uint8_t* sc = (const uint8_t*)aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = (bq8i->ds)[0];
        const int* q8 = (const int*)bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, bq4_K->dm, d8);
}
inline float vec_dot_q5_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                               const int& iqs) {
    const block_q5_K* bq5_K = (const block_q5_K*)vbq + kbx;
    int vl[2];
    int vh[2];
    int u[2 * QR5_K];
    float d8[QR5_K];
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    const int* ql = (const int*)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = (const int*)(bq5_K->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
    uint16_t aux[2];
    k_scale_min(bq5_K->scales, bq8_offset, aux);
    const uint8_t* sc = (const uint8_t*)aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = (bq8i->ds)[0];
        const int* q8 = (const int*)bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, m, bq5_K->dm, d8);
}
// Q5_0: llama.cpp's integer chain (vecdotq.cuh vec_dot_q5_0_q8_1_impl), but the constant -16 per-weight offset multiplies
// the sum of the QUANTIZED activations (dp4a with 0x01010101, times d8), like the Q5_1 and Q4_0 paths and ggml-cpu's q8_0
// dot, instead of the q8_1 block's `ds.y` (the sum of the ORIGINAL activations, upstream CUDA).  Round 0214 (owner's yes,
// 11-05): the original sum does not see the activations' rounding, which the experts' SwiGLU outputs (not zero-mean)
// make large: the whole-expert error with Q5_0 down was 2.1e-2 .. 3.1e-2 against 1.2e-2 for every other down type, and the
// GPU now agrees with the CPU path (UD-IQ4_XS, UD-Q3_K_XL).  Result: d5 * d8 * (sumi - 16 * sumu).
inline float vec_dot_q5_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                               const int& kbx, const int& iqs) {
    const block_q5_0* bq5_0 = (const block_q5_0*)vbq + kbx;
    int sumi = 0, sumu = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q5_0; ++i) {
        const int vl = get_int_b2(bq5_0->qs, iqs + i);
        const int vh = get_int_b2(bq5_0->qh, 0) >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi0, u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi1, u1, sumi);
        sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));
    }
    const float d5 = sycl::vec<sycl::half, 1>(bq5_0->d).convert<float, sycl::rounding_mode::automatic>()[0];
    const float d8 = (bq8_1->ds)[0];
    return d5 * d8 * (float)(sumi - 16 * sumu);
}
// Q5_1: llama.cpp's integer chain, but the min term multiplies the sum of the QUANTIZED activations (dp4a with
// 0x01010101, times d8) instead of the q8_1 block's `ds.y`, which our quantizer (like llama.cpp's) fills with the sum
// of the ORIGINAL activations.  That is ggml-cpu's convention (its q8_1 `s` is d * sum(q)) and the one the K-quant
// mins above use; the scaled and the min term then see the same activation (eddoursul/Strata measured 1.1-1.2%
// against 1.9% relative error per expert).  Result: sumi * (d5 * d8) + sumu * (m5 * d8).
inline float vec_dot_q5_1_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                               const int& iqs) {
    const block_q5_1* bq5_1 = (const block_q5_1*)vbq + kbx;
    int sumi = 0, sumu = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q5_1; ++i) {
        const int vl = get_int_b4(bq5_1->qs, iqs + i);
        const int vh = get_int_b4(bq5_1->qh, 0) >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        /*
        DPCT1064:326: Migrated __dp4a call is used in a macro/template
        definition and may not be valid for all macro/template uses. Adjust the
        code.
        */
        sumi = ggml_cuda_dp4a(vi0, u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi1, u1, sumi);
        /*
        DPCT1064:327: Migrated __dp4a call is used in a macro/template
        definition and may not be valid for all macro/template uses. Adjust the
        code.
        */
        sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));
    }
    const sycl::float2 dm5 = (bq5_1->dm).template convert<float, sycl::rounding_mode::automatic>();
    const float d8 = (bq8_1->ds)[0];
    return sumi * (dm5.x() * d8) + sumu * (dm5.y() * d8);
}
inline int vsubss4(int a, int b) {
    auto va = sycl::vec<int, 1>(a).as<sycl::vec<int8_t, 4>>();
    auto vb = sycl::vec<int, 1>(b).as<sycl::vec<int8_t, 4>>();
    auto vr = sycl::sub_sat(va, vb);
    return vr.as<sycl::vec<int, 1>>()[0];
}

inline float vec_dot_q6_K_q8_1_impl_mmvq(const int vl, const int vh, const int* __restrict__ u,
                                         const int8_t* __restrict__ scales, const float d,
                                         const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (ggml_cuda_dp4a(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

inline float vec_dot_q6_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                               const int& kbx, const int& iqs) {
    const block_q6_K* bq6_K = (const block_q6_K*)vbq + kbx;
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int vl = get_int_b2(bq6_K->ql, iqs);
    const int vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
    const int8_t* scales = bq6_K->scales + scale_offset;
    int u[QR6_K];
    float d8[QR6_K];
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        u[i] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
        d8[i] = (bq8_1[bq8_offset + 2 * i].ds)[0];
    }
    return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales,
        sycl::vec<sycl::half, 1>(bq6_K->d).convert<float, sycl::rounding_mode::automatic>()[0], d8);
}
inline int q4_0_centred(const int v) {
    const uint32_t b = (uint32_t)v ^ 0x08080808u;
    return (int)(b | ((b & 0x08080808u) * 0x1Eu));  // sign-extend each nibble into its byte (0x08 * 0x1E = 0xF0)
}
inline float vec_dot_q4_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                               const int& kbx, const int& iqs) {
    const block_q4_0* bq4 = (const block_q4_0*)vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q4_0; ++i) {
        const int v = get_int_b2(bq4->qs, iqs + i);
        sumi = ggml_cuda_dp4a(q4_0_centred((v >> 0) & 0x0F0F0F0F), get_int_b4(bq8_1->qs, iqs + i), sumi);
        sumi = ggml_cuda_dp4a(q4_0_centred((v >> 4) & 0x0F0F0F0F), get_int_b4(bq8_1->qs, iqs + i + QI4_0), sumi);
    }
    const float d = sycl::vec<sycl::half, 1>(bq4->d).convert<float, sycl::rounding_mode::automatic>()[0];
    return d * (bq8_1->ds)[0] * sumi;
}
inline float vec_dot_q4_1_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                               const int& kbx, const int& iqs) {
    const block_q4_1* bq4_1 = (const block_q4_1*)vbq + kbx;
    int sumi = 0, sumu = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q4_1; ++i) {
        const int v = get_int_b4(bq4_1->qs, iqs + i);
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI4_1);
        sumi = ggml_cuda_dp4a((v >> 0) & 0x0F0F0F0F, u0, sumi);
        sumi = ggml_cuda_dp4a((v >> 4) & 0x0F0F0F0F, u1, sumi);
        sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));
    }
    const sycl::float2 dm4 = (bq4_1->dm).template convert<float, sycl::rounding_mode::automatic>();
    const float d8 = (bq8_1->ds)[0];
    return sumi * (dm4.x() * d8) + sumu * (dm4.y() * d8);
}
inline float vec_dot_q8_0_q8_1_impl(float d8_0, const int* q, const block_q8_1* bq8_1, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q8_0; ++i)
        sumi = ggml_cuda_dp4a(q[i], get_int_b4(bq8_1->qs, iqs + i), sumi);
    const float d8_1 = (bq8_1->ds)[0];
    return d8_0 * d8_1 * ((float)sumi);
}

inline float vec_dot_q8_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                               const int& iqs) {
    const block_q8_0* bq8_0 = (const block_q8_0*)vbq + kbx;
    int q[VDR_Q8_0];
#pragma unroll
    for (int i = 0; i < VDR_Q8_0; ++i) q[i] = get_int_b2(bq8_0->qs, iqs + i);
    const float d8_0 = sycl::vec<sycl::half, 1>(bq8_0->d).convert<float, sycl::rounding_mode::automatic>()[0];
    return vec_dot_q8_0_q8_1_impl(d8_0, q, bq8_1, iqs);
}

inline float ue4m3_to_f32_half(uint8_t x) {
    // The same value as ldexpf(1 + man/8, exp - 7) * 0.5 (ldexpf(man, -9) * 0.5 for exp 0), built from its bits: every
    // such value is exact in FP32, so this is equal for all 256 inputs - without the ldexpf and the branches it cost
    // in the decode experts' inner loop.  Normal: 2^(exp-8) * (1 + man/8) = exponent field exp + 119, mantissa man<<20.
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xF, man = x & 0x7;
    return exp == 0 ? (float)man * 0.0009765625f : sycl::bit_cast<float>(((exp + 119u) << 23) | (man << 20));
}

// One call = two sub-blocks (32 values); `bq8_1` is the block's first q8_1 block (two per 64 values).
inline float vec_dot_nvfp4_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                const int& kbx, const int& iqs) {
    const block_nvfp4* bq4 = (const block_nvfp4*)vbq + kbx;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int iqs0 = iqs + 2 * i, iqs1 = iqs0 + 1, is = iqs0 >> 1;
        const sycl::int2 v0 = get_int_from_table_16(get_int_b4(bq4->qs, iqs0), kvalues_fp4);
        const sycl::int2 v1 = get_int_from_table_16(get_int_b4(bq4->qs, iqs1), kvalues_fp4);
        const block_q8_1* bq8 = bq8_1 + (is >> 1);
        const int i8 = (is & 1) << 2;
        int sumi = ggml_cuda_dp4a(v0.x(), get_int_b4(bq8->qs, i8 + 0), 0);
        sumi = ggml_cuda_dp4a(v0.y(), get_int_b4(bq8->qs, i8 + 2), sumi);
        sumi = ggml_cuda_dp4a(v1.x(), get_int_b4(bq8->qs, i8 + 1), sumi);
        sumi = ggml_cuda_dp4a(v1.y(), get_int_b4(bq8->qs, i8 + 3), sumi);
        const float d8 = (bq8->ds)[0];
        sum += ue4m3_to_f32_half(bq4->d[is]) * d8 * (float)sumi;
    }
    return sum;
}

// ---------------------------------------------------------------- the formats
// qk = values per block, ipb = dot calls per block (qi / vdr), step = the iqs stride between calls.
template <int TY>
struct Fmt;
template <>
struct Fmt<16> {
    static constexpr int qk = 256, ipb = 8, step = 2;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs);
    }
};
template <>
struct Fmt<17> {
    static constexpr int qk = 256, ipb = 8, step = 2;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq2_xs_q8_1(v, y, kbx, iqs);
    }
};
template <>
struct Fmt<18> {
    static constexpr int qk = 256, ipb = 8, step = 2;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs);
    }
};
template <>
struct Fmt<20> {
    static constexpr int qk = 32, ipb = 2, step = 2;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq4_nl_q8_1(v, y, kbx, iqs);
    }
};
template <>
struct Fmt<21> {
    static constexpr int qk = 256, ipb = 8, step = 2;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq3_s_q8_1(v, y, kbx, iqs);
    }
};
template <>
struct Fmt<23> {
    static constexpr int qk = 256, ipb = 8, step = 4;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq4_xs_q8_1(v, y, kbx, iqs);
    }
};
template <>
struct Fmt<22> {
    static constexpr int qk = 256, ipb = 8, step = 2;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq2_s_q8_1(v, y, kbx, iqs);
    }
};
template <>
struct Fmt<29> {
    static constexpr int qk = 256, ipb = 8, step = 1;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq1_m_q8_1(v, y, kbx, iqs);
    }
};
template <>
struct Fmt<42> {
    static constexpr int qk = 64, ipb = 2, step = 1;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q2_0_q8_1(v, y, kbx, iqs); }
};
template <>
struct Fmt<12> {
    static constexpr int qk = 256, ipb = QI4_K / VDR_Q4_K, step = VDR_Q4_K;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_K_q8_1(v, y, kbx, iqs); }
};
template <>
struct Fmt<13> {
    static constexpr int qk = 256, ipb = QI5_K / VDR_Q5_K, step = VDR_Q5_K;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_K_q8_1(v, y, kbx, iqs); }
};
template <>
struct Fmt<7> {
    static constexpr int qk = 32, ipb = QI5_1 / VDR_Q5_1, step = VDR_Q5_1;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_1_q8_1(v, y, kbx, iqs); }
};
template <>
struct Fmt<2> {
    static constexpr int qk = 32, ipb = QI4_0 / VDR_Q4_0, step = VDR_Q4_0;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_0_q8_1(v, y, kbx, iqs); }
};
template <>
struct Fmt<3> {
    static constexpr int qk = 32, ipb = QI4_1 / VDR_Q4_1, step = VDR_Q4_1;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_1_q8_1(v, y, kbx, iqs); }
};
template <>
struct Fmt<6> {
    static constexpr int qk = 32, ipb = QI5_0 / VDR_Q5_0, step = VDR_Q5_0;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_0_q8_1(v, y, kbx, iqs); }
};
template <>
struct Fmt<8> {
    static constexpr int qk = 32, ipb = QI8_0 / VDR_Q8_0, step = VDR_Q8_0;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q8_0_q8_1(v, y, kbx, iqs); }
};
template <>
struct Fmt<14> {
    [[maybe_unused]] static constexpr int qk = 256;
    [[maybe_unused]] static constexpr int ipb = QI6_K / VDR_Q6_K;
    [[maybe_unused]] static constexpr int step = VDR_Q6_K;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q6_K_q8_1(v, y, kbx, iqs); }
};
template <>
struct Fmt<40> {
    static constexpr int qk = 64, ipb = 2, step = 4;  // NVFP4: 2 calls of 32 values
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_nvfp4_q8_1(v, y, kbx, iqs); }
};

// The formats of each role, one list each so a type cannot be in one switch and missing from another.  Every
// entry is a kernel template for each CUDA architecture of the build, hence two lists rather than one.
#ifdef STRATA_Q6K_EXPERTS
#define STRATA_GU_FMTS(X) X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(29) X(42) X(12) X(13) X(14) X(6) X(2) X(3) X(8) X(40)
#define STRATA_D_FMTS(X) X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(29) X(42) X(7) X(6) X(12) X(2) X(3) X(8) X(13) X(14) X(40)
#else
#define STRATA_GU_FMTS(X) X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(29) X(42) X(12) X(13) X(6) X(2) X(3) X(8) X(40)
#define STRATA_D_FMTS(X) X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(29) X(42) X(7) X(6) X(12) X(2) X(3) X(8) X(13) X(40)
#endif
#define STRATA_MMVQ_FMTS(X) X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(29) X(42) X(12) X(13) X(7) X(6) X(2) X(3) X(8) X(40)

inline float warp_sum(float v) {
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    return sycl::reduce_over_group(sg, v, sycl::plus<float>());
}

inline float sub16_sum(float v) {
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        v += sycl::permute_group_by_xor(sg, v, o);
    }
    return v;
}

inline float sub8_sum(float v) {
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        v += sycl::permute_group_by_xor(sg, v, o);
    }
    return v;
}

// One row against one q8_1 activation, the whole warp: call k = (block, part) is lane-strided.
template <int TY>
inline float row_dot(const uint8_t* row, const block_q8_1* x, int nb, int lane) {
    using F = Fmt<TY>;
    float s = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    return warp_sum(s);
}

template <int TY>
void mmvq_kernel(const uint8_t* __restrict__ w, size_t row_bytes, const block_q8_1* __restrict__ x,
                 float* __restrict__ y, int n_in, int n_out, int ncols) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int row = item_ct1.get_group(2) * 4 + item_ct1.get_local_id(1);
    if (row >= n_out) return;
    const int lane = item_ct1.get_local_id(2);
    const int nb = n_in / Fmt<TY>::qk;
    const uint8_t* wr = w + (size_t)row * row_bytes;
    for (int c = 0; c < ncols; ++c) {
        const float s = row_dot<TY>(wr, x + (size_t)c * (n_in / 32), nb, lane);
        if (lane == 0) y[(size_t)c * n_out + row] = s;
    }
}

// ---------------------------------------------------------------- decode once, apply to every column
// The kernels above call Fmt<TY>::dot once per (call, column): each column re-reads the weight words and redoes
// the grid lookups and sign unpacking.  Here each dot is split, as native_mmvq.cu's multi-column traits are, into
// `load` (everything that depends only on the weight: the signed grid words, the integer scales, the fp16 block
// scale as a float) and `apply` (the activation loads, the dp4a chain in the same order, the same integer scale
// step and the same float expression).  `apply(load(...))` does the dot's integer and float operations in the same
// order on the same values, so a column of the kernels below is BITWISE equal to the same column of mmvq_kernel /
// native_gu_kernel / native_down_kernel (iq_multi_parity checks it; STRATA_OLD_IQ_MMVQ=1 keeps the old kernels).
template <int TY>
struct Split;
// Formats with a Split below take the decode-once kernels; the others (Q4_K, Q5_K, Q5_1, Q8_0: UD-Q4_K_XL) the
// per-entry ones, which call Fmt<TY>::dot per column exactly as before #242 (the launchers test kSplit at compile
// time, so the multi kernels are never instantiated for a type without a Split).
template <int TY>
inline constexpr bool kSplit = false;
template <>
inline constexpr bool kSplit<16> = true;
template <>
struct Split<16> {  // IQ2_XXS
    struct W {
        int g[8];
        int ls;
        float dw;
    };
    template <bool STAGE_GRID = false>
    static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*)vbq + kbx;
        const sycl::int2 qq = load8_a2((const uint8_t*)bq2->qs + 4 * iqs);
        const uint32_t q2 = (uint32_t)qq.x(), aux32 = (uint32_t)qq.y();
        const sycl::uint2* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = (const sycl::uint2*)s_grid;
        else grid_lut = (const sycl::uint2*)iq2xxs_grid;
        W r;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t gi = (q2 >> (8 * k)) & 0xFF;
            const sycl::uint2 grid_pos = grid_lut[gi];
#if STRATA_IQ_XXS_SGNMUL
            const uint32_t c7 = (aux32 >> (7 * k)) & 0x7F;
            const uint32_t sb = c7 | ((sycl::popcount(c7) & 1u) << 7);
            const uint32_t t0 = sgn01(sb & 0x0F), t1 = sgn01(sb >> 4);
            r.g[2 * k + 0] = (int)((grid_pos.x() ^ (t0 * 0xFFu)) + t0);
            r.g[2 * k + 1] = (int)((grid_pos.y() ^ (t1 * 0xFFu)) + t1);
#else
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k));
            const int signs0 = vectorized_binary<sycl::uchar4>(signs & 0x08040201, 0, std::not_equal_to<>());
            r.g[2 * k + 0] = vectorized_binary<sycl::uchar4>(grid_pos.x() ^ signs0, signs0, std::minus<>());
            const int signs1 = vectorized_binary<sycl::uchar4>(signs & 0x80402010, 0, std::not_equal_to<>());
            r.g[2 * k + 1] = vectorized_binary<sycl::uchar4>(grid_pos.y() ^ signs1, signs1, std::minus<>());
#endif
        }
        r.ls = aux32 >> 27 | 1;
        r.dw = sycl::vec<sycl::half, 1>(bq2->d).convert<float, sycl::rounding_mode::automatic>()[0];
        return r;
    }
    static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            sumi = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = sumi * r.ls / 8;
        const float d = r.dw * (bq8_1[iqs / 2].ds)[0];
        return d * sumi;
    }
    static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            sumi = ggml_cuda_dp4a(r.g[j], u[j], sumi);
        sumi = sumi * r.ls / 8;
        const float d = r.dw * d8;
        return d * sumi;
    }
};
// IQ2_XS and IQ2_S share the apply: two half sums, two 4-bit scales
struct SplitLs2 {
    struct W {
        int g[8];
        int ls0, ls1;
        float dw;
    };
    static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            sumi0 = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi0);
#pragma unroll
        for (int j = 4; j < 8; ++j)
            sumi1 = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi1);
        const int sumi = (sumi0 * r.ls0 + sumi1 * r.ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = r.dw * (bq8_1[iqs / 2].ds)[0];
        return d * sumi;
    }
    static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            sumi0 = ggml_cuda_dp4a(r.g[j], u[j], sumi0);
#pragma unroll
        for (int j = 4; j < 8; ++j)
            sumi1 = ggml_cuda_dp4a(r.g[j], u[j], sumi1);
        const int sumi = (sumi0 * r.ls0 + sumi1 * r.ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template <>
inline constexpr bool kSplit<17> = true;
template <>
struct Split<17> : SplitLs2 {  // IQ2_XS
    template <bool STAGE_GRID = false>
    static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_xs* bq2 = (const block_iq2_xs*)vbq + kbx;
        const uint16_t* q2 = (const uint16_t*)bq2->qs + 2 * iqs;
        const sycl::uint2* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = (const sycl::uint2*)s_grid;
        else grid_lut = (const sycl::uint2*)iq2xs_grid;
        W r;
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const sycl::uint2 grid_pos = grid_lut[q2[l0 / 2] & 0x1FF];
            const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
            const int signs0 = vectorized_binary<sycl::uchar4>(signs & 0x08040201, 0, std::not_equal_to<>());
            r.g[l0 + 0] = vectorized_binary<sycl::uchar4>(grid_pos.x() ^ signs0, signs0, std::minus<>());
            const int signs1 = vectorized_binary<sycl::uchar4>(signs & 0x80402010, 0, std::not_equal_to<>());
            r.g[l0 + 1] = vectorized_binary<sycl::uchar4>(grid_pos.y() ^ signs1, signs1, std::minus<>());
        }
        r.dw = sycl::vec<sycl::half, 1>(bq2->d).convert<float, sycl::rounding_mode::automatic>()[0];
        return r;
    }
};
template <>
inline constexpr bool kSplit<22> = true;
template <>
struct Split<22> : SplitLs2 {  // IQ2_S
    template <bool STAGE_GRID = false>
    static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_s* bq2 = (const block_iq2_s*)vbq + kbx;
        const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
        const uint8_t* qs = (const uint8_t*)&qs_packed;
        const int qh = bq2->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*)&signs_packed_32;
        const uint64_t* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = (const uint64_t*)s_grid;
        else grid_lut = iq2s_grid;
        W r;
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int* grid_pos = (const int*)(grid_lut + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
            const int signs0 = vectorized_binary<sycl::uchar4>(((signs_packed_8[l0 / 2] & 0x03) << 7) |
                                                                   ((signs_packed_8[l0 / 2] & 0x0C) << 21),
                                                               0x00000000, std::not_equal_to<>());
            const int signs1 = vectorized_binary<sycl::uchar4>(((signs_packed_8[l0 / 2] & 0x30) << 3) |
                                                                   ((signs_packed_8[l0 / 2] & 0xC0) << 17),
                                                               0x00000000, std::not_equal_to<>());
            r.g[l0 + 0] = vectorized_binary<sycl::uchar4>(grid_pos[0] ^ signs0, signs0, std::minus<>());
            r.g[l0 + 1] = vectorized_binary<sycl::uchar4>(grid_pos[1] ^ signs1, signs1, std::minus<>());
        }
        r.dw = sycl::vec<sycl::half, 1>(bq2->d).convert<float, sycl::rounding_mode::automatic>()[0];
        return r;
    }
};
template <>
inline constexpr bool kSplit<18> = true;
template <>
struct Split<18> {  // IQ3_XXS
    struct W {
        int g[8];
        int ls;
        float dw;
    };
    template <bool STAGE_GRID = false>
    static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*)vbq + kbx;
        const sycl::int2 q3_packed = sycl::int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = (const uint8_t*)&q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
        const uint32_t* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = s_grid;
        else grid_lut = iq3xxs_grid;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const sycl::int2 grid_pos = sycl::int2(grid_lut[q3[l0 + 0]], grid_lut[q3[l0 + 1]]);
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
            const int signs0 = vectorized_binary<sycl::uchar4>(signs & 0x08040201, 0, std::not_equal_to<>());
            r.g[l0 + 0] = vectorized_binary<sycl::uchar4>(grid_pos.x() ^ signs0, signs0, std::minus<>());
            const int signs1 = vectorized_binary<sycl::uchar4>(signs & 0x80402010, 0, std::not_equal_to<>());
            r.g[l0 + 1] = vectorized_binary<sycl::uchar4>(grid_pos.y() ^ signs1, signs1, std::minus<>());
        }
        r.ls = aux32 >> 28;
        r.dw = sycl::vec<sycl::half, 1>(bq3->d).convert<float, sycl::rounding_mode::automatic>()[0];
        return r;
    }
    static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            sumi = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = (r.ls * sumi + sumi / 2) / 2;
        const float d = r.dw * (bq8_1[iqs / 2].ds)[0];
        return d * sumi;
    }
    static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            sumi = ggml_cuda_dp4a(r.g[j], u[j], sumi);
        sumi = (r.ls * sumi + sumi / 2) / 2;
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template <>
inline constexpr bool kSplit<21> = true;
template <>
struct Split<21> {  // IQ3_S
    struct W {
        int g[8];
        int ls;
        float dw;
    };
    template <bool STAGE_GRID = false>
    static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq3_s* bq3 = (const block_iq3_s*)vbq + kbx;
        const sycl::int2 qs_packed = sycl::int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* qs = (const uint8_t*)&qs_packed;
        const int qh = bq3->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*)&signs_packed_32;
        const uint32_t* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = s_grid;
        else grid_lut = iq3s_grid;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const sycl::int2 grid_pos = sycl::int2(grid_lut[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                                   grid_lut[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
            const int signs0 = vectorized_binary<sycl::uchar4>(((signs_packed_8[l0 / 2] & 0x03) << 7) |
                                                                   ((signs_packed_8[l0 / 2] & 0x0C) << 21),
                                                               0x00000000, std::not_equal_to<>());
            const int signs1 = vectorized_binary<sycl::uchar4>(((signs_packed_8[l0 / 2] & 0x30) << 3) |
                                                                   ((signs_packed_8[l0 / 2] & 0xC0) << 17),
                                                               0x00000000, std::not_equal_to<>());
            r.g[l0 + 0] = vectorized_binary<sycl::uchar4>(grid_pos.x() ^ signs0, signs0, std::minus<>());
            r.g[l0 + 1] = vectorized_binary<sycl::uchar4>(grid_pos.y() ^ signs1, signs1, std::minus<>());
        }
        r.ls = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        r.dw = sycl::vec<sycl::half, 1>(bq3->d).convert<float, sycl::rounding_mode::automatic>()[0];
        return r;
    }
    static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            sumi = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi *= r.ls;
        const float d = r.dw * (bq8_1[iqs / 2].ds)[0];
        return d * sumi;
    }
    static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            sumi = ggml_cuda_dp4a(r.g[j], u[j], sumi);
        sumi *= r.ls;
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template <>
inline constexpr bool kSplit<29> = true;
template <>
struct Split<29> {  // IQ1_M
    struct W {
        int g[8];
        float delta[4];
        int sc0, sc1;
        float dw;
    };
    static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_iq1_m* bq1 = (const block_iq1_m*)vbq + kbx;
        const int qs_packed = get_int_b4(bq1->qs, iqs);
        const uint8_t* qs = (const uint8_t*)&qs_packed;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
            const int grid = iq1s_grid_gpu[qs[l0 / 2] | ((qhl & 0x07) << 8)];
            r.g[l0 + 0] = (grid >> 0) & 0x0F0F0F0F;
            r.g[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
            r.delta[l0 / 2] = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        }
        const uint16_t* sc = (const uint16_t*)bq1->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        r.dw = sycl::vec<sycl::half, 1>(scale.f16).convert<float, sycl::rounding_mode::automatic>()[0];
        const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
        r.sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
        r.sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
        return r;
    }
    static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi[2] = {0, 0};
        float sumf[2] = {0.0f, 0.0f};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
            sumi[l0 / 4] = ggml_cuda_dp4a(r.g[l0 + 0], u0, sumi[l0 / 4]);
            sumi[l0 / 4] = ggml_cuda_dp4a(r.g[l0 + 1], u1, sumi[l0 / 4]);
            int sumy = 0;
            sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
            sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
            sumf[l0 / 4] += r.delta[l0 / 2] * sumy;
        }
        const float d = r.dw * (bq8_1[iqs].ds)[0];
        return d * ((sumi[0] + sumf[0]) * r.sc0 + (sumi[1] + sumf[1]) * r.sc1);
    }
};
template <>
inline constexpr bool kSplit<20> = true;
template <>
struct Split<20> {  // IQ4_NL
    struct W {
        sycl::int2 v[2];
        float dw;
    };
    template <bool STAGE_GRID = false>
    static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_iq4_nl* bq4 = (const block_iq4_nl*)vbq + kbx;
        W r;
#pragma unroll
        for (int l = 0; l < 2; ++l)
            r.v[l] = get_int_from_table_16(get_int_b2(bq4->qs, iqs + l), kvalues_iq4nl);
        r.dw = sycl::vec<sycl::half, 1>(bq4->d).convert<float, sycl::rounding_mode::automatic>()[0];
        return r;
    }
    static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* q8 = (const int*)bq8_1->qs + iqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            sumi = ggml_cuda_dp4a(r.v[l].x(), q8[l + 0], sumi);
            sumi = ggml_cuda_dp4a(r.v[l].y(), q8[l + 4], sumi);
        }
        const float d = r.dw * (bq8_1->ds)[0];
        return d * sumi;
    }
    static float apply_u(const W& r, sycl::int2 p0, sycl::int2 p1, float d8) {
        int sumi = 0;
        sumi = ggml_cuda_dp4a(r.v[0].x(), p0.x(), sumi);
        sumi = ggml_cuda_dp4a(r.v[0].y(), p1.x(), sumi);
        sumi = ggml_cuda_dp4a(r.v[1].x(), p0.y(), sumi);
        sumi = ggml_cuda_dp4a(r.v[1].y(), p1.y(), sumi);
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template <>
inline constexpr bool kSplit<23> = true;
template <>
struct Split<23> {  // IQ4_XS
    struct W {
        sycl::int2 v[4];
        int ls;
        float dw;
    };
    static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_iq4_xs* bq4 = (const block_iq4_xs*)vbq + kbx;
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            r.v[j] = get_int_from_table_16(get_int_b4(bq4->qs, iqs + j), kvalues_iq4nl);
        r.ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = sycl::vec<sycl::half, 1>(bq4->d).convert<float, sycl::rounding_mode::automatic>()[0];
        return r;
    }
    static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
            const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
            sumi = ggml_cuda_dp4a(r.v[j].x(), u0, sumi);
            sumi = ggml_cuda_dp4a(r.v[j].y(), u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * (bq8_1[iqs / 4].ds)[0];
        return d * sumi;
    }
};
template <>
inline constexpr bool kSplit<42> = true;
template <>
struct Split<42> {  // Q2_0
    struct W {
        int qx[4], qy[4];
        float d2;
    };
    template <bool STAGE_GRID = false>
    static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q2_0* bq2_0 = (const block_q2_0*)vbq + kbx;
        W r;
        r.d2 = bq2_0->d;
        const int16_t* qs = (const int16_t*)bq2_0->qs + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = byte_permute(0x020100FF, 0x020100FF, q >> 0);
            const int qo = byte_permute(0x020100FF, 0x020100FF, q >> 2);
            r.qx[j] = byte_permute(qe, qo, 0x5140);
            r.qy[j] = byte_permute(qe, qo, 0x7362);
        }
        return r;
    }
    static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
            const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
            sumi = ggml_cuda_dp4a(u, r.qx[j], sumi);
            sumi = ggml_cuda_dp4a(v, r.qy[j], sumi);
        }
        const float d8 = (bq8_1_chunk->ds)[0];
        return r.d2 * d8 * sumi;
    }
    static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = ggml_cuda_dp4a(u[j * 2 + 0], r.qx[j], sumi);
            sumi = ggml_cuda_dp4a(u[j * 2 + 1], r.qy[j], sumi);
        }
        return r.d2 * d8 * sumi;
    }
};

template <>
inline constexpr bool kSplit<40> = true;
template <>
struct Split<40> {  // NVFP4: vec_dot_nvfp4_q8_1's two 16-value sub-blocks, weights decoded once per call
    struct W {
        sycl::int2 v0[2], v1[2];
        float sc[2];
    };
    template <bool STAGE_GRID = false>
    static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_nvfp4* bq4 = (const block_nvfp4*)vbq + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int iqs0 = iqs + 2 * i, iqs1 = iqs0 + 1, is = iqs0 >> 1;
            r.v0[i] = get_int_from_table_16(get_int_b4(bq4->qs, iqs0), kvalues_fp4);
            r.v1[i] = get_int_from_table_16(get_int_b4(bq4->qs, iqs1), kvalues_fp4);
            r.sc[i] = ue4m3_to_f32_half(bq4->d[is]);
        }
        return r;
    }
    static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        float sum = 0.0f;  // the same operations, in the same order, as the dot
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int is = (iqs + 2 * i) >> 1;
            const block_q8_1* bq8 = bq8_1 + (is >> 1);
            const int i8 = (is & 1) << 2;
            int sumi = ggml_cuda_dp4a(r.v0[i].x(), get_int_b4(bq8->qs, i8 + 0), 0);
            sumi = ggml_cuda_dp4a(r.v0[i].y(), get_int_b4(bq8->qs, i8 + 2), sumi);
            sumi = ggml_cuda_dp4a(r.v1[i].x(), get_int_b4(bq8->qs, i8 + 1), sumi);
            sumi = ggml_cuda_dp4a(r.v1[i].y(), get_int_b4(bq8->qs, i8 + 3), sumi);
            const float d8 = (bq8->ds)[0];
            sum += r.sc[i] * d8 * (float)sumi;
        }
        return sum;
    }
};

template <>
inline constexpr bool kSplit<12> = true;
template <>
struct Split<12> {  // Q4_K (vec_dot_q4_K_q8_1)
    struct W {
        int v[2];
        uint16_t aux[2];
        sycl::half2 dm;
    };
    static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q4_K* b = (const block_q4_K*)vbq + kbx;
        W r;
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        const int* q4 = (const int*)(b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = q4[0];
        r.v[1] = q4[4];
        k_scale_min(b->scales, bq8_offset, r.aux);
        r.dm = b->dm;
        return r;
    }
    static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        int u[2 * QR4_K];
        float d8[QR4_K];
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = (bq8i->ds)[0];
            const int* q8 = (const int*)bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = (const uint8_t*)r.aux;
        const uint8_t* m = sc + 2;
        return vec_dot_q4_K_q8_1_impl_vmmq(r.v, u, sc, m, r.dm, d8);
    }
};

template <>
inline constexpr bool kSplit<13> = true;
template <>
struct Split<13> {  // Q5_K (vec_dot_q5_K_q8_1)
    struct W {
        int vl[2];
        int vh[2];
        uint16_t aux[2];
        sycl::half2 dm;
    };
    static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q5_K* b = (const block_q5_K*)vbq + kbx;
        W r;
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const int* ql = (const int*)(b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = (const int*)(b->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> bq8_offset;
        r.vh[1] = qh[4] >> bq8_offset;
        k_scale_min(b->scales, bq8_offset, r.aux);
        r.dm = b->dm;
        return r;
    }
    static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        int u[2 * QR5_K];
        float d8[QR5_K];
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = (bq8i->ds)[0];
            const int* q8 = (const int*)bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = (const uint8_t*)r.aux;
        const uint8_t* m = sc + 2;
        return vec_dot_q5_K_q8_1_impl_vmmq(r.vl, r.vh, u, sc, m, r.dm, d8);
    }
};

template <>
[[maybe_unused]] inline constexpr bool kSplit<14> = true;
template <>
struct Split<14> {  // Q6_K (vec_dot_q6_K_q8_1)
    struct W {
        int vl, vh;
        int8_t sc[5];
        float d;
    };
    static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q6_K* bq6_K = (const block_q6_K*)vbq + kbx;
        const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
        const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
        W r;
        r.vl = get_int_b2(bq6_K->ql, iqs);
        r.vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
        const int8_t* scales = bq6_K->scales + scale_offset;
        r.sc[0] = scales[0];
        r.sc[4] = scales[4];
        r.d = sycl::vec<sycl::half, 1>(bq6_K->d).convert<float, sycl::rounding_mode::automatic>()[0];
        return r;
    }
    static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
        int u[QR6_K];
        float d8[QR6_K];
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            u[i] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
            d8[i] = (bq8_1[bq8_offset + 2 * i].ds)[0];
        }
        return vec_dot_q6_K_q8_1_impl_mmvq(r.vl, r.vh, u, r.sc, r.d, d8);
    }
};

template <>
inline constexpr bool kSplit<7> = true;
template <>
struct Split<7> {  // Q5_1 (vec_dot_q5_1_q8_1)
    struct W {
        int vl[VDR_Q5_1];
        int qh;
        sycl::half2 dm;
    };
    static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q5_1* b = (const block_q5_1*)vbq + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q5_1; ++i) r.vl[i] = get_int_b4(b->qs, iqs + i);
        r.qh = get_int_b4(b->qh, 0);
        r.dm = b->dm;
        return r;
    }
    static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0, sumu = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q5_1; ++i) {
            const int vl = r.vl[i];
            const int vh = r.qh >> (4 * (iqs + i));
            const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
            int vi0 = (vl >> 0) & 0x0F0F0F0F;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            sumi = ggml_cuda_dp4a(vi0, u0, sumi);
            int vi1 = (vl >> 4) & 0x0F0F0F0F;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            sumi = ggml_cuda_dp4a(vi1, u1, sumi);
            sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));
        }
        const sycl::float2 dm5 = (r.dm).template convert<float, sycl::rounding_mode::automatic>();
        const float d8 = (bq8_1->ds)[0];
        return sumi * (dm5.x() * d8) + sumu * (dm5.y() * d8);
    }
};

template <>
inline constexpr bool kSplit<8> = true;
template <>
struct Split<8> {  // Q8_0 (vec_dot_q8_0_q8_1)
    struct W {
        int q[VDR_Q8_0];
        float d;
    };
    static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q8_0* b = (const block_q8_0*)vbq + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) r.q[i] = get_int_b2(b->qs, iqs + i);
        r.d = sycl::vec<sycl::half, 1>(b->d).convert<float, sycl::rounding_mode::automatic>()[0];
        return r;
    }
    static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        return vec_dot_q8_0_q8_1_impl(r.d, r.q, bq8_1, iqs);
    }
};

// One row against the n <= NC activations x + off[0..n) (n >= 1, warp-uniform; offsets in q8_1 blocks, 32-bit to
// spare registers), the whole warp.  Per activation this is row_dot: the same calls k, lane-strided the same way,
// summed in the same order, then the same warp_sum.  Only the weight side moves out of the per-activation loop.
template <int TY, int NC>
inline void row_dot_multi(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n, int nb, int lane,
                          float (&s)[NC]) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c)
        s[c] = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < n) s[c] = warp_sum(s[c]);
}

template <int TY, int NC, bool EXACT_N = false>
inline void row_dot_40_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                            int t, float (&s)[NC]) {
#pragma clang fp contract(off)
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    for (int k = t; k < 40; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                float s16 = 0.0f;
                s16 += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
                s[c] = s[c] + s16;
            }
        }
    }
    float s8[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s8[c] = 0.0f;
    {
        const int k = t + 8, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s8[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    {
        const int k = t + 24, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                float s24 = 0.0f;
                s24 += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
                s[c] = s[c] + (s8[c] + s24);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = sub8_sum(s[c]);
        }
    }
}

// 8-lane sub-warp row dot for K = nb * ipb == 20 (TD == 40, NVFP4 with n_ff == 640): 4 rows per warp (32 rows per
// 256-thread block).
template <int TY, int NC, bool EXACT_N = false>
inline void row_dot_20_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                            int t, float (&s)[NC]) {
#pragma clang fp contract(off)
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    {
        const int k = t, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
    if (t < 4) {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s16[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    float s8[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s8[c] = 0.0f;
    {
        const int k = t + 8, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s8[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = (s[c] + s16[c]) + (s8[c] + 0.0f);
            s[c] = sub8_sum(s[c]);
        }
    }
}

// the 8-lane down rows: IQ4_NL's K = 40, NVFP4's K = 20
template <int TD, int NC, bool EXACT_N = false>
inline void row_dot_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n, int t,
                         float (&s)[NC]) {
    if constexpr (TD == 40) row_dot_20_sub8<TD, NC, EXACT_N>(row, x, off, n, t, s);
    else row_dot_40_sub8<TD, NC, EXACT_N>(row, x, off, n, t, s);
}

template <int TY, int NC, bool EXACT_N = false>
inline void row_dot_20_sub16(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                             int t, float (&s)[NC]) {
#pragma clang fp contract(off)
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    {
        const int k = t, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
    if (t < 4) {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s16[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = s[c] + s16[c];
            s[c] = sub16_sum(s[c]);
        }
    }
}

template <int TY, int NC, bool EXACT_N = false>
inline void row_dot_80_sub16(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                             int t, float (&s)[NC]) {
#pragma clang fp contract(off)
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    for (int k = t; k < 80; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
    for (int k = t + 16; k < 64; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s16[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = s[c] + s16[c];
            s[c] = sub16_sum(s[c]);
        }
    }
}

// mmvq_kernel with the columns taken NC at a time.  After warp_sum every lane holds the same sum, so lane c stores
// column c.
template <int TY, int NC>
void mmvq_multi_kernel(const uint8_t* __restrict__ w, size_t row_bytes, const block_q8_1* __restrict__ x,
                       float* __restrict__ y, int n_in, int n_out, int ncols) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int row = item_ct1.get_group(2) * 4 + item_ct1.get_local_id(1);
    if (row >= n_out) return;
    const int lane = item_ct1.get_local_id(2);
    const int nb = n_in / Fmt<TY>::qk, xb = n_in / 32;
    const uint8_t* wr = w + (size_t)row * row_bytes;
    for (int c0 = 0; c0 < ncols; c0 += NC) {
        const int n = sycl::min(NC, ncols - c0);
        int off[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c)
            off[c] = (c0 + sycl::min(c, n - 1)) * xb;
        float s[NC];
        row_dot_multi<TY, NC>(wr, x, off, n, nb, lane, s);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < n && lane == c) y[(size_t)(c0 + c) * n_out + row] = s[c];
    }
}

// ---------------------------------------------------------------- grouped native experts
constexpr int GU_ROWS = 8;  // rows per block (one warp each)

template <int TG>
void native_gu_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                      const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                      const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ gate,
                      float* __restrict__ up) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int warp = item_ct1.get_local_id(2) >> 5, lane = item_ct1.get_local_id(2) & 31;
    const int row = item_ct1.get_group(2) * GU_ROWS + warp;  // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int)L.n_ff : row;
    const size_t off = (is_up ? L.up_off : 0) + (size_t)r * L.gu_row;
    const int nb = (int)(L.n_embd / Fmt<TG>::qk), xb = (int)(L.n_embd / 32);
    const int ng = *n_groups;
    for (int g = item_ct1.get_group(1); g < ng; g += item_ct1.get_group_range(1)) {
        const uint8_t* blob = (const uint8_t*)grp_ptr[g];
        const uint8_t* wr = blob + off;
        float scale = 1.0f;
        if (L.tail_off) {
            const float* tail = (const float*)(blob + L.tail_off);
            scale = is_up ? tail[1] : tail[0];
        }
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot<TG>(wr, xq + (size_t)ent_tok[e] * xb, nb, lane);
            if (lane == 0) (is_up ? up : gate)[(size_t)e * L.n_ff + r] = s * scale;
        }
    }
}

// native_gu_kernel with the group's entries taken GRP_NC at a time, each weight part decoded once per pass.
// A group has at most one entry per token of the window (kVerifyMaxT = 8; setup writes --spec 4, and a split window
// has halves of <= 4), so 4 takes such windows in one pass; 8 would take ~64-80 registers against ~48 (ptxas -v).
constexpr int GRP_NC = 4;

template <int TG, bool SUB16 = true>
void native_gu_multi_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                            const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                            const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ gate,
                            float* __restrict__ up) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int ng = *n_groups;
    if (item_ct1.get_group(1) >= (size_t)ng) return;
    const int nb = (int)(L.n_embd / Fmt<TG>::qk), xb = (int)(L.n_embd / 32);
    if constexpr (SUB16 && (Fmt<TG>::qk / Fmt<TG>::ipb == 32)) {
        if (xb == 80) {
            const int warp = item_ct1.get_local_id(2) >> 5;
            const int row_warp_base = item_ct1.get_group(2) * 16 + warp * 2;
            if (row_warp_base >= 2 * L.n_ff) return;
            const int subwarp = item_ct1.get_local_id(2) >> 4, t = item_ct1.get_local_id(2) & 15;
            const int row = item_ct1.get_group(2) * 16 + subwarp;  // 0 .. 2*n_ff
            const bool valid_row = (row < 2 * L.n_ff);
            const bool is_up = row >= L.n_ff;
            const int r = is_up ? (valid_row ? row - (int)L.n_ff : 0) : row;
            const size_t w_off = (is_up ? L.up_off : 0) + (size_t)(valid_row ? r : 0) * L.gu_row;
            float* dst = is_up ? up : gate;
            for (int g = item_ct1.get_group(1); g < ng; g += item_ct1.get_group_range(1)) {
                const uint8_t* blob = (const uint8_t*)grp_ptr[g];
                const uint8_t* wr = blob + w_off;
                const float sc = L.tail_off ? ((const float*)(blob + L.tail_off))[is_up ? 1 : 0] : 1.0f;
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = sycl::min(GRP_NC, e1 - e);
                    if (n == 1) {
                        const int off1[1] = { ent_tok[e] * 80 };
                        float s1[1];
                        row_dot_80_sub16<TG, 1, true>(wr, xq, off1, 1, t, s1);
                        if (valid_row && t == 0) dst[(size_t)e * L.n_ff + r] = s1[0] * sc;
                    } else if (n == 2) {
                        const int off2[2] = { ent_tok[e] * 80, ent_tok[e + 1] * 80 };
                        float s2[2];
                        row_dot_80_sub16<TG, 2, true>(wr, xq, off2, 2, t, s2);
                        if (valid_row && t < 2) dst[(size_t)(e + t) * L.n_ff + r] = s2[t] * sc;
                    } else if (n == 3) {
                        const int off3[3] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80 };
                        float s3[3];
                        row_dot_80_sub16<TG, 3, true>(wr, xq, off3, 3, t, s3);
                        if (valid_row && t < 3) dst[(size_t)(e + t) * L.n_ff + r] = s3[t] * sc;
                    } else {
                        const int off4[4] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80, ent_tok[e + 3] * 80 };
                        float s4[4];
                        row_dot_80_sub16<TG, 4, true>(wr, xq, off4, 4, t, s4);
                        if (valid_row && t < 4) dst[(size_t)(e + t) * L.n_ff + r] = s4[t] * sc;
                    }
                }
            }
            return;
        }
    }
    const int warp = item_ct1.get_local_id(2) >> 5, lane = item_ct1.get_local_id(2) & 31;
    const int row = item_ct1.get_group(2) * GU_ROWS + warp;  // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int)L.n_ff : row;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t)r * L.gu_row;
    float* dst = is_up ? up : gate;
    for (int g = item_ct1.get_group(1); g < ng; g += item_ct1.get_group_range(1)) {
        const uint8_t* blob = (const uint8_t*)grp_ptr[g];
        const uint8_t* wr = blob + w_off;
        const float sc = L.tail_off ? ((const float*)(blob + L.tail_off))[is_up ? 1 : 0] : 1.0f;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = sycl::min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = { ent_tok[e] * xb };
                float s1[1];
                row_dot_multi<TG, 1>(wr, xq, off1, 1, nb, lane, s1);
                if (lane == 0) dst[(size_t)e * L.n_ff + r] = s1[0] * sc;
            } else if (n == 2) {
                const int off2[2] = { ent_tok[e] * xb, ent_tok[e + 1] * xb };
                float s2[2];
                row_dot_multi<TG, 2>(wr, xq, off2, 2, nb, lane, s2);
                if (lane < 2) dst[(size_t)(e + lane) * L.n_ff + r] = s2[lane] * sc;
            } else if (n == 3) {
                const int off3[3] = { ent_tok[e] * xb, ent_tok[e + 1] * xb, ent_tok[e + 2] * xb };
                float s3[3];
                row_dot_multi<TG, 3>(wr, xq, off3, 3, nb, lane, s3);
                if (lane < 3) dst[(size_t)(e + lane) * L.n_ff + r] = s3[lane] * sc;
            } else {
                const int off4[4] = { ent_tok[e] * xb, ent_tok[e + 1] * xb, ent_tok[e + 2] * xb, ent_tok[e + 3] * xb };
                float s4[4];
                row_dot_multi<TG, 4>(wr, xq, off4, 4, nb, lane, s4);
                if (lane < 4) dst[(size_t)(e + lane) * L.n_ff + r] = s4[lane] * sc;
            }
        }
    }
}

void swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ h,
                           long long n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long i = (long long)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (i >= n) return;
    const float g = gate[i];
    h[i] = (g / (1.0f + sycl::native::exp(-g))) * up[i];
}

template <int TD>
void native_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                        const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                        const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int warp = item_ct1.get_local_id(2) >> 5, lane = item_ct1.get_local_id(2) & 31;
    const int r = item_ct1.get_group(2) * 8 + warp;
    if (r >= L.n_embd) return;
    const size_t off = L.down_off + (size_t)r * L.d_row;
    const int nb = (int)(L.n_ff / Fmt<TD>::qk), hb = (int)(L.n_ff / 32);
    const int ng = *n_groups;
    for (int g = item_ct1.get_group(1); g < ng; g += item_ct1.get_group_range(1)) {
        const uint8_t* blob = (const uint8_t*)grp_ptr[g];
        const uint8_t* wr = blob + off;
        const float sd = L.tail_off ? ((const float*)(blob + L.tail_off))[2] : 1.0f;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot<TD>(wr, hq + (size_t)e * hb, nb, lane);
            if (lane == 0) out[(size_t)ent_dst[e] * L.n_embd + r] = s * sd;
        }
    }
}

// native_down_kernel with the entries taken GRP_NC at a time
template <int TD, bool SUB_DOWN = true>
void native_down_multi_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                              const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                              const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out,
                              sycl::local_accessor<uint32_t, 1> s_hq_buf) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int ng = *n_groups;
    if (item_ct1.get_group(1) >= (size_t)ng) return;
    const int nb = (int)(L.n_ff / Fmt<TD>::qk), hb = (int)(L.n_ff / 32);
    if constexpr (SUB_DOWN && (TD == 20 || TD == 40)) {
        if (hb == 20) {
            const int r = item_ct1.get_group(2) * 32 + (item_ct1.get_local_id(2) >> 3);
            const int t = item_ct1.get_local_id(2) & 7;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t)(valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf.template get_multi_ptr<sycl::access::decorated::no>().get());
            for (int g = item_ct1.get_group(1); g < ng; g += item_ct1.get_group_range(1)) {
                const uint8_t* blob = (const uint8_t*)grp_ptr[g];
                const uint8_t* wr = blob + w_off;
                const float sd = L.tail_off ? ((const float*)(blob + L.tail_off))[2] : 1.0f;
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = sycl::min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t)e * 20);
                    const int words = n * (20 * 9);
                    item_ct1.barrier(sycl::access::fence_space::local_space);
                    for (int i = item_ct1.get_local_id(2); i < words; i += 256) s_hq_buf[i] = src[i];
                    item_ct1.barrier(sycl::access::fence_space::local_space);
                    if (n == 1) {
                        const int off1[1] = { 0 };
                        float s1[1];
                        row_dot_sub8<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                        if (valid_r && t == 0) out[(size_t)ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                    } else if (n == 2) {
                        const int off2[2] = { 0, 20 };
                        float s2[2];
                        row_dot_sub8<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                        if (valid_r && t < 2) out[(size_t)ent_dst[e + t] * L.n_embd + r] = s2[t] * sd;
                    } else if (n == 3) {
                        const int off3[3] = { 0, 20, 40 };
                        float s3[3];
                        row_dot_sub8<TD, 3, true>(wr, s_hq, off3, 3, t, s3);
                        if (valid_r && t < 3) out[(size_t)ent_dst[e + t] * L.n_embd + r] = s3[t] * sd;
                    } else {
                        const int off4[4] = { 0, 20, 40, 60 };
                        float s4[4];
                        row_dot_sub8<TD, 4, true>(wr, s_hq, off4, 4, t, s4);
                        if (valid_r && t < 4) out[(size_t)ent_dst[e + t] * L.n_embd + r] = s4[t] * sd;
                    }
                }
            }
            return;
        }
    } else if constexpr (SUB_DOWN && TD == 42) {
        if (hb == 20) {
            const int r = item_ct1.get_group(2) * 16 + (item_ct1.get_local_id(2) >> 4);
            const int t = item_ct1.get_local_id(2) & 15;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t)(valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf.template get_multi_ptr<sycl::access::decorated::no>().get());
            for (int g = item_ct1.get_group(1); g < ng; g += item_ct1.get_group_range(1)) {
                const uint8_t* blob = (const uint8_t*)grp_ptr[g];
                const uint8_t* wr = blob + w_off;
                const float sd = L.tail_off ? ((const float*)(blob + L.tail_off))[2] : 1.0f;
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = sycl::min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t)e * 20);
                    const int words = n * (20 * 9);
                    item_ct1.barrier(sycl::access::fence_space::local_space);
                    for (int i = item_ct1.get_local_id(2); i < words; i += 256) s_hq_buf[i] = src[i];
                    item_ct1.barrier(sycl::access::fence_space::local_space);
                    if (n == 1) {
                        const int off1[1] = { 0 };
                        float s1[1];
                        row_dot_20_sub16<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                        if (valid_r && t == 0) out[(size_t)ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                    } else if (n == 2) {
                        const int off2[2] = { 0, 20 };
                        float s2[2];
                        row_dot_20_sub16<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                        if (valid_r && t < 2) out[(size_t)ent_dst[e + t] * L.n_embd + r] = s2[t] * sd;
                    } else if (n == 3) {
                        const int off3[3] = { 0, 20, 40 };
                        float s3[3];
                        row_dot_20_sub16<TD, 3, true>(wr, s_hq, off3, 3, t, s3);
                        if (valid_r && t < 3) out[(size_t)ent_dst[e + t] * L.n_embd + r] = s3[t] * sd;
                    } else {
                        const int off4[4] = { 0, 20, 40, 60 };
                        float s4[4];
                        row_dot_20_sub16<TD, 4, true>(wr, s_hq, off4, 4, t, s4);
                        if (valid_r && t < 4) out[(size_t)ent_dst[e + t] * L.n_embd + r] = s4[t] * sd;
                    }
                }
            }
            return;
        }
    }
    const int warp = item_ct1.get_local_id(2) >> 5, lane = item_ct1.get_local_id(2) & 31;
    const int r = item_ct1.get_group(2) * 8 + warp;
    const bool valid_r = (r < L.n_embd);
    const size_t w_off = L.down_off + (size_t)(valid_r ? r : 0) * L.d_row;
    for (int g = item_ct1.get_group(1); g < ng; g += item_ct1.get_group_range(1)) {
        const uint8_t* blob = (const uint8_t*)grp_ptr[g];
        const uint8_t* wr = blob + w_off;
        const float sd = L.tail_off ? ((const float*)(blob + L.tail_off))[2] : 1.0f;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (hb == 20) {
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf.template get_multi_ptr<sycl::access::decorated::no>().get());
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = sycl::min(GRP_NC, e1 - e);
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t)e * 20);
                const int words = n * (20 * 9);
                item_ct1.barrier(sycl::access::fence_space::local_space);
                for (int i = item_ct1.get_local_id(2); i < words; i += 256) s_hq_buf[i] = src[i];
                item_ct1.barrier(sycl::access::fence_space::local_space);
                if (n == 1) {
                    const int off1[1] = { 0 };
                    float s1[1];
                    row_dot_multi<TD, 1>(wr, s_hq, off1, 1, nb, lane, s1);
                    if (valid_r && lane == 0) out[(size_t)ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                } else if (n == 2) {
                    const int off2[2] = { 0, 20 };
                    float s2[2];
                    row_dot_multi<TD, 2>(wr, s_hq, off2, 2, nb, lane, s2);
                    if (valid_r && lane < 2) out[(size_t)ent_dst[e + lane] * L.n_embd + r] = s2[lane] * sd;
                } else {
                    int off[GRP_NC];
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c) off[c] = sycl::min(c, n - 1) * 20;
                    float s[GRP_NC];
                    row_dot_multi<TD, GRP_NC>(wr, s_hq, off, n, nb, lane, s);
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c)
                        if (valid_r && c < n && lane == c) out[(size_t)ent_dst[e + c] * L.n_embd + r] = s[c] * sd;
                }
            }
        } else if (valid_r) {
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = sycl::min(GRP_NC, e1 - e);
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = (e + sycl::min(c, n - 1)) * hb;
                float s[GRP_NC];
                row_dot_multi<TD, GRP_NC>(wr, hq, off, n, nb, lane, s);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) out[(size_t)ent_dst[e + c] * L.n_embd + r] = s[c] * sd;
            }
        }
    }
}

// ---------------------------------------------------------------- EXPDEC (STRATA_EXPDEC=1): the group's activations
// in shared memory, R rows per lane
#ifndef STRATA_EXPDEC_MINB
#define STRATA_EXPDEC_MINB 4
#endif
constexpr int ED_NC = GRP_NC;
constexpr int ED_XB = 80;
constexpr int ED_HB = 20;

template <int TG> struct EdGrid;
template <> struct EdGrid<16> {
    static constexpr int words = 512;
    static void copy(uint32_t* s, int tid) {
        const sycl::uint2* src = (const sycl::uint2*)iq2xxs_grid;
        sycl::uint2* dst = (sycl::uint2*)s;
        for (int i = tid; i < 256; i += 256) dst[i] = src[i];
    }
};
template <> struct EdGrid<17> {
    static constexpr int words = 1024;
    static void copy(uint32_t* s, int tid) {
        const sycl::uint2* src = (const sycl::uint2*)iq2xs_grid;
        sycl::uint2* dst = (sycl::uint2*)s;
        for (int i = tid; i < 512; i += 256) dst[i] = src[i];
    }
};
template <> struct EdGrid<22> {
    static constexpr int words = 2048;
    static void copy(uint32_t* s, int tid) {
        const sycl::uint2* src = (const sycl::uint2*)iq2s_grid;
        sycl::uint2* dst = (sycl::uint2*)s;
        for (int i = tid; i < 1024; i += 256) dst[i] = src[i];
    }
};
template <> struct EdGrid<18> {
    static constexpr int words = 256;
    static void copy(uint32_t* s, int tid) {
        for (int i = tid; i < 256; i += 256) s[i] = iq3xxs_grid[i];
    }
};
template <> struct EdGrid<21> {
    static constexpr int words = 512;
    static void copy(uint32_t* s, int tid) {
        for (int i = tid; i < 512; i += 256) s[i] = iq3s_grid[i];
    }
};

template <int XB, bool HALVES>
inline void ed_stage_entry(sycl::int4* __restrict__ s_u, float* __restrict__ s_ds, int c,
                           const block_q8_1* __restrict__ src, int tid) {
    int* su = (int*)s_u;
    const int* w32 = (const int*)src;
    for (int w = tid; w < XB * 9; w += 256) {
        const int k = w / 9, j = w - k * 9;
        const int v = w32[w];
        if (j == 0) {
            const sycl::half2 h = *reinterpret_cast<const sycl::half2*>(&v);
            s_ds[c * XB + k] = (float)h[0];
        } else {
            const int q = j - 1;
            if constexpr (HALVES) su[((c * 2 + (q >> 2)) * XB + k) * 4 + (q & 3)] = v;
            else su[(c * XB + k) * 8 + q] = v;
        }
    }
}

template <int XB>
inline void ed_load_u(const sycl::int4* __restrict__ s_u, int c, int k, int (&u)[8]) {
    const sycl::int4 a = s_u[(c * 2 + 0) * XB + k], b = s_u[(c * 2 + 1) * XB + k];
    u[0] = a.x(); u[1] = a.y(); u[2] = a.z(); u[3] = a.w();
    u[4] = b.x(); u[5] = b.y(); u[6] = b.z(); u[7] = b.w();
}

template <int TG, int R, int NC>
inline void ed_gu_rows(const uint8_t* const* wr, const sycl::int4* __restrict__ s_u,
                       const float* __restrict__ s_ds, const uint32_t* __restrict__ s_grid, int t,
                       float (&s)[R][NC]) {
#pragma clang fp contract(off)
    using F = Fmt<TG>;
    using S = Split<TG>;
    float s16[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) { s[r][c] = 0.0f; s16[r][c] = 0.0f; }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int k = t + 32 * j;
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        typename S::W w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = S::template load<true>(wr[r], kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int u[8];
            ed_load_u<ED_XB>(s_u, c, k, u);
            const float d8 = s_ds[c * ED_XB + k];
#pragma unroll
            for (int r = 0; r < R; ++r) s[r][c] += S::apply_u(w[r], u, d8);
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int k = t + 16 + 32 * j;
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        typename S::W w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = S::template load<true>(wr[r], kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int u[8];
            ed_load_u<ED_XB>(s_u, c, k, u);
            const float d8 = s_ds[c * ED_XB + k];
#pragma unroll
            for (int r = 0; r < R; ++r) s16[r][c] += S::apply_u(w[r], u, d8);
        }
    }
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            s[r][c] = s[r][c] + s16[r][c];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s[r][c] += sycl::permute_group_by_xor(sg, s[r][c], o);
        }
}

template <int TG, int R, int MINB>
void expdec_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                      const int32_t* __restrict__ grp_start,
                      const int32_t* __restrict__ n_groups,
                      const int32_t* __restrict__ ent_tok,
                      const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                      float* __restrict__ gate, float* __restrict__ up, int rb,
                      sycl::int4* __restrict__ s_u, float* __restrict__ s_ds,
                      uint32_t* __restrict__ s_grid_buf) {
    (void)MINB;
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int ng = *n_groups;
    if (item_ct1.get_group(1) >= (size_t)ng) return;
    const int tid = (int)item_ct1.get_local_id(2);
    EdGrid<TG>::copy(s_grid_buf, tid);
    const int sw = tid >> 4, t = tid & 15;
    const int nrow = 2 * (int)L.n_ff, n_ff = (int)L.n_ff;
    const int row_base = (int)item_ct1.get_group(2) * rb;
    for (int g = (int)item_ct1.get_group(1); g < ng; g += (int)item_ct1.get_group_range(1)) {
        const uint8_t* blob = (const uint8_t*)grp_ptr[g];
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += ED_NC) {
            const int n = sycl::min(ED_NC, e1 - e);
            item_ct1.barrier(sycl::access::fence_space::local_space);
            for (int c = 0; c < n; ++c) ed_stage_entry<ED_XB, true>(s_u, s_ds, c, xq + (size_t)ent_tok[e + c] * ED_XB, tid);
            item_ct1.barrier(sycl::access::fence_space::local_space);
            for (int p = 0; p * 16 * R < rb; ++p) {
                if (row_base + p * 16 * R >= nrow) break;
                const int row0 = row_base + p * 16 * R + sw * R;
                const bool valid_row = (row0 < nrow);
                const bool is_up = row0 >= n_ff;
                const int r0 = is_up ? (valid_row ? row0 - n_ff : 0) : row0;
                const float sc = L.tail_off ? ((const float*)(blob + L.tail_off))[is_up ? 1 : 0] : 1.0f;
                const uint8_t* wr[R];
#pragma unroll
                for (int r = 0; r < R; ++r) wr[r] = blob + (is_up ? L.up_off : 0) + (size_t)(valid_row ? (r0 + r) : 0) * L.gu_row;
                float* dst = is_up ? up : gate;
                auto run = [&](auto nc) {
                    constexpr int NC = decltype(nc)::value;
                    float s[R][NC];
                    ed_gu_rows<TG, R, NC>(wr, s_u, s_ds, s_grid_buf, t, s);
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (valid_row && t == c)
#pragma unroll
                            for (int r = 0; r < R; ++r) dst[(size_t)(e + c) * n_ff + r0 + r] = s[r][c] * sc;
                };
                switch (n) {
                    case 1: run(std::integral_constant<int, 1>{}); break;
                    case 2: run(std::integral_constant<int, 2>{}); break;
                    case 3: run(std::integral_constant<int, 3>{}); break;
                    default: run(std::integral_constant<int, 4>{}); break;
                }
            }
        }
    }
}

template <int R, int NC>
inline void ed_d20_rows(const uint8_t* const* wr, const sycl::int2* __restrict__ s_p,
                        const float* __restrict__ s_ds, int t, float (&s)[R][NC]) {
#pragma clang fp contract(off)
    using F = Fmt<20>;
    using S = Split<20>;
    auto term = [&](int k, int /*r*/, int c, const typename S::W& w) -> float {
        const int kbx = k / F::ipb, par = k & 1;
        const sycl::int2 p0 = s_p[(c * ED_HB + kbx) * 4 + par], p1 = s_p[(c * ED_HB + kbx) * 4 + 2 + par];
        return S::apply_u(w, p0, p1, s_ds[c * ED_HB + kbx]);
    };
    auto loadw = [&](int k, typename S::W (&w)[R]) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = S::load(wr[r], kbx, iqs);
    };
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int k = t + 32 * j;
        typename S::W w[R];
        loadw(k, w);
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r) s[r][c] += term(k, r, c, w[r]);
    }
    {
        const int k = t + 16;
        typename S::W w[R];
        loadw(k, w);
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float s16 = 0.0f;
                s16 += term(k, r, c, w[r]);
                s[r][c] = s[r][c] + s16;
            }
    }
    float s8[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s8[r][c] = 0.0f;
    {
        const int k = t + 8;
        typename S::W w[R];
        loadw(k, w);
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r) s8[r][c] += term(k, r, c, w[r]);
    }
    {
        const int k = t + 24;
        typename S::W w[R];
        loadw(k, w);
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float s24 = 0.0f;
                s24 += term(k, r, c, w[r]);
                s[r][c] = s[r][c] + (s8[r][c] + s24);
            }
    }
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[r][c] += sycl::permute_group_by_xor(sg, s[r][c], o);
}

template <int R, int NC>
inline void ed_d42_rows(const uint8_t* const* wr, const sycl::int4* __restrict__ s_u,
                        const float* __restrict__ s_ds, int t, float (&s)[R][NC]) {
#pragma clang fp contract(off)
    using F = Fmt<42>;
    using S = Split<42>;
    {
        const int k = t, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        typename S::W w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = S::load(wr[r], kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int u[8];
            ed_load_u<ED_HB>(s_u, c, k, u);
            const float d8 = s_ds[c * ED_HB + k];
#pragma unroll
            for (int r = 0; r < R; ++r) { s[r][c] = 0.0f; s[r][c] += S::apply_u(w[r], u, d8); }
        }
    }
    float s16[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s16[r][c] = 0.0f;
    if (t < 4) {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        typename S::W w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = S::load(wr[r], kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int u[8];
            ed_load_u<ED_HB>(s_u, c, k, u);
            const float d8 = s_ds[c * ED_HB + k];
#pragma unroll
            for (int r = 0; r < R; ++r) s16[r][c] += S::apply_u(w[r], u, d8);
        }
    }
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            s[r][c] = s[r][c] + s16[r][c];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s[r][c] += sycl::permute_group_by_xor(sg, s[r][c], o);
        }
}

template <int TD, int R>
void expdec_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                        const int32_t* __restrict__ grp_start,
                        const int32_t* __restrict__ n_groups,
                        const int32_t* __restrict__ ent_dst,
                        const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                        float* __restrict__ out, int rb,
                        sycl::int4* __restrict__ s_u, float* __restrict__ s_ds) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int ng = *n_groups;
    if (item_ct1.get_group(1) >= (size_t)ng) return;
    constexpr int LANES = TD == 20 ? 8 : 16;
    constexpr int RPP = (256 / LANES) * R;
    const int tid = (int)item_ct1.get_local_id(2);
    const int sw = tid / LANES, t = tid % LANES;
    const int nrow = (int)L.n_embd;
    const int row_base = (int)item_ct1.get_group(2) * rb;
    for (int g = (int)item_ct1.get_group(1); g < ng; g += (int)item_ct1.get_group_range(1)) {
        const uint8_t* raw_blob = (const uint8_t*)grp_ptr[g];
        const uint8_t* blob = raw_blob + L.down_off;
        const float sd = L.tail_off ? ((const float*)(raw_blob + L.tail_off))[2] : 1.0f;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += ED_NC) {
            const int n = sycl::min(ED_NC, e1 - e);
            item_ct1.barrier(sycl::access::fence_space::local_space);
            for (int c = 0; c < n; ++c) ed_stage_entry<ED_HB, TD == 42>(s_u, s_ds, c, hq + (size_t)(e + c) * ED_HB, tid);
            item_ct1.barrier(sycl::access::fence_space::local_space);
            for (int p = 0; p * RPP < rb; ++p) {
                if (row_base + p * RPP >= nrow) break;
                const int row0 = row_base + p * RPP + sw * R;
                const bool valid_row = (row0 < nrow);
                const uint8_t* wr[R];
#pragma unroll
                for (int r = 0; r < R; ++r) wr[r] = blob + (size_t)(valid_row ? (row0 + r) : 0) * L.d_row;
                auto run = [&](auto nc) {
                    constexpr int NC = decltype(nc)::value;
                    float s[R][NC];
                    if constexpr (TD == 20) ed_d20_rows<R, NC>(wr, (const sycl::int2*)s_u, s_ds, t, s);
                    else ed_d42_rows<R, NC>(wr, s_u, s_ds, t, s);
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (valid_row && t == c) {
                            const size_t o = (size_t)ent_dst[e + c] * L.n_embd + row0;
#pragma unroll
                            for (int r = 0; r < R; ++r) out[o + r] = s[r][c] * sd;
                        }
                };
                switch (n) {
                    case 1: run(std::integral_constant<int, 1>{}); break;
                    case 2: run(std::integral_constant<int, 2>{}); break;
                    case 3: run(std::integral_constant<int, 3>{}); break;
                    default: run(std::integral_constant<int, 4>{}); break;
                }
            }
        }
    }
}

// ---------------------------------------------------------------- q8_1 (quantize.cu)
inline void q8_1_store(const float xi, block_q8_1* __restrict__ y, const long long i) {
    float amax = sycl::fabs(xi), sum = xi;
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    const uint32_t sg_size = sg.get_local_range()[0];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        if (o < (int)sg_size) {
            amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, o));
            sum += sycl::permute_group_by_xor(sg, sum, o);
        }
    }
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = q8_1_ds(d, sum);
}

void quantize_q8_1_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y, long long n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long i = (long long)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (i >= n) return;
    q8_1_store(x[i], y, i);
}

void swiglu_q8_1_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                int n_ff, block_q8_1* __restrict__ hq) {
#pragma clang fp contract(off)
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long lo = (long long)grp_start[0] * n_ff, hi = (long long)grp_start[*n_groups] * n_ff;
    for (long long i = lo + (long long)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
         i < hi; i += (long long)item_ct1.get_group_range(2) * item_ct1.get_local_range(2)) {
        const float g = gate[i];
        const float h = (g / (1.0f + sycl::native::exp(-g))) * up[i];
        q8_1_store(h, hq, i);
    }
}

// ---------------------------------------------------------------- dequant (dequantize.cuh)
template <typename dst_t>
inline dst_t cvt(float v);
template <>
inline float cvt<float>(float v) {
    return v;
}
template <>
inline sycl::half cvt<sycl::half>(float v) {
    return sycl::vec<float, 1>(v).convert<sycl::half, sycl::rounding_mode::automatic>()[0];
}

// SYCL port: the dequant functions below wrote one 2-byte value at a time (dq_* = llama.cpp's per-thread loops); on Xe
// the FP16 expert dequant ran at ~80 GB/s of writes, 40% of the prompt path. Each thread's run of values goes out as one
// vector store instead (the offsets are multiples of the run length, so the stores are aligned).
template <typename dst_t, int N>
inline void store_run(dst_t* y, const float* v) {
    if constexpr (std::is_same_v<dst_t, sycl::half> && (N == 4 || N == 8)) {
        sycl::vec<sycl::half, N> h;
#pragma unroll
        for (int j = 0; j < N; ++j) h[j] = sycl::half(v[j]);
        *reinterpret_cast<sycl::vec<sycl::half, N>*>(y) = h;
    } else {
#pragma unroll
        for (int j = 0; j < N; ++j) y[j] = cvt<dst_t>(v[j]);
    }
}

template <typename dst_t>
inline void dq_iq2_xxs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_xxs* x = (const block_iq2_xxs*)vx;
    const int64_t il = tid % 4, ib = tid / 4;  // consecutive lanes write consecutive 16-byte runs (coalesced stores)
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t* aux8 = (const uint8_t*)q2;
    const uint8_t* grid = (const uint8_t*)(iq2xxs_grid + aux8[il]);
    const uint32_t aux32 = q2[2] | (q2[3] << 16);
    const float d = (float)x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
    store_run<dst_t, 8>(y, v);
}

template <typename dst_t>
inline void dq_iq2_xs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_xs* x = (const block_iq2_xs*)vx;
    const int64_t il = tid % 4, ib = tid / 4;  // consecutive lanes write consecutive 16-byte runs (coalesced stores)
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (q2[il] & 511));
    const float d = (float)x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
    store_run<dst_t, 8>(y, v);
}

template <typename dst_t>
inline void dq_iq2_s(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_s* x = (const block_iq2_s*)vx;
    const int64_t il = tid % 4, ib = tid / 4;  // consecutive lanes write consecutive 16-byte runs (coalesced stores)
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* grid =
        (const uint8_t*)(iq2s_grid + (x[ibs].qs[4 * ib + il] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 0x300)));
    const float d = (float)x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = x[ibs].qs[QK_K / 8 + 4 * ib + il];
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
    store_run<dst_t, 8>(y, v);
}

template <typename dst_t>
inline void dq_iq3_xxs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq3_xxs* x = (const block_iq3_xxs*)vx;
    const int64_t il = tid % 4, ib = tid / 4;  // consecutive lanes write consecutive 16-byte runs (coalesced stores)
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* q3 = x[ibs].qs + 8 * ib;
    const uint16_t* gas = (const uint16_t*)(x[ibs].qs + QK_K / 4) + 2 * ib;
    const uint8_t* grid1 = (const uint8_t*)(iq3xxs_grid + q3[2 * il + 0]);
    const uint8_t* grid2 = (const uint8_t*)(iq3xxs_grid + q3[2 * il + 1]);
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float)x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    float v[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j + 0] = d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
        v[j + 4] = d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
    }
    store_run<dst_t, 8>(y, v);
}

template <typename dst_t>
inline void dq_iq3_s(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq3_s* x = (const block_iq3_s*)vx;
    const int64_t il = tid % 4, ib = tid / 4;  // consecutive lanes write consecutive 16-byte runs (coalesced stores)
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* qs = x[ibs].qs + 8 * ib;
    const uint8_t* grid1 = (const uint8_t*)(iq3s_grid + (qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)));
    const uint8_t* grid2 = (const uint8_t*)(iq3s_grid + (qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)));
    const float d = (float)x[ibs].d * (1 + 2 * ((x[ibs].scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
    const uint8_t signs = x[ibs].signs[4 * ib + il];
    float v[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j + 0] = d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
        v[j + 4] = d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
    }
    store_run<dst_t, 8>(y, v);
}

template <typename dst_t>
inline void dq_iq1_m(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq1_m* x = (const block_iq1_m*)vx;
    const int64_t il = tid % 4, ib = tid / 4;  // consecutive lanes write consecutive 16-byte runs (coalesced stores)
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* sc = (const uint16_t*)x[ibs].scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int64_t ib16 = 2 * ib + il / 2;
    const float d = (float)scale.f16 * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    const float delta = x[ibs].qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*)grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * (q[j] + delta));
}

template <typename dst_t>
inline void dq_iq4_nl(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq4_nl* x = (const block_iq4_nl*)vx + ibs * (QK_K / QK4_NL);
    // SYCL port: thread (ib, il) writes the block's values [8 il, 8 il + 8) as one run: il < 2 the low nibbles of
    // qs[8 il ..], il >= 2 the high nibbles of qs[8 (il - 2) ..] (the same values as llama.cpp's 4 + 4 split)
    const int64_t il = tid % 4, ib = tid / 4;  // consecutive lanes write consecutive 16-byte runs (coalesced stores)
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* q4 = x[ib].qs + 8 * (il & 1);
    const float d = (float)x[ib].d;
    float v[8];
    if (il < 2) {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = d * kvalues_iq4nl[q4[j] & 0xf];
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = d * kvalues_iq4nl[q4[j] >> 4];
    }
    store_run<dst_t, 8>(y, v);
}

// Q3_K (the Q2_0 file's token_embd): llama.cpp's dequantize_block_q3_K, its 64 threads folded onto 32
template <typename dst_t>
inline void dq_q3_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q3_K* x = (const block_q3_K*)vx + ibs;
    for (int tt = tid; tt < 64; tt += 32) {
        const int r = tt / 4, t2 = r / 2, is0 = r % 2;
        const int l0 = 16 * is0 + 4 * (tt % 4);
        const int n = t2 / 4, j = t2 - 4 * n;
        const uint8_t m = (uint8_t)(1 << (4 * n + j));
        const int is = 8 * n + 2 * j + is0;
        const int shift = 2 * j;
        const int8_t us = is < 4    ? (int8_t)((x->scales[is - 0] & 0xF) | (((x->scales[is + 8] >> 0) & 3) << 4))
                          : is < 8  ? (int8_t)((x->scales[is - 0] & 0xF) | (((x->scales[is + 4] >> 2) & 3) << 4))
                          : is < 12 ? (int8_t)((x->scales[is - 8] >> 4) | (((x->scales[is + 0] >> 4) & 3) << 4))
                                    : (int8_t)((x->scales[is - 8] >> 4) | (((x->scales[is - 4] >> 6) & 3) << 4));
        const float dl = (float)x->d * (us - 32);
        dst_t* y = yy + 128 * n + 32 * j;
        const uint8_t* q = x->qs + 32 * n;
        const uint8_t* hm = x->hmask;
#pragma unroll
        for (int l = l0; l < l0 + 4; ++l)
            y[l] = cvt<dst_t>(dl * ((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4)));
    }
}

template <typename dst_t>
inline void dq_iq4_xs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq4_xs* x = (const block_iq4_xs*)vx + ibs;
    const int il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint8_t* q4 = x->qs + 16 * ib + 4 * il;
    const float d =
        (float)x->d * ((((x->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x->scales_h >> 2 * ib) & 3) << 4)) - 32);
    float lo[4], hi[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        lo[j] = d * kvalues_iq4nl[q4[j] & 0xf];
        hi[j] = d * kvalues_iq4nl[q4[j] >> 4];
    }
    store_run<dst_t, 4>(y, lo);
    store_run<dst_t, 4>(y + 16, hi);
}

template <typename dst_t>
inline void dq_q2_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    // one "superblock" = 256 values = 4 blocks of 64; thread tid writes 8 values
    const block_q2_0* x = (const block_q2_0*)vx + ibs * 4;
    const int b = tid / 8, part = tid % 8;  // block 0..3, 8 values each
    const float d = (float)x[b].d;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = part * 8 + j;
        const int code = (x[b].qs[i / 4] >> ((i % 4) * 2)) & 3;
        v[j] = d * (float)(code - 1);
    }
    store_run<dst_t, 8>(yy + b * 64 + part * 8, v);
}

// llama.cpp's dequantize_q4_K / dequantize_q5_K (dequantize.cuh; q5_K's 64 threads folded onto 32) and the 32-value
// blocks of Q5_1 / Q8_0, 8 of them per 256-value "superblock" (thread tid writes 8 values of block tid / 4; it was block
// tid % 8, which scattered a sub-group's 2-byte stores 64 bytes apart: B70 Q5_1 / Q8_0 at 88-93 GB/s of FP16 against 250+).
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

template <typename dst_t>
inline void dq_q4_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q4_K* x = (const block_q4_K*)vx;
    const int64_t il = tid / 8, ir = tid % 8, is = 2 * il;
    const int n = 4;
    dst_t* y = yy + 64 * il + n * ir;
    const float dall = (x[ibs].dm)[0];
    const float dmin = (x[ibs].dm)[1];
    const uint8_t* q = x[ibs].qs + 32 * il + n * ir;
    uint8_t sc, m;
    get_scale_min_k4((int)is + 0, x[ibs].scales, sc, m);
    const float d1 = dall * sc, m1 = dmin * m;
    get_scale_min_k4((int)is + 1, x[ibs].scales, sc, m);
    const float d2 = dall * sc, m2 = dmin * m;
#pragma unroll
    for (int l = 0; l < n; ++l) {
        y[l + 0] = cvt<dst_t>(d1 * (q[l] & 0xF) - m1);
        y[l + 32] = cvt<dst_t>(d2 * (q[l] >> 4) - m2);
    }
}

template <typename dst_t>
inline void dq_q5_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q5_K* x = (const block_q5_K*)vx;
    for (int tt = tid; tt < 64; tt += 32) {
        const int il = tt / 16, ir = tt % 16, is = 2 * il;
        dst_t* y = yy + 64 * il + 2 * ir;
        const float dall = (x[ibs].dm)[0];
        const float dmin = (x[ibs].dm)[1];
        const uint8_t* ql = x[ibs].qs + 32 * il + 2 * ir;
        const uint8_t* qh = x[ibs].qh + 2 * ir;
        uint8_t sc, m;
        get_scale_min_k4(is + 0, x[ibs].scales, sc, m);
        const float d1 = dall * sc, m1 = dmin * m;
        get_scale_min_k4(is + 1, x[ibs].scales, sc, m);
        const float d2 = dall * sc, m2 = dmin * m;
        uint8_t hm = (uint8_t)(1 << (2 * il));
        y[0] = cvt<dst_t>(d1 * ((ql[0] & 0xF) + (qh[0] & hm ? 16 : 0)) - m1);
        y[1] = cvt<dst_t>(d1 * ((ql[1] & 0xF) + (qh[1] & hm ? 16 : 0)) - m1);
        hm <<= 1;
        y[32] = cvt<dst_t>(d2 * ((ql[0] >> 4) + (qh[0] & hm ? 16 : 0)) - m2);
        y[33] = cvt<dst_t>(d2 * ((ql[1] >> 4) + (qh[1] & hm ? 16 : 0)) - m2);
    }
}

template <typename dst_t>
inline void dq_q5_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    // symmetric: one delta (no min), the high bit folded in then centered by the format's fixed -16 offset
    const block_q5_0* x = (const block_q5_0*)vx + ibs * (QK_K / QK5_0);
    const int ib = tid / 4, il = tid % 4;  // lanes 4b..4b+3 write block b: neighbouring lanes, neighbouring values
    const float d = sycl::vec<sycl::half, 1>(x[ib].d).convert<float, sycl::rounding_mode::automatic>()[0];
    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));
    dst_t* y = yy + 32 * ib;
    float v0[4], v1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;
        const int xh_0 = ((qh >> (iqs + 0)) << 4) & 0x10;
        const int xh_1 = ((qh >> (iqs + 12))) & 0x10;
        v0[j] = ((float)((x[ib].qs[iqs] & 0xf) | xh_0) - 16.0f) * d;
        v1[j] = ((float)((x[ib].qs[iqs] >> 4) | xh_1) - 16.0f) * d;
    }
    store_run<dst_t, 4>(y + 4 * il, v0);
    store_run<dst_t, 4>(y + 16 + 4 * il, v1);
}

template <typename dst_t>
inline void dq_q4_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q4_0* x = (const block_q4_0*)vx + ibs * (QK_K / QK4_0);
    const int ib = tid / 4, il = tid % 4;  // lanes 4b..4b+3 write block b: neighbouring lanes, neighbouring values
    const float d = sycl::vec<sycl::half, 1>(x[ib].d).convert<float, sycl::rounding_mode::automatic>()[0];
    dst_t* y = yy + 32 * ib;
    float v0[4], v1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;  // llama.cpp's dequantize_q4_0 for value pairs iqs, iqs + 16
        v0[j] = ((float)(x[ib].qs[iqs] & 0xf) - 8.0f) * d;
        v1[j] = ((float)(x[ib].qs[iqs] >> 4) - 8.0f) * d;
    }
    store_run<dst_t, 4>(y + 4 * il, v0);
    store_run<dst_t, 4>(y + 16 + 4 * il, v1);
}

template <typename dst_t>
inline void dq_q4_1(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q4_1* x = (const block_q4_1*)vx + ibs * (QK_K / QK4_1);
    const int ib = tid / 4, il = tid % 4;  // lanes 4b..4b+3 write block b: neighbouring lanes, neighbouring values
    const sycl::float2 dm = (x[ib].dm).template convert<float, sycl::rounding_mode::automatic>();
    dst_t* y = yy + 32 * ib;
    float v0[4], v1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;  // llama.cpp's dequantize_q4_1 for value pairs iqs, iqs + 16
        v0[j] = (float)(x[ib].qs[iqs] & 0xf) * dm.x() + dm.y();
        v1[j] = (float)(x[ib].qs[iqs] >> 4) * dm.x() + dm.y();
    }
    store_run<dst_t, 4>(y + 4 * il, v0);
    store_run<dst_t, 4>(y + 16 + 4 * il, v1);
}

template <typename dst_t>
inline void dq_q5_1(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q5_1* x = (const block_q5_1*)vx + ibs * (QK_K / QK5_1);
    const int ib = tid / 4, il = tid % 4;  // lanes 4b..4b+3 write block b: neighbouring lanes, neighbouring values
    const sycl::float2 dm = (x[ib].dm).template convert<float, sycl::rounding_mode::automatic>();
    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));
    dst_t* y = yy + 32 * ib;
    float v0[4], v1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;  // llama.cpp's dequantize_q5_1 for value pairs iqs, iqs + 16
        const int xh_0 = ((qh >> (iqs + 0)) << 4) & 0x10;
        const int xh_1 = ((qh >> (iqs + 12))) & 0x10;
        v0[j] = (float)((x[ib].qs[iqs] & 0xf) | xh_0) * dm.x() + dm.y();
        v1[j] = (float)((x[ib].qs[iqs] >> 4) | xh_1) * dm.x() + dm.y();
    }
    store_run<dst_t, 4>(y + 4 * il, v0);
    store_run<dst_t, 4>(y + 16 + 4 * il, v1);
}

template <typename dst_t>
void dq_q6_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    // llama.cpp's dequantize_q6_K (dequantize.cuh, written for 64 threads) folded onto the kernel's 32: each of the
    // 64 thread roles runs at tid and tid + 32.
    const block_q6_K* x = (const block_q6_K*)vx;
    for (int tt = tid; tt < 64; tt += 32) {
        const int64_t ip = tt / 32;       // 0 or 1
        const int64_t il = tt - 32 * ip;  // 0...31
        const int64_t is = 8 * ip + il / 16;
        dst_t* y = yy + 128 * ip + il;
        const float d = sycl::vec<sycl::half, 1>(x[ibs].d).convert<float, sycl::rounding_mode::automatic>()[0];
        const uint8_t* ql = x[ibs].ql + 64 * ip + il;
        const uint8_t qh = x[ibs].qh[32 * ip + il];
        const int8_t* sc = x[ibs].scales + is;
        y[0] = cvt<dst_t>(d * sc[0] * ((int8_t)((ql[0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
        y[32] = cvt<dst_t>(d * sc[2] * ((int8_t)((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
        y[64] = cvt<dst_t>(d * sc[4] * ((int8_t)((ql[0] >> 4) | (((qh >> 4) & 3) << 4)) - 32));
        y[96] = cvt<dst_t>(d * sc[6] * ((int8_t)((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32));
    }
}

template <typename dst_t>
inline void dq_q8_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q8_0* x = (const block_q8_0*)vx + ibs * (QK_K / QK8_0);
    const int ib = tid / 4, il = tid % 4;  // lanes 4b..4b+3 write block b: neighbouring lanes, neighbouring values
    const float d = sycl::vec<sycl::half, 1>(x[ib].d).convert<float, sycl::rounding_mode::automatic>()[0];
    dst_t* y = yy + 32 * ib + 8 * il;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = (float)x[ib].qs[8 * il + j] * d;
    store_run<dst_t, 8>(y, v);
}

// BF16 (the token embedding as the checkpoint ships it, tools/embd_bf16_pack.py): 8 values per thread.
template <typename dst_t>
inline void dq_bf16(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const uint16_t* x = (const uint16_t*)vx + ibs * 256 + tid * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) yy[tid * 8 + j] = cvt<dst_t>(sycl::bit_cast<float>((uint32_t)x[j] << 16));
}

// NVFP4: one "superblock" = 256 values = 4 blocks of 64; thread tid writes 8 values of block tid / 8.
// Sub-block s (16 values) keeps its codes in qs[8 s .. 8 s + 7]: byte j = value j (low nibble) and j + 8 (high).
template <typename dst_t>
void dq_nvfp4(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_nvfp4* x = (const block_nvfp4*)vx + ibs * 4;
    const int b = tid / 8, part = tid % 8;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = part * 8 + j, s = i / 16, k = i % 16;
        const uint8_t byte = x[b].qs[s * 8 + (k & 7)];
        const int code = k < 8 ? (byte & 0x0F) : (byte >> 4);
        v[j] = (float)kvalues_fp4[code] * ue4m3_to_f32_half(x[b].d[s]);
    }
    store_run<dst_t, 8>(yy + b * 64 + part * 8, v);
}

// Every type below must also be in is_iq() (BF16: embed_type_supported): the host entry points refuse the others,
// so the default is unreachable.
template <typename dst_t>
inline void dq_dispatch(int ty, const void* vx, int64_t ibs, dst_t* y, int tid) {
    switch (ty) {
        case 16:
            dq_iq2_xxs(vx, ibs, y, tid);
            break;
        case 17:
            dq_iq2_xs(vx, ibs, y, tid);
            break;
        case 18:
            dq_iq3_xxs(vx, ibs, y, tid);
            break;
        case 20:
            dq_iq4_nl(vx, ibs, y, tid);
            break;
        case 21:
            dq_iq3_s(vx, ibs, y, tid);
            break;
        case 22:
            dq_iq2_s(vx, ibs, y, tid);
            break;
        case 29:
            dq_iq1_m(vx, ibs, y, tid);
            break;
        case 23:
            dq_iq4_xs(vx, ibs, y, tid);
            break;
        case 11:
            dq_q3_k(vx, ibs, y, tid);
            break;
        case 42:
            dq_q2_0(vx, ibs, y, tid);
            break;
        case 12:
            dq_q4_k(vx, ibs, y, tid);
            break;
        case 13:
            dq_q5_k(vx, ibs, y, tid);
            break;
#ifdef STRATA_Q6K_EXPERTS
        case 14:
            dq_q6_k(vx, ibs, y, tid);
            break;
#endif
        case 7:
            dq_q5_1(vx, ibs, y, tid);
            break;
        case 6:
            dq_q5_0(vx, ibs, y, tid);
            break;
        case 2:
            dq_q4_0(vx, ibs, y, tid);
            break;
        case 3:
            dq_q4_1(vx, ibs, y, tid);
            break;
        case 40:
            dq_nvfp4(vx, ibs, y, tid);
            break;
        case 8:
            dq_q8_0(vx, ibs, y, tid);
            break;
        case 30:
            dq_bf16(vx, ibs, y, tid);
            break;
        default:
            break;
    }
}

// flat: superblock i -> y + 256 i
template <typename dst_t>
void dequant_flat_kernel(int ty, const void* __restrict__ vx, dst_t* __restrict__ y,
                         const float* __restrict__ scale) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group(2);
    const int tid = item_ct1.get_local_id(2);
    dq_dispatch<dst_t>(ty, vx, i, y + i * QK_K, tid);
    if (scale != nullptr) {
        item_ct1.barrier(sycl::access::fence_space::local_space);
        const float sc = *scale;
        for (int k = 0; k < 8; ++k) {
            const int j = tid * 8 + k;
            y[i * QK_K + j] = cvt<dst_t>((float)y[i * QK_K + j] * sc);
        }
    }
}
// gate/up: superblock i of a role matrix (n_embd/256 per row) -> interleaved row 2r + parity
void dequant_gu_kernel(int ty, const void* __restrict__ gate, const void* __restrict__ up, int64_t per_row,
                       sycl::half* __restrict__ y, const float* __restrict__ tail) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = item_ct1.get_group(2);
    const int parity = item_ct1.get_group(1);
    const int64_t r = i / per_row, c = i % per_row;
    const int tid = item_ct1.get_local_id(2);
    sycl::half* dst = y + ((2 * r + parity) * per_row + c) * QK_K;
    dq_dispatch<sycl::half>(ty, parity ? up : gate, i, dst, tid);
    if (tail != nullptr) {
        item_ct1.barrier(sycl::access::fence_space::local_space);
        const float sc = parity ? tail[1] : tail[0];
        for (int k = 0; k < 8; ++k) {
            const int j = tid * 8 + k;
            dst[j] = cvt<sycl::half>((float)dst[j] * sc);
        }
    }
}

// the types dq_dispatch dequantizes
bool is_iq(int t) {
    return t == 16 || t == 17 || t == 18 || t == 20 || t == 21 || t == 22 || t == 23 || t == 29 || t == 42 || t == 11 ||
#ifdef STRATA_Q6K_EXPERTS
           t == 12 || t == 13 || t == 14 || t == 7 || t == 6 || t == 2 || t == 3 || t == 8 || t == 40;
#else
           t == 12 || t == 13 || t == 7 || t == 6 || t == 2 || t == 3 || t == 8 || t == 40;
#endif
}
// values per block of the types the grouped expert kernels take (0 = none)
int gu_qk(int t) {
    switch (t) {
#define STRATA_QK(T) \
    case T:          \
        return Fmt<T>::qk;
        STRATA_GU_FMTS(STRATA_QK)
#undef STRATA_QK
        default:
            return 0;
    }
}
int d_qk(int t) {
    switch (t) {
#define STRATA_QK(T) \
    case T:          \
        return Fmt<T>::qk;
        STRATA_D_FMTS(STRATA_QK)
#undef STRATA_QK
        default:
            return 0;
    }
}

bool gu_split(int t) {
    switch (t) {
#define STRATA_SP(T) \
    case T:          \
        return kSplit<T> && (Fmt<T>::qk / Fmt<T>::ipb == 32);
        STRATA_GU_FMTS(STRATA_SP)
#undef STRATA_SP
        default:
            return false;
    }
}

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}
// STRATA_OLD_IQ_MMVQ=1 keeps the per-column kernels (bitwise equal to the new ones; kept for A/B timing)
bool g_old_kernels = env_on("STRATA_OLD_IQ_MMVQ");
bool g_no_sub16_gu = env_on("STRATA_NO_SUB16_GU");
// STRATA_KQ_SPLIT=0 (or native_expert_set_kq_split(false)): the K-quant / Q5_1 / Q8_0 lane kernels without the
// multi-entry split (one weight read per entry, as before); the outputs are the same bits either way
bool g_kq_split = [] {
    const char* v = std::getenv("STRATA_KQ_SPLIT");
    return !(v && v[0] == '0');
}();

// ---- EXPDEC launch: knobs, shapes, rows per block
int env_int_or(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' ? std::atoi(v) : dflt;
}
int g_expdec = env_on("STRATA_EXPDEC") ? 1 : 0;
int g_expdec_r = env_int_or("STRATA_EXPDEC_R", 1);          // gate/up rows per lane: 1, 2
int g_expdec_dr = env_int_or("STRATA_EXPDEC_DR", 4);        // down rows per lane: 1, 2, 4
int g_expdec_minb = env_int_or("STRATA_EXPDEC_MINB", 2);    // gate/up min blocks: 2 or 4
int g_expdec_d20 = env_int_or("STRATA_EXPDEC_D20", 0);      // 1: EXPDEC also for the IQ4_NL down
int g_expdec_down = env_int_or("STRATA_EXPDEC_DOWN", 0);    // 1: EXPDEC for the down too
int g_expdec_rb = env_int_or("STRATA_EXPDEC_RB", 0);        // gate/up rows per block (0 = auto)
int g_expdec_drb = env_int_or("STRATA_EXPDEC_DRB", 0);      // down rows per block (0 = auto)
int g_expdec_minblk = env_int_or("STRATA_EXPDEC_MINBLK", 800);
int expdec_r() { return g_expdec_r == 2 ? 2 : 1; }
int expdec_dr() { return g_expdec_dr == 1 || g_expdec_dr == 2 ? g_expdec_dr : 4; }

bool expdec_gu_ok(const NativeExpertLayout& L) {
    const bool fmt = L.gu_type == 16 || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22;
    return fmt && L.n_embd == 32 * ED_XB && L.n_ff % 64 == 0 && L.n_ff > 0;
}
bool expdec_down_ok(const NativeExpertLayout& L) {
    return g_expdec_down && ((L.d_type == 20 && g_expdec_d20) || L.d_type == 42) && L.n_ff == 32 * ED_HB && L.n_embd % 128 == 0 &&
           L.n_embd > 0;
}
int expdec_rows_per_block(int nrow, int rpp, int64_t cap_groups, int knob) {
    if (knob > 0) {
        int rb = (knob + rpp - 1) / rpp * rpp;
        return rb > nrow ? nrow : rb;
    }
    int rb = rpp;
    const int64_t cap = cap_groups > 0 ? cap_groups : 1;
    while (rb * 2 <= nrow && ((int64_t)((nrow + 2 * rb - 1) / (2 * rb))) * cap >= g_expdec_minblk) rb *= 2;
    return rb;
}

template <int TG, int R, int MINB>
struct ExpdecGuGrf256Functor {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_tok;
    const block_q8_1* X;
    NativeExpertLayout L;
    float* gate;
    float* up;
    int rb;
    sycl::local_accessor<sycl::int4, 1> s_u;
    sycl::local_accessor<float, 1> s_ds;
    sycl::local_accessor<uint32_t, 1> s_grid;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<32>
        };
    }
    void operator()(sycl::nd_item<3>) const {
        expdec_gu_kernel<TG, R, MINB>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, rb,
                                      &s_u[0], &s_ds[0], &s_grid[0]);
    }
};

template <int TG, int R, int MINB>
void expdec_gu_r(int64_t gy, int64_t cap_groups, sycl::queue* s, const unsigned long long* grp_ptr,
                 const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X,
                 const NativeExpertLayout& L, float* gate, float* up) {
    const int nrow = 2 * (int)L.n_ff;
    const int rb = expdec_rows_per_block(nrow, 16 * R, cap_groups, g_expdec_rb);
    const sycl::range<3> grid(1, (size_t)gy, (size_t)((nrow + rb - 1) / rb));
    const bool large_grf = [s] {
        const auto gen = strata::intel_gpu_gen(s->get_device());
        return gen == strata::IntelGpuGen::Alchemist || gen == strata::IntelGpuGen::Battlemage;
    }();
    s->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::int4, 1> s_u(sycl::range<1>(ED_NC * ED_XB * 2), cgh);
        sycl::local_accessor<float, 1> s_ds(sycl::range<1>(ED_NC * ED_XB), cgh);
        sycl::local_accessor<uint32_t, 1> s_grid(sycl::range<1>(EdGrid<TG>::words), cgh);
        auto r = sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 256), sycl::range<3>(1, 1, 256));
        if (large_grf) {
            cgh.parallel_for(r, ExpdecGuGrf256Functor<TG, R, MINB>{grp_ptr, grp_start, n_groups, ent_tok, X, L,
                                                                   gate, up, rb, s_u, s_ds, s_grid});
        } else {
            cgh.parallel_for(
                r, [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                    expdec_gu_kernel<TG, R, MINB>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, rb,
                                                  &s_u[0], &s_ds[0], &s_grid[0]);
                });
        }
    });
}
template <int TG>
void expdec_gu_t(int64_t gy, int64_t cap_groups, sycl::queue* s, const unsigned long long* grp_ptr,
                 const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X,
                 const NativeExpertLayout& L, float* gate, float* up) {
    const bool b4 = g_expdec_minb >= 4;
    if (expdec_r() == 2) {
        if (b4) expdec_gu_r<TG, 2, 4>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else expdec_gu_r<TG, 2, 2>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    } else {
        if (b4) expdec_gu_r<TG, 1, 4>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else expdec_gu_r<TG, 1, 2>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    }
}
void expdec_note(const NativeExpertLayout& L, bool gu, bool taken, int64_t gy, int64_t cap_groups) {
    static bool seen[2][64][2] = {};
    const int ty = gu ? L.gu_type : L.d_type;
    if (ty < 0 || ty >= 64 || seen[gu ? 0 : 1][ty][taken ? 1 : 0]) return;
    seen[gu ? 0 : 1][ty][taken ? 1 : 0] = true;
    if (!taken) {
        std::fprintf(stderr, "strata expdec: SYCL %s type %d (n_embd %lld, n_ff %lld) not covered: the default kernel runs\n",
                     gu ? "gate/up" : "down", ty, (long long)L.n_embd, (long long)L.n_ff);
        return;
    }
    if (gu) {
        const int R = expdec_r(), rb = expdec_rows_per_block(2 * (int)L.n_ff, 16 * R, cap_groups, g_expdec_rb);
        std::fprintf(stderr, "strata expdec: SYCL gate/up type %d: expdec_gu_kernel R %d MINB %d, %d rows per block, grid %d x %lld (cap %lld groups)\n",
                     ty, R, g_expdec_minb >= 4 ? 4 : 2, rb, (2 * (int)L.n_ff + rb - 1) / rb, (long long)gy, (long long)cap_groups);
    } else {
        const int R = expdec_dr(), lanes = ty == 20 ? 8 : 16;
        const int rb = expdec_rows_per_block((int)L.n_embd, (256 / lanes) * R, cap_groups, g_expdec_drb);
        std::fprintf(stderr, "strata expdec: SYCL down type %d: expdec_down_kernel R %d, %d rows per block, grid %d x %lld (cap %lld groups)\n",
                     ty, R, rb, ((int)L.n_embd + rb - 1) / rb, (long long)gy, (long long)cap_groups);
    }
}
bool expdec_gu(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, sycl::queue* s,
               const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
               const int32_t* ent_tok, const block_q8_1* X, float* gate, float* up) {
    if (!g_expdec || g_old_kernels) return false;
    if (!expdec_gu_ok(L)) { expdec_note(L, true, false, gy, cap_groups); return false; }
    expdec_note(L, true, true, gy, cap_groups);
    switch (L.gu_type) {
        case 16: expdec_gu_t<16>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 17: expdec_gu_t<17>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 18: expdec_gu_t<18>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 21: expdec_gu_t<21>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        default: expdec_gu_t<22>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
    }
    return true;
}
template <int TD, int R>
struct ExpdecDownGrf256Functor {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_dst;
    const block_q8_1* hq;
    NativeExpertLayout L;
    float* out;
    int rb;
    sycl::local_accessor<sycl::int4, 1> s_u;
    sycl::local_accessor<float, 1> s_ds;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<32>
        };
    }
    void operator()(sycl::nd_item<3>) const {
        expdec_down_kernel<TD, R>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, rb,
                                  &s_u[0], &s_ds[0]);
    }
};

template <int TD, int R>
void expdec_down_r(int64_t gy, int64_t cap_groups, sycl::queue* s, const unsigned long long* grp_ptr,
                   const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq,
                   const NativeExpertLayout& L, float* out) {
    constexpr int LANES = TD == 20 ? 8 : 16;
    const int nrow = (int)L.n_embd;
    const int rb = expdec_rows_per_block(nrow, (256 / LANES) * R, cap_groups, g_expdec_drb);
    const sycl::range<3> grid(1, (size_t)gy, (size_t)((nrow + rb - 1) / rb));
    const bool large_grf = [s] {
        const auto gen = strata::intel_gpu_gen(s->get_device());
        return gen == strata::IntelGpuGen::Alchemist || gen == strata::IntelGpuGen::Battlemage;
    }();
    s->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::int4, 1> s_u(sycl::range<1>(ED_NC * ED_HB * 2), cgh);
        sycl::local_accessor<float, 1> s_ds(sycl::range<1>(ED_NC * ED_HB), cgh);
        auto r = sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 256), sycl::range<3>(1, 1, 256));
        if (large_grf) {
            cgh.parallel_for(r, ExpdecDownGrf256Functor<TD, R>{grp_ptr, grp_start, n_groups, ent_dst, hq, L,
                                                               out, rb, s_u, s_ds});
        } else {
            cgh.parallel_for(
                r, [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                    expdec_down_kernel<TD, R>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, rb,
                                              &s_u[0], &s_ds[0]);
                });
        }
    });
}
template <int TD>
void expdec_down_t(int64_t gy, int64_t cap_groups, sycl::queue* s, const unsigned long long* grp_ptr,
                   const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq,
                   const NativeExpertLayout& L, float* out) {
    switch (expdec_dr()) {
        case 1: expdec_down_r<TD, 1>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 2: expdec_down_r<TD, 2>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        default: expdec_down_r<TD, 4>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
    }
}
bool expdec_down(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, sycl::queue* s,
                 const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                 const int32_t* ent_dst, const block_q8_1* hq, float* out) {
    if (!g_expdec || g_old_kernels) return false;
    if (!expdec_down_ok(L)) { expdec_note(L, false, false, gy, cap_groups); return false; }
    expdec_note(L, false, true, gy, cap_groups);
    if (L.d_type == 20) expdec_down_t<20>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else expdec_down_t<42>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    return true;
}

template <int TY>
void launch_mmvq(const uint8_t* W, size_t rb, const block_q8_1* X, float* y, int n_in, int n_out, int ncols,
                 sycl::queue* s) {
    const sycl::range<3> grid(1, 1, (unsigned)((n_out + 3) / 4)), block(1, 4, 32);
    if constexpr (!kSplit<TY>)
        s->parallel_for(sycl::nd_range<3>(grid * block, block),
                        [=](sycl::nd_item<3> /*item_ct1*/)
                            [[sycl::reqd_sub_group_size(32)]] { mmvq_kernel<TY>(W, rb, X, y, n_in, n_out, ncols); });
    else if (g_old_kernels)
        s->parallel_for(sycl::nd_range<3>(grid * block, block),
                        [=](sycl::nd_item<3> /*item_ct1*/)
                            [[sycl::reqd_sub_group_size(32)]] { mmvq_kernel<TY>(W, rb, X, y, n_in, n_out, ncols); });
    else if (ncols <= 1)
        s->parallel_for(sycl::nd_range<3>(grid * block, block),
                        [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                            mmvq_multi_kernel<TY, 1>(W, rb, X, y, n_in, n_out, ncols);
                        });
    else if (ncols == 2)
        s->parallel_for(sycl::nd_range<3>(grid * block, block),
                        [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                            mmvq_multi_kernel<TY, 2>(W, rb, X, y, n_in, n_out, ncols);
                        });
    else if (ncols <= 4)
        s->parallel_for(sycl::nd_range<3>(grid * block, block),
                        [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                            mmvq_multi_kernel<TY, 4>(W, rb, X, y, n_in, n_out, ncols);
                        });
    else
        s->parallel_for(sycl::nd_range<3>(grid * block, block),
                        [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                            mmvq_multi_kernel<TY, 8>(W, rb, X, y, n_in, n_out, ncols);
                        });  // 8 at a time past 8
}

// ---------------------------------------------------------------- SYCL port: STRATA_IQ_DECODE_FAST=1 (opt-in)
#include "iq_decode_tables.inc"
#ifndef STRATA_IQ_SGNMUL
#define STRATA_IQ_SGNMUL 1
#endif
constexpr bool kIqSgnMul = STRATA_IQ_SGNMUL != 0;

namespace iq_fast {
inline sycl::uint4 ks_mask(uint32_t code7) { return reinterpret_cast<const sycl::uint4*>(kIqKsignMask)[code7 & 0x7F]; }
inline int sgn(uint32_t g, uint32_t m, uint32_t m1) { return (int) ((g ^ m) + m1); }   // m1 = m & 0x01010101
inline float h2f(const sycl::half& h) {
    return sycl::vec<sycl::half, 1>(h).convert<float, sycl::rounding_mode::automatic>()[0];
}
inline uint32_t q2_spread4(uint32_t b) {
    uint32_t t = (b | (b << 12)) & 0x000F000Fu;
    t = (t | (t << 6)) & 0x03030303u;
    return (t + 0x7F7F7F7Fu) ^ 0x80808080u;   // no carry: c + 0x7F <= 0x82
}
inline uint32_t sgn01(uint32_t n) { return (n * 0x00204081u) & 0x01010101u; }
inline void acts8(const block_q8_1* y, int iqs, int* u, float& ds) {
#pragma unroll
    for (int j = 0; j < 8; ++j) u[j] = get_int_b4(y[iqs / 2].qs, j);
    ds = y[iqs / 2].ds[0];
}
inline sycl::int4 ld_i4(const int* p) {
    sycl::int4 v;
    v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p));
    return v;
}
inline void acts8v(const block_q8_1* b, int* u, float& ds) {
    const int* p = reinterpret_cast<const int*>(b->qs);
    const sycl::int4 lo = ld_i4(p), hi = ld_i4(p + 4);
    u[0] = lo.x(); u[1] = lo.y(); u[2] = lo.z(); u[3] = lo.w();
    u[4] = hi.x(); u[5] = hi.y(); u[6] = hi.z(); u[7] = hi.w();
    ds = b->ds[0];
}
inline sycl::int2 load8_a2v(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const int* q = reinterpret_cast<const int*>(a & ~uintptr_t(3));
    sycl::int2 w;
    w.load(0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(q));
    if (!(a & 2)) return w;
    const uint32_t w0 = (uint32_t) w.x(), w1 = (uint32_t) w.y(), w2 = (uint32_t) q[2];
    return sycl::int2((int) ((w0 >> 16) | (w1 << 16)), (int) ((w1 >> 16) | (w2 << 16)));
}
}  // namespace iq_fast

struct MultiW { int w[8]; int a = 0, b = 0; float d = 0.f; };

template <int TY> struct IqFast { [[maybe_unused]] static constexpr bool has = false; };

template <> struct IqFast<16> {   // iq2_xxs
    [[maybe_unused]] static constexpr bool has = true; static constexpr int NW = 8, BS = sizeof(block_iq2_xxs);
    inline static void prep(const uint8_t* blk, int iqs, MultiW& m) { prep_t<false>(blk, iqs, m, nullptr); }
    template <bool TS, bool V2 = false, bool SM = false>
    inline static void prep_t(const uint8_t* blk, int iqs, MultiW& m, const uint64_t* tab) {
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*) blk;
        const sycl::int2 qq = V2 ? iq_fast::load8_a2v((const uint8_t*) bq2->qs + 4 * iqs)
                                 : load8_a2((const uint8_t*) bq2->qs + 4 * iqs);
        const uint32_t q2 = (uint32_t) qq.x(), aux32 = (uint32_t) qq.y();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t gi = (q2 >> (8 * k)) & 0xFF;
            sycl::uint2 g;
            sycl::uint4 s;
            if constexpr (TS) {
                const uint64_t v = tab[gi];
                g = sycl::uint2((uint32_t) v, (uint32_t) (v >> 32));
                if constexpr (SM) {
                    const uint32_t c7 = (aux32 >> (7 * k)) & 0x7F;
                    const uint32_t sb = c7 | ((sycl::popcount(c7) & 1u) << 7);
                    const uint32_t t0 = iq_fast::sgn01(sb & 0x0F), t1 = iq_fast::sgn01(sb >> 4);
                    s = sycl::uint4(t0 * 0xFFu, t1 * 0xFFu, t0, t1);
                } else {
                    s = reinterpret_cast<const sycl::uint4*>(tab + 256)[(aux32 >> (7 * k)) & 0x7F];
                }
            } else {
                g = ((const sycl::uint2*) iq2xxs_grid)[gi];
                s = iq_fast::ks_mask(aux32 >> (7 * k));
            }
            m.w[2 * k + 0] = iq_fast::sgn(g.x(), s.x(), s.z());
            m.w[2 * k + 1] = iq_fast::sgn(g.y(), s.y(), s.w());
        }
        m.a = (int) (aux32 >> 27 | 1);
        m.d = iq_fast::h2f(bq2->d);
    }
    inline static void acts(const block_q8_1* y, int iqs, int* u, float& ds) { iq_fast::acts8(y, iqs, u, ds); }
    inline static float finish(int s0, int s1, const MultiW& m, float ds) {
        const int sumi = (s0 + s1) * m.a / 8;
        const float d = m.d * ds;
        return d * sumi;
    }
};

template <> struct IqFast<17> {   // iq2_xs
    [[maybe_unused]] static constexpr bool has = true; static constexpr int NW = 8, BS = sizeof(block_iq2_xs);
    inline static void prep(const uint8_t* blk, int iqs, MultiW& m) {
        const block_iq2_xs* bq2 = (const block_iq2_xs*) blk;
        const sycl::int2 qq = load8_a2((const uint8_t*) bq2->qs + 4 * iqs);
        const uint32_t lo = (uint32_t) qq.x(), hi = (uint32_t) qq.y();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = ((k < 2 ? lo : hi) >> (16 * (k & 1))) & 0xFFFF;
            const sycl::uint2 g = ((const sycl::uint2*) iq2xs_grid)[q & 0x1FF];
            const sycl::uint4 s = iq_fast::ks_mask(q >> 9);
            m.w[2 * k + 0] = iq_fast::sgn(g.x(), s.x(), s.z());
            m.w[2 * k + 1] = iq_fast::sgn(g.y(), s.y(), s.w());
        }
        m.a = bq2->scales[iqs / 2] & 0x0F;
        m.b = bq2->scales[iqs / 2] >> 4;
        m.d = iq_fast::h2f(bq2->d);
    }
    inline static void acts(const block_q8_1* y, int iqs, int* u, float& ds) { iq_fast::acts8(y, iqs, u, ds); }
    inline static float finish(int s0, int s1, const MultiW& m, float ds) {
        const int sumi = (s0 * m.a + s1 * m.b + (s0 + s1) / 2) / 4;
        const float d = m.d * ds;
        return d * sumi;
    }
};

template <> struct IqFast<18> {   // iq3_xxs
    [[maybe_unused]] static constexpr bool has = true; static constexpr int NW = 8, BS = sizeof(block_iq3_xxs);
    inline static void prep(const uint8_t* blk, int iqs, MultiW& m) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) blk;
        const sycl::int2 qq = load8_a2(bq3->qs + 4 * iqs);
        const uint32_t aux32 = (uint32_t) load4_a2(bq3->qs + 4 * (QK_K / 16 + iqs / 2));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = (uint32_t) (k < 2 ? qq.x() : qq.y());
            const uint32_t i0 = (w >> (16 * (k & 1))) & 0xFF, i1 = (w >> (16 * (k & 1) + 8)) & 0xFF;
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k));
            const uint32_t s0 = (uint32_t) swar_ne4(signs & 0x08040201), s1 = (uint32_t) swar_ne4(signs & 0x80402010);
            m.w[2 * k + 0] = iq_fast::sgn(iq3xxs_grid[i0], s0, s0 & 0x01010101u);
            m.w[2 * k + 1] = iq_fast::sgn(iq3xxs_grid[i1], s1, s1 & 0x01010101u);
        }
        m.a = (int) (aux32 >> 28);
        m.d = iq_fast::h2f(bq3->d);
    }
    inline static void acts(const block_q8_1* y, int iqs, int* u, float& ds) { iq_fast::acts8(y, iqs, u, ds); }
    inline static float finish(int s0, int s1, const MultiW& m, float ds) {
        const int sumi = s0 + s1;
        return m.d * ds * (float) ((m.a * sumi + sumi / 2) / 2);
    }
};

template <> struct IqFast<21> {   // iq3_s
    [[maybe_unused]] static constexpr bool has = true; static constexpr int NW = 8, BS = sizeof(block_iq3_s);
    inline static void prep(const uint8_t* blk, int iqs, MultiW& m) {
        const block_iq3_s* bq3 = (const block_iq3_s*) blk;
        const sycl::int2 qq = load8_a2(bq3->qs + 4 * iqs);
        const uint32_t sp = (uint32_t) load4_a2(bq3->signs + 4 * (iqs / 2));
        const int qh = bq3->qh[iqs / 2];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = (uint32_t) (k < 2 ? qq.x() : qq.y());
            const int l0 = 2 * k;
            const int i0 = (int) ((w >> (16 * (k & 1))) & 0xFF) | ((qh << (8 - l0)) & 0x100);
            const int i1 = (int) ((w >> (16 * (k & 1) + 8)) & 0xFF) | ((qh << (7 - l0)) & 0x100);
            const uint32_t b = (sp >> (8 * k)) & 0xFF;
            const uint32_t s0 = (uint32_t) swar_ne4(((b & 0x03) << 7) | ((b & 0x0C) << 21));
            const uint32_t s1 = (uint32_t) swar_ne4(((b & 0x30) << 3) | ((b & 0xC0) << 17));
            m.w[2 * k + 0] = iq_fast::sgn(iq3s_grid[i0], s0, s0 & 0x01010101u);
            m.w[2 * k + 1] = iq_fast::sgn(iq3s_grid[i1], s1, s1 & 0x01010101u);
        }
        m.a = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        m.d = iq_fast::h2f(bq3->d);
    }
    inline static void acts(const block_q8_1* y, int iqs, int* u, float& ds) { iq_fast::acts8(y, iqs, u, ds); }
    inline static float finish(int s0, int s1, const MultiW& m, float ds) {
        return m.d * ds * (float) ((s0 + s1) * m.a);
    }
};

template <> struct IqFast<22> {   // iq2_s
    [[maybe_unused]] static constexpr bool has = true; static constexpr int NW = 8, BS = sizeof(block_iq2_s);
    inline static void prep(const uint8_t* blk, int iqs, MultiW& m) { prep_t<false>(blk, iqs, m, nullptr); }
    template <bool TS>
    inline static void prep_t(const uint8_t* blk, int iqs, MultiW& m, const uint64_t* tab) {
        const block_iq2_s* bq2 = (const block_iq2_s*) blk;
        const uint32_t qs = (uint32_t) load4_a2(bq2->qs + 4 * (iqs / 2));
        const uint32_t sp = (uint32_t) load4_a2(bq2->qs + 4 * (QK_K / 32 + iqs / 2));
        const int qh = bq2->qh[iqs / 2];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int gi = (int) ((qs >> (8 * k)) & 0xFF) | ((qh << (8 - 2 * k)) & 0x300);
            sycl::uint2 g;
            if constexpr (TS) { const uint64_t v = tab[gi]; g = sycl::uint2((uint32_t) v, (uint32_t) (v >> 32)); }
            else g = ((const sycl::uint2*) iq2s_grid)[gi];
            if constexpr (kIqSgnMul) {
                const uint32_t t0 = iq_fast::sgn01((sp >> (8 * k)) & 0x0F), t1 = iq_fast::sgn01((sp >> (8 * k + 4)) & 0x0F);
                m.w[2 * k + 0] = iq_fast::sgn(g.x(), t0 * 0xFFu, t0);
                m.w[2 * k + 1] = iq_fast::sgn(g.y(), t1 * 0xFFu, t1);
            } else {
                const uint32_t b = (sp >> (8 * k)) & 0xFF;
                const uint32_t s0 = (uint32_t) swar_ne4(((b & 0x03) << 7) | ((b & 0x0C) << 21));
                const uint32_t s1 = (uint32_t) swar_ne4(((b & 0x30) << 3) | ((b & 0xC0) << 17));
                m.w[2 * k + 0] = iq_fast::sgn(g.x(), s0, s0 & 0x01010101u);
                m.w[2 * k + 1] = iq_fast::sgn(g.y(), s1, s1 & 0x01010101u);
            }
        }
        m.a = bq2->scales[iqs / 2] & 0x0F;
        m.b = bq2->scales[iqs / 2] >> 4;
        m.d = iq_fast::h2f(bq2->d);
    }
    inline static void acts(const block_q8_1* y, int iqs, int* u, float& ds) { iq_fast::acts8(y, iqs, u, ds); }
    inline static float finish(int s0, int s1, const MultiW& m, float ds) {
        return m.d * ds * (float) ((s0 * m.a + s1 * m.b + (s0 + s1) / 2) / 4);
    }
};

template <> struct IqFast<42> {   // q2_0 (down)
    [[maybe_unused]] static constexpr bool has = true; static constexpr int NW = 8, BS = sizeof(block_q2_0);
    inline static void prep(const uint8_t* blk, int iqs, MultiW& m) {
        const block_q2_0* bq = (const block_q2_0*) blk;
        const sycl::int2 qq = load8_a2(bq->qs + 8 * iqs);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = ((uint32_t) (j < 2 ? qq.x() : qq.y()) >> (16 * (j & 1))) & 0xFFFF;
            m.w[2 * j + 0] = (int) iq_fast::q2_spread4(q & 0xFF);
            m.w[2 * j + 1] = (int) iq_fast::q2_spread4(q >> 8);
        }
        m.d = bq->d;
    }
    inline static void acts(const block_q8_1* y, int iqs, int* u, float& ds) {
        const block_q8_1* chunk = y + iqs;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            u[2 * j + 0] = get_int_b4(chunk->qs, j * 2 + 0);
            u[2 * j + 1] = get_int_b4(chunk->qs, j * 2 + 1);
        }
        ds = chunk->ds[0];
    }
    inline static float finish(int s0, int s1, const MultiW& m, float ds) {
        return m.d * ds * (float) (s0 + s1);
    }
};

template <> struct IqFast<20> {   // iq4_nl (down)
    [[maybe_unused]] static constexpr bool has = true; static constexpr int NW = 4, BS = sizeof(block_iq4_nl);
    inline static void prep(const uint8_t* blk, int iqs, MultiW& m) {
        const block_iq4_nl* bq4 = (const block_iq4_nl*) blk;
        const sycl::int2 qq = load8_a2(bq4->qs + 4 * iqs);
        const sycl::uint2* T = reinterpret_cast<const sycl::uint2*>(kIqNlPos);
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint32_t aux = (uint32_t) (l ? qq.y() : qq.x());
            const sycl::uint2 t0 = T[0 * 256 + (aux & 0xFF)], t1 = T[1 * 256 + ((aux >> 8) & 0xFF)];
            const sycl::uint2 t2 = T[2 * 256 + ((aux >> 16) & 0xFF)], t3 = T[3 * 256 + (aux >> 24)];
            m.w[2 * l + 0] = (int) (t0.x() | t1.x() | t2.x() | t3.x());
            m.w[2 * l + 1] = (int) (t0.y() | t1.y() | t2.y() | t3.y());
        }
        m.d = iq_fast::h2f(bq4->d);
    }
    inline static void acts(const block_q8_1* y, int iqs, int* u, float& ds) {
        const int* q8 = (const int*) y->qs + iqs;
#pragma unroll
        for (int l = 0; l < 2; ++l) { u[2 * l + 0] = q8[l + 0]; u[2 * l + 1] = q8[l + 4]; }
        ds = y->ds[0];
    }
    inline static float finish(int s0, int s1, const MultiW& m, float ds) {
        return m.d * ds * (float) (s0 + s1);
    }
};

template <int LANES>
inline float lanes_sum_iq(float v) {
    if constexpr (LANES == 8) return sub8_sum(v);
    else if constexpr (LANES == 16) return sub16_sum(v);
    else return warp_sum(v);
}

template <int TY, int LANES, int R, int E, bool TS = false, bool VL = false, bool SM = false>
inline void rows_dot_fast(const uint8_t* const* rows, const block_q8_1* const* xs, int nb, int sub,
                          float (&out)[R][E], const uint64_t* tab = nullptr) {
    using M = IqFast<TY>;
    using F = Fmt<TY>;
    static_assert(LANES % F::ipb == 0, "a lane's part index must be fixed");
    constexpr int KSTEP = LANES / F::ipb, XB = F::qk / 32;
    const int iqs = F::step * (sub % F::ipb);
    const int kb0 = sub / F::ipb;
    float s[R][E];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int e = 0; e < E; ++e) s[r][e] = 0.f;
    const uint8_t* wp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wp[r] = rows[r] + (size_t) kb0 * M::BS;
    const block_q8_1* xp[E];
#pragma unroll
    for (int e = 0; e < E; ++e) xp[e] = xs[e] + (size_t) kb0 * XB;
    for (int kbx = kb0; kbx < nb; kbx += KSTEP) {
        int u[E][8];
        float ds[E];
#pragma unroll
        for (int e = 0; e < E; ++e) {
            if constexpr (VL) iq_fast::acts8v(xp[e] + iqs / 2, u[e], ds[e]);
            else M::acts(xp[e], iqs, u[e], ds[e]);
            xp[e] += KSTEP * XB;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            MultiW m;
            if constexpr (VL && TY == 16) M::template prep_t<true, true>(wp[r], iqs, m, tab);
            else if constexpr (SM && TS && TY == 16) M::template prep_t<true, false, true>(wp[r], iqs, m, tab);
            else if constexpr (TS && (TY == 16 || TY == 22)) M::template prep_t<true>(wp[r], iqs, m, tab);
            else M::prep(wp[r], iqs, m);
            wp[r] += KSTEP * M::BS;
#pragma unroll
            for (int e = 0; e < E; ++e) {
                int s0 = 0, s1 = 0;
#pragma unroll
                for (int j = 0; j < M::NW / 2; ++j) s0 = ggml_cuda_dp4a(m.w[j], u[e][j], s0);
#pragma unroll
                for (int j = M::NW / 2; j < M::NW; ++j) s1 = ggml_cuda_dp4a(m.w[j], u[e][j], s1);
                s[r][e] += M::finish(s0, s1, m, ds[e]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int e = 0; e < E; ++e) out[r][e] = lanes_sum_iq<LANES>(s[r][e]);
}

template <int TG, int LN, int RPL, bool TS = false, bool XE = false, bool SM = false>
inline void native_gu_kernel_fast(
    sycl::nd_item<3> item_ct1,
    const unsigned long long *__restrict__ grp_ptr,
    const int32_t *__restrict__ grp_start, const int32_t *__restrict__ n_groups,
    const int32_t *__restrict__ ent_tok, const block_q8_1 *__restrict__ xq,
    NativeExpertLayout L, float *__restrict__ gate, float *__restrict__ up) {
    const int ng = *n_groups;
    if ((int) item_ct1.get_group(1) >= ng) return;
    const uint64_t* tab = nullptr;
    if constexpr (TS && (TG == 16 || TG == 22)) {
        constexpr int GN = TG == 22 ? 1024 : 256, TN = TG == 22 ? 1024 : (SM ? 256 : 512);
        auto& sg = *sycl::ext::oneapi::group_local_memory_for_overwrite<uint64_t[TN]>(item_ct1.get_group());
        const uint64_t* src = TG == 22 ? (const uint64_t*) iq2s_grid : (const uint64_t*) iq2xxs_grid;
        const int t = (int) item_ct1.get_local_id(2), nt = (int) item_ct1.get_local_range(2);
        for (int i = t; i < GN; i += nt) sg[i] = src[i];
        if constexpr (TG == 16 && !SM)
            for (int i = t; i < TN - GN; i += nt) sg[GN + i] = reinterpret_cast<const uint64_t*>(kIqKsignMask)[i];
        item_ct1.barrier(sycl::access::fence_space::local_space);
        tab = &sg[0];
    }
    constexpr int RB = 256 / LN;
    const int lid = (int) item_ct1.get_local_id(2);
    const int rib = lid / LN, sub = lid % LN;
    const int row0 = (int) item_ct1.get_group(2) * RB * RPL + rib;
    const int nrows = (int) (2 * L.n_ff);
    if (row0 >= nrows) return;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    size_t off[RPL];
    float* dst[RPL];
    bool live[RPL];
    bool is_up_arr[RPL];
#pragma unroll
    for (int i = 0; i < RPL; ++i) {
        const int v = row0 + i * RB;
        live[i] = v < nrows;
        const int vv = live[i] ? v : row0;
        const bool is_up = vv >= L.n_ff;
        is_up_arr[i] = is_up;
        const int r = is_up ? vv - (int) L.n_ff : vv;
        off[i] = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
        dst[i] = (is_up ? up : gate) + r;
    }
    for (int g = (int) item_ct1.get_group(1); g < ng; g += (int) item_ct1.get_group_range(1)) {
        const uint8_t* base = (const uint8_t*) grp_ptr[g];
        const uint8_t* rows[RPL];
        float sc[RPL];
#pragma unroll
        for (int i = 0; i < RPL; ++i) {
            rows[i] = base + off[i];
            sc[i] = L.tail_off ? ((const float*)(base + L.tail_off))[is_up_arr[i] ? 1 : 0] : 1.0f;
        }
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        int e = e0;
        auto pass = [&](auto ec) {
            constexpr int EC = decltype(ec)::value;
            const block_q8_1* xs[EC];
#pragma unroll
            for (int j = 0; j < EC; ++j) xs[j] = xq + (size_t) ent_tok[e + j] * xb;
            float o[RPL][EC];
            rows_dot_fast<TG, LN, RPL, EC, TS, XE, SM>(rows, xs, nb, sub, o, tab);
            if (sub == 0)
#pragma unroll
                for (int i = 0; i < RPL; ++i)
                    if (live[i])
#pragma unroll
                        for (int j = 0; j < EC; ++j) dst[i][(size_t) (e + j) * L.n_ff] = o[i][j] * sc[i];
        };
        for (; e + 4 <= e1; e += 4) pass(std::integral_constant<int, 4>{});
        if constexpr (XE) {
            if (e + 3 == e1) { pass(std::integral_constant<int, 3>{}); e += 3; }
        }
        if (e + 2 <= e1) { pass(std::integral_constant<int, 2>{}); e += 2; }
        if (e < e1) { pass(std::integral_constant<int, 1>{}); e += 1; }
    }
}

constexpr int kDtEnt = 8, kDtW = 11, kDtMaxHb = 32;
inline void iq_tr4x4(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t* t) {
    const uint32_t p0 = (a0 & 0x00FF00FFu) | ((a1 & 0x00FF00FFu) << 8);
    const uint32_t p1 = ((a0 >> 8) & 0x00FF00FFu) | (a1 & 0xFF00FF00u);
    const uint32_t p2 = (a2 & 0x00FF00FFu) | ((a3 & 0x00FF00FFu) << 8);
    const uint32_t p3 = ((a2 >> 8) & 0x00FF00FFu) | (a3 & 0xFF00FF00u);
    t[0] = (p0 & 0xFFFFu) | (p2 << 16);
    t[1] = (p1 & 0xFFFFu) | (p3 << 16);
    t[2] = (p0 >> 16) | (p2 & 0xFFFF0000u);
    t[3] = (p1 >> 16) | (p3 & 0xFFFF0000u);
}
template <int R, int E, int DTW = kDtW>
inline void rows_dot_dt(const uint8_t* const* rows, const uint32_t* ta, int hb, int nb, int sub, float (&out)[R][E]) {
    constexpr int LANES = 8, KSTEP = 4, BS = sizeof(block_q2_0);
    const int iqs = sub % 2, kb0 = sub / 2;
    float s[R][E];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int e = 0; e < E; ++e) s[r][e] = 0.f;
    const uint8_t* wp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wp[r] = rows[r] + kb0 * BS;
    for (int kbx = kb0; kbx < nb; kbx += KSTEP) {
        uint32_t U[E][8];
        float ds[E];
        int c[E];
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const uint32_t* t = ta + (e * hb + 2 * kbx + iqs) * DTW;
#pragma unroll
            for (int k = 0; k < 8; ++k) U[e][k] = t[k];
            ds[e] = iq_fast::h2f(sycl::bit_cast<sycl::half>((uint16_t) (t[8] & 0xFFFFu)));
            c[e] = (int) t[9];
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q2_0* bq = (const block_q2_0*) wp[r];
            const sycl::int2 qq = load8_a2(bq->qs + 8 * iqs);
            MultiW m;
            m.d = bq->d;
            wp[r] += KSTEP * BS;
            uint32_t A[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                A[k] = ((uint32_t) qq.x() >> (2 * k)) & 0x03030303u;
                A[4 + k] = ((uint32_t) qq.y() >> (2 * k)) & 0x03030303u;
            }
#pragma unroll
            for (int e = 0; e < E; ++e) {
                int s0 = c[e], s1 = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) s0 = ggml_cuda_dp4a((int) A[k], (int) U[e][k], s0);
#pragma unroll
                for (int k = 4; k < 8; ++k) s1 = ggml_cuda_dp4a((int) A[k], (int) U[e][k], s1);
                s[r][e] += IqFast<42>::finish(s0, s1, m, ds[e]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int e = 0; e < E; ++e) out[r][e] = lanes_sum_iq<LANES>(s[r][e]);
}

template <int RPL, int DTW = kDtW>
inline void native_down_kernel_dt(
    sycl::nd_item<3> item_ct1,
    const unsigned long long *__restrict__ grp_ptr,
    const int32_t *__restrict__ grp_start, const int32_t *__restrict__ n_groups,
    const int32_t *__restrict__ ent_dst, const block_q8_1 *__restrict__ hq,
    NativeExpertLayout L, float *__restrict__ out) {
    constexpr int LN = 8, RB = 256 / LN;
    const int ng = *n_groups;
    if ((int) item_ct1.get_group(1) >= ng) return;
    auto& ta = *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[kDtEnt * kDtMaxHb * DTW]>(item_ct1.get_group());
    const int lid = (int) item_ct1.get_local_id(2);
    const int rib = lid / LN, sub = lid % LN;
    const int r0 = (int) item_ct1.get_group(2) * RB * RPL + rib;
    const int nb = (int) (L.n_ff / Fmt<42>::qk), hb = (int) (L.n_ff / 32);
    int rr[RPL];
#pragma unroll
    for (int i = 0; i < RPL; ++i) rr[i] = r0 + i * RB;
    for (int g = (int) item_ct1.get_group(1); g < ng; g += (int) item_ct1.get_group_range(1)) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint8_t* base = blob + L.down_off;
        const float sd = L.tail_off ? ((const float*)(blob + L.tail_off))[2] : 1.0f;
        const uint8_t* rows[RPL];
#pragma unroll
        for (int i = 0; i < RPL; ++i) rows[i] = base + (size_t) rr[i] * L.d_row;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int ec = e0; ec < e1; ec += kDtEnt) {
            const int n = e1 - ec < kDtEnt ? e1 - ec : kDtEnt;
            item_ct1.barrier(sycl::access::fence_space::local_space);
            for (int x = lid; x < n * hb; x += 256) {
                const int j = x / hb, b = x - j * hb;
                const block_q8_1* y = hq + (size_t) (ec + j) * hb + b;
                uint32_t a[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) a[i] = (uint32_t) get_int_b4(y->qs, i);
                int c = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) c = ggml_cuda_dp4a(-1, (int) a[i], c);
                uint32_t t[8];
                iq_tr4x4(a[0], a[1], a[2], a[3], t);
                iq_tr4x4(a[4], a[5], a[6], a[7], t + 4);
                uint32_t* d = &ta[(j * hb + b) * DTW];
#pragma unroll
                for (int i = 0; i < 8; ++i) d[i] = t[i];
                d[8] = *reinterpret_cast<const uint32_t*>(&y->ds);
                d[9] = (uint32_t) c;
            }
            item_ct1.barrier(sycl::access::fence_space::local_space);
            int e = ec;
            const int ee = ec + n;
            auto pass = [&](auto ecn) {
                constexpr int EC = decltype(ecn)::value;
                float o[RPL][EC];
                rows_dot_dt<RPL, EC, DTW>(rows, &ta[(e - ec) * hb * DTW], hb, nb, sub, o);
                if (sub == 0)
#pragma unroll
                    for (int i = 0; i < RPL; ++i)
#pragma unroll
                        for (int j = 0; j < EC; ++j) out[(size_t) ent_dst[e + j] * L.n_embd + rr[i]] = o[i][j] * sd;
            };
            for (; e + 4 <= ee; e += 4) pass(std::integral_constant<int, 4>{});
            if (e + 2 <= ee) { pass(std::integral_constant<int, 2>{}); e += 2; }
            if (e < ee) { pass(std::integral_constant<int, 1>{}); e += 1; }
        }
    }
}

constexpr int kDtV = 3;
template <int R, int E>
inline void rows_dot_dtx(const uint8_t* const* rows, const sycl::uint4* tv, int hb, int nb, int sub, float (&out)[R][E]) {
    constexpr int LANES = 8, KSTEP = 4, BS = sizeof(block_q2_0);
    const int iqs = sub % 2, kb0 = sub / 2;
    float s[R][E];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int e = 0; e < E; ++e) s[r][e] = 0.f;
    const uint8_t* wp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wp[r] = rows[r] + kb0 * BS;
    for (int kbx = kb0; kbx < nb; kbx += KSTEP) {
        uint32_t U[E][8];
        float ds[E];
        int c[E];
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const sycl::uint4* t = tv + (e * hb + 2 * kbx + iqs) * kDtV;
            const sycl::uint4 t0 = t[0], t1 = t[1], t2 = t[2];
            U[e][0] = t0.x(); U[e][1] = t0.y(); U[e][2] = t0.z(); U[e][3] = t0.w();
            U[e][4] = t1.x(); U[e][5] = t1.y(); U[e][6] = t1.z(); U[e][7] = t1.w();
            ds[e] = iq_fast::h2f(sycl::bit_cast<sycl::half>((uint16_t) (t2.x() & 0xFFFFu)));
            c[e] = (int) t2.y();
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q2_0* bq = (const block_q2_0*) wp[r];
            const sycl::int2 qq = load8_a2(bq->qs + 8 * iqs);
            MultiW m;
            m.d = bq->d;
            wp[r] += KSTEP * BS;
            uint32_t A[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                A[k] = ((uint32_t) qq.x() >> (2 * k)) & 0x03030303u;
                A[4 + k] = ((uint32_t) qq.y() >> (2 * k)) & 0x03030303u;
            }
#pragma unroll
            for (int e = 0; e < E; ++e) {
                int s0 = c[e], s1 = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) s0 = ggml_cuda_dp4a((int) A[k], (int) U[e][k], s0);
#pragma unroll
                for (int k = 4; k < 8; ++k) s1 = ggml_cuda_dp4a((int) A[k], (int) U[e][k], s1);
                s[r][e] += IqFast<42>::finish(s0, s1, m, ds[e]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int e = 0; e < E; ++e) out[r][e] = lanes_sum_iq<LANES>(s[r][e]);
}

template <int RPL>
inline void native_down_kernel_dtx(
    sycl::nd_item<3> item_ct1,
    const unsigned long long *__restrict__ grp_ptr,
    const int32_t *__restrict__ grp_start, const int32_t *__restrict__ n_groups,
    const int32_t *__restrict__ ent_dst, const block_q8_1 *__restrict__ hq,
    NativeExpertLayout L, float *__restrict__ out) {
    constexpr int LN = 8, RB = 256 / LN;
    const int ng = *n_groups;
    if ((int) item_ct1.get_group(1) >= ng) return;
    auto& tv = *sycl::ext::oneapi::group_local_memory_for_overwrite<sycl::uint4[kDtEnt * kDtMaxHb * kDtV]>(item_ct1.get_group());
    const int lid = (int) item_ct1.get_local_id(2);
    const int rib = lid / LN, sub = lid % LN;
    const int r0 = (int) item_ct1.get_group(2) * RB * RPL + rib;
    const int nb = (int) (L.n_ff / Fmt<42>::qk), hb = (int) (L.n_ff / 32);
    int rr[RPL];
#pragma unroll
    for (int i = 0; i < RPL; ++i) rr[i] = r0 + i * RB;
    for (int g = (int) item_ct1.get_group(1); g < ng; g += (int) item_ct1.get_group_range(1)) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint8_t* base = blob + L.down_off;
        const float sd = L.tail_off ? ((const float*)(blob + L.tail_off))[2] : 1.0f;
        const uint8_t* rows[RPL];
#pragma unroll
        for (int i = 0; i < RPL; ++i) rows[i] = base + (size_t) rr[i] * L.d_row;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int ec = e0; ec < e1; ec += kDtEnt) {
            const int n = e1 - ec < kDtEnt ? e1 - ec : kDtEnt;
            item_ct1.barrier(sycl::access::fence_space::local_space);
            for (int x = lid; x < n * hb; x += 256) {
                const int j = x / hb, b = x - j * hb;
                const block_q8_1* y = hq + (size_t) (ec + j) * hb + b;
                const int* yq = reinterpret_cast<const int*>(y->qs);
                const sycl::int4 q0 = iq_fast::ld_i4(yq), q1 = iq_fast::ld_i4(yq + 4);
                const uint32_t a[8] = {(uint32_t) q0.x(), (uint32_t) q0.y(), (uint32_t) q0.z(), (uint32_t) q0.w(),
                                       (uint32_t) q1.x(), (uint32_t) q1.y(), (uint32_t) q1.z(), (uint32_t) q1.w()};
                int c = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) c = ggml_cuda_dp4a(-1, (int) a[i], c);
                uint32_t t[8];
                iq_tr4x4(a[0], a[1], a[2], a[3], t);
                iq_tr4x4(a[4], a[5], a[6], a[7], t + 4);
                sycl::uint4* d = &tv[(j * hb + b) * kDtV];
                d[0] = sycl::uint4(t[0], t[1], t[2], t[3]);
                d[1] = sycl::uint4(t[4], t[5], t[6], t[7]);
                d[2] = sycl::uint4(*reinterpret_cast<const uint32_t*>(&y->ds), (uint32_t) c, 0u, 0u);
            }
            item_ct1.barrier(sycl::access::fence_space::local_space);
            int e = ec;
            const int ee = ec + n;
            auto pass = [&](auto ecn) {
                constexpr int EC = decltype(ecn)::value;
                float o[RPL][EC];
                rows_dot_dtx<RPL, EC>(rows, &tv[(e - ec) * hb * kDtV], hb, nb, sub, o);
                if (sub == 0)
#pragma unroll
                    for (int i = 0; i < RPL; ++i)
#pragma unroll
                        for (int j = 0; j < EC; ++j) out[(size_t) ent_dst[e + j] * L.n_embd + rr[i]] = o[i][j] * sd;
            };
            for (; e + 4 <= ee; e += 4) pass(std::integral_constant<int, 4>{});
            if (e + 3 == ee) { pass(std::integral_constant<int, 3>{}); e += 3; }
            if (e + 2 <= ee) { pass(std::integral_constant<int, 2>{}); e += 2; }
            if (e < ee) { pass(std::integral_constant<int, 1>{}); e += 1; }
        }
    }
}

template <int TD, int LN, int RPL>
inline void native_down_kernel_fast(
    sycl::nd_item<3> item_ct1,
    const unsigned long long *__restrict__ grp_ptr,
    const int32_t *__restrict__ grp_start, const int32_t *__restrict__ n_groups,
    const int32_t *__restrict__ ent_dst, const block_q8_1 *__restrict__ hq,
    NativeExpertLayout L, float *__restrict__ out) {
    const int ng = *n_groups;
    if ((int) item_ct1.get_group(1) >= ng) return;
    constexpr int RB = 256 / LN;
    const int lid = (int) item_ct1.get_local_id(2);
    const int rib = lid / LN, sub = lid % LN;
    const int r0 = (int) item_ct1.get_group(2) * RB * RPL + rib;
    if (r0 >= L.n_embd) return;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    int rr[RPL];
    bool live[RPL];
#pragma unroll
    for (int i = 0; i < RPL; ++i) {
        const int r = r0 + i * RB;
        live[i] = r < L.n_embd;
        rr[i] = live[i] ? r : r0;
    }
    for (int g = (int) item_ct1.get_group(1); g < ng; g += (int) item_ct1.get_group_range(1)) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint8_t* base = blob + L.down_off;
        const float sd = L.tail_off ? ((const float*)(blob + L.tail_off))[2] : 1.0f;
        const uint8_t* rows[RPL];
#pragma unroll
        for (int i = 0; i < RPL; ++i) rows[i] = base + (size_t) rr[i] * L.d_row;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        int e = e0;
        auto pass = [&](auto ec) {
            constexpr int EC = decltype(ec)::value;
            const block_q8_1* xs[EC];
#pragma unroll
            for (int j = 0; j < EC; ++j) xs[j] = hq + (size_t) (e + j) * hb;
            float o[RPL][EC];
            rows_dot_fast<TD, LN, RPL, EC>(rows, xs, nb, sub, o);
            if (sub == 0)
#pragma unroll
                for (int i = 0; i < RPL; ++i)
                    if (live[i])
#pragma unroll
                        for (int j = 0; j < EC; ++j) out[(size_t) ent_dst[e + j] * L.n_embd + rr[i]] = o[i][j] * sd;
        };
        for (; e + 4 <= e1; e += 4) pass(std::integral_constant<int, 4>{});
        if (e + 2 <= e1) { pass(std::integral_constant<int, 2>{}); e += 2; }
        if (e < e1) { pass(std::integral_constant<int, 1>{}); e += 1; }
    }
}

constexpr int kIqFastRows = 2;

inline bool iq_fast_on(int ty, const sycl::queue& q) {
    static const bool env = [&] {
        const char* v = std::getenv("STRATA_IQ_DECODE_FAST");
        bool b = false;
        if (v != nullptr && v[0] != '\0') {
            b = v[0] != '0';
        } else {
            namespace ex = sycl::ext::oneapi::experimental;
            try {
                const auto a = q.get_device().get_info<ex::info::device::architecture>();
                b = (a == ex::architecture::intel_gpu_bmg_g21 || 
                     a == ex::architecture::intel_gpu_bmg_g31 ||
                     a == ex::architecture::intel_gpu_lnl_m);
            } catch (...) {}
        }
        return b;
    }();
    static const uint64_t fmts = [] {
        const char* v = std::getenv("STRATA_IQ_DECODE_FAST_FMTS");
        if (v == nullptr || v[0] == '\0') return ~(uint64_t) 0;
        uint64_t m = 0;
        for (const char* p = v; *p != '\0';) {
            char* end = nullptr;
            const long t = std::strtol(p, &end, 10);
            if (end == p) break;
            if (t >= 0 && t < 64) m |= (uint64_t) 1 << t;
            p = *end == ',' ? end + 1 : end;
        }
        return m;
    }();
    return env && ty >= 0 && ty < 64 && ((fmts >> ty) & 1) != 0;
}

inline bool xe2_iq_on() {
    static const bool env = [] {
        const char* v = std::getenv("STRATA_XE2_IQ");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return env;
}

template <int TG, int LN>
bool launch_gu_fast(unsigned groups, sycl::queue* s, const unsigned long long *grp_ptr, const int32_t *grp_start,
                    const int32_t *n_groups, const int32_t *ent_tok, const block_q8_1 *X,
                    const NativeExpertLayout &L, float *gate, float *up) {
    if (g_old_kernels) return false;
    if constexpr (!(TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22) || LN != 8) { return false; }
    else {
        if (!iq_fast_on(TG, *s)) return false;
        constexpr int ROWS = (256 / LN) * kIqFastRows;
        const unsigned gx = (unsigned) ((2 * L.n_ff + ROWS - 1) / ROWS);
        static const bool ts = [] { const char* v = std::getenv("STRATA_IQ_GRID"); return !(v && v[0] == '0'); }();
        auto go = [&](auto tc) {
            constexpr bool TS = decltype(tc)::value;
            s->parallel_for(
                sycl::nd_range<3>(sycl::range<3>(1, groups, (size_t) gx * 256), sycl::range<3>(1, 1, 256)),
                [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
                    native_gu_kernel_fast<TG, LN, kIqFastRows, TS>(item, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
                });
        };
        if constexpr (TG == 16 || TG == 22) {
            if (ts && xe2_iq_on()) {
                s->parallel_for(
                    sycl::nd_range<3>(sycl::range<3>(1, groups, (size_t) gx * 256), sycl::range<3>(1, 1, 256)),
                    [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
                        native_gu_kernel_fast<TG, LN, kIqFastRows, true, true>(item, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
                    });
                return true;
            }
            if constexpr (TG == 16) {
                static const bool sm = [] { const char* v = std::getenv("STRATA_IQ_XXS_SGNMUL"); return v ? (v[0] != '0') : (STRATA_IQ_XXS_SGNMUL != 0); }();
                if (ts && sm) {
                    s->parallel_for(
                        sycl::nd_range<3>(sycl::range<3>(1, groups, (size_t) gx * 256), sycl::range<3>(1, 1, 256)),
                        [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
                            native_gu_kernel_fast<TG, LN, kIqFastRows, true, false, true>(item, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
                        });
                    return true;
                }
            }
            if (ts) { go(std::true_type{}); return true; }
        }
        go(std::false_type{});
        return true;
    }
}

template <int TD, int LN>
bool launch_down_fast(unsigned groups, sycl::queue* s, const unsigned long long *grp_ptr, const int32_t *grp_start,
                      const int32_t *n_groups, const int32_t *ent_dst, const block_q8_1 *hq,
                      const NativeExpertLayout &L, float *out) {
    if (g_old_kernels) return false;
    if constexpr (!(TD == 20 || TD == 42) || LN != 8) { return false; }
    else {
        if (!iq_fast_on(TD, *s)) return false;
        constexpr int ROWS = (256 / LN) * kIqFastRows;
        const unsigned gx = (unsigned) ((L.n_embd + ROWS - 1) / ROWS);
        if constexpr (TD == 42) {
            static const bool dt = [] { const char* e = std::getenv("STRATA_IQ_DT"); return !(e && e[0] == '0'); }();
            if (dt && L.n_embd % ROWS == 0 && L.n_ff % 64 == 0 && L.n_ff / 32 <= kDtMaxHb) {
                if (xe2_iq_on()) {
                    s->parallel_for(
                        sycl::nd_range<3>(sycl::range<3>(1, groups, (size_t) gx * 256), sycl::range<3>(1, 1, 256)),
                        [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
                            native_down_kernel_dtx<kIqFastRows>(item, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                        });
                    return true;
                }
                static const int dt_w = [] {
                    const char* e = std::getenv("STRATA_IQ_DT_W");
                    return (e && std::atoi(e) == 10) ? 10 : kDtW;
                }();
                auto go_dt = [&](auto dtw) {
                    constexpr int DTW = decltype(dtw)::value;
                    s->parallel_for(
                        sycl::nd_range<3>(sycl::range<3>(1, groups, (size_t) gx * 256), sycl::range<3>(1, 1, 256)),
                        [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
                            native_down_kernel_dt<kIqFastRows, DTW>(item, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                        });
                };
                if (dt_w == 10) go_dt(std::integral_constant<int, 10>{});
                else go_dt(std::integral_constant<int, kDtW>{});
                return true;
            }
        }
        s->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, groups, (size_t) gx * 256), sycl::range<3>(1, 1, 256)),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
                native_down_kernel_fast<TD, LN, kIqFastRows>(item, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            });
        return true;
    }
}

template <int TG>
void launch_gu(sycl::range<3> grid, sycl::queue* s, const unsigned long long* grp_ptr, const int32_t* grp_start,
               const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
               float* gate, float* up) {
    if (launch_gu_fast<TG, 8>((unsigned)grid[1], s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up)) return;
    constexpr bool is_kq = (TG == 12 || TG == 13 || TG == 14 || TG == 7 || TG == 8);
    if constexpr (!kSplit<TG>)
        s->parallel_for(sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 256), sycl::range<3>(1, 1, 256)),
                        [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<TG>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
                        });
    else if (g_old_kernels || (is_kq && !g_kq_split))
        s->parallel_for(sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 256), sycl::range<3>(1, 1, 256)),
                        [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<TG>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
                        });
    else if (g_no_sub16_gu)
        s->parallel_for(sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 256), sycl::range<3>(1, 1, 256)),
                        [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_multi_kernel<TG, false>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
                        });
    else
        s->parallel_for(sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 256), sycl::range<3>(1, 1, 256)),
                        [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_multi_kernel<TG, true>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
                        });
}

template <int TD>
void launch_down(sycl::range<3> grid, sycl::queue* s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L,
                 float* out) {
    if (launch_down_fast<TD, 8>((unsigned)grid[1], s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out)) return;
    constexpr bool is_kq = (TD == 12 || TD == 13 || TD == 14 || TD == 7 || TD == 8);
    if constexpr (!kSplit<TD>)
        s->parallel_for(sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 256), sycl::range<3>(1, 1, 256)),
                        [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                            native_down_kernel<TD>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                        });
    else if (g_old_kernels || (is_kq && !g_kq_split))
        s->parallel_for(sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 256), sycl::range<3>(1, 1, 256)),
                        [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                            native_down_kernel<TD>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                        });
    else if (g_no_sub16_gu)
        s->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<uint32_t, 1> s_hq_buf(sycl::range<1>(GRP_NC * 20 * 9), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 256), sycl::range<3>(1, 1, 256)),
                [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                    native_down_multi_kernel<TD, false>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, s_hq_buf);
                });
        });
    else
        s->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<uint32_t, 1> s_hq_buf(sycl::range<1>(GRP_NC * 20 * 9), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 256), sycl::range<3>(1, 1, 256)),
                [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                    native_down_multi_kernel<TD, true>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, s_hq_buf);
                });
        });
}

// SYCL port: a wide kernel for the dense IQ3_S matrices (attn_q, attn_gate, ssm_out, attn_k, the shared experts'
// gate/up), shaped like the Q4_K..IQ4_XS wide kernels: 8 lanes share a 256-block, lane g takes sub-block g, so a
// 32-lane sub-group has four blocks in flight. Each sub-block's value is vec_dot_iq3_s_q8_1's; only the order the
// sub-blocks are summed in differs from mmvq_multi_kernel, so the output differs in the last bits.
template <int NCOLS>
inline void iq3s_wide_kernel(const uint8_t* __restrict__ w, size_t rb, const block_q8_1* __restrict__ x,
                             float* __restrict__ y, int n_in, int n_out) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = (int)item.get_local_id(2), warp = (int)item.get_local_id(1);
    const int row = (int)item.get_group(2) * (int)item.get_local_range(1) + warp;
    if (row >= n_out) return;
    const int nb = n_in / QK_K, xs = n_in / QK8_1;
    const int g = lane & 7, sub = lane >> 3;
    const block_iq3_s* wr = (const block_iq3_s*)(w + (size_t)row * rb);
    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;
    for (int kbx = sub; kbx < nb; kbx += 4) {
        const block_iq3_s* b = wr + kbx;
        const sycl::int2 qs_packed = load8_a2(b->qs + 8 * g);
        const uint8_t* qs = (const uint8_t*)&qs_packed;
        const int qh = b->qh[g];
        const int signs_packed_32 = load4_a2(b->signs + 4 * g);
        const uint8_t* signs_packed_8 = (const uint8_t*)&signs_packed_32;
        const int scale = 1 + 2 * ((b->scales[g / 2] >> (4 * (g & 1))) & 0x0F);
        const float d3 = sycl::vec<sycl::half, 1>(b->d).convert<float, sycl::rounding_mode::automatic>()[0];
        int wv[8];
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const sycl::int2 grid_pos = sycl::int2(iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                                   iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
            const int signs0 = swar_ne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21));
            const int signs1 = swar_ne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17));
            wv[l0 + 0] = swar_sub4(grid_pos.x() ^ signs0, signs0);
            wv[l0 + 1] = swar_sub4(grid_pos.y() ^ signs1, signs1);
        }
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            const block_q8_1* xb = x + (size_t)c * xs + (size_t)kbx * (QK_K / QK8_1) + g;
            const int* u = reinterpret_cast<const int*>(xb->qs);
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < 8; ++l) sumi = ggml_cuda_dp4a(wv[l], u[l], sumi);
            sumi *= scale;
            const float d = d3 * xb->ds[0];
            acc[c] += d * sumi;
        }
    }
    auto sg = item.get_sub_group();
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        float v = acc[c];
        v = sycl::reduce_over_group(sg, v, sycl::plus<float>());
        if (lane == 0) y[(size_t)c * n_out + row] = v;
    }
}
// STRATA_IQ3S_WIDE=1: the wide kernel; unset or 0: the multi kernel (default).
bool iq3s_wide_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_IQ3S_WIDE");
        return e && std::atoi(e) != 0;
    }();
    return v;
}

template <int NCOLS>
struct Iq3sWideGrf256Functor {
    const uint8_t* w;
    size_t rb;
    const block_q8_1* x;
    float* y;
    int n_in, n_out;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<32>};
    }
    void operator()(sycl::nd_item<3>) const {
        iq3s_wide_kernel<NCOLS>(w, rb, x, y, n_in, n_out);
    }
};

static bool g_iq_decode_256grf = [] {
    const char* d = std::getenv("STRATA_MMVQ_DECODE_256GRF");
    return d != nullptr && std::atoi(d) != 0;
}();

inline bool iq3s_large_grf(sycl::queue* s) {
    static const bool v = [s] {
        const char* e = std::getenv("STRATA_MMVQ_LARGE_GRF");
        if (e != nullptr) return std::atoi(e) != 0;
        const auto gen = strata::intel_gpu_gen(s->get_device());
        return gen == strata::IntelGpuGen::Alchemist || gen == strata::IntelGpuGen::Battlemage;
    }();
    return v;
}

template <int NCOLS>
void launch_iq3s_wide_t(const uint8_t* W, size_t rb, const block_q8_1* X, float* y, int n_in, int n_out, sycl::queue* s) {
    constexpr int WPG = 4;  // sub-groups per work-group
    const unsigned groups = unsigned((n_out + WPG - 1) / WPG);
    const bool use_256 = (NCOLS > 1) ? iq3s_large_grf(s) : g_iq_decode_256grf;
    if (use_256) {
        s->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, WPG, groups * 32), sycl::range<3>(1, WPG, 32)),
            Iq3sWideGrf256Functor<NCOLS>{W, rb, X, y, n_in, n_out});
        return;
    }
    s->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, WPG, groups * 32), sycl::range<3>(1, WPG, 32)),
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { iq3s_wide_kernel<NCOLS>(W, rb, X, y, n_in, n_out); });
}
bool launch_iq3s_wide(const uint8_t* W, size_t rb, const block_q8_1* X, float* y, int n_in, int n_out, int ncols,
                      sycl::queue* s) {
    if (!iq3s_wide_on() || n_in % QK_K != 0) return false;
    switch (ncols) {
        case 1: launch_iq3s_wide_t<1>(W, rb, X, y, n_in, n_out, s); return true;
        case 2: launch_iq3s_wide_t<2>(W, rb, X, y, n_in, n_out, s); return true;
        case 3: launch_iq3s_wide_t<3>(W, rb, X, y, n_in, n_out, s); return true;
        case 4: launch_iq3s_wide_t<4>(W, rb, X, y, n_in, n_out, s); return true;
        case 5: launch_iq3s_wide_t<5>(W, rb, X, y, n_in, n_out, s); return true;
        case 6: launch_iq3s_wide_t<6>(W, rb, X, y, n_in, n_out, s); return true;
        case 7: launch_iq3s_wide_t<7>(W, rb, X, y, n_in, n_out, s); return true;
        case 8: launch_iq3s_wide_t<8>(W, rb, X, y, n_in, n_out, s); return true;
        default: return false;
    }
}

// ---------------------------------------------------------------- Mode 7 / Mode 8 (DecG + nib_neg4 + SLM grid & activations + fused SwiGLU/q8_1)
template <int TY>
struct GridOf;
template <>
struct GridOf<22> {
    using T = uint64_t;
    static constexpr int N = 1024;
    static const T* src() { return (const T*)iq2s_grid; }
};
template <>
struct GridOf<16> {
    using T = uint64_t;
    static constexpr int N = 256;
    static const T* src() { return (const T*)iq2xxs_grid; }
};
template <>
struct GridOf<17> {
    using T = uint64_t;
    static constexpr int N = 512;
    static const T* src() { return (const T*)iq2xs_grid; }
};
template <>
struct GridOf<18> {
    using T = uint32_t;
    static constexpr int N = 256;
    static const T* src() { return reinterpret_cast<const T*>(iq3xxs_grid); }
};
template <>
struct GridOf<21> {
    using T = uint32_t;
    static constexpr int N = 512;
    static const T* src() { return reinterpret_cast<const T*>(iq3s_grid); }
};
template <>
struct GridOf<23> {
    using T = uint32_t;
    static constexpr int N = 1;
    static const T* src() { return reinterpret_cast<const T*>(iq3s_grid); }
};
template <>
struct GridOf<29> {
    using T = uint32_t;
    static constexpr int N = 2048;
    static const T* src() { return reinterpret_cast<const T*>(iq1s_grid_gpu); }
};

[[maybe_unused]] inline int nib_mask(uint32_t n) {
    const uint32_t b = ((n & 0xFu) * 0x204081u) & 0x01010101u;
    return (int)((b << 8) - b);
}

// Exact two's-complement byte negation for strictly positive IQ2/IQ3 grid bytes (all bytes in [1, 62]):
// halves dp4a count from 16 to 8 per 32 weights, bit-for-bit identical.
inline int nib_neg4(int g, uint32_t n) {
    const uint32_t b = ((n & 0xFu) * 0x204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (int)(((uint32_t)g ^ m) + b);
}

template <int TY>
struct DecG;

template <>
struct DecG<22> {
    int ws[8];
    int ls0, ls1;
    float dw;
    static inline DecG load(const void* vbq, int kbx, int iqs, const uint64_t* grid) {
        const block_iq2_s* bq2 = (const block_iq2_s*)vbq + kbx;
        const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
        const uint8_t* qs = (const uint8_t*)&qs_packed;
        const int qh = bq2->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*)&signs_packed_32;
        DecG r;
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
        r.dw = iq_fast::h2f(bq2->d);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int l0 = 2 * c;
            const int* grid_pos = (const int*)(grid + (qs[c] | ((qh << (8 - l0)) & 0x300)));
            r.ws[2 * c + 0] = nib_neg4(grid_pos[0], signs_packed_8[c]);
            r.ws[2 * c + 1] = nib_neg4(grid_pos[1], signs_packed_8[c] >> 4);
        }
        return r;
    }
    inline float dot(const block_q8_1* bq8_1, int iqs) const {
        const block_q8_1& b = bq8_1[iqs / 2];
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int l0 = 0; l0 < 4; ++l0) sumi0 = ggml_cuda_dp4a(ws[l0], get_int_b4(b.qs, l0), sumi0);
#pragma unroll
        for (int l0 = 4; l0 < 8; ++l0) sumi1 = ggml_cuda_dp4a(ws[l0], get_int_b4(b.qs, l0), sumi1);
        const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = dw * iq_fast::h2f(b.ds[0]);
        return d * sumi;
    }
};

template <>
struct DecG<17> {
    int ws[8];
    int ls0, ls1;
    float dw;
    static inline DecG load(const void* vbq, int kbx, int iqs, const uint64_t* grid) {
        const block_iq2_xs* bq2 = (const block_iq2_xs*)vbq + kbx;
        const uint32_t q2_0 = (uint32_t)get_int_b2(bq2->qs, iqs + 0);
        const uint32_t q2_1 = (uint32_t)get_int_b2(bq2->qs, iqs + 1);
        const uint16_t q2[4] = {
            (uint16_t)(q2_0 & 0xFFFFu), (uint16_t)(q2_0 >> 16),
            (uint16_t)(q2_1 & 0xFFFFu), (uint16_t)(q2_1 >> 16),
        };
        DecG r;
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
        r.dw = iq_fast::h2f(bq2->d);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const sycl::uint2 grid_pos = *(const sycl::uint2*)(grid + (q2[c] & 0x1FF));
            const uint32_t v = q2[c] >> 9, sg = v | ((sycl::popcount(v) & 1) << 7);
            r.ws[2 * c + 0] = nib_neg4((int)grid_pos.x(), sg);
            r.ws[2 * c + 1] = nib_neg4((int)grid_pos.y(), sg >> 4);
        }
        return r;
    }
    inline float dot(const block_q8_1* bq8_1, int iqs) const {
        const block_q8_1& b = bq8_1[iqs / 2];
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int l0 = 0; l0 < 4; ++l0) sumi0 = ggml_cuda_dp4a(ws[l0], get_int_b4(b.qs, l0), sumi0);
#pragma unroll
        for (int l0 = 4; l0 < 8; ++l0) sumi1 = ggml_cuda_dp4a(ws[l0], get_int_b4(b.qs, l0), sumi1);
        const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = dw * iq_fast::h2f(b.ds[0]);
        return d * sumi;
    }
};

template <>
struct DecG<16> {
    int ws[8];
    int ls;
    float dw;
    static inline DecG load(const void* vbq, int kbx, int iqs, const uint64_t* grid) {
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*)vbq + kbx;
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t* aux8 = (const uint8_t*)&q2;
        const uint32_t aux32 = (uint32_t)get_int_b2(bq2->qs, iqs + 1);
        DecG r;
        r.ls = (int)(aux32 >> 27) | 1;
        r.dw = iq_fast::h2f(bq2->d);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const sycl::uint2 grid_pos = *(const sycl::uint2*)(grid + aux8[c]);
            const uint32_t v = (aux32 >> (7 * c)) & 0x7F, sg = v | ((sycl::popcount(v) & 1) << 7);
            r.ws[2 * c + 0] = nib_neg4((int)grid_pos.x(), sg);
            r.ws[2 * c + 1] = nib_neg4((int)grid_pos.y(), sg >> 4);
        }
        return r;
    }
    inline float dot(const block_q8_1* bq8_1, int iqs) const {
        const block_q8_1& b = bq8_1[iqs / 2];
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; ++l0) sumi = ggml_cuda_dp4a(ws[l0], get_int_b4(b.qs, l0), sumi);
        sumi = sumi * ls / 8;
        const float d = dw * iq_fast::h2f(b.ds[0]);
        return d * sumi;
    }
};

template <>
struct DecG<18> {
    int ws[8];
    int ls;
    float dw;
    static inline DecG load(const void* vbq, int kbx, int iqs, const uint32_t* grid) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*)vbq + kbx;
        const sycl::int2 q3_packed(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = (const uint8_t*)&q3_packed;
        const uint32_t aux32 = (uint32_t)get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
        DecG r;
        r.ls = (int)(aux32 >> 28);
        r.dw = iq_fast::h2f(bq3->d);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t signs = unpack_ksigns((uint8_t)(aux32 >> (7 * c)));
            r.ws[2 * c + 0] = nib_neg4((int)grid[q3[2 * c + 0]], signs);
            r.ws[2 * c + 1] = nib_neg4((int)grid[q3[2 * c + 1]], signs >> 4);
        }
        return r;
    }
    inline float dot(const block_q8_1* bq8_1, int iqs) const {
        const block_q8_1& b = bq8_1[iqs / 2];
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; ++l0) sumi = ggml_cuda_dp4a(ws[l0], get_int_b4(b.qs, l0), sumi);
        sumi = (ls * sumi + sumi / 2) / 2;
        const float d = dw * iq_fast::h2f(b.ds[0]);
        return d * sumi;
    }
};

template <>
struct DecG<21> {
    int ws[8];
    int ls;
    float dw;
    static inline DecG load(const void* vbq, int kbx, int iqs, const uint32_t* grid) {
        const block_iq3_s* bq3 = (const block_iq3_s*)vbq + kbx;
        const sycl::int2 qs_packed(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* qs = (const uint8_t*)&qs_packed;
        const int qh = bq3->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*)&signs_packed_32;
        DecG r;
        r.ls = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        r.dw = iq_fast::h2f(bq3->d);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int l0 = 2 * c;
            const int g0 = (int)grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
            const int g1 = (int)grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
            r.ws[l0 + 0] = nib_neg4(g0, signs_packed_8[c]);
            r.ws[l0 + 1] = nib_neg4(g1, signs_packed_8[c] >> 4);
        }
        return r;
    }
    inline float dot(const block_q8_1* bq8_1, int iqs) const {
        const block_q8_1& b = bq8_1[iqs / 2];
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; ++l0) sumi = ggml_cuda_dp4a(ws[l0], get_int_b4(b.qs, l0), sumi);
        sumi *= ls;
        const float d = dw * iq_fast::h2f(b.ds[0]);
        return d * sumi;
    }
};

template <>
struct DecG<29> {
    int g0[4], g1[4];
    int qh8[4];
    int sc0, sc1;
    float dw;
    static inline DecG load(const void* vbq, int kbx, int iqs, const uint32_t* grid_lut) {
        const block_iq1_m* bq1 = (const block_iq1_m*)vbq + kbx;
        const int qs_packed = get_int_b4(bq1->qs, iqs);
        const uint8_t* qs = (const uint8_t*)&qs_packed;
        DecG r;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int l0 = 2 * c;
            const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * (c % 2));
            const int grid = (int)grid_lut[qs[c] | ((qhl & 0x07) << 8)];
            r.g0[c] = (grid >> 0) & 0x0F0F0F0F;
            r.g1[c] = (grid >> 4) & 0x0F0F0F0F;
            r.qh8[c] = qhl & 0x08;
        }
        const uint16_t* sc = (const uint16_t*)bq1->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        r.dw = iq_fast::h2f(scale.f16);
        const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
        r.sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
        r.sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
        return r;
    }
    inline float dot(const block_q8_1* bq8_1, int iqs) const {
        const block_q8_1& b = bq8_1[iqs];
        int sumi[2] = {0, 0};
        float sumf[2] = {0.0f, 0.0f};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int u0 = get_int_b4(b.qs, 2 * c + 0);
            const int u1 = get_int_b4(b.qs, 2 * c + 1);
            sumi[c / 2] = ggml_cuda_dp4a(g0[c], u0, sumi[c / 2]);
            sumi[c / 2] = ggml_cuda_dp4a(g1[c], u1, sumi[c / 2]);
            const float delta = -1.0f + IQ1M_DELTA - qh8[c] * (2.0f * IQ1M_DELTA / 0x08);
            int sumy = 0;
            sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
            sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
            sumf[c / 2] += delta * sumy;
        }
        const float d = dw * iq_fast::h2f(b.ds[0]);
        return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
    }
};

template <>
struct DecG<23> {
    const void* vbq;
    int kbx;
    static inline DecG load(const void* v, int kb, int, const uint32_t*) { return DecG{v, kb}; }
    inline float dot(const block_q8_1* bq8_1, int iqs) const { return vec_dot_iq4_xs_q8_1(vbq, bq8_1, kbx, iqs); }
};

constexpr int kLdsRb = 64;
constexpr int kLdsNt = 4;

template <int TG>
inline void native_gu_lds_kernel(
    sycl::nd_item<3> item_ct1,
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq,
    NativeExpertLayout L,
    float* __restrict__ gate,
    float* __restrict__ up,
    sycl::local_accessor<int, 1> sx_acc) {
    static_assert(sizeof(block_q8_1) == 36);
    using GT = typename GridOf<TG>::T;
    using F = Fmt<TG>;
    auto& sgrid = *sycl::ext::oneapi::group_local_memory_for_overwrite<GT[GridOf<TG>::N]>(item_ct1.get_group());
    int* sx_raw = sx_acc.get_multi_ptr<sycl::access::decorated::no>().get();
    const int ng = *n_groups;
    if ((int)item_ct1.get_group(1) >= ng) return;
    const int tid = (int)item_ct1.get_local_id(2), lane = tid & 31, warp = tid >> 5;
    const GT* gsrc = GridOf<TG>::src();
    for (int i = tid; i < GridOf<TG>::N; i += 256) sgrid[i] = gsrc[i];
    const int nb = (int)(L.n_embd / F::qk), xb = (int)(L.n_embd / 32);
    const int nrow = 2 * (int)L.n_ff;
    const block_q8_1* sx = (const block_q8_1*)sx_raw;
    auto put = [&](int row, int e, float v) {
        const bool is_up = row >= L.n_ff;
        (is_up ? up : gate)[(size_t)e * L.n_ff + (is_up ? row - (int)L.n_ff : row)] = v;
    };
    for (int g = (int)item_ct1.get_group(1); g < ng; g += (int)item_ct1.get_group_range(1)) {
        const uint8_t* blob = (const uint8_t*)grp_ptr[g];
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        auto wrow = [&](int row) -> const uint8_t* {
            const bool is_up = row >= L.n_ff;
            return blob + (is_up ? L.up_off : 0) + (size_t)(is_up ? row - (int)L.n_ff : row) * L.gu_row;
        };
        for (int c0 = e0; c0 < e1; c0 += kLdsNt) {
            const int cn = sycl::min(kLdsNt, e1 - c0);
            item_ct1.barrier(sycl::access::fence_space::local_space);
            for (int j = 0; j < cn; ++j) {
                const int* src = (const int*)(xq + (size_t)ent_tok[c0 + j] * xb);
                for (int i = tid; i < xb * 9; i += 256) sx_raw[j * xb * 9 + i] = src[i];
            }
            item_ct1.barrier(sycl::access::fence_space::local_space);
            for (int p = 0; p < kLdsRb / 16; ++p) {
                const int row0 = (int)item_ct1.get_group(2) * kLdsRb + p * 16 + warp, row1 = row0 + 8;
                if (row0 >= nrow) break;
                const bool two = row1 < nrow;
                const uint8_t* w0 = wrow(row0);
                const uint8_t* w1 = wrow(two ? row1 : row0);
                const float sc0 = L.tail_off ? ((const float*)(blob + L.tail_off))[row0 >= L.n_ff ? 1 : 0] : 1.0f;
                const float sc1 = L.tail_off ? ((const float*)(blob + L.tail_off))[(two ? row1 : row0) >= L.n_ff ? 1 : 0] : 1.0f;
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        s0[j] = 0.0f;
                        s1[j] = 0.0f;
                    }
                    for (int k = lane; k < nb * F::ipb; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        const DecG<TG> dw0 = DecG<TG>::load(w0, kbx, iqs, &sgrid[0]);
                        const DecG<TG> dw1 = DecG<TG>::load(w1, kbx, iqs, &sgrid[0]);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + (size_t)j * xb + kbx * (F::qk / 32);
                            s0[j] += dw0.dot(xk, iqs);
                            s1[j] += dw1.dot(xk, iqs);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = warp_sum(s0[j]) * sc0, b = warp_sum(s1[j]) * sc1;
                        if (lane == 0) {
                            put(row0, c0 + j, a);
                            if (two) put(row1, c0 + j, b);
                        }
                    }
                };
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    default: pass(std::integral_constant<int, 4>{}); break;
                }
            }
        }
    }
}

template <int TG, int LNT = kLdsNt>
inline void native_gu_fused_kernel(
    sycl::nd_item<3> item_ct1,
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq,
    NativeExpertLayout L,
    block_q8_1* __restrict__ hq,
    sycl::local_accessor<int, 1> sx_acc) {
#pragma clang fp contract(off)
    static_assert(sizeof(block_q8_1) == 36);
    using GT = typename GridOf<TG>::T;
    using F = Fmt<TG>;
    auto& sgrid = *sycl::ext::oneapi::group_local_memory_for_overwrite<GT[GridOf<TG>::N]>(item_ct1.get_group());
    auto& res = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[LNT][64]>(item_ct1.get_group());
    int* sx_raw = sx_acc.get_multi_ptr<sycl::access::decorated::no>().get();
    const int ng = *n_groups;
    if ((int)item_ct1.get_group(1) >= ng) return;
    const int tid = (int)item_ct1.get_local_id(2), lane = tid & 31, warp = tid >> 5;
    const GT* gsrc = GridOf<TG>::src();
    for (int i = tid; i < GridOf<TG>::N; i += 256) sgrid[i] = gsrc[i];
    const int nb = (int)(L.n_embd / F::qk), xb = (int)(L.n_embd / 32), hb = (int)(L.n_ff / 32);
    const int r0 = (int)item_ct1.get_group(2) * 32;
    const block_q8_1* sx = (const block_q8_1*)sx_raw;
    for (int g = (int)item_ct1.get_group(1); g < ng; g += (int)item_ct1.get_group_range(1)) {
        const uint8_t* blob = (const uint8_t*)grp_ptr[g];
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        const float sc_g = L.tail_off ? ((const float*)(blob + L.tail_off))[0] : 1.0f;
        const float sc_u = L.tail_off ? ((const float*)(blob + L.tail_off))[1] : 1.0f;
        auto wrow = [&](int i) -> const uint8_t* {
            return blob + (i < 32 ? (size_t)0 : L.up_off) + (size_t)(r0 + (i & 31)) * L.gu_row;
        };
        for (int c0 = e0; c0 < e1; c0 += LNT) {
            const int cn = sycl::min(LNT, e1 - c0);
            item_ct1.barrier(sycl::access::fence_space::local_space);
            for (int j = 0; j < cn; ++j) {
                const int* src = (const int*)(xq + (size_t)ent_tok[c0 + j] * xb);
                for (int i = tid; i < xb * 9; i += 256) sx_raw[j * xb * 9 + i] = src[i];
            }
            item_ct1.barrier(sycl::access::fence_space::local_space);
            for (int p = 0; p < 4; ++p) {
                const int i0 = p * 16 + warp, i1 = i0 + 8;
                const uint8_t* w0 = wrow(i0);
                const uint8_t* w1 = wrow(i1);
                const float sc0 = i0 < 32 ? sc_g : sc_u;
                const float sc1 = i1 < 32 ? sc_g : sc_u;
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        s0[j] = 0.0f;
                        s1[j] = 0.0f;
                    }
                    for (int k = lane; k < nb * F::ipb; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        const DecG<TG> dw0 = DecG<TG>::load(w0, kbx, iqs, &sgrid[0]);
                        const DecG<TG> dw1 = DecG<TG>::load(w1, kbx, iqs, &sgrid[0]);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + (size_t)j * xb + kbx * (F::qk / 32);
                            s0[j] += dw0.dot(xk, iqs);
                            s1[j] += dw1.dot(xk, iqs);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = warp_sum(s0[j]) * sc0, b = warp_sum(s1[j]) * sc1;
                        if (lane == 0) {
                            res[j][i0] = a;
                            res[j][i1] = b;
                        }
                    }
                };
                if constexpr (LNT == 1) {
                    pass(std::integral_constant<int, 1>{});
                } else if constexpr (LNT == 2) {
                    if (cn == 1) pass(std::integral_constant<int, 1>{});
                    else pass(std::integral_constant<int, 2>{});
                } else {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        default: pass(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
            item_ct1.barrier(sycl::access::fence_space::local_space);
            if (warp < cn) {
                const float gg = res[warp][lane], uu = res[warp][32 + lane];
                const float xi = (gg / (1.0f + sycl::native::exp(-gg))) * uu;
                float amax = sycl::fabs(xi), sum = xi;
                auto sg = item_ct1.get_sub_group();
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, o));
                    sum += sycl::permute_group_by_xor(sg, sum, o);
                }
                const float d = q8_1_finite(amax / 127.0f);
                const int8_t q = q8_1_quant(xi, d, amax);
                block_q8_1* y = hq + (size_t)(c0 + warp) * hb + (size_t)item_ct1.get_group(2);
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, sum);
            }
        }
    }
}

inline int gu_lnt(int gu_type, int64_t cap_groups, int64_t cap_entries) {
    static const int cfg = [] {
        const char* v = std::getenv("STRATA_GU_LNT");
        return v ? std::atoi(v) : 0;
    }();
    if (cfg == 1 || cfg == 2 || cfg == 4) return cfg;
    (void)gu_type;
    if (cap_entries <= 10 || cap_entries <= cap_groups) return 1;
    if (cap_entries <= 20 && cap_entries <= 2 * cap_groups) return 2;
    return kLdsNt;
}

inline size_t gu_grid_bytes(int gu_type) {
    switch (gu_type) {
        case 16: return sizeof(GridOf<16>::T) * GridOf<16>::N;
        case 17: return sizeof(GridOf<17>::T) * GridOf<17>::N;
        case 18: return sizeof(GridOf<18>::T) * GridOf<18>::N;
        case 21: return sizeof(GridOf<21>::T) * GridOf<21>::N;
        case 22: return sizeof(GridOf<22>::T) * GridOf<22>::N;
        case 23: return sizeof(GridOf<23>::T) * GridOf<23>::N;
        case 29: return sizeof(GridOf<29>::T) * GridOf<29>::N;
        default: return 0;
    }
}

template <int TG, int LNT>
inline void launch_gu_fused_t(sycl::range<3> gl, sycl::queue* s, size_t xb,
                                const unsigned long long* grp_ptr, const int32_t* grp_start,
                                const int32_t* n_groups, const int32_t* ent_tok,
                                const block_q8_1* X, const NativeExpertLayout& L, block_q8_1* hq) {
    s->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<int, 1> sx_acc(sycl::range<1>((size_t)LNT * xb * 9), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(gl * sycl::range<3>(1, 1, 256), sycl::range<3>(1, 1, 256)),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(32)]] {
                native_gu_fused_kernel<TG, LNT>(item, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sx_acc);
            });
    });
}

inline bool launch_gu_fused(int64_t gy, int64_t cap_groups, int64_t cap_entries, sycl::queue* s,
                            const unsigned long long* grp_ptr, const int32_t* grp_start,
                            const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X,
                            const NativeExpertLayout& L, block_q8_1* hq) {
    const size_t max_slm = s->get_device().get_info<sycl::info::device::local_mem_size>();
    const size_t xb = (size_t)(L.n_embd / 32);
    const size_t gbytes = gu_grid_bytes(L.gu_type);
    if (gbytes == 0) return false;
    int lnt = gu_lnt(L.gu_type, cap_groups, cap_entries);
    auto slm_need = [&](int n) -> size_t {
        return gbytes + (size_t)n * 64 * sizeof(float) + (size_t)n * xb * sizeof(block_q8_1);
    };
    if (slm_need(lnt) > max_slm) lnt = 1;
    if (slm_need(lnt) > max_slm) return false;
    const sycl::range<3> gl(1, (size_t)gy, (size_t)(L.n_ff / 32));
#define STRATA_LAUNCH_GU_FUSED(T)                                                                        \
    case T:                                                                                              \
        if (lnt == 1) launch_gu_fused_t<T, 1>(gl, s, xb, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); \
        else if (lnt == 2) launch_gu_fused_t<T, 2>(gl, s, xb, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); \
        else launch_gu_fused_t<T, 4>(gl, s, xb, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);       \
        return true;
    switch (L.gu_type) {
        STRATA_LAUNCH_GU_FUSED(16)
        STRATA_LAUNCH_GU_FUSED(17)
        STRATA_LAUNCH_GU_FUSED(18)
        STRATA_LAUNCH_GU_FUSED(21)
        STRATA_LAUNCH_GU_FUSED(22)
        STRATA_LAUNCH_GU_FUSED(23)
        STRATA_LAUNCH_GU_FUSED(29)
        default: return false;
    }
#undef STRATA_LAUNCH_GU_FUSED
}

inline bool launch_gu_lds(int64_t gy, sycl::queue* s,
                          const unsigned long long* grp_ptr, const int32_t* grp_start,
                          const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X,
                          const NativeExpertLayout& L, float* gate, float* up) {
    const size_t max_slm = s->get_device().get_info<sycl::info::device::local_mem_size>();
    const size_t xb = (size_t)(L.n_embd / 32);
    const size_t gbytes = gu_grid_bytes(L.gu_type);
    if (gbytes == 0 || gbytes + (size_t)kLdsNt * xb * sizeof(block_q8_1) > max_slm) return false;
    const sycl::range<3> gl(1, (size_t)gy, (size_t)((2 * L.n_ff + kLdsRb - 1) / kLdsRb));
#define STRATA_LAUNCH_GU_LDS(T)                                                                         \
    case T:                                                                                             \
        s->submit([&](sycl::handler& cgh) {                                                             \
            sycl::local_accessor<int, 1> sx_acc(sycl::range<1>((size_t)kLdsNt * xb * 9), cgh);          \
            cgh.parallel_for(                                                                           \
                sycl::nd_range<3>(gl * sycl::range<3>(1, 1, 256), sycl::range<3>(1, 1, 256)),          \
                [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(32)]] {                          \
                    native_gu_lds_kernel<T>(item, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, sx_acc); \
                });                                                                                     \
        });                                                                                             \
        return true;
    switch (L.gu_type) {
        STRATA_LAUNCH_GU_LDS(16)
        STRATA_LAUNCH_GU_LDS(17)
        STRATA_LAUNCH_GU_LDS(18)
        STRATA_LAUNCH_GU_LDS(21)
        STRATA_LAUNCH_GU_LDS(22)
        STRATA_LAUNCH_GU_LDS(23)
        STRATA_LAUNCH_GU_LDS(29)
        default: return false;
    }
#undef STRATA_LAUNCH_GU_LDS
}

}  // namespace

void iq_set_old_kernels(bool old) { g_old_kernels = old; }
bool iq_old_kernels() { return g_old_kernels; }
void iq_set_decode_256grf(bool on) { g_iq_decode_256grf = on; }
bool iq_decode_256grf() { return g_iq_decode_256grf; }
void native_expert_set_kq_split(bool on) { g_kq_split = on; }

bool iq_supported(int t) noexcept { return is_iq(t); }
bool embed_type_supported(int t) noexcept { return is_iq(t) || t == 30; }

size_t iq_row_bytes(int t, int64_t n) noexcept {
    switch (t) {
        case 16:
            return (size_t)(n / 256) * sizeof(block_iq2_xxs);
        case 17:
            return (size_t)(n / 256) * sizeof(block_iq2_xs);
        case 18:
            return (size_t)(n / 256) * sizeof(block_iq3_xxs);
        case 20:
            return (size_t)(n / 32) * sizeof(block_iq4_nl);
        case 21:
            return (size_t)(n / 256) * sizeof(block_iq3_s);
        case 22:
            return (size_t)(n / 256) * sizeof(block_iq2_s);
        case 29:
            return (size_t)(n / 256) * sizeof(block_iq1_m);
        case 23:
            return (size_t)(n / 256) * sizeof(block_iq4_xs);
        case 11:
            return (size_t)(n / 256) * sizeof(block_q3_K);
        case 42:
            return (size_t)(n / 64) * sizeof(block_q2_0);
        case 12:
            return (size_t)(n / 256) * sizeof(block_q4_K);
        case 13:
            return (size_t)(n / 256) * sizeof(block_q5_K);
        case 14:
            return (size_t)(n / 256) * sizeof(block_q6_K);
        case 7:
            return (size_t)(n / 32) * sizeof(block_q5_1);
        case 6:
            return (size_t)(n / 32) * sizeof(block_q5_0);
        case 2:
            return (size_t)(n / 32) * sizeof(block_q4_0);
        case 3:
            return (size_t)(n / 32) * sizeof(block_q4_1);
        case 8:
            return (size_t)(n / 32) * sizeof(block_q8_0);
        case 40:
            return (size_t)(n / 64) * sizeof(block_nvfp4);
        case 30:
            return (size_t)n * 2;  // BF16: the token embedding only (iq_embed_rows, iq_dequant_f32)
        default:
            return 0;
    }
}

void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    const long long n = (long long)n_rows * n_cols;
    if (n <= 0) return;
    (stream ? (sycl::queue*)stream : &default_queue)->submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)((n + 255) / 256)) * sycl::range<3>(1, 1, 256),
                              sycl::range<3>(1, 1, 256)),
            [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                quantize_q8_1_kernel(x, (block_q8_1*)y, n);
            });
    });
    check("quantize_q8_1_rows");
}

void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const size_t rb = iq_row_bytes(t, n_in);
    sycl::queue* s = stream ? (sycl::queue*)stream : &default_queue;
    const auto* W = (const uint8_t*)w;
    const auto* X = (const block_q8_1*)x_q8_1;
    if (t == 21 && launch_iq3s_wide(W, rb, X, y, n_in, n_out, ncols, s)) {
        check("iq_mmvq");
        return;
    }
    switch (t) {
#define STRATA_MMVQ(T)                                      \
    case T:                                                 \
        launch_mmvq<T>(W, rb, X, y, n_in, n_out, ncols, s); \
        break;
        STRATA_MMVQ_FMTS(STRATA_MMVQ)
#undef STRATA_MMVQ
        default:
            std::fprintf(stderr, "iq_mmvq: type %d is not supported\n", t);
            std::exit(1);
    }
    check("iq_mmvq");
}

void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream, const float* scale) {
    if (n % 256 != 0 || !is_iq(t)) {
        std::fprintf(stderr, "iq_dequant_f16: bad arguments\n");
        std::exit(1);
    }
    (stream ? (sycl::queue*)stream : &default_queue)->submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)(n / 256)) * sycl::range<3>(1, 1, 32),
                              sycl::range<3>(1, 1, 32)),
            [=](sycl::nd_item<3> /*item_ct1*/) { dequant_flat_kernel<sycl::half>(t, src, (sycl::half*)dst, scale); });
    });
    check("iq_dequant_f16");
}

namespace {
void embed_rows_kernel(int ty, const uint8_t* __restrict__ table, size_t row_bytes, const int32_t* __restrict__ tokens,
                       int64_t n_embd, float* __restrict__ y) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(1);
    const int64_t b = item_ct1.get_group(2);
    const uint8_t* row = table + (size_t)tokens[t] * row_bytes;
    dq_dispatch<float>(ty, row, b, y + (size_t)t * n_embd + b * QK_K, item_ct1.get_local_id(2));
}
}  // namespace

void iq_embed_rows(int t, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok, int64_t n_embd,
                   float* out, void* stream) {
    if (n_tok <= 0) return;
    if (n_embd % 256 != 0 || !embed_type_supported(t)) {
        std::fprintf(stderr, "iq_embed_rows: bad arguments\n");
        std::exit(1);
    }
    (stream ? (sycl::queue*)stream : &default_queue)
        ->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, (unsigned)n_tok, (unsigned)(n_embd / 256)) * sycl::range<3>(1, 1, 32),
                              sycl::range<3>(1, 1, 32)),
            [=](sycl::nd_item<3> /*item_ct1*/) {
                embed_rows_kernel(t, (const uint8_t*)table, row_bytes, tokens, n_embd, out);
            });
    check("iq_embed_rows");
}

void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    if (n % 256 != 0 || !embed_type_supported(t)) {
        std::fprintf(stderr, "iq_dequant_f32: bad arguments\n");
        std::exit(1);
    }
    (stream ? (sycl::queue*)stream : &default_queue)->submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)(n / 256)) * sycl::range<3>(1, 1, 32),
                                           sycl::range<3>(1, 1, 32)),
                         [=](sycl::nd_item<3> /*item_ct1*/) { dequant_flat_kernel<float>(t, src, dst, nullptr); });
    });
    check("iq_dequant_f32");
}

void iq_dequant_gu_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst,
                       void* stream, const float* tail) {
    // checked like the other entry points: an unknown type used to leave `dst` unwritten, a wrong prompt and no error
    if (n_embd % 256 != 0 || !is_iq(t)) {
        std::fprintf(stderr, "iq_dequant_gu_f16: type %d / %lld\n", t, (long long)n_embd);
        std::exit(1);
    }
    const int64_t per_row = n_embd / 256;
    {
        (stream ? (sycl::queue*)stream : &default_queue)
            ->parallel_for(
                sycl::nd_range<3>(sycl::range<3>(1, 2, (unsigned)(n_ff * per_row)) * sycl::range<3>(1, 1, 32),
                                  sycl::range<3>(1, 1, 32)),
                [=](sycl::nd_item<3> /*item_ct1*/) { dequant_gu_kernel(t, gate, up, per_row, (sycl::half*)dst, tail); });
    }
    check("iq_dequant_gu_f16");
}

bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    const int qg = gu_qk(gu_type), qd = d_qk(d_type);
    return qg > 0 && qd > 0 && is_iq(gu_type) && is_iq(d_type) && n_embd % qg == 0 && n_ff % qd == 0 &&
           n_embd % 256 == 0 && (n_ff * n_embd) % 256 == 0;
}

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L;
    L.gu_type = gu_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = iq_row_bytes(gu_type, n_embd);
    L.d_row = iq_row_bytes(d_type, n_ff);
    L.up_off = (size_t)n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t)n_embd * L.d_row;
    if (gu_type == 40 || d_type == 40) {
        L.tail_off = L.bytes;
        L.bytes += 16;
    }
    return L;
}

size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff) {
    const size_t f = (size_t)cap * (size_t)n_ff * sizeof(float);
    return 3 * ((f + 255) & ~(size_t)255) +
           (((size_t)cap * (size_t)(n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t)255);
}

static int g_exp_mode = -1;  // native_expert_set_mode; -1 = STRATA_EXP_MODE (0 default, 7 = LDS, 8 = fused)
static int g_exp_phase = 0;  // the bench: 0 all, 1 gate/up + swiglu + quantize only, 2 down only, 3 gate/up + swiglu only
void native_expert_set_mode(int mode, int phase) {
    g_exp_mode = mode;
    g_exp_phase = phase;
}

static int exp_mode() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_EXP_MODE");
        return v ? std::atoi(v) : -1;
    }();
    if (g_exp_mode >= 0) return g_exp_mode;
    if (env >= 0) return env;
    return 0;
}

static bool g_grouped_v1 = env_on("STRATA_GROUPED_V1");
void native_grouped_set_v1(bool v1) { g_grouped_v1 = v1; }

void native_expert_set_expdec(int on) { g_expdec = on ? 1 : 0; }
int native_expert_expdec() { return g_expdec; }
void native_expert_set_expdec_params(const NativeExpertExpdecParams& p) {
    if (p.gu_rows_per_lane > 0) g_expdec_r = p.gu_rows_per_lane;
    if (p.down_rows_per_lane > 0) g_expdec_dr = p.down_rows_per_lane;
    if (p.gu_min_blocks_per_sm > 0) g_expdec_minb = p.gu_min_blocks_per_sm;
    if (p.down_iq4_nl >= 0) g_expdec_d20 = p.down_iq4_nl;
    if (p.down >= 0) g_expdec_down = p.down;
    if (p.gu_rows_per_block >= 0) g_expdec_rb = p.gu_rows_per_block;
    if (p.down_rows_per_block >= 0) g_expdec_drb = p.down_rows_per_block;
    if (p.min_blocks > 0) g_expdec_minblk = p.min_blocks;
}
NativeExpertExpdecParams native_expert_expdec_params() {
    NativeExpertExpdecParams p;
    p.gu_rows_per_lane = expdec_r();
    p.down_rows_per_lane = expdec_dr();
    p.gu_min_blocks_per_sm = g_expdec_minb >= 4 ? 4 : 2;
    p.down_iq4_nl = g_expdec_d20 ? 1 : 0;
    p.down = g_expdec_down ? 1 : 0;
    p.gu_rows_per_block = g_expdec_rb;
    p.down_rows_per_block = g_expdec_drb;
    p.min_blocks = g_expdec_minblk;
    return p;
}
bool native_expert_expdec_takes(const NativeExpertLayout& L, bool& gu, bool& down) {
    gu = expdec_gu_ok(L);
    down = expdec_down_ok(L);
    return gu || down;
}

void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (L.n_ff % 32 != 0) {
        std::fprintf(stderr, "native_expert_grouped: n_ff %lld\n", (long long)L.n_ff);
        std::exit(1);
    }
    sycl::queue* s = stream ? (sycl::queue*)stream : &default_queue;
    const size_t f = (size_t)cap_entries * (size_t)L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t)255;
    float* gate = (float*)scratch;
    float* up = (float*)((uint8_t*)scratch + fa);
    float* h = (float*)((uint8_t*)scratch + 2 * fa);
    block_q8_1* hq = (block_q8_1*)((uint8_t*)scratch + 3 * fa);
    const auto* X = (const block_q8_1*)x_q8_1;
    const int64_t gy =
        (g_grouped_v1 || grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups;
    const int gu_rows = (!g_old_kernels && !g_no_sub16_gu && L.n_embd == 2560 && gu_split(L.gu_type)) ? 16 : GU_ROWS;
    const sycl::range<3> ggu(1, (size_t)gy, (size_t)((2 * L.n_ff + gu_rows - 1) / gu_rows));
    const int em0 = exp_mode();
    const bool gu_lds_type = L.gu_type == 16 || L.gu_type == 17 || L.gu_type == 18 ||
                             L.gu_type == 21 || L.gu_type == 22 || L.gu_type == 23 || L.gu_type == 29;
    const bool gu_lds_eligible = !g_old_kernels && !L.gu_nib && L.had_block <= 0 && !(g_expdec && expdec_gu_ok(L)) && gu_lds_type;
    bool fused_done = false;
    if (g_exp_phase != 2) {
        if (gu_lds_eligible && em0 == 8) {
            fused_done = launch_gu_fused(gy, cap_groups, cap_entries, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
        }
        if (!fused_done) {
            bool lds_done = false;
            if (gu_lds_eligible && (em0 == 6 || em0 == 7)) {
                lds_done = launch_gu_lds(gy, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            }
            if (!lds_done && !expdec_gu(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, gate, up)) {
                switch (L.gu_type) {
#define STRATA_GU(T)                                                                 \
    case T:                                                                          \
        launch_gu<T>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
        break;
                    STRATA_GU_FMTS(STRATA_GU)
#undef STRATA_GU
                    default:
                        std::fprintf(stderr, "native_expert_grouped: gate/up type %d\n", L.gu_type);
                        std::exit(1);
                }
            }
            check("native_expert_grouped/gu");
            const long long nh = (long long)cap_entries * L.n_ff;
            if (g_grouped_v1) {
                s->parallel_for(
                    sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)((nh + 255) / 256)) * sycl::range<3>(1, 1, 256),
                                      sycl::range<3>(1, 1, 256)),
                    [=](sycl::nd_item<3> /*item_ct1*/) { swiglu_entries_kernel(gate, up, h, nh); });
                if (g_exp_phase != 3) {
                    s->submit([&](sycl::handler& cgh) {
                        cgh.parallel_for(
                            sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)((nh + 255) / 256)) * sycl::range<3>(1, 1, 256),
                                              sycl::range<3>(1, 1, 256)),
                            [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                                quantize_q8_1_kernel(h, hq, nh);
                            });
                    });
                }
            } else {
                s->parallel_for(
                    sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)((nh + 255) / 256)) * sycl::range<3>(1, 1, 256),
                                      sycl::range<3>(1, 1, 256)),
                    [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                        swiglu_q8_1_entries_kernel(gate, up, grp_start, n_groups, (int)L.n_ff, hq);
                    });
            }
            check("native_expert_grouped/swiglu");
        } else {
            check("native_expert_grouped/gu fused");
        }
    }
    if (g_exp_phase == 1 || g_exp_phase == 3) return;
    const int d_rows = (!g_old_kernels && !g_no_sub16_gu && L.n_ff == 640) ? (L.d_type == 20 || L.d_type == 40 ? 32 : (L.d_type == 42 ? 16 : 8)) : 8;
    const sycl::range<3> gd(1, (size_t)gy, (size_t)((L.n_embd + d_rows - 1) / d_rows));
    if (!expdec_down(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out)) {
        switch (L.d_type) {
#define STRATA_DOWN(T)                                                            \
    case T:                                                                       \
        launch_down<T>(gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
        break;
            STRATA_D_FMTS(STRATA_DOWN)
#undef STRATA_DOWN
            default:
                std::fprintf(stderr, "native_expert_grouped: down type %d\n", L.d_type);
                std::exit(1);
        }
    }
    check("native_expert_grouped/down");
}

// ================================================================ Grouped XMX (DPAS joint_matrix)
// Up to kXmxGroupMax experts' products in ONE launch, the weight tiles decoded straight from
// the quantized rows into local memory and multiplied via hardware DPAS joint_matrix (Xe2 8x16x16 / DG2 8x8x16).
// Per expert i of the group: Y_i = X_i . W_i^T, rows back to back (cnt[i] each).
// gate/up: b != nullptr, virtual row 2r = gate row r, 2r+1 = up row r (interleaved layout).
// down: b == nullptr, a = the [N][K] rows.
namespace xmxg {

#if defined(STRATA_TARGET_BMG) || defined(STRATA_TARGET_XE2) || defined(__INTEL_XE2__) || defined(STRATA_XMX_SG16)
constexpr int kSgW = 16;
#else
constexpr int kSgW = 8;
#endif

namespace jm = sycl::ext::oneapi::experimental::matrix;

struct Grp {
    const uint8_t* a[kXmxGroupMax];
    const uint8_t* b[kXmxGroupMax];
    int off[kXmxGroupMax + 1];
    int tstart[kXmxGroupMax + 1];
    int n;
};

template <int SGM_, int SGN_, int MT_, int NT_>
struct Cfg {
    static constexpr int SGM = SGM_, SGN = SGN_, MT = MT_, NT = NT_, KS = 32, SG = kSgW;
    static constexpr int BM = SGM * MT * 8, BN = SGN * NT * kSgW, WG = SGM * SGN * kSgW;
};

template <class C, class Name>
void launch(sycl::queue& q, int ty, bool gu, const sycl::half* X, float* Y, const Grp& gp, int ntiles, int N, int K) {
    constexpr int BM = C::BM, BN = C::BN, KS = C::KS, WG = C::WG, SG = C::SG;
    constexpr int LDA = KS + 8, LDB = KS + 8;
    const int nb = N / BN;
    constexpr int TN = kSgW;

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wignored-attributes"
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> sa(BM * LDA, h), sb(BN * LDB, h);
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
        h.parallel_for<Name>(sycl::nd_range<2>({(size_t) ntiles, (size_t) nb * WG}, {1, (size_t) WG}), props,
                             [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSgW)]] {
            auto sg = it.get_sub_group();
            const int t = (int) it.get_group(0);
            int e = 0;
            while (e + 1 < gp.n && t >= gp.tstart[e + 1]) ++e;
            const int m0 = (t - gp.tstart[e]) * BM;
            const int rows = sycl::min(BM, gp.off[e + 1] - gp.off[e] - m0);
            const sycl::half* Xe = X + ((size_t) gp.off[e] + m0) * K;
            float* Ye = Y + ((size_t) gp.off[e] + m0) * N;
            const uint8_t* wa = gp.a[e];
            const uint8_t* wb = gp.b[e];
            const int n0 = (int) it.get_group(1) * BN;
            const int lid = (int) it.get_local_id(1), sgid = lid / SG;
            const int sgm = sgid / C::SGN, sgn = sgid % C::SGN;

            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, TN> acc[C::MT][C::NT];
            for (int i = 0; i < C::MT; ++i)
                for (int j = 0; j < C::NT; ++j) jm::joint_matrix_fill(sg, acc[i][j], 0.0f);

            sycl::half* pa = sa.template get_multi_ptr<sycl::access::decorated::no>().get();
            sycl::half* pb = sb.template get_multi_ptr<sycl::access::decorated::no>().get();

            for (int k0 = 0; k0 < K; k0 += KS) {
                constexpr int VA = BM * KS / 8;
                for (int v = lid; v < VA; v += WG) {
                    const int r = v / (KS / 8), c = (v % (KS / 8)) * 8;
                    sycl::vec<sycl::half, 8> x(0);
                    if (r < rows) x = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(Xe + (size_t) r * K + k0 + c);
                    *reinterpret_cast<sycl::vec<sycl::half, 8>*>(pa + r * LDA + c) = x;
                }

                // B: row r of the tile, 32 values from k0 = 4 runs of 8, each one thread of the format's decoder
                for (int v = lid; v < BN * 4; v += WG) {
                    const int r = v >> 2, sub = v & 3, nr = n0 + r;
                    const uint8_t* base = gu ? ((nr & 1) ? wb : wa) : wa;
                    const int64_t row = gu ? (nr >> 1) : nr;
                    const int64_t flat = row * K + k0;            // a multiple of 32
                    const int64_t ibs = flat >> 8;
                    const int o32 = (int) (flat & 255), o = o32 + 8 * sub;
                    const bool run8 = ty == 16 || ty == 17 || ty == 18 || ty == 20 || ty == 21 || ty == 22 ||
                                      ty == 29 || ty == 42 || ty == 144 || ty == 145 || ty == 146;
                    const int tid = run8 ? (o >> 3) : (sub * 8 + (o32 >> 5));
                    dq_dispatch<sycl::half>(ty, base, ibs, pb + r * LDB - o32, tid);
                }

                it.barrier(sycl::access::fence_space::local_space);

                for (int kk = 0; kk < KS; kk += 16) {
                    jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major> am[C::MT];
                    jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, TN, jm::layout::col_major> bm[C::NT];
                    for (int i = 0; i < C::MT; ++i)
                        jm::joint_matrix_load(sg, am[i], sa.template get_multi_ptr<sycl::access::decorated::no>() +
                                                             (sgm * C::MT * 8 + i * 8) * LDA + kk, LDA);
                    for (int j = 0; j < C::NT; ++j)
                        jm::joint_matrix_load(sg, bm[j], sb.template get_multi_ptr<sycl::access::decorated::no>() +
                                                             (sgn * C::NT * TN + j * TN) * LDB + kk, LDB);
                    for (int i = 0; i < C::MT; ++i)
                        for (int j = 0; j < C::NT; ++j) jm::joint_matrix_mad(sg, acc[i][j], am[i], bm[j], acc[i][j]);
                }

                it.barrier(sycl::access::fence_space::local_space);
            }

            for (int i = 0; i < C::MT; ++i) {
                const int r = sgm * C::MT * 8 + i * 8;
                if (r >= rows) continue;
                for (int j = 0; j < C::NT; ++j) {
                    const int c = n0 + sgn * C::NT * TN + j * TN;
                    if (r + 8 <= rows) {
                        jm::joint_matrix_store(sg, acc[i][j],
                            sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                Ye + (size_t) r * N + c), N, jm::layout::row_major);
                    } else {
                        float* st = reinterpret_cast<float*>(pa) + sgid * 8 * TN;
                        jm::joint_matrix_store(sg, acc[i][j],
                            sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(st),
                            TN, jm::layout::row_major);
                        sycl::group_barrier(sg);
                        const int lim = rows - r, ln = (int) sg.get_local_linear_id();
                        for (int rr = 0; rr < lim; ++rr) Ye[(size_t) (r + rr) * N + c + ln] = st[rr * TN + ln];
                        sycl::group_barrier(sg);
                    }
                }
            }
        });
    });
#pragma clang diagnostic pop
}

class k_xg_micro;
class k_xg_small;
class k_xg_big;

#if defined(STRATA_TARGET_BMG) || defined(STRATA_TARGET_XE2) || defined(__INTEL_XE2__) || defined(STRATA_XMX_SG16)
using Micro = Cfg<2, 4, 2, 2>;   // 32 x 128 (8 sub-groups of 16)
using Small = Cfg<2, 4, 4, 2>;   // 64 x 128 (8 sub-groups of 16)
using Big = Cfg<4, 2, 4, 4>;     // 128 x 128
#else
using Micro = Cfg<2, 8, 2, 2>;   // 32 x 128
using Small = Cfg<2, 8, 4, 2>;   // 64 x 128
using Big = Cfg<4, 4, 4, 4>;     // 128 x 128
#endif

template <class C>
int fill(Grp& gp, const int32_t* cnt, int n) {
    int t = 0, o = 0;
    for (int i = 0; i < n; ++i) { gp.off[i] = o; gp.tstart[i] = t; o += cnt[i]; t += (cnt[i] + C::BM - 1) / C::BM; }
    gp.off[n] = o; gp.tstart[n] = t; gp.n = n;
    return t;
}

}  // namespace xmxg

void iq_xmx_grouped(int ty, const uint8_t* const* a, const uint8_t* const* b, const int32_t* cnt, int n,
                    const uint16_t* X, float* Y, int N, int K, void* stream) {
    if (n <= 0) return;
    if (n > kXmxGroupMax || N % 128 != 0 || K % 32 != 0 || !is_iq(ty)) {
        std::fprintf(stderr, "iq_xmx_grouped: bad arguments (type %d, is_iq %d, n %d [max %d], N %d, K %d)\n",
                     ty, (int)is_iq(ty), n, kXmxGroupMax, N, K);
        std::exit(1);
    }
    xmxg::Grp gp{};
    int64_t tot = 0;
    for (int i = 0; i < n; ++i) { gp.a[i] = a[i]; gp.b[i] = b ? b[i] : nullptr; tot += cnt[i]; }
    if (tot <= 0) return;
    sycl::queue& q = *(stream ? (sycl::queue*)stream : &default_queue);
    const auto* Xh = reinterpret_cast<const sycl::half*>(X);
    const bool gu = b != nullptr;

    const bool debug = [] {
        const char* e1 = std::getenv("STRATA_XMXG_DEBUG");
        const char* e2 = std::getenv("STRATA_DEBUG");
        return (e1 && std::atoi(e1) != 0) || (e2 && std::atoi(e2) != 0);
    }();

    const char* force_tile = std::getenv("STRATA_XMXG_TILE");
    const int tile_mode = force_tile ? (std::strcmp(force_tile, "micro") == 0 ? 0 :
                                        (std::strcmp(force_tile, "small") == 0 ? 1 :
                                        (std::strcmp(force_tile, "big") == 0 ? 2 : -1))) : -1;

    if (tile_mode == 0 || (tile_mode < 0 && tot / n <= 16)) {
        const int nt = xmxg::fill<xmxg::Micro>(gp, cnt, n);
        if (debug) {
            std::fprintf(stderr, "[iq_xmx_grouped] ty=%d (%s), n=%d, rows=%lld (mean %.1f/exp), N=%d, K=%d -> Micro (ntiles=%d)%s\n",
                         ty, gu ? "gate/up" : "down", n, (long long)tot, (double)tot / n, N, K, nt,
                         tile_mode == 0 ? " [forced]" : "");
        }
        xmxg::launch<xmxg::Micro, xmxg::k_xg_micro>(q, ty, gu, Xh, Y, gp, nt, N, K);
    } else if (tile_mode == 1 || (tile_mode < 0 && tot / n < 96)) {
        const int nt = xmxg::fill<xmxg::Small>(gp, cnt, n);
        if (debug) {
            std::fprintf(stderr, "[iq_xmx_grouped] ty=%d (%s), n=%d, rows=%lld (mean %.1f/exp), N=%d, K=%d -> Small (ntiles=%d)%s\n",
                         ty, gu ? "gate/up" : "down", n, (long long)tot, (double)tot / n, N, K, nt,
                         tile_mode == 1 ? " [forced]" : "");
        }
        xmxg::launch<xmxg::Small, xmxg::k_xg_small>(q, ty, gu, Xh, Y, gp, nt, N, K);
    } else {
        const int nt = xmxg::fill<xmxg::Big>(gp, cnt, n);
        if (debug) {
            std::fprintf(stderr, "[iq_xmx_grouped] ty=%d (%s), n=%d, rows=%lld (mean %.1f/exp), N=%d, K=%d -> Big (ntiles=%d)%s\n",
                         ty, gu ? "gate/up" : "down", n, (long long)tot, (double)tot / n, N, K, nt,
                         tile_mode == 2 ? " [forced]" : "");
        }
        xmxg::launch<xmxg::Big, xmxg::k_xg_big>(q, ty, gu, Xh, Y, gp, nt, N, K);
    }
    check("iq_xmx_grouped");
}

}  // namespace strata::kernels

