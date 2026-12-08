// src/kernels/sycl/qsa_select.dp.cpp - Pure SYCL 2020 migration of qsa_select
#include <sycl/sycl.hpp>
#include "strata/core/emulate.hpp"
#include "strata/core/sycl_tuning.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_select_xmx.hpp"

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace strata::kernels {
namespace {

inline sycl::queue& get_default_queue() {
    static sycl::queue q{sycl::property::queue::in_order()};
    return q;
}

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;
constexpr int MQ = 8;
constexpr int TK_T = 1024;
constexpr int TK_PER = 33;

inline uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = sycl::bit_cast<unsigned int>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

void block_scores_kernel(const float* __restrict__ pooled, const float* __restrict__ dead,
                         const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t max_blocks,
                         float* __restrict__ out, sycl::nd_item<2> item) {
    auto sg = item.get_sub_group();
    const int64_t qi = item.get_group(0);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int64_t b = (int64_t)item.get_group(1) * SCORE_WARPS + (item.get_local_id(1) >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = item.get_local_id(1) & 31;
    const float* key = (b == n_bid) ? dead : pooled + b * IDX_DIM;
    const sycl::float4 k4 = *reinterpret_cast<const sycl::float4*>(key + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const sycl::float4 q4 = *reinterpret_cast<const sycl::float4*>(q + h * IDX_DIM);
        float d = k4.x() * q4.x() + k4.y() * q4.y() + k4.z() * q4.z() + k4.w() * q4.w();
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += sycl::permute_group_by_xor(sg, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

template <typename BarrierFn>
inline void block_scores_multi_body(const float* __restrict__ pooled, const float* __restrict__ dead,
                                    const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int nq,
                                    int64_t max_blocks, float* __restrict__ out, bool early_exit,
                                    const QsaScoreRows& srow,
                                    float* qs, int64_t* s_nkv, int64_t* s_nbid,
                                    int group_id, int group_range, int lid, int lrange,
                                    sycl::sub_group sg, const BarrierFn& group_barrier) {
    if (!early_exit) {
        for (int i = lid; i < nq * IDX_HEADS * IDX_DIM; i += lrange)
            qs[i] = q_idx[i];
    }
    if (lid < nq) {
        s_nkv[lid] = steps[lid * kStepCount + kStepNKv];
        s_nbid[lid] = steps[lid * kStepCount + kStepNBid];
    }
    group_barrier();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q)
        top = s_nbid[q] > top ? s_nbid[q] : top;
    if (early_exit) {
        if ((int64_t)group_id * SCORE_WARPS > top) return;
        for (int i = lid; i < nq * IDX_HEADS * IDX_DIM; i += lrange)
            qs[i] = q_idx[i];
        group_barrier();
    }
    const int lane = lid & 31;
    const int64_t wstride = (int64_t)group_range * SCORE_WARPS;
    for (int64_t b = (int64_t)group_id * SCORE_WARPS + (lid >> 5); b <= top && b < max_blocks; b += wstride) {
        const bool own = srow.n > 0;
        const sycl::float4 kp = own ? sycl::float4(0.0f, 0.0f, 0.0f, 0.0f) : *reinterpret_cast<const sycl::float4*>(pooled + b * IDX_DIM + lane * 4);
        const sycl::float4 kd = own ? sycl::float4(0.0f, 0.0f, 0.0f, 0.0f) : *reinterpret_cast<const sycl::float4*>(dead + lane * 4);
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const sycl::float4 k4 = !own ? ((b == n_bid) ? kd : kp)
                                         : (b == n_bid) ? *reinterpret_cast<const sycl::float4*>(srow.dead[qi] + lane * 4)
                                                        : *reinterpret_cast<const sycl::float4*>(srow.pooled[qi] + b * IDX_DIM + lane * 4);
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sycl::float4 q4 = *reinterpret_cast<const sycl::float4*>(q + h * IDX_DIM);
                float d = k4.x() * q4.x() + k4.y() * q4.y() + k4.z() * q4.z() + k4.w() * q4.w();
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) d += sycl::permute_group_by_xor(sg, d, o);
                score += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) {
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

void block_scores_multi_kernel(const float* __restrict__ pooled, const float* __restrict__ dead,
                               const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int nq,
                               int64_t max_blocks, float* __restrict__ out, bool early_exit,
                               float* qs, int64_t* s_nkv, int64_t* s_nbid, sycl::nd_item<1> item,
                               QsaScoreRows srow = {}) {
    block_scores_multi_body(pooled, dead, q_idx, steps, nq, max_blocks, out, early_exit, srow,
                            qs, s_nkv, s_nbid,
                            (int)item.get_group(0), (int)item.get_group_range(0),
                            (int)item.get_local_id(0), (int)item.get_local_range(0),
                            item.get_sub_group(),
                            [&]() { item.barrier(sycl::access::fence_space::local_space); });
}

struct ScoreSlotKeys {
    const float* pooled[MQ];
    const float* dead[MQ];
};

void block_scores_slots_kernel(ScoreSlotKeys keys, const float* __restrict__ q_idx,
                               const int32_t* __restrict__ steps, int64_t max_blocks,
                               float* __restrict__ out, bool early_exit,
                               float* qs, int64_t* s_nkv, int64_t* s_nbid,
                               sycl::nd_item<2> item) {
    const unsigned z = item.get_group(0);
    const float* pooled = keys.pooled[0];
    const float* dead = keys.dead[0];
#pragma unroll
    for (unsigned i = 1; i < MQ; ++i)
        if (z == i) { pooled = keys.pooled[i]; dead = keys.dead[i]; }
    block_scores_multi_body(pooled, dead, q_idx + (size_t)z * IDX_HEADS * IDX_DIM,
                            steps + (size_t)z * kStepCount, 1, max_blocks,
                            out + (size_t)z * max_blocks, early_exit, QsaScoreRows{},
                            qs, s_nkv, s_nbid,
                            (int)item.get_group(1), (int)item.get_group_range(1),
                            (int)item.get_local_id(1), (int)item.get_local_range(1),
                            item.get_sub_group(),
                            [&]() { item.barrier(sycl::access::fence_space::local_space); });
}

template <int NQ>
void block_scores_rows_kernel(const float* __restrict__ pooled, const float* __restrict__ dead,
                              const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int nq,
                              int64_t max_blocks, float* __restrict__ out,
                              int64_t* s_nkv, int64_t* s_nbid, sycl::nd_item<1> item) {
    auto sg = item.get_sub_group();
    const int lid = item.get_local_id(0);
    if (lid < nq) {
        s_nkv[lid] = steps[lid * kStepCount + kStepNKv];
        s_nbid[lid] = steps[lid * kStepCount + kStepNBid];
    }
    item.barrier(sycl::access::fence_space::local_space);
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if ((int64_t)item.get_group(0) * SCORE_WARPS > top) return;
    const int lane = lid & 31;
    sycl::float4 qr[NQ][IDX_HEADS];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi)
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
            qr[qi][h] = qi < nq ? *reinterpret_cast<const sycl::float4*>(q_idx + qi * IDX_HEADS * IDX_DIM + h * IDX_DIM + lane * 4)
                                : sycl::float4(0.0f, 0.0f, 0.0f, 0.0f);
    const sycl::float4 kd = *reinterpret_cast<const sycl::float4*>(dead + lane * 4);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t)item.get_group_range(0) * SCORE_WARPS;
    for (int64_t b = (int64_t)item.get_group(0) * SCORE_WARPS + (lid >> 5); b <= top && b < max_blocks; b += wstride) {
        const sycl::float4 kp = *reinterpret_cast<const sycl::float4*>(pooled + b * IDX_DIM + lane * 4);
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= nq) break;
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const sycl::float4 k4 = (b == n_bid) ? kd : kp;
            float d[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sycl::float4 q4 = qr[qi][h];
                d[h] = k4.x() * q4.x() + k4.y() * q4.y() + k4.z() * q4.z() + k4.w() * q4.w();
            }
            float r2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                r2[i] = (hi16 ? d[i + 2] : d[i]) + sycl::permute_group_by_xor(sg, hi16 ? d[i] : d[i + 2], 16);
            float r = (hi8 ? r2[1] : r2[0]) + sycl::permute_group_by_xor(sg, hi8 ? r2[0] : r2[1], 8);
            asm volatile("" : "+r"(r));
            r += sycl::permute_group_by_xor(sg, r, 4);
            asm volatile("" : "+r"(r));
            r += sycl::permute_group_by_xor(sg, r, 2);
            asm volatile("" : "+r"(r));
            r += sycl::permute_group_by_xor(sg, r, 1);
            const float s1 = sycl::select_from_group(sg, r, 8);
            const float s2 = sycl::select_from_group(sg, r, 16);
            const float s3 = sycl::select_from_group(sg, r, 24);
            if (lane == 0) {
                float score = 0.0f;
                score += r > 0.0f ? r : 0.0f;
                score += s1 > 0.0f ? s1 : 0.0f;
                score += s2 > 0.0f ? s2 : 0.0f;
                score += s3 > 0.0f ? s3 : 0.0f;
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

void block_topk_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks,
                       int64_t cap, int32_t* __restrict__ ids, int* hist, int* s_a, int* s_b, int& s_digit,
                       int& s_above, sycl::nd_item<1> item) {
    const int64_t qi = item.get_group(0);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = item.get_local_id(0);
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TOPK_T)
            out[j] = (int32_t)j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
    const int64_t b0 = (int64_t)t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int)(n_kv - n_bid * R); };

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TOPK_T)
            hist[i] = 0;
        item.barrier(sycl::access::fence_space::local_space);
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) {
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(hist[(k >> shift) & 255])
                    .fetch_add(w);
            }
        }
        item.barrier(sycl::access::fence_space::local_space);
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        item.barrier(sycl::access::fence_space::local_space);
        prefix |= (uint32_t)s_digit << shift;
        above = s_above;
        item.barrier(sycl::access::fence_space::local_space);
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;
    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr)
            gt += w;
        else if (k == thr)
            eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    item.barrier(sycl::access::fence_space::local_space);
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag;
            s_b[i] = ae;
            ag += g;
            ae += e;
        }
    }
    item.barrier(sycl::access::fence_space::local_space);
    const int64_t eq_before = s_b[t];
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int)my_eq;
    item.barrier(sycl::access::fence_space::local_space);
    s_a[t] = sel;
    item.barrier(sycl::access::fence_space::local_space);
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int c = s_a[i];
            s_a[i] = a;
            a += c;
        }
    }
    item.barrier(sycl::access::fence_space::local_space);
    int64_t wpos = s_a[t];
    int64_t eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c)
                out[wpos++] = (int32_t)(b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left)
                out[wpos++] = (int32_t)(b * R + c);
        }
    }
}

inline int block_excl_scan(sycl::nd_item<1> item, int v, int* s_warp, int& total) {
    auto sg = item.get_sub_group();
    const int lane = item.get_local_id(0) & 31, warp = item.get_local_id(0) >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = sycl::shift_group_right(sg, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    item.barrier(sycl::access::fence_space::local_space);
    if (warp == 0) {
        int w = s_warp[lane];
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = sycl::shift_group_right(sg, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;
        if (lane == 31) s_warp[32] = z;
    }
    item.barrier(sycl::access::fence_space::local_space);
    const int r = s_warp[warp] + x - v;
    total = s_warp[32];
    item.barrier(sycl::access::fence_space::local_space);
    return r;
}

template <int PER>
void block_topk_reg_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks,
                           int64_t cap, int32_t* __restrict__ ids, int hist[32][256], int* s_warp, int& s_digit,
                           int& s_above, sycl::nd_item<1> item) {
    auto sg = item.get_sub_group();
    const int64_t qi = item.get_group(0);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = item.get_local_id(0), lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T)
            out[j] = (int32_t)j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;
    const int64_t b0 = (int64_t)t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j)
        key[j] = (b0 + j < b1) ? order_key(sc[b0 + j]) : 0u;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int)(n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int d = 0; d < 8; ++d)
            hist[warp][d * 32 + lane] = 0;
        item.barrier(sycl::access::fence_space::local_space);
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int64_t b = b0 + j;
            if (b >= b1) break;
            const int w = weight(b);
            if (w == 0) continue;
            if ((key[j] & hi_mask) == (prefix & hi_mask)) {
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(hist[warp][(key[j] >> shift) & 255])
                    .fetch_add(w);
            }
        }
        item.barrier(sycl::access::fence_space::local_space);
        if (t < 256) {
            int s = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2)
                s += hist[w2][t];
            hist[0][t] = s;
        }
        item.barrier(sycl::access::fence_space::local_space);
        int v = 0, x = 0;
        if (t < 256) {
            v = hist[0][255 - t];
            x = v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = sycl::shift_group_right(sg, x, o);
                if (lane >= o) x += y;
            }
            if (lane == 31) s_warp[warp] = x;
        }
        item.barrier(sycl::access::fence_space::local_space);
        if (t < 256) {
            int inc = x;
            for (int w2 = 0; w2 < warp; ++w2) inc += s_warp[w2];
            const int before = above + inc - v;
            if (before < width && (above + inc >= width || t == 255)) {
                s_digit = 255 - t;
                s_above = before;
            }
        }
        item.barrier(sycl::access::fence_space::local_space);
        prefix |= (uint32_t)s_digit << shift;
        above = s_above;
        item.barrier(sycl::access::fence_space::local_space);
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr)
            gt += w;
        else if (key[j] == thr)
            eq += w;
    }
    int tot;
    const int eq_before = block_excl_scan(item, eq, s_warp, tot);
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int)my_eq;
    int64_t wpos = block_excl_scan(item, sel, s_warp, tot);
    int64_t eq_left = my_eq;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) {
            for (int c = 0; c < w; ++c)
                out[wpos++] = (int32_t)(b * R + c);
        } else if (key[j] == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left)
                out[wpos++] = (int32_t)(b * R + c);
        }
    }
}

void block_topk_wide_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks,
                            int64_t cap, int32_t* __restrict__ ids,
                            int (*hist)[256], int* s_gt, int* s_eq, int& s_digit, int& s_above,
                            sycl::nd_item<1> item) {
    auto sg = item.get_sub_group();
    const int64_t qi = item.get_group(0);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = item.get_local_id(0), lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t)j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int)(n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        item.barrier(sycl::access::fence_space::local_space);
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = t; b < nb; b += TK_T) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) {
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(hist[warp][(k >> shift) & 255])
                    .fetch_add(w);
            }
        }
        item.barrier(sycl::access::fence_space::local_space);
        if (t < 256) {
            int sum = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) sum += hist[w2][t];
            hist[0][t] = sum;
        }
        item.barrier(sycl::access::fence_space::local_space);
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[0][d] >= width) break;
                cum += hist[0][d];
            }
            s_digit = d;
            s_above = cum;
        }
        item.barrier(sycl::access::fence_space::local_space);
        prefix |= (uint32_t)s_digit << shift;
        above = s_above;
        item.barrier(sycl::access::fence_space::local_space);
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int)(width - above);
    const int64_t w0 = (int64_t)warp * 32 * per;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < nb && b < w0 + 32 * per; b += 32) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    gt = sycl::reduce_over_group(sg, gt, sycl::plus<int>());
    eq = sycl::reduce_over_group(sg, eq, sycl::plus<int>());
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    item.barrier(sycl::access::fence_space::local_space);
    if (t == 0) {
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < TK_T / 32; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    item.barrier(sycl::access::fence_space::local_space);
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int64_t r0 = w0; r0 < nb && r0 < w0 + 32 * per; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < nb ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (!sycl::any_of_group(sg, (my_gt | my_eq) != 0)) continue;
        int pe = my_eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = sycl::shift_group_right(sg, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = sycl::shift_group_right(sg, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t)(b * R + c);
        run_eq += sycl::select_from_group(sg, pe, 31);
        run_sel += sycl::select_from_group(sg, ps, 31);
    }
}

template <int NQ>
void launch_scores_rows(sycl::queue* q_ptr, const float* pooled, const float* dead, const float* q_idx,
                        const int32_t* steps, int nq, int64_t max_blocks, float* scores) {
    q_ptr->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<int64_t, 1> s_nkv_acc(sycl::range<1>(NQ), cgh);
        sycl::local_accessor<int64_t, 1> s_nbid_acc(sycl::range<1>(NQ), cgh);
        cgh.parallel_for(sycl::nd_range<1>(256 * SCORE_WARPS * 32, SCORE_WARPS * 32),
                         [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                             block_scores_rows_kernel<NQ>(
                                 pooled, dead, q_idx, steps, nq, max_blocks, scores,
                                 s_nkv_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                                 s_nbid_acc.get_multi_ptr<sycl::access::decorated::no>().get(), item);
                         });
    });
}

}  // namespace

bool qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return true;
    if (nq > 4 || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    static sycl::queue default_queue{sycl::property::queue::in_order()};
    sycl::queue* q_ptr = stream ? static_cast<sycl::queue*>(stream) : &get_default_queue();
    const int n = (int)nq;
    if (n == 1) launch_scores_rows<1>(q_ptr, pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 2) launch_scores_rows<2>(q_ptr, pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 3) launch_scores_rows<3>(q_ptr, pooled, dead, q_idx, steps, n, max_blocks, scores);
    else launch_scores_rows<4>(q_ptr, pooled, dead, q_idx, steps, n, max_blocks, scores);
    return true;
}

void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > MQ || rows.n != nq) {
        std::fprintf(stderr, "qsa_block_scores_rows: unsupported geometry\n");
        std::exit(1);
    }
    static const bool early = [] {
        const char* v = std::getenv("STRATA_QSA_EARLY_EXIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool early_exit = early;
    static sycl::queue default_queue{sycl::property::queue::in_order()};
    sycl::queue* q_ptr = stream ? static_cast<sycl::queue*>(stream) : &get_default_queue();
    q_ptr->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> qs_acc(sycl::range<1>(MQ * IDX_HEADS * IDX_DIM), cgh);
        sycl::local_accessor<int64_t, 1> s_nkv_acc(sycl::range<1>(MQ), cgh);
        sycl::local_accessor<int64_t, 1> s_nbid_acc(sycl::range<1>(MQ), cgh);

        cgh.parallel_for(sycl::nd_range<1>(256 * SCORE_WARPS * 32, SCORE_WARPS * 32),
                         [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                             block_scores_multi_kernel(
                                 nullptr, nullptr, q_idx, steps, (int)nq, max_blocks, scores, early_exit,
                                 qs_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                                 s_nkv_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                                 s_nbid_acc.get_multi_ptr<sycl::access::decorated::no>().get(), item, rows);
                         });
    });
}

bool qsa_block_scores_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                            void* stream) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) {
        std::fprintf(stderr, "qsa_block_scores_slots: unsupported indexer geometry\n");
        std::exit(1);
    }
    static const bool multi = [] {
        const char* v = std::getenv("STRATA_SCORES_MULTI");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (nq > MQ || !multi) return false;
    ScoreSlotKeys keys{};
    for (int64_t z = 0; z < nq; ++z) {
        keys.pooled[z] = pooled[z];
        keys.dead[z] = dead[z];
    }
    static const bool early = [] {
        const char* v = std::getenv("STRATA_QSA_EARLY_EXIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool early_exit = early;
    static sycl::queue default_queue{sycl::property::queue::in_order()};
    sycl::queue* q_ptr = stream ? static_cast<sycl::queue*>(stream) : &get_default_queue();
    q_ptr->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> qs_acc(sycl::range<1>(MQ * IDX_HEADS * IDX_DIM), cgh);
        sycl::local_accessor<int64_t, 1> s_nkv_acc(sycl::range<1>(MQ), cgh);
        sycl::local_accessor<int64_t, 1> s_nbid_acc(sycl::range<1>(MQ), cgh);

        cgh.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)nq, 256 * SCORE_WARPS * 32),
                                           sycl::range<2>(1, SCORE_WARPS * 32)),
                         [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(32)]] {
                             block_scores_slots_kernel(
                                 keys, q_idx, steps, max_blocks, scores, early_exit,
                                 qs_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                                 s_nkv_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                                 s_nbid_acc.get_multi_ptr<sycl::access::decorated::no>().get(), item);
                         });
    });
    return true;
}

void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535) {
        std::fprintf(stderr, "qsa_block_scores: unsupported indexer geometry\n");
        std::exit(1);
    }
    static sycl::queue default_queue{sycl::property::queue::in_order()};
    sycl::queue* q_ptr = stream ? static_cast<sycl::queue*>(stream) : &get_default_queue();

    const char* multi_v = std::getenv("STRATA_SCORES_MULTI");
    const bool multi = (multi_v == nullptr || std::atoi(multi_v) != 0);
    const char* early_v = std::getenv("STRATA_QSA_EARLY_EXIT");
    const bool early_exit = (early_v == nullptr || std::atoi(early_v) != 0);
    if (multi && nq <= MQ && active_blocks <= 0) {
        const char* rows_env_v = std::getenv("STRATA_QSA_ROWS");
        const bool rows_env = (rows_env_v != nullptr && rows_env_v[0] == '1' && rows_env_v[1] == '\0');
        if (rows_env && qsa_block_scores_rows(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream)) return;
        q_ptr->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> qs_acc(sycl::range<1>(MQ * IDX_HEADS * IDX_DIM), cgh);
            sycl::local_accessor<int64_t, 1> s_nkv_acc(sycl::range<1>(MQ), cgh);
            sycl::local_accessor<int64_t, 1> s_nbid_acc(sycl::range<1>(MQ), cgh);

            cgh.parallel_for(sycl::nd_range<1>(256 * SCORE_WARPS * 32, SCORE_WARPS * 32),
                             [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                                 block_scores_multi_kernel(
                                     pooled, dead, q_idx, steps, (int)nq, max_blocks, scores, early_exit,
                                     qs_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                                     s_nkv_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                                     s_nbid_acc.get_multi_ptr<sycl::access::decorated::no>().get(), item);
                             });
        });
        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const unsigned grid_x = (unsigned)((reach + SCORE_WARPS - 1) / SCORE_WARPS);

    q_ptr->parallel_for(
        sycl::nd_range<2>(sycl::range<2>(nq, grid_x * SCORE_WARPS * 32), sycl::range<2>(1, SCORE_WARPS * 32)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(32)]] {
            block_scores_kernel(pooled, dead, q_idx, steps, max_blocks, scores, item);
        });
}

struct PerDeviceScratch {
    void* ptr = nullptr;
    size_t bytes = 0;
    int64_t cap_blocks = 0;
    int64_t cap_q = 0;
    const float* last_pooled = nullptr;
    int64_t last_key_blocks = 0;
    int64_t last_max_q = 0;
};
static std::mutex g_scratch_mu;
static std::unordered_map<sycl::device, PerDeviceScratch> g_scratch_cache;

void qsa_block_scores_reduce(const float* S, int64_t ld, int64_t b0, int64_t nb, const float* dead, const float* q_idx,
                             const int32_t* steps, int64_t nq, int64_t max_blocks, float* scores, void* stream) {
    if (nq <= 0 || nb <= 0) return;
    sycl::queue* q_ptr = stream ? static_cast<sycl::queue*>(stream) : &get_default_queue();
    q_ptr->parallel_for(sycl::range<2>((size_t) nq, (size_t) nb), [=](sycl::id<2> it) {
        const int64_t qi = (int64_t) it[0], b = b0 + (int64_t) it[1];
        const int64_t n_kv = steps[qi * kStepCount + kStepNKv], n_bid = steps[qi * kStepCount + kStepNBid];
        if (b > n_bid || b >= max_blocks) return;
        float score = 0.0f;
        if (b == n_bid) {
            for (int h = 0; h < IDX_HEADS; ++h) {
                float d = 0.0f;
                for (int i = 0; i < IDX_DIM; ++i) d += dead[i] * q_idx[(qi * IDX_HEADS + h) * IDX_DIM + i];
                score += d > 0.0f ? d : 0.0f;
            }
            if (n_kv % R != 0) score += 1e9f;
        } else {
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float d = S[(size_t) (qi * IDX_HEADS + h) * (size_t) ld + (size_t) (b - b0)];
                score += d > 0.0f ? d : 0.0f;
            }
        }
        scores[(size_t) qi * (size_t) max_blocks + (size_t) b] = score;
    });
}

bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    if (!qsa_select_xmx_supported(stream)) return false;

    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    if (reach <= 0) return false;

    sycl::queue* q_ptr = stream ? static_cast<sycl::queue*>(stream) : &get_default_queue();
    const sycl::device dev = q_ptr->get_device();

    std::lock_guard<std::mutex> lock(g_scratch_mu);
    PerDeviceScratch& entry = g_scratch_cache[dev];

    int64_t alloc_blocks = reach;
    if (max_blocks > 0 && max_blocks <= 131072) {
        alloc_blocks = std::max(alloc_blocks, max_blocks);
    } else {
        alloc_blocks = (alloc_blocks + 4095) / 4096 * 4096;
    }
    int64_t alloc_q = std::max(nq, (int64_t) 256);

    bool realloc = false;
    const uint64_t needed_bytes = qsa_select_xmx_bytes(alloc_blocks, alloc_q);
    if (!entry.ptr || entry.cap_blocks < reach || entry.cap_q < nq || entry.bytes < needed_bytes) {
        if (entry.ptr) {
            q_ptr->wait();  // ensure in-flight qsa_block_scores_xmx kernels finish before freeing USM scratch
            try { sycl::free(entry.ptr, *q_ptr); } catch (...) {}
            entry.ptr = nullptr;
            entry.bytes = 0;
        }
        try {
            entry.ptr = sycl::malloc_device(needed_bytes, *q_ptr);
        } catch (...) {
            entry.ptr = nullptr;
        }
        if (!entry.ptr) return false;
        entry.bytes = needed_bytes;
        entry.cap_blocks = alloc_blocks;
        entry.cap_q = alloc_q;
        realloc = true;
    }

    QsaSelectXmx xs;
    xs.scratch = entry.ptr;
    xs.key_blocks = reach;
    xs.max_q = entry.cap_q;

    const bool need_split = realloc || (pooled != entry.last_pooled) || (reach != entry.last_key_blocks) || (entry.cap_q != entry.last_max_q);
    if (need_split) {
        if (!qsa_select_xmx_keys(xs, pooled, s, stream)) return false;
        entry.last_pooled = pooled;
        entry.last_key_blocks = reach;
        entry.last_max_q = entry.cap_q;
    }

    return qsa_block_scores_xmx(xs, dead, q_idx, steps, nq, max_blocks, reach, scores, stream);
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    static sycl::queue default_queue{sycl::property::queue::in_order()};
    sycl::queue* q_ptr = stream ? static_cast<sycl::queue*>(stream) : &get_default_queue();

    q_ptr->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<int, 1> hist_acc(sycl::range<1>(256), cgh);
        sycl::local_accessor<int, 1> s_a_acc(sycl::range<1>(TOPK_T), cgh);
        sycl::local_accessor<int, 1> s_b_acc(sycl::range<1>(TOPK_T), cgh);
        sycl::local_accessor<int, 0> s_digit_acc(cgh);
        sycl::local_accessor<int, 0> s_above_acc(cgh);

        cgh.parallel_for(sycl::nd_range<1>(nq * TOPK_T, TOPK_T), [=](sycl::nd_item<1> item) {
            block_topk_kernel(
                scores, steps, max_blocks, cap, ids, hist_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                s_a_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                s_b_acc.get_multi_ptr<sycl::access::decorated::no>().get(), s_digit_acc, s_above_acc, item);
        });
    });
}

bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream) {
    (void)scores;
    (void)steps;
    (void)nq;
    (void)max_blocks;
    (void)cap;
    (void)s;
    (void)ids;
    (void)stream;
    return false;
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    static const bool old = std::getenv("STRATA_TOPK_OLD") != nullptr;
    if (nq <= 0) return;
#if !defined(__HIPCC__)
    static const bool cluster = [] {
        const char* v = std::getenv("STRATA_QSA_CLUSTER");
        return !v || std::atoi(v) != 0;
    }();
    if (cluster && !old && nq <= 16 && qsa_block_topk_cluster(scores, steps, nq, max_blocks, cap, s, ids, stream))
        return;
#endif
    const bool counted = active_blocks > 0;
    const int64_t reach = counted && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t fit = (int64_t)TK_T * TK_PER;
    if (old) {
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    sycl::queue* q_ptr = stream ? static_cast<sycl::queue*>(stream) : &get_default_queue();

    // Prefill (counted == true) with large block*query work can thrash L2 / GRF in block_topk_reg_kernel<33>;
    // route counted dispatches with reach * nq >= STRATA_QSA_TOPK_WIDE_MIN (default 7168) to block_topk_wide_kernel.
    // STRATA_QSA_TOPK_PREFILL_WIDE=0 disables the guard; =1 forces wide for all counted calls.
    const char* prefill_wide_env = std::getenv("STRATA_QSA_TOPK_PREFILL_WIDE");
    const char* wide_min_env = std::getenv("STRATA_QSA_TOPK_WIDE_MIN");
    bool prefill_wide = false;
    if (counted) {
        if (prefill_wide_env != nullptr && prefill_wide_env[0] == '0') {
            prefill_wide = false;
        } else if (prefill_wide_env != nullptr && prefill_wide_env[0] == '1') {
            prefill_wide = true;
        } else {
            const int64_t wide_min = (wide_min_env != nullptr && wide_min_env[0] != '\0')
                                         ? std::atoll(wide_min_env)
                                         : (int64_t)7168;
            if (wide_min >= 0) {
                prefill_wide = (wide_min == 0) || (reach > 0 && reach >= (wide_min + nq - 1) / nq);
            }
        }
    }

    if (reach > fit || prefill_wide) {
        q_ptr->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<int[TK_T / 32][256], 0> hist_acc(cgh);
            sycl::local_accessor<int, 1> s_gt_acc(sycl::range<1>(TK_T / 32), cgh);
            sycl::local_accessor<int, 1> s_eq_acc(sycl::range<1>(TK_T / 32), cgh);
            sycl::local_accessor<int, 0> s_digit_acc(cgh);
            sycl::local_accessor<int, 0> s_above_acc(cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(nq * TK_T, TK_T), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                    block_topk_wide_kernel(scores, steps, max_blocks, cap, ids, hist_acc,
                                           s_gt_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                                           s_eq_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                                           s_digit_acc, s_above_acc, item);
                });
        });
    } else {
        q_ptr->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<int[TK_T / 32][256], 0> hist_acc(cgh);
            sycl::local_accessor<int, 1> s_warp_acc(sycl::range<1>(33), cgh);
            sycl::local_accessor<int, 0> s_digit_acc(cgh);
            sycl::local_accessor<int, 0> s_above_acc(cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(nq * TK_T, TK_T), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                    block_topk_reg_kernel<TK_PER>(scores, steps, max_blocks, cap, ids, hist_acc,
                                                  s_warp_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                                                  s_digit_acc, s_above_acc, item);
                });
        });
    }
}

// =========================================================================
// STRATA_SELECT_LONG: Multi-Workgroup Top-K & DX Decode Scorer
// =========================================================================

constexpr int DX_NB = 32;                   // blocks per tile: one per lane
constexpr int DX_T = 32 * IDX_HEADS;        // 128 threads: warp h: indexer head h
constexpr int DX_KS = IDX_DIM + 4;          // key row in shared memory (132 floats)

inline int dx_lane(int j) {
    static constexpr uint8_t lut[32] = {
        0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30,
        1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31
    };
    return lut[j & 31];
}

template <int NQ>
void block_scores_dx_kernel(const float* __restrict__ pooled,
                            const float* __restrict__ q_idx,
                            const int32_t* __restrict__ steps, int64_t max_blocks,
                            float* __restrict__ out,
                            float* dx_smem, int64_t* s_nbid,
                            const sycl::nd_item<1>& item) {
    float* Ks = dx_smem;
    float* Qs = Ks + DX_NB * DX_KS;
    float* Ds = Qs + NQ * IDX_HEADS * IDX_DIM;
    const int t = item.get_local_id(0);
    const int lane = t & 31;
    const int h = t >> 5;
    if (t < NQ) s_nbid[t] = steps[t * kStepCount + kStepNBid];
    item.barrier(sycl::access::fence_space::local_space);
    int64_t top = 0;
#pragma unroll
    for (int q = 0; q < NQ; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if (top > max_blocks) top = max_blocks;
    if ((int64_t)item.get_group(0) * DX_NB >= top) return;
    for (int i = t; i < NQ * IDX_HEADS * IDX_DIM / 4; i += DX_T)
        reinterpret_cast<sycl::float4*>(Qs)[i] = reinterpret_cast<const sycl::float4*>(q_idx)[i];
    const float* krow = Ks + lane * DX_KS;
    constexpr int PF = DX_NB * (IDX_DIM / 4) / DX_T;
    sycl::float4 pre[PF];
    const int64_t stride = (int64_t)item.get_group_range(0) * DX_NB;
    auto fetch = [&](int64_t tb) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int idx = t + i * DX_T, row = idx / (IDX_DIM / 4), c4 = idx % (IDX_DIM / 4);
            pre[i] = tb + row < top ? reinterpret_cast<const sycl::float4*>(pooled + (tb + row) * IDX_DIM)[c4]
                                    : sycl::float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    fetch((int64_t)item.get_group(0) * DX_NB);
    for (int64_t b0 = (int64_t)item.get_group(0) * DX_NB; b0 < top; b0 += stride) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int idx = t + i * DX_T, row = idx / (IDX_DIM / 4), c4 = idx % (IDX_DIM / 4);
            reinterpret_cast<sycl::float4*>(Ks + row * DX_KS + c4 * 4)[0] = pre[i];
        }
        item.barrier(sycl::access::fence_space::local_space);
        if (b0 + stride < top) fetch(b0 + stride);
        float half0[NQ], half1[NQ];
#pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            float l0[NQ], l1[NQ], l2[NQ];
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const int L = dx_lane(8 * c + jj);
                const sycl::float4 k4 = *reinterpret_cast<const sycl::float4*>(krow + L * 4);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const sycl::float4 q4 = *reinterpret_cast<const sycl::float4*>(Qs + (q * IDX_HEADS + h) * IDX_DIM + L * 4);
                    const float d = k4.x() * q4.x() + k4.y() * q4.y() + k4.z() * q4.z() + k4.w() * q4.w();
                    if (jj == 0 || jj == 2 || jj == 4 || jj == 6) l0[q] = d;
                    else if (jj == 1 || jj == 5) l1[q] = l0[q] + d;
                    else if (jj == 3) l2[q] = l1[q] + (l0[q] + d);
                    else {
                        const float oct = l2[q] + (l1[q] + (l0[q] + d));
                        if (c == 0) half0[q] = oct;
                        else if (c == 1) half0[q] = half0[q] + oct;
                        else if (c == 2) half1[q] = oct;
                        else half1[q] = half1[q] + oct;
                    }
                }
            }
        }
#pragma unroll
        for (int q = 0; q < NQ; ++q) Ds[(q * IDX_HEADS + h) * DX_NB + lane] = half0[q] + half1[q];
        item.barrier(sycl::access::fence_space::local_space);
        for (int q = h; q < NQ; q += IDX_HEADS) {
            const int64_t b = b0 + lane;
            if (b >= s_nbid[q]) continue;
            float score = 0.0f;
#pragma unroll
            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                const float d = Ds[(q * IDX_HEADS + hh) * DX_NB + lane];
                score += d > 0.0f ? d : 0.0f;
            }
            out[q * max_blocks + b] = score;
        }
    }
}

void block_scores_tail_kernel(const float* __restrict__ dead, const float* __restrict__ q_idx,
                              const int32_t* __restrict__ steps, int64_t max_blocks, float* __restrict__ out,
                              const sycl::nd_item<1>& item) {
    const int64_t qi = item.get_group(0);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = item.get_local_id(0) & 31;
    auto sg = item.get_sub_group();
    const sycl::float4 k4 = *reinterpret_cast<const sycl::float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const sycl::float4 q4 = *reinterpret_cast<const sycl::float4*>(q + h * IDX_DIM);
        float d = k4.x() * q4.x() + k4.y() * q4.y() + k4.z() * q4.z() + k4.w() * q4.w();
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += sycl::permute_group_by_xor(sg, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}

template <int NQ>
void scores_dx_launch(const float* pooled, const float* q_idx, const int32_t* steps, int64_t max_blocks,
                      float* scores, sycl::queue* q) {
    const size_t smem_floats = (size_t)(DX_NB * DX_KS + NQ * IDX_HEADS * IDX_DIM + NQ * IDX_HEADS * DX_NB);
    const int64_t tiles = (max_blocks + DX_NB - 1) / DX_NB;
    uint32_t cu_count = q->get_device().get_info<sycl::info::device::max_compute_units>();
    int64_t want = (int64_t)cu_count * 2;
    if (want < 1) want = 1;
    const size_t grid = (size_t)(want < tiles ? want : tiles);
    if (grid == 0) return;

    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem_acc(sycl::range<1>(smem_floats), cgh);
        sycl::local_accessor<int64_t, 1> nbid_acc(sycl::range<1>(NQ), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(grid * DX_T, DX_T),
            [=](sycl::nd_item<1> item) {
                block_scores_dx_kernel<NQ>(
                    pooled, q_idx, steps, max_blocks, scores,
                    smem_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                    nbid_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                    item);
            });
    });
}

bool scores_multi_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_SCORES_MULTI"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}

bool scores_dx_mode() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_SCORES_DX");
        return v == nullptr || *v == '\0' ? -1 : std::atoi(v);
    }();
    if (env >= 0) return env != 0;
    return true;
}

bool qsa_block_scores_dx(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                         int64_t nq, int64_t max_blocks, float* scores, void* stream) {
    if (nq < 1 || nq > MQ || !scores_dx_mode()) return false;
    static sycl::queue default_queue{sycl::property::queue::in_order()};
    sycl::queue* q = stream ? static_cast<sycl::queue*>(stream) : &default_queue;

    STRATA_SYCL_RECORD_SHAPE(strata::sycl_tuning::KernelType::QSA_SELECT_LONG, max_blocks, nq, 0, 0, 0);
    auto& reg = strata::sycl_tuning::SyclTuningRegistry::instance();
    reg.try_auto_load(q->get_device());
    const uint64_t key = strata::sycl_tuning::make_kernel_key(
        strata::sycl_tuning::KernelType::QSA_SELECT_LONG, max_blocks, nq, 0, 0, 0);
    const auto tuned = reg.get_or_fallback(key, {128, 0, 0, strata::sycl_tuning::CachePolicy::CachedL1L3});
    (void)tuned;

    switch (nq) {
        case 1: scores_dx_launch<1>(pooled, q_idx, steps, max_blocks, scores, q); break;
        case 2: scores_dx_launch<2>(pooled, q_idx, steps, max_blocks, scores, q); break;
        case 3: scores_dx_launch<3>(pooled, q_idx, steps, max_blocks, scores, q); break;
        case 4: scores_dx_launch<4>(pooled, q_idx, steps, max_blocks, scores, q); break;
        case 5: scores_dx_launch<5>(pooled, q_idx, steps, max_blocks, scores, q); break;
        case 6: scores_dx_launch<6>(pooled, q_idx, steps, max_blocks, scores, q); break;
        case 7: scores_dx_launch<7>(pooled, q_idx, steps, max_blocks, scores, q); break;
        default: scores_dx_launch<8>(pooled, q_idx, steps, max_blocks, scores, q); break;
    }

    q->parallel_for(
        sycl::nd_range<1>(nq * 32, 32),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
            block_scores_tail_kernel(dead, q_idx, steps, max_blocks, scores, item);
        });
    return true;
}

constexpr int MT_T = 256;                   // threads per CTA
constexpr int MT_W = MT_T / 32;             // 8 warps
constexpr int MT_U = 4;                     // rows of loads in flight per warp
constexpr int MT_NMAX = 32;                 // CTAs per query, at most
constexpr int MT_MAXQ = 16;                 // more queries per call fill the GPU with one CTA each already
constexpr int MT_ACC = MT_NMAX * 256, MT_STATE = MT_ACC + 3 * 256, MT_CNT = MT_STATE + 16;
constexpr int MT_Q_INTS = MT_CNT + 2 * MT_NMAX * MT_W + 64;

struct MtQuery {
    int64_t n_kv, n_bid, width, lo, hi, row0;
    int rpw, wtail;
    bool all;
};

inline MtQuery mt_query(const int32_t* __restrict__ steps, int group_x, int group_y, int grid_x, int tid) {
    const int32_t* st = steps + (int64_t)group_y * kStepCount;
    MtQuery m;
    m.n_kv = st[kStepNKv];
    m.n_bid = st[kStepNBid];
    m.width = st[kStepWidth];
    m.all = m.n_kv <= m.width;
    m.wtail = (int)(m.n_kv - m.n_bid * R);
    const int64_t nbe = m.n_bid + (m.wtail > 0 ? 1 : 0);
    const int64_t per = (nbe + grid_x - 1) / grid_x;
    m.lo = (int64_t)group_x * per < nbe ? (int64_t)group_x * per : nbe;
    m.hi = m.lo + per < nbe ? m.lo + per : nbe;
    m.rpw = (int)(((m.hi - m.lo + 31) / 32 + MT_W - 1) / MT_W);
    m.row0 = m.lo + (int64_t)(tid >> 5) * m.rpw * 32;
    return m;
}

inline void mt_load(const MtQuery& m, const float* __restrict__ sc, int j0, uint32_t (&key)[MT_U], int lane) {
#pragma unroll
    for (int u = 0; u < MT_U; ++u) {
        const int64_t b = m.row0 + 32 * (j0 + u) + lane;
        key[u] = (j0 + u < m.rpw && b < m.hi) ? order_key(sc[b]) : 0u;
    }
}

inline void mt_choose(int v, int64_t width, int shift, uint32_t& prefix, int& above, int* s_ex, int* s_i,
                      const sycl::nd_item<1>& item) {
    const int t = item.get_local_id(0);
    if (t == 0) *s_i = 255;
    item.barrier(sycl::access::fence_space::local_space);
    const int incl = sycl::inclusive_scan_over_group(item.get_group(), v, sycl::plus<int>());
    s_ex[t] = incl - v;
    const int64_t need = width - above;
    if (t < 255 && incl >= need && incl - v < need) *s_i = t;
    item.barrier(sycl::access::fence_space::local_space);
    const int i = *s_i;
    prefix |= (uint32_t)(255 - i) << shift;
    above += s_ex[i];
    item.barrier(sycl::access::fence_space::local_space);
}

template <int PASS>
void block_topk_multi_hist_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps,
                                  int64_t max_blocks, int32_t* __restrict__ scratch,
                                  int (*h)[256], int* s_ex, int* s_i,
                                  int group_x, int group_y, int grid_x,
                                  const sycl::nd_item<1>& item) {
    const int t = item.get_local_id(0), lane = t & 31, warp = t >> 5;
    const MtQuery m = mt_query(steps, group_x, group_y, grid_x, t);
    if (m.all) return;
    const float* sc = scores + (int64_t)group_y * max_blocks;
    uint32_t key[MT_U];
    mt_load(m, sc, 0, key, lane);
    for (int i = t; i < MT_W * 256; i += MT_T) (&h[0][0])[i] = 0;
    int32_t* qs = scratch + (int64_t)group_y * MT_Q_INTS;
    uint32_t prefix = 0;
    int above = 0;
    if (PASS == 0) {
        if (group_x == 0) {
            for (int i = t; i < 3 * 256; i += MT_T) qs[MT_ACC + i] = 0;
        }
    } else {
        int v = 0;
        if (PASS == 1) {
            for (int r = 0; r < grid_x; ++r) v += qs[r * 256 + 255 - t];
        } else {
            prefix = (uint32_t)qs[MT_STATE + 2 * (PASS - 1)];
            above = qs[MT_STATE + 2 * (PASS - 1) + 1];
            v = qs[MT_ACC + (PASS - 2) * 256 + 255 - t];
        }
        mt_choose(v, m.width, 32 - 8 * PASS, prefix, above, s_ex, s_i, item);
        if (group_x == 0 && t == 0) {
            qs[MT_STATE + 2 * PASS] = (int)prefix;
            qs[MT_STATE + 2 * PASS + 1] = above;
        }
    }
    item.barrier(sycl::access::fence_space::local_space);
    const int shift = 24 - 8 * PASS;
    const uint32_t hmask = PASS == 0 ? 0u : (0xffffffffu << (shift + 8));
    for (int j0 = 0; j0 < m.rpw; j0 += MT_U) {
        if (j0 > 0) mt_load(m, sc, j0, key, lane);
#pragma unroll
        for (int u = 0; u < MT_U; ++u) {
            if (j0 + u >= m.rpw) break;
            const int64_t b = m.row0 + 32 * (j0 + u) + lane;
            const int bin = (b < m.hi && (key[u] & hmask) == prefix) ? (int)((key[u] >> shift) & 255) : -1;
            if (bin >= 0) {
                const int add_val = (b == m.n_bid) ? m.wtail : R;
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(h[warp][bin]).fetch_add(add_val);
            }
        }
    }
    item.barrier(sycl::access::fence_space::local_space);
    int sum = 0;
#pragma unroll
    for (int w = 0; w < MT_W; ++w) sum += h[w][t];
    if (PASS == 0) qs[group_x * 256 + t] = sum;
    else if (sum != 0) {
        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(qs[MT_ACC + (PASS - 1) * 256 + t]).fetch_add(sum);
    }
}

void block_topk_multi_count_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps,
                                   int64_t max_blocks, int32_t* __restrict__ scratch,
                                   int* s_ex, int* s_i,
                                   int group_x, int group_y, int grid_x,
                                   const sycl::nd_item<1>& item) {
    const int t = item.get_local_id(0), lane = t & 31, warp = t >> 5;
    auto sg = item.get_sub_group();
    const MtQuery m = mt_query(steps, group_x, group_y, grid_x, t);
    if (m.all) return;
    const float* sc = scores + (int64_t)group_y * max_blocks;
    uint32_t key[MT_U];
    mt_load(m, sc, 0, key, lane);
    int32_t* qs = scratch + (int64_t)group_y * MT_Q_INTS;
    uint32_t prefix = (uint32_t)qs[MT_STATE + 6];
    int above = qs[MT_STATE + 7];
    mt_choose(qs[MT_ACC + 2 * 256 + 255 - t], m.width, 0, prefix, above, s_ex, s_i, item);
    if (group_x == 0 && t == 0) {
        qs[MT_STATE + 8] = (int)prefix;
        qs[MT_STATE + 9] = above;
    }
    const uint32_t thr = prefix;
    int gt = 0, eq = 0;
    for (int j0 = 0; j0 < m.rpw; j0 += MT_U) {
        if (j0 > 0) mt_load(m, sc, j0, key, lane);
#pragma unroll
        for (int u = 0; u < MT_U; ++u) {
            const int64_t b = m.row0 + 32 * (j0 + u) + lane;
            if (j0 + u >= m.rpw || b >= m.hi) continue;
            const int w = (b == m.n_bid) ? m.wtail : R;
            if (key[u] > thr) gt += w;
            else if (key[u] == thr) eq += w;
        }
    }
    gt = sycl::reduce_over_group(sg, gt, sycl::plus<int>());
    eq = sycl::reduce_over_group(sg, eq, sycl::plus<int>());
    if (lane == 0) {
        qs[MT_CNT + 2 * (group_x * MT_W + warp)] = gt;
        qs[MT_CNT + 2 * (group_x * MT_W + warp) + 1] = eq;
    }
}

void block_topk_multi_emit_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps,
                                  int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ scratch,
                                  uint64_t* s_w,
                                  int group_x, int group_y, int grid_x,
                                  const sycl::nd_item<1>& item) {
    const int t = item.get_local_id(0), lane = t & 31, warp = t >> 5;
    auto sg = item.get_sub_group();
    const MtQuery m = mt_query(steps, group_x, group_y, grid_x, t);
    int32_t* out = ids + (int64_t)group_y * cap;
    if (m.all) {
        for (int64_t j = (int64_t)group_x * MT_T + t; j < m.n_kv; j += (int64_t)grid_x * MT_T) out[j] = (int32_t)j;
        return;
    }
    const float* sc = scores + (int64_t)group_y * max_blocks;
    uint32_t key[MT_U];
    mt_load(m, sc, 0, key, lane);
    const int32_t* qs = scratch + (int64_t)group_y * MT_Q_INTS;
    const uint32_t thr = (uint32_t)qs[MT_STATE + 8];
    const int eq_budget = (int)(m.width - qs[MT_STATE + 9]);
    uint64_t c = 0;
    if (t < group_x * MT_W)
        c = (uint64_t)(uint32_t)qs[MT_CNT + 2 * t] | ((uint64_t)(uint32_t)qs[MT_CNT + 2 * t + 1] << 32);
    c = sycl::reduce_over_group(sg, c, sycl::plus<uint64_t>());
    if (lane == 0) s_w[warp] = c;
    item.barrier(sycl::access::fence_space::local_space);
    uint64_t before = 0;
    for (int w = 0; w < MT_W; ++w) before += s_w[w];
    for (int w = 0; w < warp; ++w) {
        const int i = group_x * MT_W + w;
        before += (uint64_t)(uint32_t)qs[MT_CNT + 2 * i] |
                  ((uint64_t)(uint32_t)qs[MT_CNT + 2 * i + 1] << 32);
    }
    const int gt_before = (int)(before & 0xffffffffu), eq_before = (int)(before >> 32);
    int run_sel = gt_before + (eq_before < eq_budget ? eq_before : eq_budget), run_eq = eq_before;
    for (int j0 = 0; j0 < m.rpw; j0 += MT_U) {
        if (j0 > 0) mt_load(m, sc, j0, key, lane);
#pragma unroll
        for (int u = 0; u < MT_U; ++u) {
            if (j0 + u >= m.rpw) break;
            const int64_t b = m.row0 + 32 * (j0 + u) + lane;
            const int w = b < m.hi ? (b == m.n_bid ? m.wtail : R) : 0;
            const uint32_t k = key[u];
            const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
            if (!sycl::any_of_group(sg, (my_gt | my_eq) != 0)) continue;
            int pe = my_eq;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = sycl::shift_group_right(sg, pe, o);
                if (lane >= o) pe += y;
            }
            const int left = eq_budget - (run_eq + pe - my_eq);
            const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
            const int my_sel = my_gt + take;
            int ps = my_sel;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = sycl::shift_group_right(sg, ps, o);
                if (lane >= o) ps += y;
            }
            int32_t* dst = out + run_sel + ps - my_sel;
            for (int cc = 0; cc < my_sel; ++cc) dst[cc] = (int32_t)(b * R + cc);
            run_eq += sycl::select_from_group(sg, pe, 31);
            run_sel += sycl::select_from_group(sg, ps, 31);
        }
    }
}

int topk_multi_mode() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_TOPK_MULTI");
        return v == nullptr || *v == '\0' ? -1 : std::atoi(v);
    }();
    if (env >= 0) return env != 0 ? 1 : 0;
    return 2;
}

bool qsa_block_topk_multi(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                          int32_t* ids, void* stream, int32_t* scratch) {
    static const int n_env = [] { const char* v = std::getenv("STRATA_TOPK_MULTI_N"); return v ? std::atoi(v) : 0; }();
    int64_t n = n_env > 0 ? n_env : (max_blocks + 2047) / 2048;
    n = n < 1 ? 1 : n > MT_NMAX ? MT_NMAX : n;

    static sycl::queue default_queue{sycl::property::queue::in_order()};
    sycl::queue* q = stream ? static_cast<sycl::queue*>(stream) : &default_queue;
    const size_t total_threads = (size_t)(n * nq * MT_T);
    const int grid_x = (int)n;

    auto launch_hist = [&](auto pass_tag) {
        constexpr int PASS = decltype(pass_tag)::value;
        q->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<int[MT_W][256], 0> h_acc(cgh);
            sycl::local_accessor<int, 1> s_ex_acc(sycl::range<1>(256), cgh);
            sycl::local_accessor<int, 0> s_i_acc(cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(total_threads, MT_T),
                [=](sycl::nd_item<1> item) {
                    const int group_linear = item.get_group(0);
                    const int group_x = group_linear % grid_x;
                    const int group_y = group_linear / grid_x;
                    block_topk_multi_hist_kernel<PASS>(
                        scores, steps, max_blocks, scratch,
                        h_acc,
                        s_ex_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                        s_i_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                        group_x, group_y, grid_x, item);
                });
        });
    };

    launch_hist(std::integral_constant<int, 0>{});
    launch_hist(std::integral_constant<int, 1>{});
    launch_hist(std::integral_constant<int, 2>{});
    launch_hist(std::integral_constant<int, 3>{});

    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<int, 1> s_ex_acc(sycl::range<1>(256), cgh);
        sycl::local_accessor<int, 0> s_i_acc(cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(total_threads, MT_T),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                const int group_linear = item.get_group(0);
                const int group_x = group_linear % grid_x;
                const int group_y = group_linear / grid_x;
                block_topk_multi_count_kernel(
                    scores, steps, max_blocks, scratch,
                    s_ex_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                    s_i_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                    group_x, group_y, grid_x, item);
            });
    });

    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<uint64_t, 1> s_w_acc(sycl::range<1>(MT_W), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(total_threads, MT_T),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                const int group_linear = item.get_group(0);
                const int group_x = group_linear % grid_x;
                const int group_y = group_linear / grid_x;
                block_topk_multi_emit_kernel(
                    scores, steps, max_blocks, cap, ids, scratch,
                    s_w_acc.get_multi_ptr<sycl::access::decorated::no>().get(),
                    group_x, group_y, grid_x, item);
            });
    });

    return true;
}

int64_t qsa_topk_multi_scratch_ints(int64_t nq) {
    return (nq < MT_MAXQ ? nq : MT_MAXQ) * (int64_t)MT_Q_INTS;
}

void qsa_block_topk_long(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks, int32_t* multi_scratch) {
    static const bool old = std::getenv("STRATA_TOPK_OLD") != nullptr;
    if (nq > 0 && multi_scratch != nullptr && !old && active_blocks <= 0 && nq <= MT_MAXQ && s.idx_block == R &&
        cap >= qsa_selection_width(kTopkMaxCells, s)) {
        const int mode = topk_multi_mode();
        if ((mode == 1 || (mode == 2 && max_blocks > (int64_t)TK_T * TK_PER)) &&
            qsa_block_topk_multi(scores, steps, nq, max_blocks, cap, ids, stream, multi_scratch))
            return;
    }
    qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, stream, active_blocks);
}

void qsa_block_scores_long(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq > 0 && s.idx_dim == IDX_DIM && s.idx_n_head == IDX_HEADS && s.idx_block == R && scores_multi_on() &&
        nq <= MQ && active_blocks <= 0 &&
        qsa_block_scores_dx(pooled, dead, q_idx, steps, nq, max_blocks, scores, stream))
        return;
    qsa_block_scores(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks);
}

}  // namespace strata::kernels
