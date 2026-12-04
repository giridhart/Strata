// ink_sy_ops.h - Fused Intel Arc SYCL SG16 48-Visit Inkling2Loop Ops
// Strictly uses INK_REQD_SG16 (zero SG8 ICE on Battlemage B70 bmg_g31!).
// Supports c = 1, 4, 8, 32, 64 continuous multi-request batching + prefill + Vision bypass.
// 100% MIT clean-room implementation.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "ink_sy_common.h"

namespace ink_sycl {

constexpr int INK_D = 2304;
constexpr int INK_NH = 24;
constexpr int INK_NKV = 8;
constexpr int INK_HD = 128;
constexpr int INK_DREL = 16;
constexpr float INK_RMS_EPS = 1e-6f;

inline void k_embed_sg16(const InkTensorInfo& eti, const float* norm_w, const int* tok_ids,
                         const uint8_t* is_img, const float* img_emb, float* cur_out, int M, int V_padded) {
    const uint8_t* ew = eti.dev_ptr;
    const bool is_bf16 = (eti.fmt == FMT_BF16);
    Q().parallel_for(NR(M, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        float* sh = lmem<float, 16>(it);
        const int m = (int)it.get_group(0), tid = (int)it.get_local_id(0);
        if (is_img && is_img[m] != 0) {
            for (int d = tid; d < INK_D; d += 256) cur_out[(size_t)m * INK_D + d] = img_emb[(size_t)m * INK_D + d];
            return;
        }
        const int id = tok_ids[m];
        float ss = 0.0f;
        if (is_bf16) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(ew) + (size_t)id * INK_D;
            for (int d = tid; d < INK_D; d += 256) { float v = bf16_to_f32(row[d]); ss += v * v; }
            const float inv = sycl::rsqrt(wg_sum16(it, ss, sh) / (float)INK_D + INK_RMS_EPS);
            for (int d = tid; d < INK_D; d += 256) cur_out[(size_t)m * INK_D + d] = bf16_to_f32(row[d]) * inv * norm_w[d];
        } else {
            const float sc = reinterpret_cast<const float*>(ew)[id];
            const int8_t* row = reinterpret_cast<const int8_t*>(ew + (size_t)V_padded * 4) + (size_t)id * INK_D;
            for (int d = tid; d < INK_D; d += 256) { float v = (float)row[d] * sc; ss += v * v; }
            const float inv = sycl::rsqrt(wg_sum16(it, ss, sh) / (float)INK_D + INK_RMS_EPS);
            for (int d = tid; d < INK_D; d += 256) cur_out[(size_t)m * INK_D + d] = (float)row[d] * sc * inv * norm_w[d];
        }
    });
}

// Several work-group sums at once: the same operations as N calls of wg_sum16 (sub-group reduce, cross-sub-group sum through local memory,
// sub-group reduce), so every sum is bit for bit what wg_sum16 gives, but the barriers are shared: two for all N values instead of two each.
// sh holds N * 16 floats.
template <int N, class It, class P>
inline void wg_sum16_multi(const It& it, float (&v)[N], P sh) {
    auto sg = it.get_sub_group();
    const int w = (int)sg.get_group_linear_id();
    const int l = (int)sg.get_local_linear_id();
    const int nw = (int)sg.get_group_linear_range();
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = sycl::reduce_over_group(sg, v[i], sycl::plus<float>());
    sycl::group_barrier(it.get_group());
    if (l == 0) {
#pragma unroll
        for (int i = 0; i < N; ++i) sh[i * 16 + w] = v[i];
    }
    sycl::group_barrier(it.get_group());
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float r = (l < nw) ? (float)sh[i * 16 + l] : 0.0f;
        v[i] = sycl::reduce_over_group(sg, r, sycl::plus<float>());
    }
}

// One work-group per (token, query): the queries are independent, and every query repeats the (cheap) block norms, so the values are bit for bit
// those of the one-group-does-everything kernel; the S block norms and the S dot products are each reduced in one batch (two barriers) instead
// of one after the other.
// copy_cur (optional): the kernel also writes its current-stream input to copy_cur (the residual of the sublayer), replacing a separate d2d copy.
inline void k_attn_res_mix_sg16(const float* blocks_buf, const float* cur_buf, const float* queries, float* out_buf,
                                int n_blocks, int block_stride, int M, int n_queries, float* copy_cur = nullptr) {
    const int M_stride = M * INK_D;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(8 * 16, h);
        sycl::local_accessor<float, 1> probs(8, h);
        h.parallel_for(NR2((size_t)n_queries, (size_t)M, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), q = (int)it.get_group(1), tid = (int)it.get_local_id(1);
            const int S = n_blocks + 1;
            const float* sp[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                sp[s] = (s < n_blocks) ? (blocks_buf + (size_t)s * block_stride + (size_t)m * INK_D) : (cur_buf + (size_t)m * INK_D);
            }
            float ss[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                float a = 0.0f;
                if (s < S) for (int d = tid; d < INK_D; d += 256) a += sp[s][d] * sp[s][d];
                ss[s] = a;
            }
            wg_sum16_multi<8>(it, ss, sh);
            float inv_s[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) inv_s[s] = sycl::rsqrt(ss[s] / (float)INK_D + INK_RMS_EPS);
            sycl::group_barrier(it.get_group());   // sh is read again below
            const float inv_sqrt_d = 1.0f / 48.0f;
            const float* qv = queries + (size_t)q * INK_D;
            float dt[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                float a = 0.0f;
                if (s < S) for (int d = tid; d < INK_D; d += 256) a += sp[s][d] * qv[d];
                dt[s] = a;
            }
            wg_sum16_multi<8>(it, dt, sh);
            if (tid == 0) {
                float sc[8];
                for (int s = 0; s < S; ++s) sc[s] = dt[s] * inv_s[s] * inv_sqrt_d;
                float mx = -1e30f;
                for (int s = 0; s < S; ++s) mx = sycl::fmax(mx, sc[s]);
                float sum = 0.0f;
                for (int s = 0; s < S; ++s) { sc[s] = sycl::exp(sc[s] - mx); sum += sc[s]; }
                const float isum = 1.0f / sum;
                for (int s = 0; s < S; ++s) probs[s] = sc[s] * (isum * inv_s[s]);
            }
            sycl::group_barrier(it.get_group());
            float* dst = out_buf + (size_t)q * M_stride + (size_t)m * INK_D;
            for (int d = tid; d < INK_D; d += 256) {
                float acc = 0.0f;
                for (int s = 0; s < S; ++s) acc += probs[s] * sp[s][d];
                dst[d] = acc;
            }
            if (copy_cur != nullptr && q == 0) {
                for (int d = tid; d < INK_D; d += 256) copy_cur[(size_t)m * INK_D + d] = cur_buf[(size_t)m * INK_D + d];
            }
        });
    });
}

inline void k_ctrl_cat_rms_sg16(const float* cur_buf, const float* msg_buf, float* cat_out, int M) {
    Q().parallel_for(NR(M, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        float* sh = lmem<float, 16>(it);
        const int m = (int)it.get_group(0), tid = (int)it.get_local_id(0);
        const float* cp = cur_buf + (size_t)m * INK_D;
        const float* mp = msg_buf + (size_t)m * INK_D;
        float ssc = 0.0f, ssm = 0.0f;
        for (int d = tid; d < INK_D; d += 256) { ssc += cp[d] * cp[d]; ssm += mp[d] * mp[d]; }
        const float invc = sycl::rsqrt(wg_sum16(it, ssc, sh) / (float)INK_D + INK_RMS_EPS);
        const float invm = sycl::rsqrt(wg_sum16(it, ssm, sh) / (float)INK_D + INK_RMS_EPS);
        float* dst = cat_out + (size_t)m * (2 * INK_D);
        for (int d = tid; d < INK_D; d += 256) { dst[d] = cp[d] * invc; dst[INK_D + d] = mp[d] * invm; }
    });
}

// The loop controller's gated mix, then (when do_norm) the RMS norm. Two kernels instead of one work-group per token: the mix runs one thread per
// output channel across D/64 work-groups (same order of the 64-term dots, so the same bits), the norm is one work-group per token that adds the
// squares in exactly the order the old single kernel did (thread t takes channels t, t+256, ...; then wg_sum16), so the result is bit for bit the same.
inline void k_ctrl_apply_norm_sg16(const float* cur_buf, const float* msg_buf, const float* gate_buf,
                                   const float* w_gain, const float* w_forget, const float* norm_w,
                                   float* out_buf, int M, int do_norm) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> g_sh(64, h);
        h.parallel_for(NR2(INK_D / 64, (size_t)M, 64), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), blk = (int)it.get_group(1), tid = (int)it.get_local_id(1);
            g_sh[tid] = gate_buf[(size_t)m * 64 + tid];
            sycl::group_barrier(it.get_group());
            const int d = blk * 64 + tid;
            const float* wg = w_gain + (size_t)d * 64;
            const float* wf = w_forget + (size_t)d * 64;
            float sg = 0.0f, sf = 0.0f;
            for (int r = 0; r < 64; ++r) { sg += wg[r] * g_sh[r]; sf += wf[r] * g_sh[r]; }
            const float cp = cur_buf[(size_t)m * INK_D + d];
            const float mp = msg_buf[(size_t)m * INK_D + d];
            out_buf[(size_t)m * INK_D + d] = (1.0f - sycl::tanh(sycl::clamp(sf, -15.0f, 15.0f))) * cp
                                           + sycl::tanh(sycl::clamp(sg, -15.0f, 15.0f)) * mp;
        });
    });
    if (!do_norm) return;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(NR(M, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), tid = (int)it.get_local_id(0);
            float* dst = out_buf + (size_t)m * INK_D;
            float ss = 0.0f;
            for (int d = tid; d < INK_D; d += 256) { const float v = dst[d]; ss += v * v; }
            const float inv = sycl::rsqrt(wg_sum16(it, ss, sh) / (float)INK_D + INK_RMS_EPS);
            for (int d = tid; d < INK_D; d += 256) dst[d] = dst[d] * inv * norm_w[d];
        });
    });
}

inline void k_rms_norm_sg16(const float* x_in, const float* w, float* y_out, int D, int M) {
    Q().parallel_for(NR(M, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        float* sh = lmem<float, 16>(it);
        const int m = (int)it.get_group(0), tid = (int)it.get_local_id(0);
        const float* xp = x_in + (size_t)m * D;
        float ss = 0.0f;
        for (int d = tid; d < D; d += 256) ss += xp[d] * xp[d];
        const float inv = sycl::rsqrt(wg_sum16(it, ss, sh) / (float)D + INK_RMS_EPS);
        float* yp = y_out + (size_t)m * D;
        for (int d = tid; d < D; d += 256) yp[d] = xp[d] * inv * w[d];
    });
}

inline void k_add_sg16(const float* a, const float* b, float* out, int N) {
    Q().parallel_for(NR((N + 255) / 256, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int i = (int)it.get_global_id(0);
        if (i < N) out[i] = a[i] + b[i];
    });
}

inline void k_sconv4_multi_sg16(
    const float* x_in, const float* static_w, const float* dyn_taps, float* hist_pool,
    const int* active_slots, const int* slot_tok_off, const int* slot_tok_cnt, const int* slot_tok_idx,
    float* y_out, int n_active_slots, int C, int has_dyn,
    float* ring_out = nullptr, int save_ring = 0, int M_max = 1) {
    if (n_active_slots <= 0 || C <= 0) return;
    if (M_max > 16) {
        constexpr int TB = 64;
        const int n_tb = (M_max + TB - 1) / TB;
        Q().parallel_for(NR2((C + 255) / 256, (size_t)n_active_slots * (size_t)n_tb, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int g0 = (int)it.get_group(0);
            const int si = g0 / n_tb, tb = g0 % n_tb;
            const int c = (int)it.get_group(1) * 256 + (int)it.get_local_id(1);
            if (c >= C) return;
            const int slot = active_slots[si], off = slot_tok_off[si], cnt = slot_tok_cnt[si];
            const int k0 = tb * TB;
            if (k0 >= cnt) return;
            const int k_end = sycl::min(cnt, k0 + TB);
            float* h = hist_pool + (size_t)slot * 3 * C;
            float h0, h1, h2;
            if (tb == 0) {
                h0 = h[0 * C + c]; h1 = h[1 * C + c]; h2 = h[2 * C + c];
            } else {
                h0 = x_in[(size_t)slot_tok_idx[off + k0 - 3] * C + c];
                h1 = x_in[(size_t)slot_tok_idx[off + k0 - 2] * C + c];
                h2 = x_in[(size_t)slot_tok_idx[off + k0 - 1] * C + c];
            }
            const float* sw = static_w + (size_t)c * 4;
            const float sw0 = sw[0], sw1 = sw[1], sw2 = sw[2], sw3 = sw[3];
            const float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
            const int hd_idx = c >> 7;
            for (int k = k0; k < k_end; ++k) {
                const int m = slot_tok_idx[off + k];
                const float cur = x_in[(size_t)m * C + c];
                float acc = h0 * sw0 + h1 * sw1 + h2 * sw2 + cur * sw3;
                if (has_dyn) {
                    const float* dt = dyn_taps + ((size_t)m * 8 + hd_idx) * 4;
                    acc += cur * dt[0] + h2 * dt[1] + h1 * dt[2] + h0 * dt[3];
                }
                y_out[(size_t)m * C + c] = (cur + acc) * scale;
                h0 = h1; h1 = h2; h2 = cur;
                if (save_ring && ring_out && si == 0 && k < 16) {
                    float* rdst = ring_out + (size_t)k * 3 * C;
                    rdst[0 * C + c] = h0; rdst[1 * C + c] = h1; rdst[2 * C + c] = h2;
                }
            }
            if (tb == 0) {
                if (k_end == cnt) {
                    h[0 * C + c] = h0; h[1 * C + c] = h1; h[2 * C + c] = h2;
                } else {
                    h[0 * C + c] = x_in[(size_t)slot_tok_idx[off + cnt - 3] * C + c];
                    h[1 * C + c] = x_in[(size_t)slot_tok_idx[off + cnt - 2] * C + c];
                    h[2 * C + c] = x_in[(size_t)slot_tok_idx[off + cnt - 1] * C + c];
                }
            }
        });
        return;
    }
    Q().parallel_for(NR2((C + 255) / 256, (size_t)n_active_slots, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int si = (int)it.get_group(0);
        const int c = (int)it.get_group(1) * 256 + (int)it.get_local_id(1);
        if (c >= C) return;
        const int slot = active_slots[si], off = slot_tok_off[si], cnt = slot_tok_cnt[si];
        float* h = hist_pool + (size_t)slot * 3 * C;
        float h0 = h[0 * C + c], h1 = h[1 * C + c], h2 = h[2 * C + c];
        const float* sw = static_w + (size_t)c * 4;
        const float sw0 = sw[0], sw1 = sw[1], sw2 = sw[2], sw3 = sw[3];
        const float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
        const int hd_idx = c >> 7;
        for (int k = 0; k < cnt; ++k) {
            const int m = slot_tok_idx[off + k];
            const float cur = x_in[(size_t)m * C + c];
            float acc = h0 * sw0 + h1 * sw1 + h2 * sw2 + cur * sw3;
            if (has_dyn) {
                const float* dt = dyn_taps + ((size_t)m * 8 + hd_idx) * 4;
                acc += cur * dt[0] + h2 * dt[1] + h1 * dt[2] + h0 * dt[3];
            }
            y_out[(size_t)m * C + c] = (cur + acc) * scale;
            h0 = h1; h1 = h2; h2 = cur;
            if (save_ring && ring_out && si == 0 && k < 16) {
                float* rdst = ring_out + (size_t)k * 3 * C;
                rdst[0 * C + c] = h0; rdst[1 * C + c] = h1; rdst[2 * C + c] = h2;
            }
        }
        h[0 * C + c] = h0; h[1 * C + c] = h1; h[2 * C + c] = h2;
    });
}

inline void k_qr_clip_tau_sg16(float* q_buf, const float* q_scale, float* r_buf, const float* r_scale,
                               const int* pos_buf, int M, int is_swa) {
    Q().parallel_for(NR2(INK_NH, (size_t)M, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        float* sh = lmem<float, 16>(it);
        const int m = (int)it.get_group(0), h = (int)it.get_group(1), tid = (int)it.get_local_id(1);
        const float r_pos = (float)(pos_buf[m] + 1) * (1.0f / 8192.0f);
        const float tau = is_swa ? 1.0f : (1.0f + 0.1f * sycl::log(sycl::fmax(1.0f, r_pos)));

        float* qp = q_buf + ((size_t)m * INK_NH + h) * INK_HD;
        const float qv = qp[tid] * q_scale[h * INK_HD + tid];
        const float qss = wg_sum16(it, qv * qv, sh);
        const float qfac = sycl::fmin(1.0f, 22.627416997969522f / (sycl::sqrt(qss) + 1e-6f)) * tau;
        qp[tid] = qv * qfac;

        if (tid < 16) {
            float* rp = r_buf + ((size_t)m * INK_NH + h) * INK_DREL;
            const float rv = rp[tid] * r_scale[h * INK_DREL + tid];
            const float rss = sg_sum(it, rv * rv);
            const float rfac = sycl::fmin(1.0f, 8.0f / (sycl::sqrt(rss) + 1e-6f)) * tau;
            rp[tid] = rv * rfac;
        }
    });
}

inline void k_kv_norm_store_f16_sg16(const float* k_in, const float* v_in, half* k_cache, half* v_cache,
                                     const int* slot_ids, const int* pos_buf, int M, int is_swa, int kv_stride,
                                     int swa_win = 1024) {
    if (M <= 0) return;
    const int swa_mask = (kv_stride > 0) ? (kv_stride - 1) : 1023;
    Q().parallel_for(NR2(INK_NKV, (size_t)M, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        float* sh = lmem<float, 16>(it);
        const int m = (int)it.get_group(0), kh = (int)it.get_group(1), tid = (int)it.get_local_id(1);
        const int slot = slot_ids[m], pos = pos_buf[m];
        const int kpos = is_swa ? (pos & (kv_stride - 1)) : pos;

        const float kv = k_in[((size_t)m * INK_NKV + kh) * INK_HD + tid];
        const float kss = wg_sum16(it, kv * kv, sh);
        const float kfac = sycl::fmin(1.0f, 22.627416997969522f / (sycl::sqrt(kss) + 1e-6f));

        const float vv = v_in[((size_t)m * INK_NKV + kh) * INK_HD + tid];
        const float vss = wg_sum16(it, vv * vv, sh);
        const float vfac = sycl::rsqrt(vss / (float)INK_HD + INK_RMS_EPS);

        const size_t dst = (((size_t)slot * kv_stride + kpos) * INK_NKV + kh) * INK_HD + tid;
        k_cache[dst] = (half)(kv * kfac);
        v_cache[dst] = (half)(vv * vfac);
    });
}

// ============================================================================
// Opt-in Per-Visit Fused Decode Kernels (STRATA_INK_SYCL_FUSED_VISIT=1)
// Collapses launch overhead & DRAM round-trips across all 48 visits while
// preserving exact mathematical equivalence.
// ============================================================================
inline bool ink_sycl_fused_visit_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("STRATA_INK_SYCL_FUSED_VISIT");
        return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y');
    }();
    return enabled;
}

// Fused Attention-Residual Mix + RMSNorm (used when !has_msgs and at final output norm)
inline void k_attn_res_mix_norm_sg16(
    const float* blocks_buf, const float* cur_buf, const float* queries,
    const float* norm_w0, const float* norm_w1, const float* norm_w2,
    float* out_buf, int n_blocks, int block_stride, int M, int n_queries, float* copy_cur = nullptr) {
    const int M_stride = M * INK_D;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(8 * 16, h);
        sycl::local_accessor<float, 1> probs(8, h);
        h.parallel_for(NR2((size_t)n_queries, (size_t)M, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), q = (int)it.get_group(1), tid = (int)it.get_local_id(1);
            const int S = n_blocks + 1;
            const float* sp[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                sp[s] = (s < n_blocks) ? (blocks_buf + (size_t)s * block_stride + (size_t)m * INK_D)
                                       : (cur_buf + (size_t)m * INK_D);
            }
            float ss[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                float a = 0.0f;
                if (s < S) for (int d = tid; d < INK_D; d += 256) a += sp[s][d] * sp[s][d];
                ss[s] = a;
            }
            wg_sum16_multi<8>(it, ss, sh);
            float inv_s[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) inv_s[s] = sycl::rsqrt(ss[s] / (float)INK_D + INK_RMS_EPS);
            sycl::group_barrier(it.get_group());
            const float inv_sqrt_d = 1.0f / 48.0f;
            const float* qv = queries + (size_t)q * INK_D;
            float dt[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                float a = 0.0f;
                if (s < S) for (int d = tid; d < INK_D; d += 256) a += sp[s][d] * qv[d];
                dt[s] = a;
            }
            wg_sum16_multi<8>(it, dt, sh);
            if (tid == 0) {
                float sc[8];
                for (int s = 0; s < S; ++s) sc[s] = dt[s] * inv_s[s] * inv_sqrt_d;
                float mx = -1e30f;
                for (int s = 0; s < S; ++s) mx = sycl::fmax(mx, sc[s]);
                float sum = 0.0f;
                for (int s = 0; s < S; ++s) { sc[s] = sycl::exp(sc[s] - mx); sum += sc[s]; }
                const float isum = 1.0f / sum;
                for (int s = 0; s < S; ++s) probs[s] = sc[s] * (isum * inv_s[s]);
            }
            sycl::group_barrier(it.get_group());
            // Keep mixed values in registers (INK_D / 256 = 9 floats/thread) and fuse RMSNorm!
            float mv[9];
            float nss = 0.0f;
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                const int d = tid + k * 256;
                float acc = 0.0f;
                for (int s = 0; s < S; ++s) acc += probs[s] * sp[s][d];
                mv[k] = acc;
                nss += acc * acc;
            }
            const float inv_n = sycl::rsqrt(wg_sum16(it, nss, sh) / (float)INK_D + INK_RMS_EPS);
            const float* nw = (q == 0) ? norm_w0 : ((q == 1) ? norm_w1 : norm_w2);
            float* dst = out_buf + (size_t)q * M_stride + (size_t)m * INK_D;
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                const int d = tid + k * 256;
                dst[d] = mv[k] * inv_n * nw[d];
            }
            if (copy_cur != nullptr && q == 0) {
                for (int d = tid; d < INK_D; d += 256) copy_cur[(size_t)m * INK_D + d] = cur_buf[(size_t)m * INK_D + d];
            }
        });
    });
}

// Vectorized float4 loop controller apply + optional RMSNorm (4x fewer load instructions in rank-64 dot)
inline void k_ctrl_apply_norm_vec4_sg16(const float* cur_buf, const float* msg_buf, const float* gate_buf,
                                        const float* w_gain, const float* w_forget, const float* norm_w,
                                        float* out_buf, int M, int do_norm) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> g_sh(16, h);
        h.parallel_for(NR2(INK_D / 64, (size_t)M, 64), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), blk = (int)it.get_group(1), tid = (int)it.get_local_id(1);
            if (tid < 16) {
                g_sh[tid] = reinterpret_cast<const sycl::float4*>(gate_buf + (size_t)m * 64)[tid];
            }
            sycl::group_barrier(it.get_group());
            const int d = blk * 64 + tid;
            const sycl::float4* wg = reinterpret_cast<const sycl::float4*>(w_gain + (size_t)d * 64);
            const sycl::float4* wf = reinterpret_cast<const sycl::float4*>(w_forget + (size_t)d * 64);
            float sg = 0.0f, sf = 0.0f;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const sycl::float4 gv = g_sh[r];
                const sycl::float4 vg = wg[r];
                const sycl::float4 vf = wf[r];
                sg = sycl::fma(vg.x(), gv.x(), sg); sg = sycl::fma(vg.y(), gv.y(), sg);
                sg = sycl::fma(vg.z(), gv.z(), sg); sg = sycl::fma(vg.w(), gv.w(), sg);
                sf = sycl::fma(vf.x(), gv.x(), sf); sf = sycl::fma(vf.y(), gv.y(), sf);
                sf = sycl::fma(vf.z(), gv.z(), sf); sf = sycl::fma(vf.w(), gv.w(), sf);
            }
            const float cp = cur_buf[(size_t)m * INK_D + d];
            const float mp = msg_buf[(size_t)m * INK_D + d];
            out_buf[(size_t)m * INK_D + d] = (1.0f - sycl::tanh(sycl::clamp(sf, -15.0f, 15.0f))) * cp
                                           + sycl::tanh(sycl::clamp(sg, -15.0f, 15.0f)) * mp;
        });
    });
    if (!do_norm) return;
    k_rms_norm_sg16(out_buf, norm_w, out_buf, INK_D, M);
}

// Fused M==1 QKV Post-Processing: combines 4 kernels (K sconv4 + V sconv4 + Q/R clip&tau + K/V norm&FP16 store)
// into 1 launch (32 WGs x 128 threads: WGs 0..23 handle Q/R heads, WGs 24..31 handle K/V heads in registers).
inline void k_qkv_post_m1_sg16(
    float* q_buf, const float* q_scale, float* r_buf, const float* r_scale,
    const float* k_raw, const float* v_raw,
    const float* sw_k, const float* sw_v, const float* kd_taps, const float* vd_taps,
    float* hist_k_f32, float* hist_v_f32, uint16_t* hist_k_bf16, uint16_t* hist_v_bf16,
    half* k_cache, half* v_cache, const int* slot_ids, const int* pos_buf,
    int is_swa, int kv_stride, int swa_win = 1024) {
    const int has_dyn = is_swa ? 0 : 1;
    const int swa_mask = (kv_stride > 0) ? (kv_stride - 1) : 1023;
    const float sc_scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
    Q().parallel_for(NR(INK_NH + INK_NKV, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        float* sh = lmem<float, 16>(it);
        const int wg = (int)it.get_group(0);
        const int tid = (int)it.get_local_id(0);
        const int pos = pos_buf[0];

        if (wg < INK_NH) {
            const int h = wg;
            const float r_pos = (float)(pos + 1) * (1.0f / 8192.0f);
            const float tau = is_swa ? 1.0f : (1.0f + 0.1f * sycl::log(sycl::fmax(1.0f, r_pos)));

            float* qp = q_buf + (size_t)h * INK_HD;
            const float qv = qp[tid] * q_scale[h * INK_HD + tid];
            const float qss = wg_sum16(it, qv * qv, sh);
            const float qfac = sycl::fmin(1.0f, 22.627416997969522f / (sycl::sqrt(qss) + 1e-6f)) * tau;
            qp[tid] = qv * qfac;

            if (tid < 16) {
                float* rp = r_buf + (size_t)h * INK_DREL;
                const float rv = rp[tid] * r_scale[h * INK_DREL + tid];
                const float rss = sg_sum(it, rv * rv);
                const float rfac = sycl::fmin(1.0f, 8.0f / (sycl::sqrt(rss) + 1e-6f)) * tau;
                rp[tid] = rv * rfac;
            }
            return;
        }

        const int kh = wg - INK_NH;
        const int c = kh * INK_HD + tid;
        const int slot = slot_ids[0];
        const int kpos = is_swa ? (pos & swa_mask) : pos;

        auto run_sc = [&](const float* x_raw, const float* sw_base, const float* dt_base,
                          float* hf, uint16_t* hb) -> float {
            const float cur = x_raw[c];
            float h0, h1, h2;
            if (hb != nullptr) {
                uint16_t* hp = hb + (size_t)slot * 3 * 1024;
                h0 = bf16_to_f32(hp[0 * 1024 + c]);
                h1 = bf16_to_f32(hp[1 * 1024 + c]);
                h2 = bf16_to_f32(hp[2 * 1024 + c]);
                const uint32_t cb = sycl::bit_cast<uint32_t>(cur);
                const uint16_t c16 = (uint16_t)((cb + 0x7FFFu + ((cb >> 16) & 1u)) >> 16);
                hp[0 * 1024 + c] = hp[1 * 1024 + c];
                hp[1 * 1024 + c] = hp[2 * 1024 + c];
                hp[2 * 1024 + c] = c16;
            } else {
                float* hp = hf + (size_t)slot * 3 * 1024;
                h0 = hp[0 * 1024 + c];
                h1 = hp[1 * 1024 + c];
                h2 = hp[2 * 1024 + c];
                hp[0 * 1024 + c] = h1;
                hp[1 * 1024 + c] = h2;
                hp[2 * 1024 + c] = cur;
            }
            const float* sw = sw_base + (size_t)c * 4;
            float acc = h0 * sw[0] + h1 * sw[1] + h2 * sw[2] + cur * sw[3];
            if (has_dyn) {
                const float* dt = dt_base + (size_t)kh * 4;
                acc += cur * dt[0] + h2 * dt[1] + h1 * dt[2] + h0 * dt[3];
            }
            return (cur + acc) * sc_scale;
        };

        const float kv = run_sc(k_raw, sw_k, kd_taps, hist_k_f32, hist_k_bf16);
        const float kss = wg_sum16(it, kv * kv, sh);
        const float kfac = sycl::fmin(1.0f, 22.627416997969522f / (sycl::sqrt(kss) + 1e-6f));

        const float vv = run_sc(v_raw, sw_v, vd_taps, hist_v_f32, hist_v_bf16);
        const float vss = wg_sum16(it, vv * vv, sh);
        const float vfac = sycl::rsqrt(vss / (float)INK_HD + INK_RMS_EPS);

        const size_t dst = (((size_t)slot * kv_stride + kpos) * INK_NKV + kh) * INK_HD + tid;
        k_cache[dst] = (half)(kv * kfac);
        v_cache[dst] = (half)(vv * vfac);
    });
}

// Fused M==1 4-tap static ShortConv + Residual Add (or Block-Boundary Push):
// If block_dst != nullptr (block start): saves res_in -> block_dst and sets cur_out = y_conv.
// Otherwise: sets cur_out = res_in + y_conv.
inline void k_sconv4_add_m1_sg16(
    const float* x_in, const float* static_w,
    float* hist_f32, uint16_t* hist_bf16,
    const int* slot_ids, const float* res_in, float* cur_out, float* block_dst = nullptr) {
    constexpr int C = INK_D;
    Q().parallel_for(NR((C + 255) / 256, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int c = (int)it.get_global_id(0);
        if (c >= C) return;
        const int slot = slot_ids[0];
        const float cur = x_in[c];
        float h0, h1, h2;
        if (hist_bf16 != nullptr) {
            uint16_t* hp = hist_bf16 + (size_t)slot * 3 * C;
            h0 = bf16_to_f32(hp[0 * C + c]);
            h1 = bf16_to_f32(hp[1 * C + c]);
            h2 = bf16_to_f32(hp[2 * C + c]);
            const uint32_t cb = sycl::bit_cast<uint32_t>(cur);
            const uint16_t c16 = (uint16_t)((cb + 0x7FFFu + ((cb >> 16) & 1u)) >> 16);
            hp[0 * C + c] = hp[1 * C + c];
            hp[1 * C + c] = hp[2 * C + c];
            hp[2 * C + c] = c16;
        } else {
            float* hp = hist_f32 + (size_t)slot * 3 * C;
            h0 = hp[0 * C + c];
            h1 = hp[1 * C + c];
            h2 = hp[2 * C + c];
            hp[0 * C + c] = h1;
            hp[1 * C + c] = h2;
            hp[2 * C + c] = cur;
        }
        const float* sw = static_w + (size_t)c * 4;
        const float acc = h0 * sw[0] + h1 * sw[1] + h2 * sw[2] + cur * sw[3];
        const float y = (cur + acc) * 0.4472135954999579f;
        const float rv = res_in[c];
        if (block_dst != nullptr) {
            block_dst[c] = rv;
            cur_out[c] = y;
        } else {
            cur_out[c] = rv + y;
        }
    });
}

// Opt-in 3:1 GQA head-grouped + 16B vectorized KV decode attention (STRATA_INK_SYCL_GQA_GROUP=1).
// Groups all 3 Q heads per KV head in one WG so K and V are read once instead of 3x, using 16B LSC loads.
inline bool ink_sycl_gqa_group_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("STRATA_INK_SYCL_GQA_GROUP");
        return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y');
    }();
    return enabled;
}

inline void k_relpos_sink_gqa_grouped_sg16(
    const float* q_buf, const float* r_buf, const float* rel_proj_pad, const float* sinks_buf,
    const float* gate_buf, const half* k_cache, const half* v_cache,
    const int* slot_ids, const int* pos_buf, float* attn_out,
    int M, int is_swa, int swa_win, int rel_extent, int kv_stride) {
    if (M <= 0) return;
    const float scale = 1.0f / std::sqrt((float)INK_HD);
    const int swa_mask = (kv_stride > 0) ? (kv_stride - 1) : 1023;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_m(3 * 8, h);
        sycl::local_accessor<float, 1> sh_l(3 * 8, h);
        sycl::local_accessor<float, 1> sh_o(3 * 8 * INK_HD, h);
        sycl::local_accessor<float, 1> sh_r(3 * 16, h);
        h.parallel_for(NR2(INK_NKV, (size_t)M, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), kh = (int)it.get_group(1);
            const int tid = (int)it.get_local_id(1);
            const int sg = tid >> 4, lane = tid & 15;
            const int head0 = kh * 3;
            const int slot = slot_ids[m], qpos = pos_buf[m];

            if (tid < 48) {
                const int qg = tid >> 4, rl = tid & 15;
                sh_r[tid] = r_buf[((size_t)m * INK_NH + (head0 + qg)) * INK_DREL + rl];
            }
            sycl::group_barrier(it.get_group());

            float qv[3][8], o_acc[3][8];
#pragma unroll
            for (int qg = 0; qg < 3; ++qg) {
                const float* qp = q_buf + ((size_t)m * INK_NH + (head0 + qg)) * INK_HD + lane * 8;
                const sycl::float4 q0 = *reinterpret_cast<const sycl::float4*>(qp + 0);
                const sycl::float4 q1 = *reinterpret_cast<const sycl::float4*>(qp + 4);
                qv[qg][0] = q0.x() * scale; qv[qg][1] = q0.y() * scale; qv[qg][2] = q0.z() * scale; qv[qg][3] = q0.w() * scale;
                qv[qg][4] = q1.x() * scale; qv[qg][5] = q1.y() * scale; qv[qg][6] = q1.z() * scale; qv[qg][7] = q1.w() * scale;
#pragma unroll
                for (int u = 0; u < 8; ++u) o_acc[qg][u] = 0.0f;
            }

            const int k_start = is_swa ? sycl::max(0, qpos - swa_win + 1) : 0;
            const int k_end = qpos + 1;
            float m_max[3], l_sum[3];
#pragma unroll
            for (int qg = 0; qg < 3; ++qg) {
                m_max[qg] = (sg == 0) ? sinks_buf[(size_t)m * INK_NH + (head0 + qg)] : -1e30f;
                l_sum[qg] = (sg == 0) ? 1.0f : 0.0f;
            }
            const size_t slot_base = (size_t)slot * kv_stride;

            for (int k = k_start + sg; k < k_end; k += 8) {
                const int kidx = is_swa ? (k & swa_mask) : k;
                const size_t kv_off = ((slot_base + kidx) * INK_NKV + kh) * INK_HD + lane * 8;
                // Single 16B vectorized load for K and V shared across all 3 Q heads!
                const sycl::vec<half, 8> kh8 = *reinterpret_cast<const sycl::vec<half, 8>*>(k_cache + kv_off);
                const sycl::vec<half, 8> vh8 = *reinterpret_cast<const sycl::vec<half, 8>*>(v_cache + kv_off);
                float kv[8], vv[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) { kv[u] = (float)kh8[u]; vv[u] = (float)vh8[u]; }
                const int dist = sycl::min(qpos - k, rel_extent);
                const float rp_val = rel_proj_pad[(size_t)lane * 1025 + dist];
#pragma unroll
                for (int qg = 0; qg < 3; ++qg) {
                    float dt = 0.0f;
#pragma unroll
                    for (int u = 0; u < 8; ++u) dt = sycl::fma(qv[qg][u], kv[u], dt);
                    float sc = sg_sum(it, dt);
                    sc += sg_sum(it, sh_r[qg * 16 + lane] * rp_val);
                    const float mn = sycl::fmax(m_max[qg], sc);
                    const float corr = sycl::exp(m_max[qg] - mn);
                    const float p = sycl::exp(sc - mn);
                    l_sum[qg] = l_sum[qg] * corr + p;
                    m_max[qg] = mn;
#pragma unroll
                    for (int u = 0; u < 8; ++u) o_acc[qg][u] = sycl::fma(o_acc[qg][u], corr, p * vv[u]);
                }
            }

#pragma unroll
            for (int qg = 0; qg < 3; ++qg) {
                if (lane == 0) { sh_m[qg * 8 + sg] = m_max[qg]; sh_l[qg * 8 + sg] = l_sum[qg]; }
#pragma unroll
                for (int u = 0; u < 8; ++u) sh_o[(qg * 8 + sg) * INK_HD + lane * 8 + u] = o_acc[qg][u];
            }
            sycl::group_barrier(it.get_group());

            // First 3 subgroups each reduce one Q head in parallel!
            if (sg < 3) {
                const int qg = sg;
                float gm = -1e30f;
                for (int s = 0; s < 8; ++s) gm = sycl::fmax(gm, sh_m[qg * 8 + s]);
                float gl = 0.0f, go[8] = {};
                for (int s = 0; s < 8; ++s) {
                    const float w = sycl::exp(sh_m[qg * 8 + s] - gm);
                    gl += sh_l[qg * 8 + s] * w;
#pragma unroll
                    for (int u = 0; u < 8; ++u) go[u] += sh_o[(qg * 8 + s) * INK_HD + lane * 8 + u] * w;
                }
                const float il = 1.0f / gl;
                const int head = head0 + qg;
                const float* gp = gate_buf + ((size_t)m * INK_NH + head) * INK_HD + lane * 8;
                float* op = attn_out + ((size_t)m * INK_NH + head) * INK_HD + lane * 8;
#pragma unroll
                for (int u = 0; u < 8; ++u) op[u] = (go[u] * il) / (1.0f + sycl::exp(-gp[u]));
            }
        });
    });
}

// Opt-in Active-Chunk-Bounded Split-K FlashDecoding Attention for long-context M==1 decode
// (STRATA_INK_SYCL_SPLITK_ATTN=1, ported from Qwen qsa_decode_attn.cpp STRATA_ATTN_MERGE_ACTIVE).
// Splits [k_start, k_end) across S=4..8 chunks per KV head (32..64 WGs total) with 3:1 GQA grouping
// and 16B vectorized KV loads to saturate Xe2 memory bandwidth at 2K..128K context.
inline bool ink_sycl_splitk_attn_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("STRATA_INK_SYCL_SPLITK_ATTN");
        return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y');
    }();
    return enabled;
}

struct InkSplitKAttnScratch {
    static constexpr int kMaxSplits = 8;
    float* part_m = nullptr;  // [INK_NH, kMaxSplits]
    float* part_l = nullptr;  // [INK_NH, kMaxSplits]
    float* part_o = nullptr;  // [INK_NH, kMaxSplits, INK_HD]
    InkSyDeviceArena arena;
    void ensure() {
        if (part_m) return;
        arena.reserve<float>(INK_NH * kMaxSplits);
        arena.reserve<float>(INK_NH * kMaxSplits);
        arena.reserve<float>(INK_NH * kMaxSplits * INK_HD);
        arena.allocate();
        part_m = arena.claim<float>(INK_NH * kMaxSplits);
        part_l = arena.claim<float>(INK_NH * kMaxSplits);
        part_o = arena.claim<float>(INK_NH * kMaxSplits * INK_HD);
    }
};

inline InkSplitKAttnScratch& splitk_attn_scratch() {
    static InkSplitKAttnScratch s;
    s.ensure();
    return s;
}

inline void k_relpos_sink_gqa_splitk_sg16(
    const float* q_buf, const float* r_buf, const float* rel_proj_pad, const float* sinks_buf,
    const float* gate_buf, const half* k_cache, const half* v_cache,
    const int* slot_ids, const int* pos_buf, float* attn_out,
    int is_swa, int swa_win, int rel_extent, int kv_stride, int n_splits = 8) {
    const int S = std::max(1, std::min(n_splits, InkSplitKAttnScratch::kMaxSplits));
    auto& sc = splitk_attn_scratch();
    float* part_m = sc.part_m;
    float* part_l = sc.part_l;
    float* part_o = sc.part_o;
    const float scale = 1.0f / std::sqrt((float)INK_HD);
    const int swa_mask = (kv_stride > 0) ? (kv_stride - 1) : 1023;

    // Pass 1: 8 KV heads x S splits = up to 64 WGs, 3:1 GQA grouped + 16B vectorized KV loads
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_m(3 * 8, h);
        sycl::local_accessor<float, 1> sh_l(3 * 8, h);
        sycl::local_accessor<float, 1> sh_o(3 * 8 * INK_HD, h);
        sycl::local_accessor<float, 1> sh_r(3 * 16, h);
        h.parallel_for(NR2(INK_NKV, (size_t)S, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int sp = (int)it.get_group(0), kh = (int)it.get_group(1);
            const int tid = (int)it.get_local_id(1);
            const int sg = tid >> 4, lane = tid & 15;
            const int head0 = kh * 3;
            const int slot = slot_ids[0], qpos = pos_buf[0];

            if (tid < 48) {
                const int qg = tid >> 4, rl = tid & 15;
                sh_r[tid] = r_buf[(size_t)(head0 + qg) * INK_DREL + rl];
            }
            sycl::group_barrier(it.get_group());

            const int k_start = is_swa ? sycl::max(0, qpos - swa_win + 1) : 0;
            const int k_end = qpos + 1;
            const int total_len = k_end - k_start;
            const int chunk = (total_len + S - 1) / S;
            const int c_start = k_start + sp * chunk;
            const int c_end = sycl::min(k_end, c_start + chunk);

            float qv[3][8], o_acc[3][8];
#pragma unroll
            for (int qg = 0; qg < 3; ++qg) {
                const float* qp = q_buf + (size_t)(head0 + qg) * INK_HD + lane * 8;
                const sycl::float4 q0 = *reinterpret_cast<const sycl::float4*>(qp + 0);
                const sycl::float4 q1 = *reinterpret_cast<const sycl::float4*>(qp + 4);
                qv[qg][0] = q0.x() * scale; qv[qg][1] = q0.y() * scale; qv[qg][2] = q0.z() * scale; qv[qg][3] = q0.w() * scale;
                qv[qg][4] = q1.x() * scale; qv[qg][5] = q1.y() * scale; qv[qg][6] = q1.z() * scale; qv[qg][7] = q1.w() * scale;
#pragma unroll
                for (int u = 0; u < 8; ++u) o_acc[qg][u] = 0.0f;
            }

            float m_max[3] = {-1e30f, -1e30f, -1e30f};
            float l_sum[3] = {0.0f, 0.0f, 0.0f};
            const size_t slot_base = (size_t)slot * kv_stride;

            for (int k = c_start + sg; k < c_end; k += 8) {
                const int kidx = is_swa ? (k & swa_mask) : k;
                const size_t kv_off = ((slot_base + kidx) * INK_NKV + kh) * INK_HD + lane * 8;
                const sycl::vec<half, 8> kh8 = *reinterpret_cast<const sycl::vec<half, 8>*>(k_cache + kv_off);
                const sycl::vec<half, 8> vh8 = *reinterpret_cast<const sycl::vec<half, 8>*>(v_cache + kv_off);
                float kv[8], vv[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) { kv[u] = (float)kh8[u]; vv[u] = (float)vh8[u]; }
                const int dist = sycl::min(qpos - k, rel_extent);
                const float rp_val = rel_proj_pad[(size_t)lane * 1025 + dist];
#pragma unroll
                for (int qg = 0; qg < 3; ++qg) {
                    float dt = 0.0f;
#pragma unroll
                    for (int u = 0; u < 8; ++u) dt = sycl::fma(qv[qg][u], kv[u], dt);
                    float sc_v = sg_sum(it, dt);
                    sc_v += sg_sum(it, sh_r[qg * 16 + lane] * rp_val);
                    const float mn = sycl::fmax(m_max[qg], sc_v);
                    const float corr = sycl::exp(m_max[qg] - mn);
                    const float p = sycl::exp(sc_v - mn);
                    l_sum[qg] = l_sum[qg] * corr + p;
                    m_max[qg] = mn;
#pragma unroll
                    for (int u = 0; u < 8; ++u) o_acc[qg][u] = sycl::fma(o_acc[qg][u], corr, p * vv[u]);
                }
            }

#pragma unroll
            for (int qg = 0; qg < 3; ++qg) {
                if (lane == 0) { sh_m[qg * 8 + sg] = m_max[qg]; sh_l[qg * 8 + sg] = l_sum[qg]; }
#pragma unroll
                for (int u = 0; u < 8; ++u) sh_o[(qg * 8 + sg) * INK_HD + lane * 8 + u] = o_acc[qg][u];
            }
            sycl::group_barrier(it.get_group());

            if (sg < 3) {
                const int qg = sg;
                const int head = head0 + qg;
                float gm = -1e30f;
                for (int s = 0; s < 8; ++s) gm = sycl::fmax(gm, sh_m[qg * 8 + s]);
                float gl = 0.0f, go[8] = {};
                for (int s = 0; s < 8; ++s) {
                    const float w = sycl::exp(sh_m[qg * 8 + s] - gm);
                    gl += sh_l[qg * 8 + s] * w;
#pragma unroll
                    for (int u = 0; u < 8; ++u) go[u] += sh_o[(qg * 8 + s) * INK_HD + lane * 8 + u] * w;
                }
                const size_t pidx = (size_t)head * InkSplitKAttnScratch::kMaxSplits + sp;
                if (lane == 0) { part_m[pidx] = gm; part_l[pidx] = gl; }
                float* po = part_o + pidx * INK_HD + lane * 8;
#pragma unroll
                for (int u = 0; u < 8; ++u) po[u] = go[u];
            }
        });
    });

    // Pass 2: Active-chunk merge + sink + sigmoid gate (24 WGs x 128 threads = 1 dim/thread)
    Q().parallel_for(NR(INK_NH, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int head = (int)it.get_group(0);
        const int d = (int)it.get_local_id(0);
        const float sink = sinks_buf[head];
        float gm = sink;
        const size_t base = (size_t)head * InkSplitKAttnScratch::kMaxSplits;
        for (int sp = 0; sp < S; ++sp) {
            if (part_l[base + sp] > 0.0f) gm = sycl::fmax(gm, part_m[base + sp]);
        }
        float gl = sycl::exp(sink - gm);
        float go = 0.0f;
        for (int sp = 0; sp < S; ++sp) {
            const float pl = part_l[base + sp];
            if (pl > 0.0f) {
                const float w = sycl::exp(part_m[base + sp] - gm);
                gl += pl * w;
                go = sycl::fma(part_o[(base + sp) * INK_HD + d], w, go);
            }
        }
        const float g = gate_buf[(size_t)head * INK_HD + d];
        attn_out[(size_t)head * INK_HD + d] = (go / gl) / (1.0f + sycl::exp(-g));
    });
}

// Opt-in Split-K V2 FlashDecoding Attention (STRATA_INK_SYCL_SPLITK_V2=1):
// Adaptive SWA (64-key / 128-thread) vs Full (256-key / 256-thread) chunking, 2-pass register-split
// 3:1 GQA scoring + zero-atomic share_v accumulation with 16B coalesced token-major loads, FP16 & FP8 KV
// support, and 8-way parallel CG=8 chunk combine (512-thread WGs).
inline bool ink_sycl_splitk_v2_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("STRATA_INK_SYCL_SPLITK_V2");
        return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y');
    }();
    return enabled;
}

struct InkSplitKV2Scratch {
    static constexpr int kMaxChunks = 512;  // covers up to 128K context at 256 keys/chunk
    float* part = nullptr;                  // [INK_NH, kMaxChunks, INK_HD + 2] (m, l, o[128])
    InkSyDeviceArena arena;
    void ensure() {
        if (part) return;
        arena.reserve<float>((size_t)INK_NH * kMaxChunks * (INK_HD + 2));
        arena.allocate();
        part = arena.claim<float>((size_t)INK_NH * kMaxChunks * (INK_HD + 2));
    }
};

inline InkSplitKV2Scratch& splitk_v2_scratch() {
    static InkSplitKV2Scratch s;
    s.ensure();
    return s;
}

inline void k_relpos_sink_gqa_splitk_v2_sg16(
    const float* q_buf, const float* r_buf, const float* rel_proj_pad, const float* sinks_buf,
    const float* gate_buf,
    const half* k_cache_f16, const half* v_cache_f16,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const half* k_scale_fp8, const half* v_scale_fp8,
    const int* slot_ids, const int* pos_buf, float* attn_out,
    int is_swa, int swa_win, int rel_extent, int kv_stride, int use_fp8,
    int max_ctx_hint = 0) {
    auto& sc = splitk_v2_scratch();
    float* part = sc.part;
    constexpr int kMaxC = InkSplitKV2Scratch::kMaxChunks;
    const float scale = 1.0f / std::sqrt((float)INK_HD);
    const int swa_mask = (kv_stride > 0) ? (kv_stride - 1) : 1023;
    const int eff_ctx = is_swa ? ((swa_win > 0) ? swa_win : 1024)
                               : ((max_ctx_hint > 0) ? max_ctx_hint : kv_stride);
    const int chunk_sz = is_swa ? 64 : 256;
    const int n_chunks = std::max(1, std::min(kMaxC, (eff_ctx + chunk_sz - 1) / chunk_sz));

    auto run_pass1 = [&](auto awg_c, auto ch_c) {
        constexpr int AWG = decltype(awg_c)::value;
        constexpr int CH = decltype(ch_c)::value;
        constexpr int NSG = AWG / 16;
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sh_r(3 * 16, h);
            sycl::local_accessor<float, 1> sp(3 * CH, h);
            sycl::local_accessor<float, 1> sh_o(NSG * 3 * INK_HD, h);
            h.parallel_for(NR2((size_t)n_chunks, (size_t)INK_NKV, AWG), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
                const auto grp = it.get_group();
                const int kh = (int)it.get_group(0), c = (int)it.get_group(1);
                const int tid = (int)it.get_local_id(1);
                const int sg = tid >> 4, lane = tid & 15;
                const int head0 = kh * 3;
                const int slot = slot_ids[0], qpos = pos_buf[0];

                const int k_start = is_swa ? sycl::max(0, qpos - swa_win + 1) : 0;
                const int k_end = qpos + 1;
                const int k0 = k_start + c * CH;
                if (k0 >= k_end) {
                    if (tid == 0) {
#pragma unroll
                        for (int qg = 0; qg < 3; ++qg) {
                            float* out = part + ((size_t)(head0 + qg) * kMaxC + c) * (INK_HD + 2);
                            out[0] = -INFINITY;
                            out[1] = 0.0f;
                        }
                    }
                    return;
                }
                const int nk = sycl::min(CH, k_end - k0);
                if (tid < 48) {
                    const int qg = tid >> 4, rl = tid & 15;
                    sh_r[tid] = r_buf[(size_t)(head0 + qg) * INK_DREL + rl];
                }
                sycl::group_barrier(grp);

                const size_t slot_base = (size_t)slot * kv_stride;
                // Pass A: Q.K^T + RelPos (qv live, o_acc not yet allocated -> low GRF pressure!)
                {
                    float qv[3][8];
#pragma unroll
                    for (int qg = 0; qg < 3; ++qg) {
                        const float* qp = q_buf + (size_t)(head0 + qg) * INK_HD + lane * 8;
                        const sycl::float4 q0 = *reinterpret_cast<const sycl::float4*>(qp + 0);
                        const sycl::float4 q1 = *reinterpret_cast<const sycl::float4*>(qp + 4);
                        qv[qg][0] = q0.x() * scale; qv[qg][1] = q0.y() * scale; qv[qg][2] = q0.z() * scale; qv[qg][3] = q0.w() * scale;
                        qv[qg][4] = q1.x() * scale; qv[qg][5] = q1.y() * scale; qv[qg][6] = q1.z() * scale; qv[qg][7] = q1.w() * scale;
                    }
                    for (int kl = sg; kl < nk; kl += NSG) {
                        const int k = k0 + kl;
                        const int kidx = is_swa ? (k & swa_mask) : k;
                        const size_t kv_off = ((slot_base + kidx) * INK_NKV + kh) * INK_HD + lane * 8;
                        float kv[8];
                        if (!use_fp8) {
                            const sycl::vec<half, 8> kh8 = *reinterpret_cast<const sycl::vec<half, 8>*>(k_cache_f16 + kv_off);
#pragma unroll
                            for (int u = 0; u < 8; ++u) kv[u] = (float)kh8[u];
                        } else {
                            const float ksc = (float)k_scale_fp8[(slot_base + kidx) * INK_NKV + kh];
                            const sycl::uint2 raw = *reinterpret_cast<const sycl::uint2*>(k_cache_fp8 + kv_off);
                            const uint32_t w0 = raw.x(), w1 = raw.y();
                            kv[0] = e4m3_to_f32((w0 >> 0) & 0xFFu) * ksc;
                            kv[1] = e4m3_to_f32((w0 >> 8) & 0xFFu) * ksc;
                            kv[2] = e4m3_to_f32((w0 >> 16) & 0xFFu) * ksc;
                            kv[3] = e4m3_to_f32((w0 >> 24) & 0xFFu) * ksc;
                            kv[4] = e4m3_to_f32((w1 >> 0) & 0xFFu) * ksc;
                            kv[5] = e4m3_to_f32((w1 >> 8) & 0xFFu) * ksc;
                            kv[6] = e4m3_to_f32((w1 >> 16) & 0xFFu) * ksc;
                            kv[7] = e4m3_to_f32((w1 >> 24) & 0xFFu) * ksc;
                        }
                        const int dist = sycl::min(qpos - k, rel_extent);
                        const float rp_val = rel_proj_pad[(size_t)lane * 1025 + dist];
#pragma unroll
                        for (int qg = 0; qg < 3; ++qg) {
                            float dt = 0.0f;
#pragma unroll
                            for (int u = 0; u < 8; ++u) dt = sycl::fma(qv[qg][u], kv[u], dt);
                            float sc_v = sg_sum(it, dt);
                            sc_v += sg_sum(it, sh_r[qg * 16 + lane] * rp_val);
                            if (lane == 0) sp[qg * CH + kl] = sc_v;
                        }
                    }
                }
                sycl::group_barrier(grp);

                // Chunk-local softmax over [0, nk) across the work-group
                float gm[3], gl[3];
#pragma unroll
                for (int qg = 0; qg < 3; ++qg) {
                    float mx = -INFINITY;
                    for (int kl = tid; kl < nk; kl += AWG) mx = sycl::fmax(mx, sp[qg * CH + kl]);
                    gm[qg] = sycl::reduce_over_group(grp, mx, sycl::maximum<float>());
                    float ls = 0.0f;
                    for (int kl = tid; kl < nk; kl += AWG) {
                        const float pr = sycl::exp(sp[qg * CH + kl] - gm[qg]);
                        sp[qg * CH + kl] = pr;
                        ls += pr;
                    }
                    gl[qg] = sycl::reduce_over_group(grp, ls, sycl::plus<float>());
                }
                sycl::group_barrier(grp);

                // Pass B: Zero-atomic share_v accumulation (16B coalesced V read shared across all 3 Q heads!)
                float o_acc[3][8];
#pragma unroll
                for (int qg = 0; qg < 3; ++qg) {
#pragma unroll
                    for (int u = 0; u < 8; ++u) o_acc[qg][u] = 0.0f;
                }
                for (int kl = sg; kl < nk; kl += NSG) {
                    const float w0 = sp[0 * CH + kl];
                    const float w1 = sp[1 * CH + kl];
                    const float w2 = sp[2 * CH + kl];
                    const int k = k0 + kl;
                    const int kidx = is_swa ? (k & swa_mask) : k;
                    const size_t kv_off = ((slot_base + kidx) * INK_NKV + kh) * INK_HD + lane * 8;
                    float vv[8];
                    if (!use_fp8) {
                        const sycl::vec<half, 8> vh8 = *reinterpret_cast<const sycl::vec<half, 8>*>(v_cache_f16 + kv_off);
#pragma unroll
                        for (int u = 0; u < 8; ++u) vv[u] = (float)vh8[u];
                    } else {
                        const float vsc = (float)v_scale_fp8[(slot_base + kidx) * INK_NKV + kh];
                        const sycl::uint2 raw = *reinterpret_cast<const sycl::uint2*>(v_cache_fp8 + kv_off);
                        const uint32_t r0 = raw.x(), r1 = raw.y();
                        vv[0] = e4m3_to_f32((r0 >> 0) & 0xFFu) * vsc;
                        vv[1] = e4m3_to_f32((r0 >> 8) & 0xFFu) * vsc;
                        vv[2] = e4m3_to_f32((r0 >> 16) & 0xFFu) * vsc;
                        vv[3] = e4m3_to_f32((r0 >> 24) & 0xFFu) * vsc;
                        vv[4] = e4m3_to_f32((r1 >> 0) & 0xFFu) * vsc;
                        vv[5] = e4m3_to_f32((r1 >> 8) & 0xFFu) * vsc;
                        vv[6] = e4m3_to_f32((r1 >> 16) & 0xFFu) * vsc;
                        vv[7] = e4m3_to_f32((r1 >> 24) & 0xFFu) * vsc;
                    }
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        o_acc[0][u] = sycl::fma(w0, vv[u], o_acc[0][u]);
                        o_acc[1][u] = sycl::fma(w1, vv[u], o_acc[1][u]);
                        o_acc[2][u] = sycl::fma(w2, vv[u], o_acc[2][u]);
                    }
                }
#pragma unroll
                for (int qg = 0; qg < 3; ++qg) {
#pragma unroll
                    for (int u = 0; u < 8; ++u) sh_o[(sg * 3 + qg) * INK_HD + lane * 8 + u] = o_acc[qg][u];
                }
                sycl::group_barrier(grp);

                if (sg < 3) {
                    const int qg = sg;
                    const int head = head0 + qg;
                    float go[8] = {};
                    for (int s = 0; s < NSG; ++s) {
#pragma unroll
                        for (int u = 0; u < 8; ++u) go[u] += sh_o[(s * 3 + qg) * INK_HD + lane * 8 + u];
                    }
                    float* out = part + ((size_t)head * kMaxC + c) * (INK_HD + 2);
                    if (lane == 0) { out[0] = gm[qg]; out[1] = gl[qg]; }
#pragma unroll
                    for (int u = 0; u < 8; ++u) out[2 + lane * 8 + u] = go[u];
                }
            });
        });
    };

    if (is_swa) run_pass1(std::integral_constant<int, 128>{}, std::integral_constant<int, 64>{});
    else        run_pass1(std::integral_constant<int, 256>{}, std::integral_constant<int, 256>{});

    // Pass 2: 8-way parallel CG=8 chunk combine (24 WGs x 512 threads = 8 chunk groups x 64 threads x 2 dims)
    constexpr int CG = 8;
    constexpr int WG2 = CG * 64;  // 512 threads (safe in both 128-GRF and 256-GRF mode)
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sacc(CG * INK_HD, h);
        sycl::local_accessor<float, 1> sls(CG, h);
        h.parallel_for(NR(INK_NH, WG2), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const auto grp = it.get_group();
            const int head = (int)it.get_group(0);
            const int t = (int)it.get_local_id(0);
            const int gq = t >> 6;   // 0..7 chunk group
            const int d0 = (t & 63) * 2;
            const float* base = part + (size_t)head * kMaxC * (INK_HD + 2);
            const float sink = sinks_buf[head];

            float ml = -INFINITY;
            for (int c = t; c < n_chunks; c += WG2) {
                const float mc = base[(size_t)c * (INK_HD + 2)];
                if (mc > ml) ml = mc;
            }
            const float M = sycl::fmax(sink, sycl::reduce_over_group(grp, ml, sycl::maximum<float>()));

            float ls = 0.0f, a0 = 0.0f, a1 = 0.0f;
            for (int c = gq; c < n_chunks; c += CG) {
                const float* pc = base + (size_t)c * (INK_HD + 2);
                const float mc = pc[0];
                if (mc == -INFINITY) continue;
                const float w = sycl::exp(mc - M);
                ls += pc[1] * w;
                a0 = sycl::fma(pc[2 + d0], w, a0);
                a1 = sycl::fma(pc[2 + d0 + 1], w, a1);
            }
            sacc[gq * INK_HD + d0] = a0;
            sacc[gq * INK_HD + d0 + 1] = a1;
            if (d0 == 0) sls[gq] = ls;
            sycl::group_barrier(grp);

            if (t < INK_HD) {
                float o = 0.0f;
                float L = sycl::exp(sink - M);
#pragma unroll
                for (int g2 = 0; g2 < CG; ++g2) {
                    o += sacc[g2 * INK_HD + t];
                    L += sls[g2];
                }
                const float g = gate_buf[(size_t)head * INK_HD + t];
                attn_out[(size_t)head * INK_HD + t] = (o / L) / (1.0f + sycl::exp(-g));
            }
        });
    });
}

// Fused RelPos + Sink 24:8 GQA Flash Attention + Sigmoid Gate (SG16: 8 SGs = 128 threads, 8 dims/lane!)
inline void k_relpos_sink_gqa_sg16(
    const float* q_buf, const float* r_buf, const float* rel_proj_pad, const float* sinks_buf,
    const float* gate_buf, const half* k_cache, const half* v_cache,
    const int* slot_ids, const int* pos_buf, float* attn_out,
    int M, int is_swa, int swa_win, int rel_extent, int kv_stride) {
    if (M <= 0) return;
    if (M == 1 && ink_sycl_splitk_v2_enabled()) {
        k_relpos_sink_gqa_splitk_v2_sg16(q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf,
                                         k_cache, v_cache, nullptr, nullptr, nullptr, nullptr,
                                         slot_ids, pos_buf, attn_out,
                                         is_swa, swa_win, rel_extent, kv_stride, 0);
        return;
    }
    if (M == 1 && ink_sycl_splitk_attn_enabled()) {
        k_relpos_sink_gqa_splitk_sg16(q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf,
                                      k_cache, v_cache, slot_ids, pos_buf, attn_out,
                                      is_swa, swa_win, rel_extent, kv_stride, 8);
        return;
    }
    if (ink_sycl_gqa_group_enabled()) {
        k_relpos_sink_gqa_grouped_sg16(q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf,
                                       k_cache, v_cache, slot_ids, pos_buf, attn_out,
                                       M, is_swa, swa_win, rel_extent, kv_stride);
        return;
    }
    const float scale = 1.0f / std::sqrt((float)INK_HD);
    const int swa_mask = (kv_stride > 0) ? (kv_stride - 1) : 1023;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_m(8, h);
        sycl::local_accessor<float, 1> sh_l(8, h);
        sycl::local_accessor<float, 1> sh_o(8 * INK_HD, h);
        sycl::local_accessor<float, 1> sh_r(16, h);
        h.parallel_for(NR2(INK_NH, (size_t)M, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), head = (int)it.get_group(1);
            const int tid = (int)it.get_local_id(1);
            const int sg = tid >> 4, lane = tid & 15;
            const int kh = head / 3;
            const int slot = slot_ids[m], qpos = pos_buf[m];

            if (tid < 16) sh_r[tid] = r_buf[((size_t)m * INK_NH + head) * INK_DREL + tid];
            sycl::group_barrier(it.get_group());

            // Each SG16 lane holds 8 dims: d = lane*8 .. lane*8+7
            float qv[8], o_acc[8];
            const float* qp = q_buf + ((size_t)m * INK_NH + head) * INK_HD + lane * 8;
            for (int u = 0; u < 8; ++u) { qv[u] = qp[u] * scale; o_acc[u] = 0.0f; }

            const int k_start = is_swa ? sycl::max(0, qpos - swa_win + 1) : 0;
            const int k_end = qpos + 1;
            float m_max = (sg == 0) ? sinks_buf[(size_t)m * INK_NH + head] : -1e30f;
            float l_sum = (sg == 0) ? 1.0f : 0.0f;
            const size_t slot_base = (size_t)slot * kv_stride;

            for (int k = k_start + sg; k < k_end; k += 8) {
                const int kidx = is_swa ? (k & (kv_stride - 1)) : k;
                const size_t kv_off = ((slot_base + kidx) * INK_NKV + kh) * INK_HD + lane * 8;
                float dt = 0.0f;
                for (int u = 0; u < 8; ++u) dt += qv[u] * (float)k_cache[kv_off + u];
                float sc = sg_sum(it, dt);

                const int dist = sycl::min(qpos - k, rel_extent);
                sc += sg_sum(it, sh_r[lane] * rel_proj_pad[(size_t)lane * 1025 + dist]);

                const float mn = sycl::fmax(m_max, sc);
                const float corr = sycl::exp(m_max - mn);
                const float p = sycl::exp(sc - mn);
                l_sum = l_sum * corr + p;
                m_max = mn;
                for (int u = 0; u < 8; ++u) o_acc[u] = o_acc[u] * corr + p * (float)v_cache[kv_off + u];
            }

            if (lane == 0) { sh_m[sg] = m_max; sh_l[sg] = l_sum; }
            for (int u = 0; u < 8; ++u) sh_o[sg * INK_HD + lane * 8 + u] = o_acc[u];
            sycl::group_barrier(it.get_group());

            if (sg == 0) {
                float gm = -1e30f;
                for (int s = 0; s < 8; ++s) gm = sycl::fmax(gm, sh_m[s]);
                float gl = 0.0f, go[8] = {};
                for (int s = 0; s < 8; ++s) {
                    const float w = sycl::exp(sh_m[s] - gm);
                    gl += sh_l[s] * w;
                    for (int u = 0; u < 8; ++u) go[u] += sh_o[s * INK_HD + lane * 8 + u] * w;
                }
                const float il = 1.0f / gl;
                const float* gp = gate_buf + ((size_t)m * INK_NH + head) * INK_HD + lane * 8;
                float* op = attn_out + ((size_t)m * INK_NH + head) * INK_HD + lane * 8;
                for (int u = 0; u < 8; ++u) op[u] = (go[u] * il) / (1.0f + sycl::exp(-gp[u]));
            }
        });
    });
}

// ============================================================================
// Router Tail-Skip (STRATA_INK_TAIL_SKIP=turbo|turbo-max|...)
// ============================================================================
constexpr int kInkTailVisits = 48;

struct InkTailCfg {
    bool on = false;
    int first_rank = 7;                 // 1-based (2..8)
    float thr = 0.05f;
    float cap = 0.0f;
    int renorm = 1;
    uint64_t visit_mask = 0;            // bit v = visit v
};

struct InkTailArgs {
    int on = 0;
    int first_rank0 = 6;                // 0-based first droppable index
    int renorm = 1;
    int visit = 0;
    float thr = 0.0f;
    float cap = 0.0f;
    float* y_pair = nullptr;            // [M * 8, 2304] zeroed for a dropped slot
};

inline bool ink_tail_parse_visits(const std::string& s, uint64_t& mask, std::string& err) {
    mask = 0;
    if (s == "all") { mask = (1ull << kInkTailVisits) - 1; return true; }
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find('+', i);
        if (j == std::string::npos) j = s.size();
        const std::string part = s.substr(i, j - i);
        int a = -1, b = -1;
        if (std::sscanf(part.c_str(), "%d-%d", &a, &b) != 2) {
            if (std::sscanf(part.c_str(), "%d", &a) != 1) { err = "bad visits: " + s; return false; }
            b = a;
        }
        if (a < 0 || b < a || b >= kInkTailVisits) { err = "visits out of 0..47: " + s; return false; }
        for (int v = a; v <= b; ++v) mask |= (1ull << v);
        i = j + 1;
    }
    if (!mask) { err = "empty visits"; return false; }
    return true;
}

inline const char* ink_tail_preset(const std::string& name) {
    if (name == "turbo") return "thr=0.08,rank=7,visits=30-41,cap=0,renorm=0";
    if (name == "turbo-max" || name == "turbo_max") return "thr=0.08,rank=6,visits=all,cap=0,renorm=1";
    return nullptr;
}

inline bool ink_tail_parse(const std::string& spec_in, InkTailCfg& out, std::string& err) {
    InkTailCfg c;
    const char* preset = ink_tail_preset(spec_in);
    const std::string spec = preset ? std::string(preset) : spec_in;
    if (spec.empty() || spec == "off" || spec == "0") { out = c; return true; }
    c.on = true;
    (void)ink_tail_parse_visits("18-41", c.visit_mask, err);
    size_t i = 0;
    while (i < spec.size()) {
        size_t j = spec.find(',', i);
        if (j == std::string::npos) j = spec.size();
        const std::string kv = spec.substr(i, j - i);
        const size_t eq = kv.find('=');
        const std::string k = kv.substr(0, eq);
        const std::string v = eq == std::string::npos ? "" : kv.substr(eq + 1);
        if (k == "thr") c.thr = (float)std::atof(v.c_str());
        else if (k == "rank") c.first_rank = std::atoi(v.c_str());
        else if (k == "cap") c.cap = (float)std::atof(v.c_str());
        else if (k == "renorm") c.renorm = std::atoi(v.c_str());
        else if (k == "visits") { if (!ink_tail_parse_visits(v, c.visit_mask, err)) return false; }
        else if (k == "on") { /* accepted */ }
        else { err = "unknown tail-skip key: " + k; return false; }
        i = j + 1;
    }
    if (c.first_rank < 2 || c.first_rank > 8) { err = "rank must be 2..8"; return false; }
    if (!(c.thr >= 0.0f && c.thr <= 0.5f)) { err = "thr must be 0..0.5"; return false; }
    if (!(c.cap >= 0.0f && c.cap <= 1.0f)) { err = "cap must be 0..1"; return false; }
    out = c;
    return true;
}

inline InkTailCfg& ink_tail_cfg_ref() { static InkTailCfg c; return c; }

inline InkTailCfg& ink_tail_cfg() {
    static bool once = false;
    InkTailCfg& c = ink_tail_cfg_ref();
    if (!once) {
        once = true;
        if (const char* e = std::getenv("STRATA_INK_TAIL_SKIP"); e && e[0]) {
            std::string err;
            InkTailCfg t;
            if (ink_tail_parse(e, t, err)) {
                c = t;
            } else {
                std::fprintf(stderr, "[InkSYCL] STRATA_INK_TAIL_SKIP ignored: %s\n", err.c_str());
            }
            if (c.on) {
                std::fprintf(stderr, "[InkSYCL] STRATA_INK_TAIL_SKIP is ON: thr=%.4f first_rank=%d cap=%.3f renorm=%d visit_mask=0x%llx\n",
                             c.thr, c.first_rank, c.cap, c.renorm, (unsigned long long)c.visit_mask);
            }
        }
    }
    return c;
}

inline InkTailArgs ink_tail_args_now(int visit, float* y_pair = nullptr) {
    InkTailArgs ta;
    const InkTailCfg& tc = ink_tail_cfg();
    if (!tc.on || visit < 0 || visit >= kInkTailVisits) return ta;
    if (!((tc.visit_mask >> visit) & 1ull)) return ta;
    ta.on = 1;
    ta.first_rank0 = tc.first_rank - 1;
    ta.renorm = tc.renorm;
    ta.visit = visit;
    ta.thr = tc.thr;
    ta.cap = tc.cap;
    ta.y_pair = y_pair;
    return ta;
}

inline void k_router_topk8_sg16(const float* r_logits, const float* r_bias, int* topk_idx, float* topk_w,
                                float route_scale, int M, const InkTailArgs& ta = InkTailArgs{}) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_p(128, h);
        sycl::local_accessor<float, 1> sh_s(128, h);
        h.parallel_for(NR(M, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), tid = (int)it.get_local_id(0);
            auto grp = it.get_group();
            const float raw_l = r_logits[(size_t)m * 128 + tid];
            const float p_raw = 1.0f / (1.0f + sycl::exp(-raw_l));
            const float p = sycl::isfinite(p_raw) ? p_raw : 0.0f;
            const float sc = p + r_bias[tid];
            sh_p[tid] = p;
            sh_s[tid] = sycl::isfinite(sc) ? sc : -1e29f;
            sycl::group_barrier(grp);
            // eight rounds of "the best remaining expert, the lowest index among equals" (max and min are exact, so the choice is
            // the same as the serial scan it replaces); thread 0 keeps the weights in the old order
            int sel[8]; float pw[8]; float sum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                const float v = sh_s[tid];
                const float mx = sycl::reduce_over_group(grp, v, sycl::maximum<float>());
                const int cand = (v == mx) ? tid : (1 << 30);
                int bi = sycl::reduce_over_group(grp, cand, sycl::minimum<int>());
                if (!(mx > -1e30f)) bi = k;
                if (tid == 0) { sel[k] = bi; pw[k] = sh_p[bi]; sum += pw[k]; }
                sycl::group_barrier(grp);
                if (tid == bi) sh_s[tid] = -1e30f;
                sycl::group_barrier(grp);
            }
            uint32_t drop_mask = 0;
            float kept_sum = sum;
            if (ta.on) {
                float dropped_share = 0.0f, dropped_p = 0.0f;
                const float inv_ps = 1.0f / (sum + 1e-20f);
                for (int k = 7; k >= 1; --k) {
                    if (k < ta.first_rank0) continue;
                    const float s = pw[k] * inv_ps;
                    if (s <= ta.thr && (ta.cap <= 0.0f || dropped_share + s <= ta.cap)) {
                        drop_mask |= (1u << k);
                        dropped_share += s;
                        dropped_p += pw[k];
                    }
                }
                if (ta.renorm && drop_mask) {
                    kept_sum = sum - dropped_p;
                }
            }
            const float inv = route_scale / (kept_sum + 1e-20f);
            if (tid == 0) {
                for (int k = 0; k < 8; ++k) {
                    if (drop_mask & (1u << k)) {
                        topk_idx[(size_t)m * 8 + k] = -1;
                        topk_w[(size_t)m * 8 + k] = 0.0f;
                    } else {
                        topk_idx[(size_t)m * 8 + k] = sel[k];
                        topk_w[(size_t)m * 8 + k] = pw[k] * inv;
                    }
                }
            }
            if (ta.y_pair) {
                if (tid == 0) sh_s[0] = (float)drop_mask;
                sycl::group_barrier(grp);
                const uint32_t dmask = (uint32_t)sh_s[0];
                if (dmask) {
                    for (int k = 1; k < 8; ++k) {
                        if (dmask & (1u << k)) {
                            float* row = ta.y_pair + ((size_t)m * 8 + k) * 2304;
                            for (int d = tid; d < 2304; d += 128) row[d] = 0.0f;
                        }
                    }
                }
                sycl::group_barrier(grp);
            }
        });
    });
}

inline void k_softcap_sg16(float* logits, int total, float cap) {
    const float inv = 1.0f / cap;
    Q().parallel_for(NR((total + 255) / 256, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int i = (int)it.get_global_id(0);
        if (i < total) logits[i] = cap * sycl::tanh(sycl::clamp(logits[i] * inv, -15.0f, 15.0f));
    });
}

inline void k_argmax_rows_sg16(const float* logits, int* out_ids, int V, int M) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_v(256, h);
        sycl::local_accessor<int, 1> sh_i(256, h);
        h.parallel_for(NR(M, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), tid = (int)it.get_local_id(0);
            const float* row = logits + (size_t)m * V;
            float bv = -1e30f; int bi = 0;
            for (int i = tid; i < V; i += 256) {
                const float v = row[i];
                if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
            }
            sh_v[tid] = bv; sh_i[tid] = bi;
            sycl::group_barrier(it.get_group());
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) {
                    const float v1 = sh_v[tid + s]; const int i1 = sh_i[tid + s];
                    if (v1 > sh_v[tid] || (v1 == sh_v[tid] && i1 < sh_i[tid])) { sh_v[tid] = v1; sh_i[tid] = i1; }
                }
                sycl::group_barrier(it.get_group());
            }
            if (tid == 0) out_ids[m] = sh_i[0];
        });
    });
}

// ============================================================================
// Exact Cauchy-Schwarz INT8 Head Screening (STRATA_INK_SYCL_HEAD_SCREEN=1)
// ============================================================================
constexpr int kHsBins = 65536;
constexpr int kHsCap = 2048;

inline uint32_t hs_ordered(float v) {
    const uint32_t b = sycl::bit_cast<uint32_t>(v);
    return b ^ ((b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

inline float hs_from_ordered(uint32_t o) {
    const uint32_t b = o ^ ((o & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu);
    return sycl::bit_cast<float>(b);
}

inline uint64_t ink_topk_key(float v, int idx) {
    if (v != v) return 0ull;
    if (v == 0.0f) v = 0.0f;
    uint32_t b = sycl::bit_cast<uint32_t>(v);
    b ^= (b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return ((uint64_t)b << 32) | (uint64_t)(0xFFFFFFFFu - (uint32_t)idx);
}

inline float ink_topk_key_value(uint64_t key) {
    uint32_t b = (uint32_t)(key >> 32);
    b ^= (b & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return sycl::bit_cast<float>(b);
}

inline int32_t ink_topk_key_index(uint64_t key) {
    return (int32_t)(0xFFFFFFFFu - (uint32_t)(key & 0xFFFFFFFFu));
}

template <typename AccT>
inline void ink_topk_sort2048(AccT& a, sycl::nd_item<1>& it) {
    const int tid = (int)it.get_local_id(0);
    auto grp = it.get_group();
    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < 2048; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint64_t x = a[i], y = a[ixj];
                    if ((i & k) == 0) {
                        if (x < y) { a[i] = y; a[ixj] = x; }
                    } else {
                        if (x > y) { a[i] = y; a[ixj] = x; }
                    }
                }
            }
            sycl::group_barrier(grp);
        }
    }
}

// Build exact INT8 Cauchy-Schwarz screening index from BF16 unembed weights [V, 2304]
inline void k_build_unembed_screen_bf16(const uint16_t* W, int8_t* q8_out, float* sc_out, float* eps_out, int V) {
    Q().parallel_for(NR((V + 15) / 16, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int sg = (int)it.get_local_id(0) >> 4;
        const int lane = (int)it.get_local_id(0) & 15;
        const int row = (int)it.get_group(0) * 16 + sg;
        if (row >= V) return;
        const uint16_t* wr = W + (size_t)row * 2304;
        float am = 0.0f;
        for (int k = lane; k < 2304; k += 16) {
            const float w = sycl::fabs(bf16_to_f32(wr[k]));
            if (w > am) am = w;
        }
        am = sg_max(it, am);
        const float s = am * (1.0f / 127.0f);
        const float inv = (s > 0.0f) ? (127.0f / am) : 0.0f;
        int8_t* dst = q8_out + (size_t)row * 2304;
        float err2 = 0.0f;
        for (int k = lane; k < 2304; k += 16) {
            const float w = bf16_to_f32(wr[k]);
            int q = (int)sycl::round(w * inv);
            q = sycl::clamp(q, -127, 127);
            dst[k] = (int8_t)q;
            const float d = w - (float)q * s;
            err2 += d * d;
        }
        err2 = sg_sum(it, err2);
        if (lane == 0) {
            sc_out[row] = s;
            eps_out[row] = sycl::sqrt(err2) * 1.001f + 1e-4f;
        }
    });
}

// Build exact INT8 Cauchy-Schwarz screening index from FP32 unembed weights [V, 2304]
inline void k_build_unembed_screen_f32(const float* W, int8_t* q8_out, float* sc_out, float* eps_out, int V) {
    Q().parallel_for(NR((V + 15) / 16, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int sg = (int)it.get_local_id(0) >> 4;
        const int lane = (int)it.get_local_id(0) & 15;
        const int row = (int)it.get_group(0) * 16 + sg;
        if (row >= V) return;
        const float* wr = W + (size_t)row * 2304;
        float am = 0.0f;
        for (int k = lane; k < 2304; k += 16) {
            const float w = sycl::fabs(wr[k]);
            if (w > am) am = w;
        }
        am = sg_max(it, am);
        const float s = am * (1.0f / 127.0f);
        const float inv = (s > 0.0f) ? (127.0f / am) : 0.0f;
        int8_t* dst = q8_out + (size_t)row * 2304;
        float err2 = 0.0f;
        for (int k = lane; k < 2304; k += 16) {
            const float w = wr[k];
            int q = (int)sycl::round(w * inv);
            q = sycl::clamp(q, -127, 127);
            dst[k] = (int8_t)q;
            const float d = w - (float)q * s;
            err2 += d * d;
        }
        err2 = sg_sum(it, err2);
        if (lane == 0) {
            sc_out[row] = s;
            eps_out[row] = sycl::sqrt(err2) * 1.001f + 1e-4f;
        }
    });
}

// Build exact INT8 Cauchy-Schwarz screening index from MX8 unembed weights ([N_total, 2304] E4M3 + [N_total, 72] UE8M0)
inline void k_build_unembed_screen_mx8(const uint8_t* W, int8_t* q8_out, float* sc_out, float* eps_out,
                                       int V, int N_total) {
    const int n_tot = (N_total > 0) ? N_total : V;
    const uint8_t* S = W + (size_t)n_tot * 2304;
    Q().parallel_for(NR((V + 15) / 16, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int sg = (int)it.get_local_id(0) >> 4;
        const int lane = (int)it.get_local_id(0) & 15;
        const int row = (int)it.get_group(0) * 16 + sg;
        if (row >= V) return;
        const uint8_t* wr = W + (size_t)row * 2304;
        const uint8_t* sr = S + (size_t)row * 72;
        float am = 0.0f;
        for (int blk0 = 0; blk0 < 72; blk0 += 8) {
            const int blk = blk0 + (lane >> 1);
            if (blk < 72) {
                const int col0 = (blk << 5) + ((lane & 1) << 4);
                const float sc = ue8m0_to_f32(sr[blk]);
                const sycl::uchar16 w16 = *reinterpret_cast<const sycl::uchar16*>(wr + col0);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float w = sycl::fabs(e4m3_to_f32(w16[j]) * sc);
                    if (w > am) am = w;
                }
            }
        }
        am = sg_max(it, am);
        const float s = am * (1.0f / 127.0f);
        const float inv = (s > 0.0f) ? (127.0f / am) : 0.0f;
        int8_t* dst = q8_out + (size_t)row * 2304;
        float err2 = 0.0f;
        for (int blk0 = 0; blk0 < 72; blk0 += 8) {
            const int blk = blk0 + (lane >> 1);
            if (blk < 72) {
                const int col0 = (blk << 5) + ((lane & 1) << 4);
                const float sc = ue8m0_to_f32(sr[blk]);
                const sycl::uchar16 w16 = *reinterpret_cast<const sycl::uchar16*>(wr + col0);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float w = e4m3_to_f32(w16[j]) * sc;
                    int q = sycl::clamp((int)sycl::round(w * inv), -127, 127);
                    dst[col0 + j] = (int8_t)q;
                    const float d = w - (float)q * s;
                    err2 += d * d;
                }
            }
        }
        err2 = sg_sum(it, err2);
        if (lane == 0) {
            sc_out[row] = s;
            eps_out[row] = sycl::sqrt(err2) * 1.001f + 1e-4f;
        }
    });
}

// Hidden vector L2 norm ||h||_2
inline void k_hs_l2norm(const float* h, float* out_norm) {
    Q().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(NR(1, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int tid = (int)it.get_local_id(0);
            auto grp = it.get_group();
            float ss = 0.0f;
            for (int i = tid; i < 2304; i += 256) ss += h[i] * h[i];
            ss = sycl::reduce_over_group(grp, ss, sycl::plus<float>());
            if (tid == 0) out_norm[0] = sycl::sqrt(ss);
        });
    });
}

// Pass 1: 16B vectorized INT8 dot against h + 65536-bin lower-bound histogram
inline void k_hs_pass1(const int8_t* q8, const float* sc, const float* eps,
                       const float* h, const float* h_norm,
                       float* dot_hat, int* hist, int V) {
    Q().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> s_h(2304, cgh);
        cgh.parallel_for(NR((V + 15) / 16, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int tid = (int)it.get_local_id(0);
            const int sg = tid >> 4;
            const int lane = tid & 15;
            const int row = (int)it.get_group(0) * 16 + sg;
            for (int i = tid; i < 2304; i += 256) s_h[i] = h[i];
            sycl::group_barrier(it.get_group());
            if (row >= V) return;

            const sycl::uint4* qr4 = reinterpret_cast<const sycl::uint4*>(q8 + (size_t)row * 2304);
            float acc = 0.0f;
            for (int b = lane; b < 144; b += 16) {
                const sycl::uint4 wv = qr4[b];
                const int k0 = b << 4;
                auto dot4 = [&](uint32_t w, int off) {
                    acc = sycl::fma((float)(int8_t)((w >> 0) & 0xFFu),  s_h[off + 0], acc);
                    acc = sycl::fma((float)(int8_t)((w >> 8) & 0xFFu),  s_h[off + 1], acc);
                    acc = sycl::fma((float)(int8_t)((w >> 16) & 0xFFu), s_h[off + 2], acc);
                    acc = sycl::fma((float)(int8_t)((w >> 24) & 0xFFu), s_h[off + 3], acc);
                };
                dot4(wv.x(), k0 + 0);
                dot4(wv.y(), k0 + 4);
                dot4(wv.z(), k0 + 8);
                dot4(wv.w(), k0 + 12);
            }
            acc = sg_sum(it, acc);
            if (lane == 0) {
                const float d = acc * sc[row];
                dot_hat[row] = d;
                const float lb = d - eps[row] * h_norm[0];
                if (sycl::isfinite(lb)) {
                    const uint32_t bin = hs_ordered(lb) >> 16;
                    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space> r(hist[bin]);
                    r.fetch_add(1);
                }
            }
        });
    });
}

// Find threshold T where >= min_count (128) rows reach lower bound; clear histogram & reset counters
inline void k_hs_threshold(int* hist, float* d_T, int* cnt, int* flag, int* fin, int V_target) {
    const int min_count = sycl::min(128, V_target);
    Q().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<int, 1> s_sum(256, cgh);
        sycl::local_accessor<int, 1> s_pre(256, cgh);
        sycl::local_accessor<int, 1> s_found(1, cgh);
        cgh.parallel_for(NR(1, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int t = (int)it.get_local_id(0);
            auto grp = it.get_group();
            const int b0 = (255 - t) * 256;
            int sum = 0;
            for (int i = 0; i < 256; ++i) sum += hist[b0 + i];
            s_sum[t] = sum;
            if (t == 0) s_found[0] = -1;
            sycl::group_barrier(grp);

            if (t == 0) {
                int run = 0;
                for (int i = 0; i < 256; ++i) {
                    s_pre[i] = run;
                    run += s_sum[i];
                    if (s_found[0] < 0 && run >= min_count) s_found[0] = i;
                }
                cnt[0] = 0;
                fin[0] = 1;
                flag[0] = (s_found[0] < 0) ? 1 : 0;
            }
            sycl::group_barrier(grp);

            if (t == s_found[0]) {
                int run = s_pre[t];
                for (int i = 255; i >= 0; --i) {
                    run += hist[b0 + i];
                    if (run >= min_count) {
                        d_T[0] = hs_from_ordered((uint32_t)(b0 + i) << 16);
                        break;
                    }
                }
            }
            for (int i = 0; i < 256; ++i) hist[b0 + i] = 0;
        });
    });
}

// Candidates with upper bound ub >= T; finite check on every 67th row
inline void k_hs_cand(const float* dot_hat, const float* eps, const float* h_norm,
                      const float* d_T, int32_t* cand, int* cnt, int* fin, int V) {
    Q().parallel_for(NR((V + 255) / 256, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int row = (int)it.get_global_id(0);
        if (row >= V) return;
        const float d = dot_hat[row];
        if (row % 67 == 0 && !sycl::isfinite(d)) {
            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space> r(*fin);
            r.fetch_and(0);
        }
        if (d + eps[row] * h_norm[0] >= d_T[0]) {
            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space> r(*cnt);
            const int pos = r.fetch_add(1);
            if (pos < kHsCap) cand[pos] = row;
        }
    });
}

// Exact logit evaluation for candidates: matches k_linear_bf16_sg16 FMA & softcap arithmetic bit-for-bit!
template <typename WT>
inline void k_hs_exact(const WT* W, const float* h, const int32_t* cand,
                       const int* cnt, uint64_t* keys, float cap) {
    const float inv = 1.0f / cap;
    Q().parallel_for(NR(64, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int tid = (int)it.get_local_id(0);
        const int sub = tid >> 4;
        const int lane = tid & 15;

        const int n = sycl::min(cnt[0], kHsCap);
        const int grid_step = (int)it.get_group_range(0) * 8;
        for (int ci = (int)it.get_group(0) * 8 + sub; ci < n; ci += grid_step) {
            const int row = cand[ci];
            const WT* wp = W + (size_t)row * 2304;
            float a = 0.0f;
            for (int k = lane * 4; k < 2304; k += 64) {
                float w0, w1, w2, w3;
                if constexpr (std::is_same_v<WT, uint16_t>) {
                    w0 = bf16_to_f32(wp[k + 0]); w1 = bf16_to_f32(wp[k + 1]);
                    w2 = bf16_to_f32(wp[k + 2]); w3 = bf16_to_f32(wp[k + 3]);
                } else {
                    w0 = (float)wp[k + 0]; w1 = (float)wp[k + 1];
                    w2 = (float)wp[k + 2]; w3 = (float)wp[k + 3];
                }
                const float* xp = h + k;
                a += w0 * xp[0] + w1 * xp[1] + w2 * xp[2] + w3 * xp[3];
            }
            const float v = sg_sum(it, a);
            if (lane == 0) {
                const float val = cap * sycl::tanh(sycl::clamp(v * inv, -15.0f, 15.0f));
                keys[ci] = ink_topk_key(val, row);
            }
        }
    });
}

// Exact MX8 logit evaluation for candidates: matches k_linear_mx8_sg16 + softcap bit-for-bit!
inline void k_hs_exact_mx8(const uint8_t* W, int N_total, const float* h, const int32_t* cand,
                           const int* cnt, uint64_t* keys, float cap) {
    const float inv = 1.0f / cap;
    const uint8_t* S = W + (size_t)N_total * 2304;
    Q().parallel_for(NR(64, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int tid = (int)it.get_local_id(0);
        const int sub = tid >> 4;
        const int lane = tid & 15;

        const int n = sycl::min(cnt[0], kHsCap);
        const int grid_step = (int)it.get_group_range(0) * 8;
        for (int ci = (int)it.get_group(0) * 8 + sub; ci < n; ci += grid_step) {
            const int row = cand[ci];
            const uint8_t* wr = W + (size_t)row * 2304;
            const uint8_t* sr = S + (size_t)row * 72;
            float acc = 0.0f;
            for (int blk0 = 0; blk0 < 72; blk0 += 8) {
                const int blk = blk0 + (lane >> 1);
                if (blk < 72) {
                    const int col0 = (blk << 5) + ((lane & 1) << 4);
                    const float sc = ue8m0_to_f32(sr[blk]);
                    const sycl::uchar16 w16 = *reinterpret_cast<const sycl::uchar16*>(wr + col0);
                    float wf[16];
#pragma unroll
                    for (int j = 0; j < 16; ++j) wf[j] = e4m3_to_f32(w16[j]) * sc;
                    const float* xp = h + col0;
                    float p = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) p = sycl::fma(wf[j], xp[j], p);
                    acc += p;
                }
            }
            const float v = sg_sum(it, acc);
            if (lane == 0) {
                const float val = cap * sycl::tanh(sycl::clamp(v * inv, -15.0f, 15.0f));
                keys[ci] = ink_topk_key(val, row);
            }
        }
    });
}

// Bitonic sort 2048 keys and extract Top-128
inline void k_hs_sort(const uint64_t* keys, const int* cnt, int* flag,
                      float* out_val, int32_t* out_idx, int* out_argmax,
                      uint8_t* out_fin, const int* fin, int V_target) {
    const int min_count = sycl::min(128, V_target);
    Q().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<uint64_t, 1> s_key(2048, cgh);
        cgh.parallel_for(NR(1, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int tid = (int)it.get_local_id(0);
            const int n = cnt[0];
            for (int i = tid; i < 2048; i += 256) {
                s_key[i] = (i < n && i < kHsCap) ? keys[i] : 0ull;
            }
            sycl::group_barrier(it.get_group());

            ink_topk_sort2048(s_key, it);

            if (tid < 128) {
                const uint64_t k = s_key[tid];
                if (out_val) out_val[tid] = ink_topk_key_value(k);
                if (out_idx) out_idx[tid] = ink_topk_key_index(k);
            }
            if (tid == 0) {
                if (out_argmax) out_argmax[0] = ink_topk_key_index(s_key[0]);
                if (out_fin && fin) out_fin[0] = (uint8_t)(fin[0] != 0 ? 1 : 0);
                if (n > kHsCap || n < min_count) flag[0] = 1;
            }
        });
    });
}

// Head screening state & memory manager for SYCL
struct HeadScreenSycl {
    int8_t* d_q8 = nullptr;       // [V * 2304]
    float* d_sc = nullptr;        // [V]
    float* d_eps = nullptr;       // [V]
    float* d_dot = nullptr;       // [V]
    int* d_hist = nullptr;        // [kHsBins = 65536]
    float* d_T = nullptr;         // [1]
    float* d_hn = nullptr;        // [1]
    int32_t* d_cand = nullptr;    // [kHsCap = 2048]
    uint64_t* d_keys = nullptr;   // [kHsCap = 2048]
    int* d_misc = nullptr;        // [8] {cnt, flag, fin, ...}
    int* h_misc = nullptr;        // host pinned [8]

    int V = 0;
    bool ready = false;
    bool index_built = false;
    long calls = 0, fallbacks = 0, cand_sum = 0;

    bool ensure(int v) {
        if (ready && V == v) return true;
        free_all();
        V = v;
        auto& q = Q();
        d_q8 = sycl::malloc_device<int8_t>((size_t)V * 2304, q);
        d_sc = sycl::malloc_device<float>(V, q);
        d_eps = sycl::malloc_device<float>(V, q);
        d_dot = sycl::malloc_device<float>(V, q);
        d_hist = sycl::malloc_device<int>(kHsBins, q);
        d_T = sycl::malloc_device<float>(1, q);
        d_hn = sycl::malloc_device<float>(1, q);
        d_cand = sycl::malloc_device<int32_t>(kHsCap, q);
        d_keys = sycl::malloc_device<uint64_t>(kHsCap, q);
        d_misc = sycl::malloc_device<int>(8, q);
        h_misc = sycl::malloc_host<int>(8, q);
        if (!d_q8 || !d_sc || !d_eps || !d_dot || !d_hist || !d_T || !d_hn || !d_cand || !d_keys || !d_misc || !h_misc) {
            free_all();
            return false;
        }
        q.memset(d_hist, 0, kHsBins * sizeof(int));
        q.memset(d_misc, 0, 8 * sizeof(int));
        q.wait();
        ready = true;
        return true;
    }

    template <typename WT>
    void ensure_index(const WT* W, int v) {
        if (index_built && V == v) return;
        if (!ensure(v)) return;
        if constexpr (std::is_same_v<WT, uint16_t>) {
            k_build_unembed_screen_bf16(W, d_q8, d_sc, d_eps, V);
        } else {
            k_build_unembed_screen_f32(reinterpret_cast<const float*>(W), d_q8, d_sc, d_eps, V);
        }
        Q().wait();
        index_built = true;
    }

    void ensure_index_mx8(const uint8_t* W, int v, int n_total) {
        if (index_built && V == v) return;
        if (!ensure(v)) return;
        k_build_unembed_screen_mx8(W, d_q8, d_sc, d_eps, V, n_total);
        Q().wait();
        index_built = true;
    }

    void free_all() {
        auto& q = Q();
        if (d_q8) sycl::free(d_q8, q);
        if (d_sc) sycl::free(d_sc, q);
        if (d_eps) sycl::free(d_eps, q);
        if (d_dot) sycl::free(d_dot, q);
        if (d_hist) sycl::free(d_hist, q);
        if (d_T) sycl::free(d_T, q);
        if (d_hn) sycl::free(d_hn, q);
        if (d_cand) sycl::free(d_cand, q);
        if (d_keys) sycl::free(d_keys, q);
        if (d_misc) sycl::free(d_misc, q);
        if (h_misc) sycl::free(h_misc, q);
        d_q8 = nullptr; d_sc = nullptr; d_eps = nullptr; d_dot = nullptr;
        d_hist = nullptr; d_T = nullptr; d_hn = nullptr; d_cand = nullptr;
        d_keys = nullptr; d_misc = nullptr; h_misc = nullptr;
        ready = false; index_built = false; V = 0;
    }

    ~HeadScreenSycl() { free_all(); }

    template <typename WT>
    bool screen_top128(const WT* W, const float* d_h, float cap, int v,
                       float* out_val, int32_t* out_idx, uint8_t* out_fin, int* out_argmax = nullptr) {
        if (!index_built || V != v) ensure_index(W, v);
        if (!ready || !index_built) return false;

        auto& q = Q();
        k_hs_l2norm(d_h, d_hn);
        k_hs_pass1(d_q8, d_sc, d_eps, d_h, d_hn, d_dot, d_hist, V);
        k_hs_threshold(d_hist, d_T, d_misc + 0, d_misc + 1, d_misc + 2, V);
        k_hs_cand(d_dot, d_eps, d_hn, d_T, d_cand, d_misc + 0, d_misc + 2, V);
        k_hs_exact(W, d_h, d_cand, d_misc + 0, d_keys, cap);
        k_hs_sort(d_keys, d_misc + 0, d_misc + 1, out_val, out_idx, out_argmax, out_fin, d_misc + 2, V);

        q.memcpy(h_misc, d_misc, 3 * sizeof(int)).wait();
        ++calls;
        cand_sum += h_misc[0];
        if (h_misc[1] != 0) {
            ++fallbacks;
            return false;
        }
        return true;
    }

    bool screen_top128_mx8(const uint8_t* W, int n_total, const float* d_h, float cap, int v,
                           float* out_val, int32_t* out_idx, uint8_t* out_fin, int* out_argmax = nullptr) {
        if (!index_built || V != v) ensure_index_mx8(W, v, n_total);
        if (!ready || !index_built) return false;

        auto& q = Q();
        k_hs_l2norm(d_h, d_hn);
        k_hs_pass1(d_q8, d_sc, d_eps, d_h, d_hn, d_dot, d_hist, V);
        k_hs_threshold(d_hist, d_T, d_misc + 0, d_misc + 1, d_misc + 2, V);
        k_hs_cand(d_dot, d_eps, d_hn, d_T, d_cand, d_misc + 0, d_misc + 2, V);
        k_hs_exact_mx8(W, n_total, d_h, d_cand, d_misc + 0, d_keys, cap);
        k_hs_sort(d_keys, d_misc + 0, d_misc + 1, out_val, out_idx, out_argmax, out_fin, d_misc + 2, V);

        q.memcpy(h_misc, d_misc, 3 * sizeof(int)).wait();
        ++calls;
        cand_sum += h_misc[0];
        if (h_misc[1] != 0) {
            ++fallbacks;
            return false;
        }
        return true;
    }
};

}  // namespace ink_sycl
