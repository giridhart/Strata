// src/prefill/kernels.cu - see include/strata/prefill/kernels.hpp.
#include <sycl/sycl.hpp>
#include "strata/core/geometry.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/core/sycl_tuning.hpp"
#include "strata/prefill/gdn_xe.hpp"
#include "strata/prefill/gdn_chunk.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/router_top10.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace strata::prefill {
namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc, D = N * HC, LR = strata::core::kCompiledGeometry.hc_lr;
constexpr int KU = strata::core::kCompiledGeometry.n_expert_used;
constexpr int64_t FFC = strata::core::kCompiledGeometry.n_ff;
constexpr int S = strata::core::kCompiledGeometry.ssm_state_size, HK = strata::core::kCompiledGeometry.ssm_k_heads,
              HV = strata::core::kCompiledGeometry.ssm_v_heads, C = strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int NH = strata::core::kCompiledGeometry.n_head, HD = strata::core::kCompiledGeometry.head_dim;

inline float warp_sum(float v) {
    return sycl::reduce_over_group(sycl::ext::oneapi::this_work_item::get_sub_group(), v, sycl::plus<float>());
}
inline float warp_max(float v) {
    return sycl::reduce_over_group(sycl::ext::oneapi::this_work_item::get_sub_group(), v, sycl::maximum<float>());
}
inline uint16_t bf(float f) {
    uint32_t u = sycl::bit_cast<unsigned int>(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
// The BF16 GEMMs' second operand (STRATA_PREFILL_BF16X2): what the BF16 image `hi` left out of f, itself in BF16.
// W.hi + W.lo carries ~16 mantissa bits of the activation - the decode path's FP32 x to within ~1e-5.
inline uint16_t bf_lo(float f, uint16_t hi) { return bf(f - sycl::bit_cast<float>((uint32_t)hi << 16)); }
inline float sigm(float x) { return 1.0f / (1.0f + sycl::native::exp(-x)); }
inline uint16_t hf(float f) {
    return sycl::bit_cast<unsigned short, sycl::half>(
        sycl::vec<float, 1>(f).convert<sycl::half, sycl::rounding_mode::rte>()[0]);
}
// A SwiGLU product for an FP16 GEMM: saturated, so a token with a massive activation cannot turn into inf and then
// NaN in the down projection (decode's q8_1 has room to ~8e6; FP16 ends at 65504).  A NaN stays NaN (fminf/fmaxf
// would make it -65504 and hide where it came from); finite values below 65504 round exactly as before.
inline uint16_t hf_sat(float f) { return hf(sycl::isnan(f) ? f : sycl::fmin(sycl::fmax(f, -65504.0f), 65504.0f)); }
// block-wide sum for blockDim.x <= 1024, result broadcast
float block_sum(float v, float* sh) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = item_ct1.get_local_id(2) & 31, w = item_ct1.get_local_id(2) >> 5;
    v = warp_sum(v);
    /*
    DPCT1065:495: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (lane == 0) sh[w] = v;
    /*
    DPCT1065:496: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    const size_t nw = (item_ct1.get_local_range(2) + 31) >> 5;
    float t = (item_ct1.get_local_id(2) < nw) ? sh[item_ct1.get_local_id(2)] : 0.0f;
    if (w == 0) t = warp_sum(t);
    if (item_ct1.get_local_id(2) == 0) sh[0] = t;
    /*
    DPCT1065:497: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    return sh[0];
}
void check(const char* what) { (void)what; }
inline sycl::queue& get_default_queue() {
    static sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order()};
    return q;
}
unsigned blocks_for(int64_t n, int t = 256) { return (unsigned)((n + t - 1) / t); }

// ---------------------------------------------------------------- hyper-connection
void gr_norm_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps, float* __restrict__ xn,
                    uint16_t* __restrict__ xn16, uint16_t* __restrict__ xn16_lo, float* sh) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

    const int64_t row = item_ct1.get_group(2);  // t * 4 + c
    const int c = (int)(row % HC);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int d = item_ct1.get_local_id(2); d < N; d += item_ct1.get_local_range(2))
        ss += r[d] * r[d];
    const float rs = sycl::rsqrt(block_sum(ss, sh) / (float)N + eps);
    for (int d = item_ct1.get_local_id(2); d < N; d += item_ct1.get_local_range(2)) {
        const float v = r[d] * rs * w[c * N + d];
        xn[row * N + d] = v;
        const uint16_t h = bf(v);
        xn16[row * N + d] = h;
        if (xn16_lo) xn16_lo[row * N + d] = bf_lo(v, h);
    }
}
// F-1: the row scale only (and the BF16 image); gr_mix_r_kernel recomputes r * rs * w itself, in the same order,
// so the FP32 copy of the normalized rows (T x 10240 floats) is neither written nor read
void gr_norm_rs_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps, float* __restrict__ rs_out,
                       uint16_t* __restrict__ xn16, uint16_t* __restrict__ xn16_lo, float* sh) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

    const int64_t row = item_ct1.get_group(2);  // t * 4 + c
    const int c = (int)(row % HC);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int d = item_ct1.get_local_id(2); d < N; d += item_ct1.get_local_range(2))
        ss += r[d] * r[d];
    const float rs = sycl::rsqrt(block_sum(ss, sh) / (float)N + eps);
    if (item_ct1.get_local_id(2) == 0) rs_out[row] = rs;
    for (int d = item_ct1.get_local_id(2); d < N; d += item_ct1.get_local_range(2)) {
        const float v = r[d] * rs * w[c * N + d];
        const uint16_t h = bf(v);
        xn16[row * N + d] = h;
        if (xn16_lo) xn16_lo[row * N + d] = bf_lo(v, h);
    }
}
void gr_mix_r_kernel(const float* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
                     const float* __restrict__ g, float* __restrict__ mixed, uint16_t* __restrict__ mixed16, int64_t T,
                     uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed16_lo) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        const float x = R[j] * rs[t * HC + c] * w[c * N + d];  // gr_norm_kernel's value, bit for bit
        s = sycl::fma((float)x, sigm(g[j]), s);
    }
    s /= (float)HC;
    mixed[i] = s;
    if (mixed16) {
        const uint16_t h = bf(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
// F-2: gr_write_kernel for one row (t, c), then gr_norm_rs_kernel's reduction over it with the next half's norm
// weights - the same thread-to-element mapping (256 threads, stride 256) and block_sum, so rs and the BF16 image are
// the same bits, and R is not read back
constexpr int GRW_PER = (N + 255) / 256;
void gr_write_norm_rs_kernel(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj,
                             int64_t inj_ld, const float* __restrict__ w, float eps, float* __restrict__ rs_out,
                             uint16_t* __restrict__ xn16, uint16_t* __restrict__ xn16_lo, float* sh) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

    const int64_t row = item_ct1.get_group(2);  // t * 4 + c
    const int64_t t = row / HC;
    const int c = (int)(row % HC);
    float* r = R + row * N;
    const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float)HC);
    float v[GRW_PER];
    float ss = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = item_ct1.get_local_id(2); d < N; d += 256, ++k) {
        const float x = sycl::fma((float)(bo[t * N + d]), (float)sc, r[d]);
        r[d] = x;
        v[k] = x;
        ss += x * x;
    }
    const float rs = sycl::rsqrt(block_sum(ss, sh) / (float)N + eps);
    if (item_ct1.get_local_id(2) == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = item_ct1.get_local_id(2); d < N; d += 256, ++k) {
        const float x = v[k] * rs * w[c * N + d];
        const uint16_t h = bf(x);
        xn16[row * N + d] = h;
        if (xn16_lo) xn16_lo[row * N + d] = bf_lo(x, h);
    }
}
void gr_silu_kernel(const float* __restrict__ lo, uint16_t* __restrict__ lo16, uint16_t* __restrict__ lo16_lo,
                    int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (i >= n) return;
    const float x = lo[i] / (float)HC;
    const float v = x / (1.0f + sycl::native::exp(-x));
    const uint16_t h = bf(v);
    lo16[i] = h;
    if (lo16_lo) lo16_lo[i] = bf_lo(v, h);
}
void gr_mix_kernel(const float* __restrict__ xn, const float* __restrict__ g, float* __restrict__ mixed,
                   uint16_t* __restrict__ mixed16, int64_t T, uint16_t* __restrict__ mixed_h,
                   uint16_t* __restrict__ mixed16_lo) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        s = sycl::fma((float)(xn[j]), sigm(g[j]), s);
    }
    s /= (float)HC;
    mixed[i] = s;
    if (mixed16) {
        const uint16_t h = bf(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
void gr_write_kernel(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj, int64_t inj_ld,
                     int64_t T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (i >= T * D) return;
    const int64_t t = i / D, c = (i % D) / N, d = i % N;
    R[i] = sycl::fma((float)(bo[t * N + d]), 2.0f * sigm(inj[t * inj_ld + c] / (float)HC), R[i]);
}
void gr_broadcast_kernel(const float* __restrict__ e, float* __restrict__ R, int64_t T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (i >= T * D) return;
    const int64_t t = i / D, d = i % N;
    R[i] = e[t * N + d];
}

// ---------------------------------------------------------------- GDN
void gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt, const float* __restrict__ ssm_a,
                      float* __restrict__ gate, float* __restrict__ beta, int64_t T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (i >= T * HV) return;
    const int64_t t = i / HV, h = i % HV;
    const float v = ab[t * 2 * HV + h] + dt[h];
    gate[i] = (v > 20.0f ? v : sycl::log1p(sycl::native::exp(v))) * ssm_a[h];
    beta[i] = sigm(ab[t * 2 * HV + HV + h]);
}
// one thread per channel, walks the chunk; then a second kernel normalises
void gdn_conv_kernel(float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
                     float* __restrict__ h, int64_t T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int c = item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (c >= C) return;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = 0; t < T; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + sycl::native::exp(-s));
        v0 = v1;
        v1 = v2;
        v2 = x;
    }
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}
// C-3: the same 4-tap causal conv, tiled over tokens: thread (c, tile) reads its tile's 3 predecessors from the
// chunk (or the history before it) instead of carrying them - the conv reads inputs, not its own outputs, so the
// tiles are independent. The same expression per element (so the same bits); the history is written afterwards.
constexpr int CONV_TILE = 64;
void gdn_conv_tiled_kernel(const float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
                           float* __restrict__ h, int64_t T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int c = item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (c >= C) return;
    const int64_t t0 = (int64_t)item_ct1.get_group(1) * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int)(t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = t0; t < t1; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + sycl::native::exp(-s));
        v0 = v1;
        v1 = v2;
        v2 = x;
    }
}
// the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)
void gdn_conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int64_t T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int c = item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int)(t + 3)];
    }
    hist[c * 3] = v[0];
    hist[c * 3 + 1] = v[1];
    hist[c * 3 + 2] = v[2];
}
void gdn_l2_kernel(float* __restrict__ h, float eps, float* part) {
    // block (t, head) over the 32 q/k heads, 128 threads
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t t = item_ct1.get_group(1);
    const int head = item_ct1.get_group(2);
    float* x = h + t * C + head * S;
    const float v = x[item_ct1.get_local_id(2)];
    float sq = warp_sum(v * v);

    if ((item_ct1.get_local_id(2) & 31) == 0) part[item_ct1.get_local_id(2) >> 5] = sq;
    /*
    DPCT1065:500: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    const float ss = part[0] + part[1] + part[2] + part[3];
    x[item_ct1.get_local_id(2)] = v * sycl::rsqrt(ss + eps);
}
constexpr int RG = 4, RPG = S / RG;
/*
DPCT1110:40: The total declared local variable size in device function
gdn_rec_kernel exceeds 128 bytes and may cause high register pressure. Consult
with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
void gdn_rec_kernel(float* __restrict__ state, const float* __restrict__ h, const float* __restrict__ gate,
                    const float* __restrict__ beta, const float* __restrict__ z, const float* __restrict__ gamma,
                    float eps, float* __restrict__ y, uint16_t* __restrict__ y16, int64_t T, float* sk, float* sq,
                    float red[4 /*RG*/][128 /*S*/], float* wsum) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

    const int head = item_ct1.get_group(2), col = item_ct1.get_local_id(2), rg = item_ct1.get_local_id(1),
              tid = rg * S + col;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t)(rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t)HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r)
        s[r] = base[r * rs];
    const float g_col = gamma[col];
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        /*
        DPCT1118:41: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:501: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (tid < S) {
            sq[tid] = ht[qh * S + tid];
            sk[tid] = ht[HK * S + qh * S + tid];
        }
        /*
        DPCT1118:42: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:502: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        const float g = sycl::native::exp(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r)
            kv = sycl::fma(s[r], sk[rg * RPG + r], kv);
        red[rg][col] = kv;
        /*
        DPCT1118:43: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:503: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = sycl::fma((float)g, s[r], sk[rg * RPG + r] * delta);
            o = sycl::fma(s[r], sq[rg * RPG + r], o);
        }
        /*
        DPCT1118:44: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:504: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        red[rg][col] = o;
        /*
        DPCT1118:45: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:505: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        float oc = 0.0f, sp = 0.0f;
        if (rg == 0) {
            oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * sycl::rsqrt((float)S);
            sp = oc * oc;
        }
        sp = warp_sum(sp);
        if ((tid & 31) == 0) wsum[tid >> 5] = sp;
        /*
        DPCT1118:46: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:506: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float v = oc * sycl::rsqrt(ss / (float)S + eps) * g_col * sigm(z[t * HV * S + head * S + col]);
            y[t * HV * S + head * S + col] = v;
            y16[t * HV * S + head * S + col] = hf(v);
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r)
        base[r * rs] = s[r];
}

// D-2: the recurrence with the value columns split over 4 blocks per head (4x the blocks of the kernel above, a
// quarter of its threads per __syncthreads), and the output norm - the only step that couples the head's columns -
// in its own kernel. Per column the same arithmetic in the same order (the 4 row-group partial sums added as
// red[0] + red[1] + red[2] + red[3]; the norm's warp sums over the same 32-column warps): the same bits.
constexpr int CB = 32, NCB = S / CB;
/*
DPCT1110:47: The total declared local variable size in device function
gdn_rec_cols_kernel exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void gdn_rec_cols_kernel(float* __restrict__ state, const float* __restrict__ h, const float* __restrict__ gate,
                         const float* __restrict__ beta, float* __restrict__ oc_out, int64_t T, float* sk, float* sq,
                         float red[4 /*RG*/][32 /*CB*/]) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

    const int head = item_ct1.get_group(2) / NCB, cb = item_ct1.get_group(2) % NCB;
    const int c = item_ct1.get_local_id(2), rg = item_ct1.get_local_id(1), tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t)(rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t)HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r)
        s[r] = base[r * rs];
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        /*
        DPCT1118:48: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:507: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (tid < S) {
            sq[tid] = ht[qh * S + tid];
            sk[tid] = ht[HK * S + qh * S + tid];
        }
        /*
        DPCT1118:49: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:508: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        const float g = sycl::native::exp(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r)
            kv = sycl::fma(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        /*
        DPCT1118:50: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:509: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = sycl::fma((float)g, s[r], sk[rg * RPG + r] * delta);
            o = sycl::fma(s[r], sq[rg * RPG + r], o);
        }
        /*
        DPCT1118:51: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:510: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        red[rg][c] = o;
        /*
        DPCT1118:52: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:511: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (rg == 0)
            oc_out[t * HV * S + head * S + col] =
                (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * sycl::rsqrt((float)S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r)
        base[r * rs] = s[r];
}
// gdn_rec_cols_kernel with the next token's inputs (q/k rows, v, gate, beta) loaded into registers while this token
// computes (software pipelining).  The same arithmetic in the same order: the same bits, and the same CB-column split.
// STRATA_GDN_PIPELINE=0: gdn_rec_cols_kernel.
/*
DPCT1110:53: The total declared local variable size in device function
gdn_rec_cols_pipe_kernel exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void gdn_rec_cols_pipe_kernel(float* __restrict__ state, const float* __restrict__ h, const float* __restrict__ gate,
                              const float* __restrict__ beta, float* __restrict__ oc_out, int64_t T, float* sk,
                              float* sq, float red[4 /*RG*/][32 /*CB*/]) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int NT = CB * RG,
                  LPT = S / NT;  // threads, q/k rows loaded per thread

    const int head = item_ct1.get_group(2) / NCB, cb = item_ct1.get_group(2) % NCB;
    const int c = item_ct1.get_local_id(2), rg = item_ct1.get_local_id(1), tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t)(rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t)HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r)
        s[r] = base[r * rs];
    float nq[LPT], nk[LPT], nv = 0.0f, ng = 0.0f, nb = 0.0f;
    auto fetch = [&](int64_t t) {
        const float* ht = h + t * C;
#pragma unroll
        for (int u = 0; u < LPT; ++u) {
            nq[u] = ht[qh * S + tid + u * NT];
            nk[u] = ht[HK * S + qh * S + tid + u * NT];
        }
        nv = ht[2 * HK * S + head * S + col];
        ng = gate[t * HV + head];
        nb = beta[t * HV + head];
    };
    if (T > 0) fetch(0);
    for (int64_t t = 0; t < T; ++t) {
        float cq[LPT], ck[LPT];
#pragma unroll
        for (int u = 0; u < LPT; ++u) {
            cq[u] = nq[u];
            ck[u] = nk[u];
        }
        const float cv = nv, cg = ng, cbt = nb;
        /*
        DPCT1118:54: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:512: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
#pragma unroll
        for (int u = 0; u < LPT; ++u) {
            sq[tid + u * NT] = cq[u];
            sk[tid + u * NT] = ck[u];
        }
        /*
        DPCT1118:55: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:513: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (t + 1 < T) fetch(t + 1);
        const float g = sycl::native::exp(cg);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r)
            kv = sycl::fma(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        /*
        DPCT1118:56: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:514: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (cv - g * kv_col) * cbt;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = sycl::fma((float)g, s[r], sk[rg * RPG + r] * delta);
            o = sycl::fma(s[r], sq[rg * RPG + r], o);
        }
        /*
        DPCT1118:57: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:515: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        red[rg][c] = o;
        /*
        DPCT1118:58: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:516: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (rg == 0)
            oc_out[t * HV * S + head * S + col] =
                (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * sycl::rsqrt((float)S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r)
        base[r * rs] = s[r];
}
void gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma, float eps, float* __restrict__ y,
                         uint16_t* __restrict__ y16, float* wsum) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

    const int64_t t = item_ct1.get_group(2);
    const int head = item_ct1.get_group(1), col = item_ct1.get_local_id(2);
    const size_t at = (size_t)t * HV * S + (size_t)head * S + col;
    const float oc = y[at];
    float sp = warp_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    /*
    DPCT1065:517: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float v = oc * sycl::rsqrt(ss / (float)S + eps) * gamma[col] * sigm(z[t * HV * S + head * S + col]);
    y[at] = v;
    y16[at] = hf(v);
}

// ---------------------------------------------------------------- MoE
template <int REG>
/*
DPCT1110:59: The total declared local variable size in device function
route_kernel exceeds 128 bytes and may cause high register pressure. Consult
with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
void route_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ wout, int64_t T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t t =
        (int64_t)item_ct1.get_group(2) * (item_ct1.get_local_range(2) >> 5) + (item_ct1.get_local_id(2) >> 5);
    if (t >= T) return;
    const int lane = item_ct1.get_local_id(2) & 31;
    const float* lg = logits + t * (REG * 32);
    float v[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i)
        v[i] = lg[lane + i * 32];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i)
        mx = sycl::fmax(mx, v[i]);
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        v[i] = sycl::native::exp(v[i] - mx);
        sum += v[i];
    }
    const float rcp = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        v[i] *= rcp;
        if (sycl::isnan(v[i])) v[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < KU; ++rank) {
        float best = v[0];
        int ex = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i)
            if (v[i] > best) {
                best = v[i];
                ex = lane + i * 32;
            }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = sycl::permute_group_by_xor(sycl::ext::oneapi::this_work_item::get_sub_group(), best, m);
            const int oi = sycl::permute_group_by_xor(sycl::ext::oneapi::this_work_item::get_sub_group(), ex, m);
            if (ob > best || (ob == best && oi < ex)) {
                best = ob;
                ex = oi;
            }
        }
        if ((ex & 31) == lane) {
            v[ex / 32] = -INFINITY;
            selected_sum += best;
        }
        if (lane == 0) ids[t * KU + rank] = ex;
        if (rank == lane) selected = best;
    }
    selected_sum = sycl::fmax(warp_sum(selected_sum), 6.103515625e-5f);
    if (lane < KU) wout[t * KU + lane] = selected / selected_sum;
}
// Strata blob: gate/up codes [1280][640 B], down codes [2560][160 B], gate/up scales [1280][40] f16, down scales
// [2560][10] f16
template <bool HALF>
/*
DPCT1110:60: The total declared local variable size in device function
blob_dequant_kernel exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void blob_dequant_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ gu16, uint16_t* __restrict__ d16) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int64_t GU_ROWS = 2 * FFC, GU_RB = N / 4, D_RB = FFC / 4, GU_SC = N / 64, D_SC = FFC / 64;
    constexpr size_t O_D_CODES = (size_t)GU_ROWS * GU_RB, O_GU_SC = O_D_CODES + (size_t)N * D_RB,
                     O_D_SC = O_GU_SC + (size_t)GU_ROWS * GU_SC * 2;
    const int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                      item_ct1.get_local_id(2);  // one thread per 4 weights (one code byte)
    const int64_t n_gu = GU_ROWS * GU_RB, n_d = (int64_t)N * D_RB;
    if (i < n_gu) {
        const int64_t row = i / GU_RB, byte = i % GU_RB;
        const uint8_t c = blob[row * GU_RB + byte];
        const uint8_t* sp = blob + O_GU_SC + (size_t)(row * GU_SC + (byte * 4) / 64) * 2;
        const float d =
            sycl::vec<sycl::half, 1>(sycl::bit_cast<sycl::half, unsigned short>((uint16_t)(sp[0] | (sp[1] << 8))))
                .convert<float, sycl::rounding_mode::automatic>()[0];
        uint16_t* o = gu16 + row * N + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = (float)(((c >> (2 * k)) & 3) - 1) * d;
            o[k] = HALF ? hf(v) : bf(v);
        }
    } else if (i < n_gu + n_d) {
        const int64_t j = i - n_gu, row = j / D_RB, byte = j % D_RB;
        const uint8_t c = blob[O_D_CODES + row * D_RB + byte];
        const uint8_t* sp = blob + O_D_SC + (size_t)(row * D_SC + (byte * 4) / 64) * 2;
        const float d =
            sycl::vec<sycl::half, 1>(sycl::bit_cast<sycl::half, unsigned short>((uint16_t)(sp[0] | (sp[1] << 8))))
                .convert<float, sycl::rounding_mode::automatic>()[0];
        uint16_t* o = d16 + row * FFC + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = (float)(((c >> (2 * k)) & 3) - 1) * d;
            o[k] = HALF ? hf(v) : bf(v);
        }
    }
}
void swiglu_il_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (i >= n * FFC) return;
    const int64_t r = i / FFC, k = i % FFC;
    const float g = gu[r * (2 * FFC) + 2 * k], u = gu[r * (2 * FFC) + 2 * k + 1];
    h16[i] = hf_sat(g / (1.0f + sycl::native::exp(-g)) * u);
}
void swiglu_pair_kernel(const float* __restrict__ g, const float* __restrict__ u, uint16_t* __restrict__ h16,
                        int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (i >= n * FFC) return;
    const float a = g[i];
    h16[i] = hf_sat(a / (1.0f + sycl::native::exp(-a)) * u[i]);
}
void gather_rows16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ src, uint16_t* __restrict__ dst,
                          int64_t n, int64_t width) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i =
        (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);  // one uint4 (8 bf16)
    const int64_t per = width / 8;
    if (i >= n * per) return;
    const int64_t r = i / per, j = i % per;
    reinterpret_cast<sycl::uint4*>(dst)[r * per + j] =
        reinterpret_cast<const sycl::uint4*>(x)[(int64_t)src[r] * per + j];
}
void moe_combine_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot, const float* __restrict__ w,
                        const float* __restrict__ shared, const float* __restrict__ sg, float* __restrict__ bo,
                        int64_t T, const float* __restrict__ row_sd = nullptr) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        const int64_t r = slot[t * KU + k];
        const float v = row_sd ? Dm[r * N + d] * row_sd[r] : Dm[r * N + d];
        s = sycl::fma((float)(w[t * KU + k]), v, s);
    }
    bo[i] = s + shared[i] * sigm(sg[t]);
}
// Four columns per thread, 128-bit vector loads per slot (bitwise equal to moe_combine_kernel).
// Requires 16-byte aligned Dm / shared / bo (N is a multiple of 4, N * 4 bytes per row is a multiple of 16).
void moe_combine4_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                         const float* __restrict__ w, const sycl::float4* __restrict__ shared,
                         const float* __restrict__ sg, sycl::float4* __restrict__ bo,
                         int64_t T, const float* __restrict__ row_sd = nullptr) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (i >= T * (N / 4)) return;
    const int64_t t = i / (N / 4), d = (i % (N / 4)) * 4;
    sycl::float4 s(0.0f, 0.0f, 0.0f, 0.0f);
    sycl::float4 v[KU];
    float ww[KU];
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        ww[k] = w[t * KU + k];
        const int64_t r = slot[t * KU + k];
        v[k] = *reinterpret_cast<const sycl::float4*>(Dm + r * N + d);
        if (row_sd) {
            const float sd = row_sd[r];
            v[k] = sycl::float4(v[k].x() * sd, v[k].y() * sd, v[k].z() * sd, v[k].w() * sd);
        }
    }
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        s.x() = sycl::fma(ww[k], v[k].x(), s.x());
        s.y() = sycl::fma(ww[k], v[k].y(), s.y());
        s.z() = sycl::fma(ww[k], v[k].z(), s.z());
        s.w() = sycl::fma(ww[k], v[k].w(), s.w());
    }
    const float g = sigm(sg[t]);
    const sycl::float4 sh = shared[i];
    bo[i] = sycl::float4(s.x() + sh.x() * g, s.y() + sh.y() * g, s.z() + sh.z() * g, s.w() + sh.w() * g);
}
void moe_shared_init_kernel(const float* __restrict__ shared, const float* __restrict__ sg,
                            float* __restrict__ acc, int64_t T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (i >= T * N) return;
    acc[i] = shared[i] * sigm(sg[i / N]);
}
void moe_scatter_add_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ u_tok,
                            const int32_t* __restrict__ u_off, const int32_t* __restrict__ u_rows,
                            const float* __restrict__ u_w, float* __restrict__ acc) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t u = (int64_t)item_ct1.get_group(1);
    const int64_t d = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (d >= N) return;
    float s = 0.0f;
    for (int32_t j = u_off[u]; j < u_off[u + 1]; ++j)
        s = sycl::fma(u_w[j], Dm[(int64_t)u_rows[j] * N + d], s);
    acc[(int64_t)u_tok[u] * N + d] += s;
}

// ---------------------------------------------------------------- QSA helpers
void rms_rows_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t cols, int64_t ld, float eps,
                     float* sh) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

    float* r = x + (int64_t)item_ct1.get_group(2) * ld;
    float ss = 0.0f;
    for (int64_t c = item_ct1.get_local_id(2); c < cols; c += item_ct1.get_local_range(2))
        ss += r[c] * r[c];
    const float s = sycl::rsqrt(block_sum(ss, sh) / (float)cols + eps);
    /*
    DPCT1065:518: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    for (int64_t c = item_ct1.get_local_id(2); c < cols; c += item_ct1.get_local_range(2))
        r[c] = s * r[c] * w[c];
}
// TAB (#280, STRATA_ROPE_TABLE=1): the angles from the session's float64 table.  The host launches <false> whenever
// no table applies - the default - so the default kernel is 0.1.31's code exactly (the table read is not in it;
// with it merely skipped at run time, the compiled default path changed its results).
template <bool TAB>
void rope_kernel(float* __restrict__ x, int64_t heads, int64_t dim, int64_t ld, int64_t pos0, float theta_scale,
                 float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale,
                 const int32_t* __restrict__ mtab, strata::kernels::RopeTab rt) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t row = item_ct1.get_group(2);  // t * heads + h
    const int pair = item_ct1.get_local_id(2);  // 0..31
    const int64_t t = row / heads, h = row % heads;
    float* p = x + t * ld + h * dim;
    float c, s;
    if (!(TAB &&
          strata::kernels::rope_tab_cs(rt, strata::kernels::mrope_pos(mtab, (int)(pos0 + t), pair), pair, c, s))) {
        const float theta_extrap =
            (float)strata::kernels::mrope_pos(mtab, (int)(pos0 + t), pair) * sycl::pow(theta_scale, (float)pair);
        strata::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c,
                                           s);
    }
    const float a = p[pair], b = p[pair + 32];
    p[pair] = a * c - b * s;
    p[pair + 32] = a * s + b * c;
}
void split_q_kernel(const float* __restrict__ qf, float* __restrict__ q, int64_t T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (i >= T * NH * HD) return;
    const int64_t t = i / (NH * HD), h = (i / HD) % NH, d = i % HD;
    q[i] = qf[t * NH * (2 * HD) + h * (2 * HD) + d];
}
void gate_attn_kernel(const float* __restrict__ a, const float* __restrict__ qf, uint16_t* __restrict__ o16,
                      int64_t T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    if (i >= T * NH * HD) return;
    const int64_t t = i / (NH * HD), h = (i / HD) % NH, d = i % HD;
    o16[i] = hf(a[i] * (1.0f / (1.0f + sycl::native::exp(-qf[t * NH * (2 * HD) + h * (2 * HD) + HD + d]))));
}

// one block per (token, kv head, 64-value group); 64 threads. KV streaming: the pool page only if the block is
// resident (table >= 0), and the host copy and the prompt path's staging pool (both identity layout) when given.
void kv_append_kernel(const float* __restrict__ K, const float* __restrict__ V, int64_t pos0,
                      const int32_t* __restrict__ table, int64_t page_size, uint16_t* k_pool, uint16_t* v_pool,
                      int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, strata::kernels::KvHostPools host,
                      strata::kernels::KvHostPools stage, float* wm) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t t = item_ct1.get_group(2);
    const int kvh = item_ct1.get_group(1), g = item_ct1.get_group(0) >> 1;
    const bool is_v = (item_ct1.get_group(0) & 1) != 0;
    const int d = g * 64 + item_ct1.get_local_id(2);
    const float x = (is_v ? V : K)[t * 512 + kvh * 256 + d];
    const int64_t pos = pos0 + t;
    const int64_t page = table[pos / page_size];
    const int64_t row = (page * 2 + kvh) * page_size + pos % page_size;
    const int64_t row_id = ((pos / page_size) * 2 + kvh) * page_size + pos % page_size;
    if (k_pool != nullptr) {
        const uint16_t h = hf(x);
        if (page >= 0) (is_v ? v_pool : k_pool)[row * 256 + d] = h;
        if (host.k_pool != nullptr) (is_v ? host.v_pool : host.k_pool)[row_id * 256 + d] = h;
        if (stage.k_pool != nullptr) (is_v ? stage.v_pool : stage.k_pool)[row_id * 256 + d] = h;
        return;
    }
    float a = sycl::fabs(x);
    a = sycl::reduce_over_group(sycl::ext::oneapi::this_work_item::get_sub_group(), a, sycl::maximum<float>());

    if ((item_ct1.get_local_id(2) & 31) == 0) wm[item_ct1.get_local_id(2) >> 5] = a;
    /*
    DPCT1065:519: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    const float amax = sycl::fmax(wm[0], wm[1]);
    const uint16_t sb = hf(amax / 127.0f);
    const float sf = sycl::vec<sycl::half, 1>(sycl::bit_cast<sycl::half, unsigned short>(sb))
                         .convert<float, sycl::rounding_mode::automatic>()[0];
    int q = 0;
    if (sf > 0.0f) {
        q = sycl::vec<float, 1>{(x / sf)}.convert<int, sycl::rounding_mode::rte>()[0];
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    if (page >= 0) {
        (is_v ? v_q : k_q)[row * 256 + d] = (int8_t)q;
        if (item_ct1.get_local_id(2) == 0) (is_v ? v_scale : k_scale)[row * 4 + g] = sb;
    }
    if (host.k_q != nullptr) {
        (is_v ? host.v_q : host.k_q)[row_id * 256 + d] = (int8_t)q;
        if (item_ct1.get_local_id(2) == 0) (is_v ? host.v_scale : host.k_scale)[row_id * 4 + g] = sb;
    }
    if (stage.k_q != nullptr) {
        (is_v ? stage.v_q : stage.k_q)[row_id * 256 + d] = (int8_t)q;
        if (item_ct1.get_local_id(2) == 0) (is_v ? stage.v_scale : stage.k_scale)[row_id * 4 + g] = sb;
    }
}
void to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    for (int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2); i < n;
         i += (int64_t)item_ct1.get_group_range(2) * item_ct1.get_local_range(2))
        y[i] = hf(x[i]);
}
void round_f16_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    for (int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2); i < n;
         i += (int64_t)item_ct1.get_group_range(2) * item_ct1.get_local_range(2))
        y[i] = sycl::vec<sycl::half, 1>(sycl::vec<float, 1>(x[i]).convert<sycl::half, sycl::rounding_mode::rte>()[0])
                   .convert<float, sycl::rounding_mode::automatic>()[0];
}
void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, uint16_t* __restrict__ ylo, int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    for (int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2); i < n;
         i += (int64_t)item_ct1.get_group_range(2) * item_ct1.get_local_range(2)) {
        const uint16_t h = bf(x[i]);
        y[i] = h;
        if (ylo) ylo[i] = bf_lo(x[i], h);
    }
}

}  // namespace

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const strata::kernels::KvHostPools* host, const strata::kernels::KvHostPools* stage) {
    if (T <= 0) return;
    static_cast<sycl::queue*>(stream)->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> wm_acc_ct1(sycl::range<1>(2), cgh);

        strata::kernels::KvHostPools host_host_strata_kernels_KvHostPools_ct11 =
            host ? *host : strata::kernels::KvHostPools{};
        strata::kernels::KvHostPools stage_stage_strata_kernels_KvHostPools_ct12 =
            stage ? *stage : strata::kernels::KvHostPools{};

        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(8, 2, (unsigned)T) * sycl::range<3>(1, 1, 64), sycl::range<3>(1, 1, 64)),
            [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                kv_append_kernel(K, V, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale,
                                 host_host_strata_kernels_KvHostPools_ct11, stage_stage_strata_kernels_KvHostPools_ct12,
                                 wm_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
            });
    });
    check("kv_append");
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096)) *
                              sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { to_f16_kernel(x, y, n); });
    check("to_f16");
}
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096)) *
                              sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { round_f16_kernel(x, y, n); });
    check("round_f16");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    if (n <= 0) return;
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096)) *
                              sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { to_bf16_kernel(x, y, ylo, n); });
    check("to_bf16");
}

void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo, bool /*f16img*/) {
    static_cast<sycl::queue*>(stream)->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sh_acc_ct1(sycl::range<1>(32), cgh);

        cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)(T * HC)) * sycl::range<3>(1, 1, 256),
                                           sycl::range<3>(1, 1, 256)),
                         [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                             gr_norm_kernel(R, w_norm, eps, xn, xn16, xn16_lo,
                                            sh_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                         });
    });
    check("gr_norm");
}
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo, int64_t ldx, bool /*f16img*/) {
    (void)ldx;
    static_cast<sycl::queue*>(stream)->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sh_acc_ct1(sycl::range<1>(32), cgh);

        cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)(T * HC)) * sycl::range<3>(1, 1, 256),
                                           sycl::range<3>(1, 1, 256)),
                         [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                             gr_norm_rs_kernel(R, w_norm, eps, rs, xn16, xn16_lo,
                                               sh_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                         });
    });
    check("gr_norm_rs");
}
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(T * N)) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) {
            gr_mix_r_kernel(R, rs, w_norm, gated, mixed, mixed16, T, mixed_h, mixed16_lo);
        });
    check("gr_mix_r");
}
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, bool /*f16img*/) {
    (void)ldx;
    static_cast<sycl::queue*>(stream)->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sh_acc_ct1(sycl::range<1>(32), cgh);

        cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)(T * HC)) * sycl::range<3>(1, 1, 256),
                                           sycl::range<3>(1, 1, 256)),
                         [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                             gr_write_norm_rs_kernel(R, bo, inj, inj_ld, w_norm_next, eps, rs, xn16, xn16_lo,
                                                     sh_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                         });
    });
    check("gr_write_norm_rs");
}
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    static_cast<sycl::queue*>(stream)->submit([&](sycl::handler& cgh) {
        auto T_LR_ct3 = T * LR;

        cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(T * LR)) * sycl::range<3>(1, 1, 256),
                                           sycl::range<3>(1, 1, 256)),
                         [=](sycl::nd_item<3> /*item_ct1*/) { gr_silu_kernel(lo, lo16, lo16_lo, T_LR_ct3); });
    });
    check("gr_silu");
}
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h, uint16_t* mixed16_lo) {
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(T * N)) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { gr_mix_kernel(xn, gated, mixed, mixed16, T, mixed_h, mixed16_lo); });
    check("gr_mix");
}
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(T * D)) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { gr_write_kernel(R, bo, inj, inj_ld, T); });
    check("gr_write");
}
void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(T * D)) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { gr_broadcast_kernel(e, R, T); });
    check("gr_broadcast");
}
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T,
               void* stream) {
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(T * HV)) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { gdn_gates_kernel(ab, dt, ssm_a, gate, beta, T); });
    check("gdn_gates");
}
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream) {
    static const bool serial = std::getenv("STRATA_GDN_CONV_SERIAL") != nullptr;  // the old walk (A/B)
    if (serial || T <= CONV_TILE) {
        static_cast<sycl::queue*>(stream)->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, C / 128) * sycl::range<3>(1, 1, 128), sycl::range<3>(1, 1, 128)),
            [=](sycl::nd_item<3> /*item_ct1*/) { gdn_conv_kernel(history, qkv, conv_w, h, T); });
    } else {
        static_cast<sycl::queue*>(stream)->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, (unsigned)((T + CONV_TILE - 1) / CONV_TILE), C / 128) *
                                  sycl::range<3>(1, 1, 128),
                              sycl::range<3>(1, 1, 128)),
            [=](sycl::nd_item<3> /*item_ct1*/) { gdn_conv_tiled_kernel(history, qkv, conv_w, h, T); });
        static_cast<sycl::queue*>(stream)->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, C / 128) * sycl::range<3>(1, 1, 128), sycl::range<3>(1, 1, 128)),
            [=](sycl::nd_item<3> /*item_ct1*/) { gdn_conv_hist_kernel(history, qkv, T); });
    }
    static_cast<sycl::queue*>(stream)->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> part_acc_ct1(sycl::range<1>(4), cgh);

        cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, (unsigned)T, 2 * HK) * sycl::range<3>(1, 1, S),
                                           sycl::range<3>(1, 1, S)),
                         [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                             gdn_l2_kernel(h, eps, part_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                         });
    });
    check("gdn_conv");
}
// Variant 6, the Xe sub-group recurrence (gdn_xe.hpp): one barrier per token instead of five, the same bits.
// Arc A770 (Coder IQ1_M, 128K context, int8 KV): recurrence 1.83 -> 0.92 s on an 8K prompt (+5% prompt tok/s),
// 7.3 -> 3.65 s on 32K (+8%), the same output tokens.  On by default on Alchemist only (not measured on other cards).
// STRATA_GDN_XE=0: the column kernels everywhere; STRATA_GDN_XE=1: variant 6 on any Intel GPU with 16-lane sub-groups.
static bool gdn_xe_device(void* stream) {
    if (!stream) return false;
    auto* q = static_cast<sycl::queue*>(stream);
    const auto device = q->get_device();
    const auto subgroups = device.get_info<sycl::info::device::sub_group_sizes>();
    const bool sg16 = std::find(subgroups.begin(), subgroups.end(), size_t(16)) != subgroups.end();
    return sg16 && device.is_gpu() && device.get_info<sycl::info::device::vendor_id>() == 0x8086;
}
static bool gdn_xe_on(void* stream) {
    static const bool on = [stream] {
        const char* v = std::getenv("STRATA_GDN_XE");
        if (v && *v) return std::atoi(v) != 0 && gdn_xe_device(stream);
        try {
            auto* q = static_cast<sycl::queue*>(stream);
            std::string n = q->get_device().get_info<sycl::info::device::name>();
            if (n.find("Alchemist") != std::string::npos || n.find("Arc(TM) A") != std::string::npos)
                return gdn_xe_device(stream);
        } catch (...) {}
        return false;
    }();
    return on;
}

void gdn_recurrence_variant(int variant, float* state, const float* h, const float* gate, const float* beta,
                            const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                            void* stream, int64_t ld16) {
    (void)ld16;
    auto* q = static_cast<sycl::queue*>(stream);
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;  // the one-block-per-head kernel (A/B)
    const bool xe = T > 0 && !serial && variant == 6;
    if (xe && !gdn_xe_device(stream)) {
        throw std::runtime_error("GDN Xe variant requires an Intel GPU with 16-lane sub-groups");
    }
    if (!xe && (serial || T <= 0 || variant == 2)) {
        q->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> sk_acc_ct1(sycl::range<1>(128 /*S*/), cgh);
            sycl::local_accessor<float, 1> sq_acc_ct1(sycl::range<1>(128 /*S*/), cgh);
            sycl::local_accessor<float[4 /*RG*/][128 /*S*/], 0> red_acc_ct1(cgh);
            sycl::local_accessor<float, 1> wsum_acc_ct1(sycl::range<1>(16), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(1, 1, HV) * sycl::range<3>(1, RG, S), sycl::range<3>(1, RG, S)),
                [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                    gdn_rec_kernel(state, h, gate, beta, z, gamma, eps, y, y16, T,
                                   sk_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                   sq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(), red_acc_ct1,
                                   wsum_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                });
        });
    } else {
        if (xe) {
            detail::gdn_xe_launch(*q, state, h, gate, beta, y, T);
        } else {
            static const bool pipe = [] {
                const char* v = std::getenv("STRATA_GDN_PIPELINE");
                return v == nullptr || std::atoi(v) != 0;
            }();
            if (pipe)  // the software-pipelined loads (same bits)
                q->submit([&](sycl::handler& cgh) {
                    sycl::local_accessor<float, 1> sk_acc_ct1(sycl::range<1>(128 /*S*/), cgh);
                    sycl::local_accessor<float, 1> sq_acc_ct1(sycl::range<1>(128 /*S*/), cgh);
                    sycl::local_accessor<float[4 /*RG*/][32 /*CB*/], 0> red_acc_ct1(cgh);

                    cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, HV * NCB) * sycl::range<3>(1, RG, CB),
                                                       sycl::range<3>(1, RG, CB)),
                                     [=](sycl::nd_item<3> /*item_ct1*/) {
                                         gdn_rec_cols_pipe_kernel(
                                             state, h, gate, beta, y, T,
                                             sk_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                             sq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(), red_acc_ct1);
                                     });
                });
            else
                q->submit([&](sycl::handler& cgh) {
                    sycl::local_accessor<float, 1> sk_acc_ct1(sycl::range<1>(128 /*S*/), cgh);
                    sycl::local_accessor<float, 1> sq_acc_ct1(sycl::range<1>(128 /*S*/), cgh);
                    sycl::local_accessor<float[4 /*RG*/][32 /*CB*/], 0> red_acc_ct1(cgh);

                    cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, HV * NCB) * sycl::range<3>(1, RG, CB),
                                                       sycl::range<3>(1, RG, CB)),
                                     [=](sycl::nd_item<3> /*item_ct1*/) {
                                         gdn_rec_cols_kernel(state, h, gate, beta, y, T,
                                                             sk_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                                             sq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                                             red_acc_ct1);
                                     });
                });
        }
        q->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> wsum_acc_ct1(sycl::range<1>(4), cgh);

            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, HV, (unsigned)T) * sycl::range<3>(1, 1, S),
                                               sycl::range<3>(1, 1, S)),
                             [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                                 gdn_out_norm_kernel(z, gamma, eps, y, y16,
                                                     wsum_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                             });
        });
    }
    check("gdn_recurrence_variant");
}

void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream,
                    int64_t ldy) {
    if (gdn_chunk_step(state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ldy)) {
        return;
    }
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;
    const int v = (!serial && gdn_xe_on(stream)) ? 6 : 0;
    gdn_recurrence_variant(v, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ldy);
}
void gdn_recurrence_state_only(float* state, const float* h, const float* gate, const float* beta, float* y,
                               int64_t T, void* stream) {
    if (T <= 0) return;
    auto* q = stream ? static_cast<sycl::queue*>(stream) : &get_default_queue();
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;
    const bool xe = !serial && gdn_xe_on(q);
    if (xe) {
        detail::gdn_xe_launch(*q, state, h, gate, beta, y, T);
    } else {
        static const bool pipe = [] {
            const char* v = std::getenv("STRATA_GDN_PIPELINE");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (pipe)
            q->submit([&](sycl::handler& cgh) {
                sycl::local_accessor<float, 1> sk_acc_ct1(sycl::range<1>(128 /*S*/), cgh);
                sycl::local_accessor<float, 1> sq_acc_ct1(sycl::range<1>(128 /*S*/), cgh);
                sycl::local_accessor<float[4 /*RG*/][32 /*CB*/], 0> red_acc_ct1(cgh);

                cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, HV * NCB) * sycl::range<3>(1, RG, CB),
                                                   sycl::range<3>(1, RG, CB)),
                                 [=](sycl::nd_item<3> /*item_ct1*/) {
                                     gdn_rec_cols_pipe_kernel(
                                         state, h, gate, beta, y, T,
                                         sk_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                         sq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(), red_acc_ct1);
                                 });
            });
        else
            q->submit([&](sycl::handler& cgh) {
                sycl::local_accessor<float, 1> sk_acc_ct1(sycl::range<1>(128 /*S*/), cgh);
                sycl::local_accessor<float, 1> sq_acc_ct1(sycl::range<1>(128 /*S*/), cgh);
                sycl::local_accessor<float[4 /*RG*/][32 /*CB*/], 0> red_acc_ct1(cgh);

                cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, HV * NCB) * sycl::range<3>(1, RG, CB),
                                                   sycl::range<3>(1, RG, CB)),
                                 [=](sycl::nd_item<3> /*item_ct1*/) {
                                     gdn_rec_cols_kernel(state, h, gate, beta, y, T,
                                                         sk_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                                         sq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                                         red_acc_ct1);
                                 });
            });
    }
    check("gdn_recurrence_state_only");
    if (!stream) q->wait();
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream) {
    if (n_expert == 512)
        static_cast<sycl::queue*>(stream)->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)((T + 7) / 8)) * sycl::range<3>(1, 1, 256),
                              sycl::range<3>(1, 1, 256)),
            [=](sycl::nd_item<3> /*item_ct1*/)
                [[sycl::reqd_sub_group_size(32)]] { route_kernel<16>(logits, ids, weights, T); });
    else if (n_expert == 256)
        static_cast<sycl::queue*>(stream)->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)((T + 7) / 8)) * sycl::range<3>(1, 1, 256),
                              sycl::range<3>(1, 1, 256)),
            [=](sycl::nd_item<3> /*item_ct1*/)
                [[sycl::reqd_sub_group_size(32)]] { route_kernel<8>(logits, ids, weights, T); });
    else
        strata::kernels::router_top10(logits, (int)T, (int)n_expert, KU, ids, weights, stream);
    check("route");
}
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    constexpr int64_t n_tot = (2 * FFC) * (N / 4) + (int64_t)N * (FFC / 4);
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(n_tot)) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { blob_dequant_kernel<false>(blob, gu16, down16); });
    check("blob_dequant");
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    constexpr int64_t n_tot = (2 * FFC) * (N / 4) + (int64_t)N * (FFC / 4);
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(n_tot)) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { blob_dequant_kernel<true>(blob, gu16, down16); });
    check("blob_dequant_f16");
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(n * FFC)) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { swiglu_il_kernel(gu, h16, n); });
    check("swiglu_interleaved");
}
void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream) {
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(n * FFC)) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { swiglu_pair_kernel(g, u, h16, n); });
    check("swiglu_pair");
}
namespace {
void copy_i32_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    for (int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2); i < n;
         i += (int64_t)item_ct1.get_group_range(2) * item_ct1.get_local_range(2))
        dst[i] = src[i];
}
}  // namespace
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t b = (n + 255) / 256;
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)(b < 256 ? b : 256)) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { copy_i32_kernel(dst, src, n); });
    check("copy_i32");
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(n * (width / 8))) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { gather_rows16_kernel(x16, src, dst16, n, width); });
    check("gather_rows16");
}
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream, const float* row_sd) {
    if (T <= 0) return;
    auto* q = stream ? static_cast<sycl::queue*>(stream) : &get_default_queue();
    const bool no_comb4 = [] {
        const char* e = std::getenv("STRATA_NO_COMB4");
        return e && std::atoi(e) != 0;
    }();
    if (!no_comb4 && (N % 4 == 0) &&
        (((reinterpret_cast<uintptr_t>(Dm) | reinterpret_cast<uintptr_t>(shared) | reinterpret_cast<uintptr_t>(bo)) & 15) == 0)) {
        q->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(T * (N / 4))) * sycl::range<3>(1, 1, 256),
                              sycl::range<3>(1, 1, 256)),
            [=](sycl::nd_item<3> /*item_ct1*/) {
                moe_combine4_kernel(Dm, slot, w, reinterpret_cast<const sycl::float4*>(shared),
                                    sg, reinterpret_cast<sycl::float4*>(bo), T, row_sd);
            });
        check("moe_combine");
        if (!stream) q->wait();
        return;
    }
    q->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(T * N)) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { moe_combine_kernel(Dm, slot, w, shared, sg, bo, T, row_sd); });
    check("moe_combine");
    if (!stream) q->wait();
}
void moe_shared_init(const float* shared, const float* sg, float* acc, int64_t T, void* stream) {
    if (T <= 0) return;
    auto* q = stream ? static_cast<sycl::queue*>(stream) : &get_default_queue();
    q->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(T * N)) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { moe_shared_init_kernel(shared, sg, acc, T); });
    check("moe_shared_init");
    if (!stream) q->wait();
}
void moe_scatter_add(const float* Dm, const int32_t* u_tok, const int32_t* u_off, const int32_t* u_rows,
                     const float* u_w, int64_t n_u, float* acc, void* stream) {
    if (n_u <= 0) return;
    auto* q = stream ? static_cast<sycl::queue*>(stream) : &get_default_queue();
    STRATA_SYCL_RECORD_SHAPE(strata::sycl_tuning::KernelType::MOE_SCATTER_ADD, n_u, N, 0, 0, 0);
    auto& reg = strata::sycl_tuning::SyclTuningRegistry::instance();
    reg.try_auto_load(q->get_device());
    const uint64_t key = strata::sycl_tuning::make_kernel_key(
        strata::sycl_tuning::KernelType::MOE_SCATTER_ADD, n_u, N, 0, 0, 0);
    const auto tuned = reg.get_or_fallback(key, {256, 0, 0, strata::sycl_tuning::CachePolicy::StreamingL3});
    const int lws = (tuned.lws > 0 && tuned.lws % 16 == 0) ? tuned.lws : 256;
    q->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, (unsigned)n_u, blocks_for(N, lws)) * sycl::range<3>(1, 1, lws),
                          sycl::range<3>(1, 1, lws)),
        [=](sycl::nd_item<3> /*item_ct1*/) { moe_scatter_add_kernel(Dm, u_tok, u_off, u_rows, u_w, acc); });
    check("moe_scatter_add");
    if (!stream) q->wait();
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    if (rows <= 0) return;
    static_cast<sycl::queue*>(stream)->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sh_acc_ct1(sycl::range<1>(32), cgh);

        cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)rows) * sycl::range<3>(1, 1, 256),
                                           sycl::range<3>(1, 1, 256)),
                         [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(32)]] {
                             rms_rows_kernel(x, w, cols, ld, eps,
                                             sh_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                         });
    });
    check("rms_rows");
}
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const strata::kernels::RopeScaling& scaling, void* stream) {
    // The engine validates the resolved config at startup with the same rule (generate.cpp), so this only
    // fires for a caller that bypassed it; the prompt path has no error return here, so it stops the process.
    if (const char* why = strata::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const float theta_scale = powf((float)scaling.freq_base, -2.0f / 64.0f);
    const strata::kernels::RopeKernelArgs k = scaling.kernel_args(64);  // none: the identity constants
    const strata::kernels::RopeTab rt = strata::kernels::rope_table_for(scaling);
    if (rt.cos != nullptr)
        static_cast<sycl::queue*>(stream)->submit([&](sycl::handler& cgh) {
            auto strata_kernels_mrope_table_ct11 = strata::kernels::mrope_table();

            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)(T * heads)) * sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> /*item_ct1*/) {
                                 rope_kernel<true>(x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low,
                                                   k.corr_high, k.ext_factor, k.attn_factor,
                                                   strata_kernels_mrope_table_ct11, rt);
                             });
        });
    else
        static_cast<sycl::queue*>(stream)->submit([&](sycl::handler& cgh) {
            auto strata_kernels_mrope_table_ct11 = strata::kernels::mrope_table();

            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, (unsigned)(T * heads)) * sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> /*item_ct1*/) {
                                 rope_kernel<false>(x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low,
                                                    k.corr_high, k.ext_factor, k.attn_factor,
                                                    strata_kernels_mrope_table_ct11, rt);
                             });
        });
    check("rope");
}
void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(T * NH * HD)) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { split_q_kernel(q_full, q, T); });
    check("split_q");
}
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t ldo) {
    (void)ldo;
    static_cast<sycl::queue*>(stream)->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(T * NH * HD)) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> /*item_ct1*/) { gate_attn_kernel(attn, q_full, out16, T); });
    check("gate_attn");
}

}  // namespace strata::prefill
