// src/kernels/cuda/ple.cu - P2.S4: the PLE block's GPU half.
//
// See include/strata/kernels/ple.hpp for the structure and for the `normalized`-is-the-conv-input finding.
//
// The legacy arithmetic below follows the captured CPU ggml graph
// (`bench/micro/ple_in.bin` / `ple_out.bin`, produced by `ple_layer_xcheck.cpp`):
//
//   * `rms_norm` accumulates `(double)(x*x)` with the PRODUCT rounded in f32 first - that is literally what
//     `ggml_compute_forward_rms_norm_f32` does (`sum += (ggml_float)(x[i00]*x[i00])` with `ggml_float` =
//     double), and it is not the same as accumulating in f32 or as widening before the multiply.
//   * `silu` is `x / (1 + expf(-x))` in f32, which is `ggml_silu_f32`.
//   * the gate's `sqrt` and `sigmoid` are f32.
//
// The opt-in native BF16 path replaces only ple_value with the pinned CUDA single-token BF16/F32 MMVF.
// A separate opt-in native postops path follows the pinned CUDA arithmetic after both projections.
#include <sycl/sycl.hpp>
#include <cstdint>
#include "strata/kernels/ple.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/sycl_tuning.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
bool native_bf16 = false;
bool native_postops = false;

bool overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) return false;
    const uintptr_t aa = reinterpret_cast<uintptr_t>(a), bb = reinterpret_cast<uintptr_t>(b);
    return aa < bb ? bb - aa < a_bytes : aa - bb < b_bytes;
}

void history_advance_kernel(float* __restrict__ history, const float* __restrict__ normalized) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    const int channel = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
    if (channel >= NG_HC_DIM) return;
    float* column = history + (size_t)channel * NG_HIST;
    for (int row = 0; row + 1 < NG_HIST; ++row)
        column[row] = column[row + 1];
    column[NG_HIST - 1] = normalized[channel];
}

inline uint16_t bf16_bits(float f) {
    uint32_t i;
    memcpy(&i, &f, 4);
    i = (i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return (uint16_t)(i >> 16);
}

inline float bf16_float(uint16_t h) {
    const uint32_t i = (uint32_t)h << 16;
    float f;
    memcpy(&f, &i, 4);
    return f;
}

inline float silu_f(float x) { return x / (1.0f + sycl::native::exp(-x)); }

/// Block-wide sum in double, broadcast to all threads.  The leading `__syncthreads` matters: the result is
/// read out of `scratch[0]` and a later call reuses the array, so without a barrier a fast thread can
/// overwrite it before a slow one has read it - invisible in most runs and a slightly different norm when it
/// fires.
double block_sum(double v, double* scratch) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    item.barrier();
    const int lane = item.get_local_id(0) & 31, warp = item.get_local_id(0) >> 5;
    v = sycl::reduce_over_group(item.get_sub_group(), v, sycl::plus<double>());
    if (lane == 0) scratch[warp] = v;
    item.barrier();
    const int nw = ((int)item.get_local_range(0) + 31) >> 5;
    v = (int(item.get_local_id(0)) < nw) ? scratch[item.get_local_id(0)] : 0.0;
    if (warp == 0)
        v = sycl::reduce_over_group(item.get_sub_group(), v, sycl::plus<double>());
    if (item.get_local_id(0) == 0) scratch[0] = v;
    item.barrier();
    return scratch[0];
}

/// `grouped_norm`, ONE BLOCK PER STREAM.  The ggml form is `reshape_3d(x, n_embd, hc, T)` then
/// `rms_norm(..., eps) * w`, so ne0 = n_embd is the reduction axis and each hc stream is normalised on its
/// own.  In the flat ggml layout (ne0 fastest) stream c occupies [c*n_embd, (c+1)*n_embd).
void gnorm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n_embd,
                  float eps, double* scratch) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();

    const int c = item.get_group(0);
    const float* xc = x + (size_t)c * n_embd;
    const float* wc = w + (size_t)c * n_embd;
    float* yc = y + (size_t)c * n_embd;

    double acc = 0.0;
    for (int d = item.get_local_id(0); d < n_embd; d += item.get_local_range(0)) {
        // The PRODUCT is rounded in f32 before it is widened - `(ggml_float)(x[i00]*x[i00])`.
        const float sq = xc[d] * xc[d];
        acc += (double)sq;
    }
    const float mean = (float)(block_sum(acc, scratch) / (double)n_embd);
    const float scale = 1.0f / sycl::sqrt(mean + eps);
    for (int d = item.get_local_id(0); d < n_embd; d += item.get_local_range(0))
        yc[d] = xc[d] * scale * wc[d];
}

/// `s[c] = sum_d key[c][d]*query[c][d] / sqrt(n_embd)`, then the signed square root and the sigmoid.
///
/// `mag = sqrt(clamp(|s|, 1e-6, inf))` and `gate = sigmoid(sgn(s) * mag)`.  The clamp is a floor on |s|, so
/// it only bites near zero; the SIGN is carried separately, which is what keeps the gate symmetric about 0.5.
void gate_kernel(const float* __restrict__ key, const float* __restrict__ query, float* __restrict__ gate, int n_embd,
                 float inv_sqrt_n, double* scratch) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();

    const int c = item.get_group(0);
    const float* kc = key + (size_t)c * n_embd;
    const float* qc = query + (size_t)c * n_embd;
    double acc = 0.0;
    for (int d = item.get_local_id(0); d < n_embd; d += item.get_local_range(0))
        acc += (double)(kc[d] * qc[d]);
    const float s = (float)(block_sum(acc, scratch) / (double)1.0) * inv_sqrt_n;
    const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(s), 1e-6f));
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    if (item.get_local_id(0) == 0) gate[c] = 1.0f / (1.0f + sycl::native::exp(-(sgn * mag)));
}

/// `gated[c][d] = value[d] * gate[c]` - the value broadcast across the hc streams.
void bcast_kernel(const float* __restrict__ value, const float* __restrict__ gate, float* __restrict__ gated,
                  int n_embd, int hc) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    const int i = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
    if (i >= n_embd * hc) return;
    gated[i] = value[i % n_embd] * gate[i / n_embd];
}

/// The depthwise causal dilated conv, then SiLU.  One thread per channel.
///
/// `out[c] = sum_k kW[k][c] * terms[t - (kern-1-k)*dil][c]` with `t = hist` (the first new position), so tap k
/// reads row `hist - (kern-1-k)*dil` of `[history | new]`.  For the real geometry (kern 4, dil 3, hist 9) the
/// four taps read rows 0, 3, 6 and 9 - and row 9 is the NEW row, which is the only one beyond the history.
/// That is why no `terms` buffer is built: three taps come from the caller's history and one from `norm`.
///
/// `kW` IS GGML-NATIVE: `kW[k + kern*c]`.  The manifest's shape is [4, 10240] with ne0 = 4 fast, and
/// `ref/ngram.py`'s (4, 10240) numpy `kernel[k][c]` is the TRANSPOSE of that.  The source's own view
/// (`ggml_view_2d(model.layers[il].ple_conv1d, 1, hc_dim, nb[1], k*nb[0])`) settles which one is meant.
void conv_kernel(const float* __restrict__ hist, const float* __restrict__ norm, const uint16_t* __restrict__ kW,
                 float* __restrict__ out, int hc_dim, int kern, int dil, int nhist) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    const int c = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
    if (c >= hc_dim) return;
    float acc = 0.0f;
    for (int k = 0; k < kern; ++k) {
        const int row = nhist - (kern - 1 - k) * dil;  // tap 0 reads the FURTHEST back
        // ROW-FASTEST: `hist[row + nhist*c]`.  The conv state is `ggml_reshape_3d(state, d_conv-1,
        // conv_channels, n_seqs)`, so ne0 = hist varies fastest and the flat index is row + hist*channel.
        // Channel-slowest (`row*hc_dim + c`) is the natural thing to write and would read a transposed state -
        // `ple_layer_xcheck.cpp` L79-83 records getting this wrong once already.
        const float v = (row == nhist) ? norm[c] : hist[(size_t)row + (size_t)nhist * c];
        acc += f32_from_f16(kW[k + kern * c]) * v;
    }
    out[c] = silu_f(acc);
}

/// `result = hidden + gated + conv`, elementwise over hc_dim.
void add3_kernel(const float* __restrict__ hidden, const float* __restrict__ gated, const float* __restrict__ conv,
                 float* __restrict__ result, int n) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    const int i = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
    if (i < n) result[i] = hidden[i] + gated[i] + conv[i];
}

/// `y[o] = sum_i bf16(x[i]) * bf16(w[o*n_in + i])`.  The weight is BF16 and so is the ACTIVATION, which is
/// the contract for a BF16 tensor (`docs/activation-contract.md`); with both sides bf16 the products are
/// exact in f32 and only the summation order differs from ggml's.
void bf16_gemv_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ y, int n_in,
                      int n_out) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    const int o = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
    if (o >= n_out) return;
    const uint16_t* row = w + (size_t)o * n_in;
    double acc = 0.0;
    for (int i = 0; i < n_in; ++i)
        acc += (double)bf16_float(x[i]) * (double)bf16_float(row[i]);
    y[o] = (float)acc;
}

void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int n) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    const int i = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
    if (i < n) y[i] = bf16_bits(x[i]);
}

}  // namespace

void ple_set_native_bf16(bool enabled) { native_bf16 = enabled; }
bool ple_native_bf16_enabled() { return native_bf16; }
void ple_set_native_postops(bool enabled) { native_postops = enabled; }
bool ple_native_postops_enabled() { return native_postops; }

void ple_history_advance(float* hist, const float* normalized, void* stream) {
    static sycl::queue default_queue;
    sycl::queue* q = stream ? static_cast<sycl::queue*>(stream) : &default_queue;

    if (hist == nullptr || normalized == nullptr)
        throw std::invalid_argument("ple_history_advance: null history or normalized input");
    if (overlap(hist, (size_t)NG_HIST * NG_HC_DIM * sizeof(float), normalized, (size_t)NG_HC_DIM * sizeof(float)))
        throw std::invalid_argument("ple_history_advance: history and normalized input overlap");
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(((NG_HC_DIM + THREADS - 1) / THREADS) * (THREADS)), sycl::range<1>(THREADS)),
        [=](sycl::nd_item<1> /*item*/) { history_advance_kernel(hist, normalized); });
}

bool ple_block_available() { return true; }

uint64_t ple_block_scratch_bytes() {
    // five hc_dim floats + n_embd + hc, then the Q8 activation image, then the BF16 embedding copy, each
    // 16-byte aligned because `d_scratch` is cast to `float*` and `d_act` to `uint8_t*` at those offsets.
    const size_t f = (size_t)(5 * NG_HC_DIM + NG_N_EMBD + NG_HC) * sizeof(float);
    const size_t q = (size_t)(NG_N_EMBD / 32) * 34;
    const size_t e = (size_t)NG_N_EMBD * sizeof(uint16_t);
    return ((f + 15) & ~(size_t)15) + ((q + 15) & ~(size_t)15) + e + 256;
}

void ple_block(const float* emb, const float* hidden, const float* hist_rows, const PleWeights& w, PleOut& out,
               void* scratch, void* stream) {
    static sycl::queue default_queue;
    sycl::queue* q = stream ? static_cast<sycl::queue*>(stream) : &default_queue;

    const bool native_key = w.key_native_data != nullptr && w.key_bf16 == nullptr;
    if (native_key &&
        (!emb || !hidden || !hist_rows || !out.result || !scratch || !stream || !w.key_native_q8_1 ||
         (w.key_native_type != 42 && w.key_native_type != 18 && w.key_native_type != 23 && w.key_native_type != 8)))
        throw std::invalid_argument(
            "ple_block: native key requires Q2_0, IQ3_XXS, IQ4_XS or Q8_0 weights, input/output, private scratch and "
            "explicit stream");
    if (emb == nullptr || hidden == nullptr || hist_rows == nullptr || out.result == nullptr) return;
    const int n_embd = NG_N_EMBD, hc = NG_HC, hc_dim = NG_HC_DIM;
    static_assert(NG_N_EMBD == strata::core::kCompiledGeometry.n_embd &&
                  NG_HC_DIM == strata::core::kCompiledGeometry.hc * strata::core::kCompiledGeometry.n_embd,
                  "native PLE key geometry changed");
    const size_t float_bytes = (size_t)(5 * hc_dim + n_embd + hc) * sizeof(float);

    // One allocation for every intermediate.
    //
    // THE ENGINE WILL NOT DO THIS.  P2.T10 requires zero token-path allocations, and the fix is the same one
    // `gr_read` already uses: a caller-owned workspace carved once at startup.  It is done this way here
    // because this function's job in P2.S4 is to be CORRECT and comparable against the oracle, and matching
    // `shared_expert.cu`'s existing shape keeps the diff small.  Recorded rather than hidden.
    //
    // FIVE SEPARATE hc_dim BUFFERS, deliberately.  `key` and `normalized` are both needed at the end for the
    // oracle comparison, so aliasing one onto the other - which the first version did - silently returns the
    // WRONG `key`.  Two buffers of the same size look like an obvious saving and the only thing it saves is
    // 40 KB.
    // **THE WORKSPACE IS CARVED FROM THE CALLER'S, NOT ALLOCATED.**  Three `cudaMalloc`s and a
    // `cudaStreamSynchronize` used to live here, and inside a stream capture both are errors: the engine
    // reported `ple_block: scratch: operation not permitted when stream is capturing`, and a token-path
    // allocation is a P2.T10 violation besides.  The comment this replaces already said the right shape was
    // "a caller-owned workspace carved once at startup"; this is that.
    const size_t q8_bytes = (size_t)(n_embd / 32) * 34;
    if (scratch == nullptr) {
        std::fprintf(stderr, "ple_block: scratch is null; the caller owns it (see ple_block_scratch_bytes)\n");
        std::exit(1);
    }
    const struct Export {
        const float* pointer;
        size_t count;
        const char* name;
    } exports[] = {{out.key, (size_t)hc_dim, "key"},
                   {out.value, (size_t)n_embd, "value"},
                   {out.gate, (size_t)hc, "gate"},
                   {out.gated, (size_t)hc_dim, "gated"},
                   {out.normalized, (size_t)hc_dim, "normalized"},
                   {out.conv, (size_t)hc_dim, "conv"},
                   {out.result, (size_t)hc_dim, "result"}};
    for (const auto& item : exports) {
        if (overlap(item.pointer, item.count * sizeof(float), scratch, (size_t)ple_block_scratch_bytes()))
            throw std::invalid_argument(std::string("ple_block: output ") + item.name + " overlaps scratch");
    }
    if (native_key) {
        const size_t native_bytes = native_q8_1_bytes(n_embd);
        const size_t weight_bytes = native_mmvq_weight_bytes(w.key_native_type, n_embd, hc_dim);
        if ((reinterpret_cast<uintptr_t>(w.key_native_data) & 3u) ||
            (reinterpret_cast<uintptr_t>(w.key_native_q8_1) & 3u))
            throw std::invalid_argument("ple_block: native key buffers require four-byte alignment");
        const struct Region {
            const void* pointer;
            size_t bytes;
        } regions[] = {{scratch, (size_t)ple_block_scratch_bytes()},
                       {emb, (size_t)n_embd * 4},
                       {hidden, (size_t)hc_dim * 4},
                       {hist_rows, (size_t)NG_HIST * hc_dim * 4},
                       {w.key_native_data, weight_bytes},
                       {w.value_bf16, (size_t)n_embd * n_embd * 2},
                       {w.norm_key, (size_t)hc_dim * 4},
                       {w.norm_query, (size_t)hc_dim * 4},
                       {w.norm_conv, (size_t)hc_dim * 4},
                       {w.conv1d_f16, (size_t)PLE_CONV_KERNEL * hc_dim * 2}};
        for (const auto& region : regions)
            if (overlap(w.key_native_q8_1, native_bytes, region.pointer, region.bytes))
                throw std::invalid_argument("ple_block: native key scratch overlaps workspace, input or weight");
        for (const auto& item : exports)
            if (overlap(w.key_native_q8_1, native_bytes, item.pointer, item.count * sizeof(float)))
                throw std::invalid_argument(std::string("ple_block: native key scratch overlaps output ") + item.name);
    }
    uint8_t* base = (uint8_t*)scratch;
    float* d_scratch = (float*)base;
    uint8_t* d_act = base + ((float_bytes + 15) & ~(size_t)15);
    uint16_t* d_emb16 = (uint16_t*)(d_act + ((q8_bytes + 15) & ~(size_t)15));
    float* d_key = d_scratch;
    float* d_query = d_key + hc_dim;
    float* d_norm = d_query + hc_dim;
    float* d_gated = d_norm + hc_dim;
    float* d_conv = d_gated + hc_dim;
    float* d_value = d_conv + hc_dim;
    float* d_gate = d_value + n_embd;

    // ---- key = grouped_norm(ple_key @ emb). The optional native projection
    // follows pinned CUDA Q8_1 MMVQ; the default retains its canonical Q8_0 path.
    if (w.key_bf16 != nullptr) {
        bf16_gemv_fp32_mmvf(emb, w.key_bf16, d_key, n_embd, hc_dim, stream);
    } else if (native_key) {
        native_quantize_q8_1(emb, w.key_native_q8_1, n_embd, 1, stream);
        native_mmvq(w.key_native_type, w.key_native_data, w.key_native_q8_1, d_key, n_embd, hc_dim, 1, stream);
    } else {
        quantize_q8_0(emb, d_act, n_embd, q);
        s2_gemv_q8(d_act, w.key_codes, w.key_scales, d_key, n_embd, hc_dim, 8, q);
    }
    if (!native_postops) {
        {
            q->submit([&](sycl::handler& cgh) {
                sycl::local_accessor<double, 1> scratch_acc_ct1(sycl::range<1>(8), cgh);

                auto NG_RMS_EPS_ct4 = NG_RMS_EPS;

                cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((hc) * (THREADS)), sycl::range<1>(THREADS)),
                                 [=](sycl::nd_item<1> /*item*/) [[sycl::reqd_sub_group_size(32)]] {
                                     gnorm_kernel(d_key, w.norm_key, d_key, n_embd, NG_RMS_EPS_ct4,
                                                  scratch_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                                 });
            });
        }
        {
            q->submit([&](sycl::handler& cgh) {
                sycl::local_accessor<double, 1> scratch_acc_ct1(sycl::range<1>(8), cgh);

                auto NG_RMS_EPS_ct4 = NG_RMS_EPS;

                cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((hc) * (THREADS)), sycl::range<1>(THREADS)),
                                 [=](sycl::nd_item<1> /*item*/) [[sycl::reqd_sub_group_size(32)]] {
                                     gnorm_kernel(hidden, w.norm_query, d_query, n_embd, NG_RMS_EPS_ct4,
                                                  scratch_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                                 });
            });
        }
    }

    // The value projection's independent option leaves the nonlinear PLE operations unchanged.
    if (native_bf16) {
        bf16_gemv_fp32_mmvf(emb, w.value_bf16, d_value, n_embd, n_embd, stream);
    } else {
        q->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(((n_embd + THREADS - 1) / THREADS) * (THREADS)), sycl::range<1>(THREADS)),
            [=](sycl::nd_item<1> /*item*/) { to_bf16_kernel(emb, d_emb16, n_embd); });
        {
            q->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(((n_embd + THREADS - 1) / THREADS) * (THREADS)),
                                  sycl::range<1>(THREADS)),
                [=](sycl::nd_item<1> /*item*/) { bf16_gemv_kernel(d_emb16, w.value_bf16, d_value, n_embd, n_embd); });
        }
    }

    const float* normalized_key = d_key;
    if (native_postops) {
        // The key norm has a distinct destination; temporary query storage can
        // be reused for normalized gated values after the gate consumes it.
        NativePlePostopsBuffers buffers{d_query, d_norm, d_gate, d_gated, d_norm, d_conv, out.result};
        native_ple_postops(d_key, hidden, d_value, hist_rows, w, buffers, stream);
        normalized_key = d_query;
    } else {
        {
            q->submit([&](sycl::handler& cgh) {
                sycl::local_accessor<double, 1> scratch_acc_ct1(sycl::range<1>(8), cgh);

                auto sqrtf_float_n_embd_ct4 = 1.0f / sqrtf((float)n_embd);

                cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((hc) * (THREADS)), sycl::range<1>(THREADS)),
                                 [=](sycl::nd_item<1> /*item*/) [[sycl::reqd_sub_group_size(32)]] {
                                     gate_kernel(d_key, d_query, d_gate, n_embd, sqrtf_float_n_embd_ct4,
                                                 scratch_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                                 });
            });
        }
        q->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(((hc_dim + THREADS - 1) / THREADS) * (THREADS)), sycl::range<1>(THREADS)),
            [=](sycl::nd_item<1> /*item*/) { bcast_kernel(d_value, d_gate, d_gated, n_embd, hc); });
        {
            q->submit([&](sycl::handler& cgh) {
                sycl::local_accessor<double, 1> scratch_acc_ct1(sycl::range<1>(8), cgh);

                auto NG_RMS_EPS_ct4 = NG_RMS_EPS;

                cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((hc) * (THREADS)), sycl::range<1>(THREADS)),
                                 [=](sycl::nd_item<1> /*item*/) [[sycl::reqd_sub_group_size(32)]] {
                                     gnorm_kernel(d_gated, w.norm_conv, d_norm, n_embd, NG_RMS_EPS_ct4,
                                                  scratch_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                                 });
            });
        }
        q->submit([&](sycl::handler& cgh) {
            auto PLE_CONV_KERNEL_ct5 = PLE_CONV_KERNEL;
            auto NGRAM_SIZE_ct6 = NGRAM_SIZE;
            auto NG_HIST_ct7 = NG_HIST;

            cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(((hc_dim + THREADS - 1) / THREADS) * (THREADS)),
                                               sycl::range<1>(THREADS)),
                             [=](sycl::nd_item<1> /*item*/) {
                                 conv_kernel(hist_rows, d_norm, w.conv1d_f16, d_conv, hc_dim, PLE_CONV_KERNEL_ct5,
                                             NGRAM_SIZE_ct6, NG_HIST_ct7);
                             });
        });
        q->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(((hc_dim + THREADS - 1) / THREADS) * (THREADS)), sycl::range<1>(THREADS)),
            [=](sycl::nd_item<1> /*item*/) { add3_kernel(hidden, d_gated, d_conv, out.result, hc_dim); });
    }

    // ---- the intermediates the oracle comparison needs.  `key` is the NORMALISED key, because the source's
    //      `cb(key, ...)` capture is after `gnorm`; `value` is the projection before the gate.  Each stage the
    //      oracle records is reproduced here so a mismatch can be attributed instead of guessed at.
    if (out.key) q->memcpy(out.key, normalized_key, hc_dim * sizeof(float));
    if (out.value) q->memcpy(out.value, d_value, n_embd * sizeof(float));
    if (out.gate) q->memcpy(out.gate, d_gate, hc * sizeof(float));
    if (out.gated) q->memcpy(out.gated, d_gated, hc_dim * sizeof(float));
    if (out.normalized) q->memcpy(out.normalized, d_norm, hc_dim * sizeof(float));
    if (out.conv) q->memcpy(out.conv, d_conv, hc_dim * sizeof(float));
}

void ple_block_projected(const float* projected_key, const float* projected_value, const float* hidden,
                         const float* hist_rows, const PleWeights& w, PleOut& out, void* scratch, void* stream) {
    const int n_embd = NG_N_EMBD, hc_dim = NG_HC_DIM;
    [[maybe_unused]] const int hc = NG_HC;
    float* d_scratch = (float*)scratch;
    float* d_key = d_scratch;
    float* d_query = d_key + hc_dim;
    float* d_norm = d_query + hc_dim;
    float* d_gated = d_norm + hc_dim;
    float* d_conv = d_gated + hc_dim;
    float* d_value = d_conv + hc_dim;
    float* d_gate = d_value + n_embd;
    float* norm_dst = out.normalized ? out.normalized : d_norm;
    NativePlePostopsBuffers buffers{d_query, norm_dst, d_gate, d_gated, norm_dst, d_conv, out.result};
    native_ple_postops(projected_key, hidden, projected_value, hist_rows, w, buffers, stream);
}

namespace {
static const int8_t kPleIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

void ple_iq4nl_dequant_kernel(const uint8_t* __restrict__ raw, int64_t n, float* __restrict__ out,
                              const sycl::nd_item<1>& item) {
    const int64_t i = (int64_t)item.get_global_id(0);
    if (i >= n) return;
    const int64_t r = i / PLE_HEAD_DIM;
    const int e = (int)(i - r * PLE_HEAD_DIM), b = e >> 5, j = e & 31;
    const uint8_t* blk = raw + r * PLE_ROW_BYTES + b * 18;
    const uint16_t dbits = (uint16_t)(blk[0] | (blk[1] << 8));
    const float d = f32_from_f16(dbits);
    const uint8_t q = blk[2 + (j & 15)];
    out[i] = d * (float)kPleIq4Nl[j < 16 ? (q & 15) : (q >> 4)];
}
}  // namespace

void ple_iq4nl_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream) {
    const int64_t n = rows * PLE_HEAD_DIM;
    if (n <= 0) return;
    static sycl::queue default_queue{sycl::property::queue::in_order()};
    sycl::queue* q = stream ? static_cast<sycl::queue*>(stream) : &default_queue;
    STRATA_SYCL_RECORD_SHAPE(strata::sycl_tuning::KernelType::PLE_DEQUANT, rows, PLE_HEAD_DIM, 4, 32, 0);
    auto& reg = strata::sycl_tuning::SyclTuningRegistry::instance();
    reg.try_auto_load(q->get_device());
    const uint64_t key = strata::sycl_tuning::make_kernel_key(
        strata::sycl_tuning::KernelType::PLE_DEQUANT, rows, PLE_HEAD_DIM, 4, 32, 0);
    const auto tuned = reg.get_or_fallback(key, {256, 0, 0, strata::sycl_tuning::CachePolicy::StreamingL3});
    const int block_size = (tuned.lws > 0 && tuned.lws % 16 == 0) ? tuned.lws : 256;
    const size_t total_items = ((size_t)n + block_size - 1) / block_size * block_size;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(total_items), sycl::range<1>(block_size)),
                    [=](sycl::nd_item<1> item) {
                        ple_iq4nl_dequant_kernel(raw, n, out, item);
                    });
    if (!stream) default_queue.wait();
}

}  // namespace strata::kernels
