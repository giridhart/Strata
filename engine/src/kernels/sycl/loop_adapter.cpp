// src/kernels/sycl/loop_adapter.cpp - Looped Qwen3.8-Flash-Next (qwen4_exp) safetensors loader & native SYCL kernels.
//
// Zero-oneMKL native SYCL implementation for Intel Arc Battlemage (Xe2-HPG) and Lunar Lake (Xe2-LPG):
//   * Strict FP32 device arithmetic (zero FP64 anywhere in device code)
//   * Subgroup-width-safe reductions using sycl::reduce_over_group + strata::sycl_arch::SUB_GROUP_SIZE (SG16 on Xe2)
//   * Native SYCL SLM-tiled FP32 GEMM for batched prefill (n_tok >= 8) matching this fork's zero-oneMKL math backend
//   * Zero extra VRAM / zero extra state slots when unloaded or when --loop-passes 1
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>

#include "strata/core/sycl_arch.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/xmx_gemm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kChunkTok = 256;
constexpr int kBf16TmpCap = 1024;
constexpr int kMaxRank = 128;
constexpr int kMaxDevices = 16;
constexpr int kGemmMinTok = 8;
constexpr int kRedWg = 256;
constexpr int kSgSize = strata::sycl_arch::SUB_GROUP_SIZE;
constexpr float kRmsEps = 1e-6f;

inline bool loop_bf16_env() {
    const char* v = std::getenv("STRATA_LOOP_BF16");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

// Match verify.cpp / prefill.cpp / cvec.cpp default-platform in-order queue so USM pointers share one SYCL context.
// Heap-allocated singleton avoids static destruction order crashes during Level Zero teardown.
inline sycl::queue& loop_default_queue() {
    static sycl::queue* q = new sycl::queue{sycl::default_selector_v, sycl::property::queue::in_order{}};
    return *q;
}

inline sycl::queue* resolve_queue(void* stream) {
    return stream ? static_cast<sycl::queue*>(stream) : &loop_default_queue();
}

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

// Minimal, zero-dependency JSON parser for safetensors header & sidecar ckpt_*.json.
struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;  // Host-only JSON parsing (never reaches device code)
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') {
                ++p;
                return true;
            }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') {
                    ++p;
                    continue;
                }
                if (p < end && *p == '}') {
                    ++p;
                    return true;
                }
                return false;
            }
        }
        if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') {
                ++p;
                return true;
            }
            for (;;) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') {
                    ++p;
                    continue;
                }
                if (p < end && *p == ']') {
                    ++p;
                    return true;
                }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool;
            out.b = true;
            p += 4;
            return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool;
            out.b = false;
            p += 5;
            return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull;
            p += 4;
            return true;
        }
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(p, &ep);
        if (ep == p) return false;
        p = ep;
        return true;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    return jp.parse_val(root);
}

bool validate_safetensors_header(const std::string& path, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "loop_adapter: cannot open " + path;
        return false;
    }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20)) {
        err = "loop_adapter: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t)hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize)hdr_len);
    if (!f) {
        err = "loop_adapter: truncated safetensors header in " + path;
        return false;
    }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "loop_adapter: failed to parse safetensors JSON header in " + path;
        return false;
    }
    return true;
}

bool load_safetensors_cpu(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "loop_adapter: cannot open " + path;
        return false;
    }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20)) {
        err = "loop_adapter: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t)hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize)hdr_len);
    if (!f) {
        err = "loop_adapter: truncated safetensors header in " + path;
        return false;
    }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "loop_adapter: failed to parse safetensors JSON header in " + path;
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__") continue;
        if (val.type != JsonVal::kObj) continue;
        auto it_dt = val.obj.find("dtype");
        auto it_sh = val.obj.find("shape");
        auto it_of = val.obj.find("data_offsets");
        if (it_dt == val.obj.end() || it_sh == val.obj.end() || it_of == val.obj.end() ||
            it_of->second.arr.size() != 2) {
            err = "loop_adapter: malformed tensor entry '" + name + "'";
            return false;
        }
        const std::string& dtype = it_dt->second.str;
        const uint64_t off0 = (uint64_t)it_of->second.arr[0].num;
        const uint64_t off1 = (uint64_t)it_of->second.arr[1].num;
        if (off1 < off0) {
            err = "loop_adapter: invalid offsets for " + name;
            return false;
        }
        const uint64_t nbytes = off1 - off0;
        HostTensor ht;
        uint64_t nelem = 1;
        for (const auto& d : it_sh->second.arr) {
            const int64_t dim = (int64_t)d.num;
            ht.shape.push_back(dim);
            nelem *= (uint64_t)dim;
        }
        raw.resize((size_t)nbytes);
        f.seekg((std::streamoff)(data_base + off0), std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)nbytes);
        if (!f) {
            err = "loop_adapter: truncated tensor data for " + name;
            return false;
        }

        ht.data.resize((size_t)nelem);
        if (dtype == "F32") {
            if (nbytes != nelem * 4) {
                err = "loop_adapter: F32 byte size mismatch for " + name;
                return false;
            }
            std::memcpy(ht.data.data(), raw.data(), (size_t)nbytes);
        } else if (dtype == "BF16") {
            if (nbytes != nelem * 2) {
                err = "loop_adapter: BF16 byte size mismatch for " + name;
                return false;
            }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_bf16(src[i]);
        } else if (dtype == "F16") {
            if (nbytes != nelem * 2) {
                err = "loop_adapter: F16 byte size mismatch for " + name;
                return false;
            }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_f16(src[i]);
        } else {
            err = "loop_adapter: unsupported dtype '" + dtype + "' for " + name;
            return false;
        }
        out.emplace(name, std::move(ht));
    }
    return true;
}

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, max_slot);
    return std::max(0, std::min(idx, cap));
}

struct WorkspaceEntryDev {
    float* norm_s_w = nullptr;          // [hc_dim] FP32
    float* norm_a_w = nullptr;          // [hc_dim] FP32
    float* entry_a = nullptr;           // [entry_rank, 2 * hc_dim] FP32 (default mode)
    float* entry_b = nullptr;           // [hc_dim, entry_rank] FP32 (default mode)
    uint16_t* entry_a_l_bf16 = nullptr; // [entry_rank, hc_dim] BF16 (STRATA_LOOP_BF16=1)
    uint16_t* entry_a_r_bf16 = nullptr; // [entry_rank, hc_dim] BF16 (STRATA_LOOP_BF16=1)
    uint16_t* entry_b_bf16 = nullptr;   // [hc_dim, entry_rank] BF16 (STRATA_LOOP_BF16=1)
    std::vector<float*> gs_eff;         // per extra pass [hc_dim] FP32 (already tanh-folded)
    std::vector<float*> gm_eff;         // per extra pass [hc_dim] FP32
};

struct CrossPassMixerStepDev {
    float* norm_w = nullptr;            // [hc_dim] FP32
    float* mix_a = nullptr;             // [mixer_rank, hc_dim] FP32 (default mode)
    float* mix_b = nullptr;             // [hc_dim, mixer_rank] FP32 (default mode)
    uint16_t* mix_a_bf16 = nullptr;     // [mixer_rank, hc_dim] BF16 (STRATA_LOOP_BF16=1)
    uint16_t* mix_b_bf16 = nullptr;     // [hc_dim, mixer_rank] BF16 (STRATA_LOOP_BF16=1)
    std::vector<float*> g_eff;          // per extra pass [hc_dim] FP32
    std::vector<float*> dk_eff;         // per extra pass [hc_dim] FP32
};

struct LoopAdapterStore {
    bool ready = false;
    bool bf16_mode = false;
    int device = -1;
    size_t vram_bytes = 0;
    std::vector<void*> dev_allocs;
    WorkspaceEntryDev we;
    std::vector<CrossPassMixerStepDev> mixers;  // [core_len]

    // Core LoRAs: [extra_passes][core_len][kCount]
    std::vector<LoopLoraPair> core_loras;
    // Coda LoRAs: [coda_lora_layers][kCount]
    std::vector<LoopLoraPair> coda_loras;

    // Fixed scratch buffers (zero token-path allocs, SYCL-graph safe)
    float* d_lora_tmp = nullptr;         // [kChunkTok or kBf16TmpCap, kMaxRank]
    float* d_sh_lora_tmp = nullptr;      // [kChunkTok or kBf16TmpCap, kMaxRank]
    uint16_t* d_lora_tmp_bf16 = nullptr; // [kBf16TmpCap, kMaxRank] (BF16 mode)
    uint16_t* d_sh_tmp_bf16 = nullptr;   // [kBf16TmpCap, kMaxRank] (BF16 mode)
    float* d_f16_tmp = nullptr;          // [kChunkTok, max_f16_in_dim] (FP32 mode)
    int max_f16_in_dim = 0;
    float* d_ws_ns = nullptr;            // [kChunkTok, hc_dim] (FP32 mode)
    float* d_ws_na = nullptr;            // [kChunkTok, hc_dim] (FP32 mode)
    uint16_t* d_ws_ns_bf16 = nullptr;    // [kChunkTok, hc_dim] (BF16 mode)
    uint16_t* d_ws_na_bf16 = nullptr;    // [kChunkTok, hc_dim] (BF16 mode)
    float* d_ws_delta = nullptr;         // [kChunkTok, hc_dim] FP32 (BF16 mode; aliased as d_x_bf16 for LoRAs)
    size_t ws_delta_bf16_elems = 0;      // capacity of d_ws_delta in uint16_t elements
    float* d_ws_rms = nullptr;           // [kChunkTok, hc]

    void* alloc_dev(size_t bytes, std::string& err) {
        const size_t aligned_bytes = (bytes + 63u) & ~size_t(63u);
        void* p = nullptr;
        try {
            p = sycl::aligned_alloc_device(64, aligned_bytes, loop_default_queue());
        } catch (const std::exception& ex) {
            err = std::string("loop_adapter: sycl::aligned_alloc_device failed (") +
                  std::to_string(aligned_bytes >> 20) + " MiB): " + ex.what();
            return nullptr;
        }
        if (!p) {
            err = std::string("loop_adapter: sycl::aligned_alloc_device returned null (") +
                  std::to_string(aligned_bytes >> 20) + " MiB)";
            return nullptr;
        }
        dev_allocs.push_back(p);
        vram_bytes += aligned_bytes;
        return p;
    }

    float* upload_f32(const std::vector<float>& v, std::string& err) {
        const size_t bytes = v.size() * sizeof(float);
        float* p = static_cast<float*>(alloc_dev(bytes, err));
        if (!p) return nullptr;
        try {
            loop_default_queue().memcpy(p, v.data(), bytes).wait();
        } catch (const std::exception& ex) {
            err = std::string("loop_adapter: sycl memcpy H2D failed: ") + ex.what();
            return nullptr;
        }
        return p;
    }

    uint16_t* upload_bf16(const std::vector<float>& v, std::string& err) {
        std::vector<uint16_t> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) h[i] = bf16_from_f32(v[i]);
        const size_t bytes = h.size() * sizeof(uint16_t);
        uint16_t* p = static_cast<uint16_t*>(alloc_dev(bytes, err));
        if (!p) return nullptr;
        try {
            loop_default_queue().memcpy(p, h.data(), bytes).wait();
        } catch (const std::exception& ex) {
            err = std::string("loop_adapter: sycl memcpy H2D (bf16) failed: ") + ex.what();
            return nullptr;
        }
        return p;
    }

    void reset() {
        if (!dev_allocs.empty()) {
            try {
                sycl::queue& q = loop_default_queue();
                q.wait();
                for (void* p : dev_allocs) sycl::free(p, q);
            } catch (...) {
            }
        }
        dev_allocs.clear();
        vram_bytes = 0;
        we = WorkspaceEntryDev{};
        mixers.clear();
        core_loras.clear();
        coda_loras.clear();
        d_lora_tmp = nullptr;
        d_sh_lora_tmp = nullptr;
        d_lora_tmp_bf16 = nullptr;
        d_sh_tmp_bf16 = nullptr;
        d_f16_tmp = nullptr;
        max_f16_in_dim = 0;
        d_ws_ns = nullptr;
        d_ws_na = nullptr;
        d_ws_ns_bf16 = nullptr;
        d_ws_na_bf16 = nullptr;
        d_ws_delta = nullptr;
        ws_delta_bf16_elems = 0;
        d_ws_rms = nullptr;
        bf16_mode = false;
        ready = false;
        device = -1;
    }
};

LoopAdapter g_pub;
bool g_per_pass_cond = true;
LoopAdapterStore g_stores[kMaxDevices];

int current_dev() { return 0; }
LoopAdapterStore& current_store() { return g_stores[current_dev()]; }

// ================================ NATIVE SYCL KERNELS (STRICT FP32, SG16-SAFE) ================================

// Workgroup FP32 sum reduction using dynamic subgroup width (no 32-wide warp assumption).
// Requires local_range == kRedWg (256) and smem size >= kRedWg / kSgSize (16 for SG16, 8 for SG32).
inline float wg_sum_f32(float val, float* smem, const sycl::nd_item<2>& item) {
    auto sg = item.get_sub_group();
    const uint32_t sg_id = sg.get_group_id()[0];
    const uint32_t lane = sg.get_local_id()[0];
    const uint32_t n_sg = sg.get_group_range()[0];
    val = sycl::reduce_over_group(sg, val, sycl::plus<float>());
    if (lane == 0) smem[sg_id] = val;
    item.barrier(sycl::access::fence_space::local_space);
    if (sg_id == 0) {
        float tot = (lane < n_sg) ? smem[lane] : 0.0f;
        tot = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
        if (lane == 0) smem[0] = tot;
    }
    item.barrier(sycl::access::fence_space::local_space);
    return smem[0];
}

// Grouped RMSNorm: x [n_tok, hc * n_embd] -> out [n_tok, hc * n_embd]
// Optional rms_out [n_tok, hc] stores sqrt(mean(x^2) + eps) per (tok, stream).
// nd_range<2>: dim0 = n_tok, dim1 = hc * kRedWg, local = (1, kRedWg).
void launch_grouped_rmsnorm(sycl::queue* q, const float* x, const float* w, float* out, float* rms_out, int n_embd,
                            int hc, int n_tok, float eps) {
    if (n_tok <= 0) return;
    constexpr int kSmem = kRedWg / kSgSize;
    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kSmem), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, (size_t)hc * kRedWg), sycl::range<2>(1, kRedWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                const int t = (int)item.get_group(0);
                const int c = (int)item.get_group(1);
                const int tid = (int)item.get_local_id(1);
                const size_t base = ((size_t)t * (size_t)hc + (size_t)c) * (size_t)n_embd;
                const float* xr = x + base;
                const float* wr = w + (size_t)c * (size_t)n_embd;
                float* yr = out + base;

                float sum = 0.0f;
                for (int i = tid; i < n_embd; i += kRedWg) {
                    const float v = xr[i];
                    sum = sycl::fma(v, v, sum);
                }
                float* sp = smem.get_multi_ptr<sycl::access::decorated::no>().get();
                const float tot = wg_sum_f32(sum, sp, item);
                const float ms = tot / (float)n_embd + eps;
                const float inv = sycl::rsqrt(ms);
                if (tid == 0 && rms_out != nullptr) {
                    rms_out[(size_t)t * (size_t)hc + (size_t)c] = sycl::sqrt(ms);
                }
                for (int i = tid; i < n_embd; i += kRedWg) {
                    yr[i] = xr[i] * inv * wr[i];
                }
            });
    });
}

// Small-batch (n_tok < kGemmMinTok) Project A (FP32): tmp[t, r] = sum_k x[t, k] * A[r, k]
void launch_lora_proj_a_f32(sycl::queue* q, const float* x, int x_ld, const float* a, float* tmp, int in_dim, int rank,
                            int n_tok) {
    constexpr int kSmem = kRedWg / kSgSize;
    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kSmem), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, (size_t)rank * kRedWg), sycl::range<2>(1, kRedWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                const int t = (int)item.get_group(0);
                const int r = (int)item.get_group(1);
                const int tid = (int)item.get_local_id(1);
                const float* xr = x + (size_t)t * (size_t)x_ld;
                const float* ar = a + (size_t)r * (size_t)in_dim;
                float sum = 0.0f;
                for (int k = tid; k < in_dim; k += kRedWg) {
                    sum = sycl::fma(xr[k], ar[k], sum);
                }
                float* sp = smem.get_multi_ptr<sycl::access::decorated::no>().get();
                const float tot = wg_sum_f32(sum, sp, item);
                if (tid == 0) tmp[(size_t)t * (size_t)rank + (size_t)r] = tot;
            });
    });
}

// Small-batch (n_tok < kGemmMinTok) Project A (FP16 input): tmp[t, r] = sum_k f32(x_f16[t, k]) * A[r, k]
void launch_lora_proj_a_f16(sycl::queue* q, const uint16_t* x_f16, int x_ld, const float* a, float* tmp, int in_dim,
                            int rank, int n_tok) {
    constexpr int kSmem = kRedWg / kSgSize;
    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kSmem), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, (size_t)rank * kRedWg), sycl::range<2>(1, kRedWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                const int t = (int)item.get_group(0);
                const int r = (int)item.get_group(1);
                const int tid = (int)item.get_local_id(1);
                const uint16_t* xr = x_f16 + (size_t)t * (size_t)x_ld;
                const float* ar = a + (size_t)r * (size_t)in_dim;
                float sum = 0.0f;
                for (int k = tid; k < in_dim; k += kRedWg) {
                    const float xv = static_cast<float>(sycl::bit_cast<sycl::half>(xr[k]));
                    sum = sycl::fma(xv, ar[k], sum);
                }
                float* sp = smem.get_multi_ptr<sycl::access::decorated::no>().get();
                const float tot = wg_sum_f32(sum, sp, item);
                if (tid == 0) tmp[(size_t)t * (size_t)rank + (size_t)r] = tot;
            });
    });
}

// Small-batch WorkspaceEntry Project A over concatenated [ns, na] of width 2 * hc_dim
void launch_workspace_proj_a(sycl::queue* q, const float* ns, const float* na, const float* entry_a, float* tmp,
                             int hc_dim, int rank, int n_tok) {
    constexpr int kSmem = kRedWg / kSgSize;
    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kSmem), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, (size_t)rank * kRedWg), sycl::range<2>(1, kRedWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                const int t = (int)item.get_group(0);
                const int r = (int)item.get_group(1);
                const int tid = (int)item.get_local_id(1);
                const float* nsr = ns + (size_t)t * (size_t)hc_dim;
                const float* nar = na + (size_t)t * (size_t)hc_dim;
                const float* ar = entry_a + (size_t)r * (size_t)(2 * hc_dim);
                float sum = 0.0f;
                for (int k = tid; k < hc_dim; k += kRedWg) {
                    sum = sycl::fma(nsr[k], ar[k], sum);
                    sum = sycl::fma(nar[k], ar[hc_dim + k], sum);
                }
                float* sp = smem.get_multi_ptr<sycl::access::decorated::no>().get();
                const float tot = wg_sum_f32(sum, sp, item);
                if (tid == 0) tmp[(size_t)t * (size_t)rank + (size_t)r] = tot;
            });
    });
}

// Small-batch Project B and accumulate into y: y[t, o] += sum_r tmp[t, r] * b_eff[o, r]
void launch_lora_proj_b_add(sycl::queue* q, const float* tmp, const float* b_eff, float* y, int y_ld, int out_dim,
                            int rank, int n_tok) {
    constexpr int kWg = 256;
    const size_t gn = ((size_t)out_dim + kWg - 1) / kWg * kWg;
    q->parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, gn), sycl::range<2>(1, kWg)),
                    [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                        const int t = (int)item.get_group(0);
                        const int o = (int)item.get_global_id(1);
                        if (o >= out_dim) return;
                        const float* tr = tmp + (size_t)t * (size_t)rank;
                        const float* br = b_eff + (size_t)o * (size_t)rank;
                        float acc = 0.0f;
                        for (int r = 0; r < rank; ++r) acc = sycl::fma(tr[r], br[r], acc);
                        y[(size_t)t * (size_t)y_ld + (size_t)o] += acc;
                    });
}

// Small-batch WorkspaceEntry combine:
//   s_hat[t, j] = ns[t, j] * rms_a[t, j / n_embd]
//   delta[t, j] = sum_r tmp[t, r] * entry_b[j, r]
//   R_out[t, j] = anchor[t, j] + gs_eff[j] * (s_hat - anchor[t, j]) + gm_eff[j] * delta
void launch_workspace_combine(sycl::queue* q, const float* anchor, const float* ns, const float* rms_a,
                              const float* tmp, const float* entry_b, const float* gs_eff, const float* gm_eff,
                              float* R_out, int n_embd, int hc, int hc_dim, int rank, int n_tok) {
    constexpr int kWg = 256;
    const size_t gn = ((size_t)hc_dim + kWg - 1) / kWg * kWg;
    q->parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, gn), sycl::range<2>(1, kWg)),
                    [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                        const int t = (int)item.get_group(0);
                        const int j = (int)item.get_global_id(1);
                        if (j >= hc_dim) return;
                        const int c = j / n_embd;
                        const size_t idx = (size_t)t * (size_t)hc_dim + (size_t)j;
                        const float a = anchor[idx];
                        const float s_hat = ns[idx] * rms_a[(size_t)t * (size_t)hc + (size_t)c];
                        const float* tr = tmp + (size_t)t * (size_t)rank;
                        const float* br = entry_b + (size_t)j * (size_t)rank;
                        float delta = 0.0f;
                        for (int r = 0; r < rank; ++r) delta = sycl::fma(tr[r], br[r], delta);
                        R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta;
                    });
}

// Small-batch CrossPassMixer combine:
//   delta[t, j] = sum_r tmp[t, r] * mix_b[j, r]
//   R_out[t, j] = x[t, j] + dk_eff[j] * x[t, j] + g_eff[j] * delta
void launch_mixer_combine(sycl::queue* q, const float* x, const float* tmp, const float* mix_b, const float* g_eff,
                          const float* dk_eff, float* R_out, int hc_dim, int rank, int n_tok) {
    constexpr int kWg = 256;
    const size_t gn = ((size_t)hc_dim + kWg - 1) / kWg * kWg;
    q->parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, gn), sycl::range<2>(1, kWg)),
                    [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                        const int t = (int)item.get_group(0);
                        const int j = (int)item.get_global_id(1);
                        if (j >= hc_dim) return;
                        const size_t idx = (size_t)t * (size_t)hc_dim + (size_t)j;
                        const float xv = x[idx];
                        const float* tr = tmp + (size_t)t * (size_t)rank;
                        const float* br = mix_b + (size_t)j * (size_t)rank;
                        float delta = 0.0f;
                        for (int r = 0; r < rank; ++r) delta = sycl::fma(tr[r], br[r], delta);
                        R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
                    });
}

// Native SYCL SLM-tiled FP32 GEMM (zero oneMKL, strict FP32, SG16-safe):
//   C[M, N] = A[M, K] @ B[N, K]^T + beta * C[M, N]   (beta in {0.0f, 1.0f})
// A is row-major [M, K] with row stride lda; B is row-major [N, K] with row stride ldb;
// C is row-major [M, N] with row stride ldc.
template <int BM, int BN, int BK, int TM, int TN>
void launch_sgemm_nt_tiled(sycl::queue* q, const float* A, int lda, const float* B, int ldb, float* C, int ldc, int M,
                           int N, int K, bool add_c) {
    constexpr int WG_M = BM / TM;
    constexpr int WG_N = BN / TN;
    static_assert(WG_N == 16, "WG_N must match Xe2 SIMD16 fast axis");
    constexpr int WG = WG_M * WG_N;
    constexpr int SA_STRIDE = BK + 1;  // +1 padding prevents SLM bank conflicts
    constexpr int SB_STRIDE = BK + 1;

    const size_t gm = ((size_t)M + BM - 1) / BM;
    const size_t gn = ((size_t)N + BN - 1) / BN;

    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sa(sycl::range<1>(BM * SA_STRIDE), cgh);
        sycl::local_accessor<float, 1> sb(sycl::range<1>(BN * SB_STRIDE), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(gm * WG_M, gn * WG_N), sycl::range<2>(WG_M, WG_N)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                const int ly = (int)item.get_local_id(0);
                const int lx = (int)item.get_local_id(1);
                const int lid = ly * WG_N + lx;
                const int m0 = (int)item.get_group(0) * BM;
                const int n0 = (int)item.get_group(1) * BN;

                float* pa = sa.get_multi_ptr<sycl::access::decorated::no>().get();
                float* pb = sb.get_multi_ptr<sycl::access::decorated::no>().get();

                float acc[TM][TN];
#pragma unroll
                for (int im = 0; im < TM; ++im) {
#pragma unroll
                    for (int in = 0; in < TN; ++in) acc[im][in] = 0.0f;
                }

                for (int k0 = 0; k0 < K; k0 += BK) {
                    for (int idx = lid; idx < BM * BK; idx += WG) {
                        const int am = idx / BK;
                        const int ak = idx % BK;
                        const int gm_r = m0 + am;
                        const int gk = k0 + ak;
                        pa[am * SA_STRIDE + ak] =
                            (gm_r < M && gk < K) ? A[(size_t)gm_r * (size_t)lda + (size_t)gk] : 0.0f;
                    }
                    for (int idx = lid; idx < BN * BK; idx += WG) {
                        const int bn = idx / BK;
                        const int bk = idx % BK;
                        const int gn_r = n0 + bn;
                        const int gk = k0 + bk;
                        pb[bn * SB_STRIDE + bk] =
                            (gn_r < N && gk < K) ? B[(size_t)gn_r * (size_t)ldb + (size_t)gk] : 0.0f;
                    }
                    item.barrier(sycl::access::fence_space::local_space);

                    for (int kk = 0; kk < BK; ++kk) {
                        float a_reg[TM];
                        float b_reg[TN];
#pragma unroll
                        for (int im = 0; im < TM; ++im) a_reg[im] = pa[(im * WG_M + ly) * SA_STRIDE + kk];
#pragma unroll
                        for (int in = 0; in < TN; ++in) b_reg[in] = pb[(in * WG_N + lx) * SB_STRIDE + kk];
#pragma unroll
                        for (int im = 0; im < TM; ++im) {
#pragma unroll
                            for (int in = 0; in < TN; ++in) {
                                acc[im][in] = sycl::fma(a_reg[im], b_reg[in], acc[im][in]);
                            }
                        }
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                }

#pragma unroll
                for (int im = 0; im < TM; ++im) {
                    const int r = m0 + im * WG_M + ly;
                    if (r >= M) continue;
#pragma unroll
                    for (int in = 0; in < TN; ++in) {
                        const int c = n0 + in * WG_N + lx;
                        if (c >= N) continue;
                        const size_t idx = (size_t)r * (size_t)ldc + (size_t)c;
                        if (add_c) {
                            C[idx] += acc[im][in];
                        } else {
                            C[idx] = acc[im][in];
                        }
                    }
                }
            });
    });
}

void sgemm_nt_sycl(sycl::queue* q, const float* A, int lda, const float* B, int ldb, float* C, int ldc, int M, int N,
                   int K, bool add_c) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (N <= 16 && K >= 64) {
        // Tall-skinny LoRA proj_a (rank=16, K=640..6144): maximize workgroup count over M with BK=32
        launch_sgemm_nt_tiled<16, 16, 32, 1, 1>(q, A, lda, B, ldb, C, ldc, M, N, K, add_c);
    } else {
        // General LoRA proj_b / WorkspaceEntry / CrossPassMixer (N=48..12288): 32x32 output tiles per WG
        launch_sgemm_nt_tiled<32, 32, 16, 2, 2>(q, A, lda, B, ldb, C, ldc, M, N, K, add_c);
    }
}

// Elementwise FP16 -> FP32 row pack for batched prefill LoRA path
void launch_f16_to_f32_rows(sycl::queue* q, const uint16_t* src, int src_ld, float* dst, int cols, int rows) {
    constexpr int kWg = 256;
    const size_t total = (size_t)rows * (size_t)cols;
    const size_t g = (total + kWg - 1) / kWg * kWg;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(kWg)),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                        const size_t idx = item.get_global_id(0);
                        if (idx >= total) return;
                        const int r = (int)(idx / (size_t)cols);
                        const int c = (int)(idx % (size_t)cols);
                        dst[idx] = static_cast<float>(sycl::bit_cast<sycl::half>(src[(size_t)r * (size_t)src_ld + (size_t)c]));
                    });
}

// WorkspaceEntry elementwise combine after GEMM computed delta [nt, hc_dim]
void launch_workspace_combine_delta(sycl::queue* q, const float* anchor, const float* ns, const float* rms_a,
                                    const float* delta, const float* gs_eff, const float* gm_eff, float* R_out,
                                    int n_embd, int hc, int hc_dim, int n_tok) {
    constexpr int kWg = 256;
    const size_t gn = ((size_t)hc_dim + kWg - 1) / kWg * kWg;
    q->parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, gn), sycl::range<2>(1, kWg)),
                    [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                        const int t = (int)item.get_group(0);
                        const int j = (int)item.get_global_id(1);
                        if (j >= hc_dim) return;
                        const int c = j / n_embd;
                        const size_t idx = (size_t)t * (size_t)hc_dim + (size_t)j;
                        const float a = anchor[idx];
                        const float s_hat = ns[idx] * rms_a[(size_t)t * (size_t)hc + (size_t)c];
                        R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta[idx];
                    });
}

// CrossPassMixer elementwise combine after GEMM computed delta [nt, hc_dim]
void launch_mixer_combine_delta(sycl::queue* q, const float* x, const float* delta, const float* g_eff,
                                const float* dk_eff, float* R_out, int hc_dim, int n_tok) {
    constexpr int kWg = 256;
    const size_t gn = ((size_t)hc_dim + kWg - 1) / kWg * kWg;
    q->parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, gn), sycl::range<2>(1, kWg)),
                    [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                        const int t = (int)item.get_group(0);
                        const int j = (int)item.get_global_id(1);
                        if (j >= hc_dim) return;
                        const size_t idx = (size_t)t * (size_t)hc_dim + (size_t)j;
                        const float xv = x[idx];
                        R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta[idx];
                    });
}

// GDN alpha/beta epilogue: gate = softplus(alpha + dt) * ssm_a; beta = sigmoid(beta)
void launch_gdn_ab_epilogue(sycl::queue* q, const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                            float* gate_out, float* beta_out, int hv, int n_tok) {
    constexpr int kWg = 128;
    const int n = n_tok * hv;
    const size_t g = ((size_t)n + kWg - 1) / kWg * kWg;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(kWg)),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                        const int idx = (int)item.get_global_id(0);
                        if (idx >= n) return;
                        const int h = idx % hv;
                        const float a = alpha[idx] + dt[h];
                        const float sp = (a > 20.0f) ? a : sycl::log1p(sycl::exp(a));
                        gate_out[idx] = sp * ssm_a[h];
                        const float b = beta[idx];
                        beta_out[idx] = 1.0f / (1.0f + sycl::exp(-b));
                    });
}

// Ratio-preserving LoopCD-Hidden with per-stream RMS match (strict FP32, SG16-safe)
void launch_loop_cd_hidden(sycl::queue* q, const float* m_cur, const float* m_ref, float* R_out, float omega,
                           int n_embd, int hc, int n_tok) {
    constexpr int kSmem = kRedWg / kSgSize;
    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> s1(sycl::range<1>(kSmem), cgh);
        sycl::local_accessor<float, 1> s2(sycl::range<1>(kSmem), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, (size_t)hc * kRedWg), sycl::range<2>(1, kRedWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                const int t = (int)item.get_group(0);
                const int c = (int)item.get_group(1);
                const int tid = (int)item.get_local_id(1);
                const size_t base = ((size_t)t * (size_t)hc + (size_t)c) * (size_t)n_embd;
                const float* cr = m_cur + base;
                const float* rr = m_ref + base;
                float* yr = R_out + base;

                float sc = 0.0f, sb = 0.0f;
                for (int i = tid; i < n_embd; i += kRedWg) {
                    const float cv = cr[i];
                    const float bv = cv + omega * (cv - rr[i]);
                    sc = sycl::fma(cv, cv, sc);
                    sb = sycl::fma(bv, bv, sb);
                }
                float* p1 = s1.get_multi_ptr<sycl::access::decorated::no>().get();
                float* p2 = s2.get_multi_ptr<sycl::access::decorated::no>().get();
                const float tot1 = wg_sum_f32(sc, p1, item);
                const float tot2 = wg_sum_f32(sb, p2, item);
                const float rms_c = sycl::sqrt(tot1 / (float)n_embd + kRmsEps);
                const float rms_b = sycl::sqrt(tot2 / (float)n_embd + kRmsEps);
                const float scale = rms_c / rms_b;
                for (int i = tid; i < n_embd; i += kRedWg) {
                    const float cv = cr[i];
                    const float bv = cv + omega * (cv - rr[i]);
                    yr[i] = bv * scale;
                }
            });
    });
}

// Per-token LoopCD-Hidden (graph-safe; omega == 0 leaves output bit-identical to m_cur)
void launch_loop_cd_hidden_per_tok(sycl::queue* q, const float* m_cur, const float* m_ref, float* R_out,
                                   const float* omega_per_tok, int n_embd, int hc, int n_tok) {
    constexpr int kSmem = kRedWg / kSgSize;
    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> s1(sycl::range<1>(kSmem), cgh);
        sycl::local_accessor<float, 1> s2(sycl::range<1>(kSmem), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, (size_t)hc * kRedWg), sycl::range<2>(1, kRedWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                const int t = (int)item.get_group(0);
                const int c = (int)item.get_group(1);
                const int tid = (int)item.get_local_id(1);
                const float omega = omega_per_tok[t];
                const size_t base = ((size_t)t * (size_t)hc + (size_t)c) * (size_t)n_embd;
                const float* cr = m_cur + base;
                const float* rr = m_ref + base;
                float* yr = R_out + base;

                if (omega == 0.0f) {
                    if (yr != cr) {
                        for (int i = tid; i < n_embd; i += kRedWg) yr[i] = cr[i];
                    }
                    return;
                }

                float sc = 0.0f, sb = 0.0f;
                for (int i = tid; i < n_embd; i += kRedWg) {
                    const float cv = cr[i];
                    const float bv = cv + omega * (cv - rr[i]);
                    sc = sycl::fma(cv, cv, sc);
                    sb = sycl::fma(bv, bv, sb);
                }
                float* p1 = s1.get_multi_ptr<sycl::access::decorated::no>().get();
                float* p2 = s2.get_multi_ptr<sycl::access::decorated::no>().get();
                const float tot1 = wg_sum_f32(sc, p1, item);
                const float tot2 = wg_sum_f32(sb, p2, item);
                const float rms_c = sycl::sqrt(tot1 / (float)n_embd + kRmsEps);
                const float rms_b = sycl::sqrt(tot2 / (float)n_embd + kRmsEps);
                const float scale = rms_c / rms_b;
                for (int i = tid; i < n_embd; i += kRedWg) {
                    const float cv = cr[i];
                    const float bv = cv + omega * (cv - rr[i]);
                    yr[i] = bv * scale;
                }
            });
    });
}

// ================================ OPT-IN BF16 / XE2 XMX KERNELS (STRATA_LOOP_BF16=1) ================================

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace ix = sycl::ext::intel::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
using loop_bf16_t = sycl::ext::oneapi::bfloat16;

// Pack strided FP32 [rows, cols] -> contiguous BF16 [rows, cols]
void launch_f32_to_bf16_rows(sycl::queue* q, const float* src, int src_ld, uint16_t* dst, int cols, int rows) {
    constexpr int kWg = 256;
    const size_t total = (size_t)rows * (size_t)cols;
    const size_t g = (total + kWg - 1) / kWg * kWg;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(kWg)),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                        const size_t idx = item.get_global_id(0);
                        if (idx >= total) return;
                        const int r = (int)(idx / (size_t)cols);
                        const int c = (int)(idx % (size_t)cols);
                        dst[idx] = bf16_from_f32(src[(size_t)r * (size_t)src_ld + (size_t)c]);
                    });
}

// Pack strided FP16 [rows, cols] -> contiguous BF16 [rows, cols]
void launch_f16_to_bf16_rows(sycl::queue* q, const uint16_t* src, int src_ld, uint16_t* dst, int cols, int rows) {
    constexpr int kWg = 256;
    const size_t total = (size_t)rows * (size_t)cols;
    const size_t g = (total + kWg - 1) / kWg * kWg;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(kWg)),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                        const size_t idx = item.get_global_id(0);
                        if (idx >= total) return;
                        const int r = (int)(idx / (size_t)cols);
                        const int c = (int)(idx % (size_t)cols);
                        const float v = static_cast<float>(sycl::bit_cast<sycl::half>(src[(size_t)r * (size_t)src_ld + (size_t)c]));
                        dst[idx] = bf16_from_f32(v);
                    });
}

// Grouped RMSNorm (FP32 compute -> BF16 output, optional FP32 rms_out)
void launch_grouped_rmsnorm_bf16(sycl::queue* q, const float* x, const float* w, uint16_t* out_bf16, float* rms_out,
                                 int n_embd, int hc, int n_tok, float eps) {
    if (n_tok <= 0) return;
    constexpr int kSmem = kRedWg / kSgSize;
    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kSmem), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, (size_t)hc * kRedWg), sycl::range<2>(1, kRedWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                const int t = (int)item.get_group(0);
                const int c = (int)item.get_group(1);
                const int tid = (int)item.get_local_id(1);
                const size_t base = ((size_t)t * (size_t)hc + (size_t)c) * (size_t)n_embd;
                const float* xr = x + base;
                const float* wr = w + (size_t)c * (size_t)n_embd;
                uint16_t* yr = out_bf16 + base;

                float sum = 0.0f;
                for (int i = tid; i < n_embd; i += kRedWg) {
                    const float v = xr[i];
                    sum = sycl::fma(v, v, sum);
                }
                float* sp = smem.get_multi_ptr<sycl::access::decorated::no>().get();
                const float tot = wg_sum_f32(sum, sp, item);
                const float ms = tot / (float)n_embd + eps;
                const float inv = sycl::rsqrt(ms);
                if (tid == 0 && rms_out != nullptr) {
                    rms_out[(size_t)t * (size_t)hc + (size_t)c] = sycl::sqrt(ms);
                }
                for (int i = tid; i < n_embd; i += kRedWg) {
                    yr[i] = bf16_from_f32(xr[i] * inv * wr[i]);
                }
            });
    });
}

// WorkspaceEntry elementwise combine reading ns from BF16 buffer
void launch_workspace_combine_delta_bf16ns(sycl::queue* q, const float* anchor, const uint16_t* ns_bf16,
                                           const float* rms_a, const float* delta, const float* gs_eff,
                                           const float* gm_eff, float* R_out, int n_embd, int hc, int hc_dim,
                                           int n_tok) {
    constexpr int kWg = 256;
    const size_t gn = ((size_t)hc_dim + kWg - 1) / kWg * kWg;
    q->parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, gn), sycl::range<2>(1, kWg)),
                    [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                        const int t = (int)item.get_group(0);
                        const int j = (int)item.get_global_id(1);
                        if (j >= hc_dim) return;
                        const int c = j / n_embd;
                        const size_t idx = (size_t)t * (size_t)hc_dim + (size_t)j;
                        const float a = anchor[idx];
                        const float s_hat = f32_from_bf16(ns_bf16[idx]) * rms_a[(size_t)t * (size_t)hc + (size_t)c];
                        R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta[idx];
                    });
}

// Small-batch (n_tok < kGemmMinTok) BF16-weight decode kernels (half VRAM bandwidth vs FP32 weights)
void launch_lora_proj_a_f32_bf16w(sycl::queue* q, const float* x, int x_ld, const uint16_t* a_bf16, float* tmp,
                                  int in_dim, int rank, int n_tok) {
    constexpr int kSmem = kRedWg / kSgSize;
    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kSmem), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, (size_t)rank * kRedWg), sycl::range<2>(1, kRedWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                const int t = (int)item.get_group(0);
                const int r = (int)item.get_group(1);
                const int tid = (int)item.get_local_id(1);
                const float* xr = x + (size_t)t * (size_t)x_ld;
                const uint16_t* ar = a_bf16 + (size_t)r * (size_t)in_dim;
                float sum = 0.0f;
                for (int k = tid; k < in_dim; k += kRedWg) {
                    sum = sycl::fma(xr[k], f32_from_bf16(ar[k]), sum);
                }
                float* sp = smem.get_multi_ptr<sycl::access::decorated::no>().get();
                const float tot = wg_sum_f32(sum, sp, item);
                if (tid == 0) tmp[(size_t)t * (size_t)rank + (size_t)r] = tot;
            });
    });
}

void launch_lora_proj_a_bf16_bf16w(sycl::queue* q, const uint16_t* x_bf16, int x_ld, const uint16_t* a_bf16, float* tmp,
                                   int in_dim, int rank, int n_tok) {
    constexpr int kSmem = kRedWg / kSgSize;
    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kSmem), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, (size_t)rank * kRedWg), sycl::range<2>(1, kRedWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                const int t = (int)item.get_group(0);
                const int r = (int)item.get_group(1);
                const int tid = (int)item.get_local_id(1);
                const uint16_t* xr = x_bf16 + (size_t)t * (size_t)x_ld;
                const uint16_t* ar = a_bf16 + (size_t)r * (size_t)in_dim;
                float sum = 0.0f;
                for (int k = tid; k < in_dim; k += kRedWg) {
                    sum = sycl::fma(f32_from_bf16(xr[k]), f32_from_bf16(ar[k]), sum);
                }
                float* sp = smem.get_multi_ptr<sycl::access::decorated::no>().get();
                const float tot = wg_sum_f32(sum, sp, item);
                if (tid == 0) tmp[(size_t)t * (size_t)rank + (size_t)r] = tot;
            });
    });
}

void launch_lora_proj_a_f16_bf16w(sycl::queue* q, const uint16_t* x_f16, int x_ld, const uint16_t* a_bf16, float* tmp,
                                  int in_dim, int rank, int n_tok) {
    constexpr int kSmem = kRedWg / kSgSize;
    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kSmem), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, (size_t)rank * kRedWg), sycl::range<2>(1, kRedWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                const int t = (int)item.get_group(0);
                const int r = (int)item.get_group(1);
                const int tid = (int)item.get_local_id(1);
                const uint16_t* xr = x_f16 + (size_t)t * (size_t)x_ld;
                const uint16_t* ar = a_bf16 + (size_t)r * (size_t)in_dim;
                float sum = 0.0f;
                for (int k = tid; k < in_dim; k += kRedWg) {
                    const float xv = static_cast<float>(sycl::bit_cast<sycl::half>(xr[k]));
                    sum = sycl::fma(xv, f32_from_bf16(ar[k]), sum);
                }
                float* sp = smem.get_multi_ptr<sycl::access::decorated::no>().get();
                const float tot = wg_sum_f32(sum, sp, item);
                if (tid == 0) tmp[(size_t)t * (size_t)rank + (size_t)r] = tot;
            });
    });
}

void launch_workspace_proj_a_bf16w(sycl::queue* q, const uint16_t* ns_bf16, const uint16_t* na_bf16,
                                   const uint16_t* entry_a_l_bf16, const uint16_t* entry_a_r_bf16, float* tmp,
                                   int hc_dim, int rank, int n_tok) {
    constexpr int kSmem = kRedWg / kSgSize;
    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kSmem), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, (size_t)rank * kRedWg), sycl::range<2>(1, kRedWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                const int t = (int)item.get_group(0);
                const int r = (int)item.get_group(1);
                const int tid = (int)item.get_local_id(1);
                const uint16_t* nsr = ns_bf16 + (size_t)t * (size_t)hc_dim;
                const uint16_t* nar = na_bf16 + (size_t)t * (size_t)hc_dim;
                const uint16_t* alr = entry_a_l_bf16 + (size_t)r * (size_t)hc_dim;
                const uint16_t* arr = entry_a_r_bf16 + (size_t)r * (size_t)hc_dim;
                float sum = 0.0f;
                for (int k = tid; k < hc_dim; k += kRedWg) {
                    sum = sycl::fma(f32_from_bf16(nsr[k]), f32_from_bf16(alr[k]), sum);
                    sum = sycl::fma(f32_from_bf16(nar[k]), f32_from_bf16(arr[k]), sum);
                }
                float* sp = smem.get_multi_ptr<sycl::access::decorated::no>().get();
                const float tot = wg_sum_f32(sum, sp, item);
                if (tid == 0) tmp[(size_t)t * (size_t)rank + (size_t)r] = tot;
            });
    });
}

void launch_lora_proj_b_add_bf16w(sycl::queue* q, const float* tmp, const uint16_t* b_eff_bf16, float* y, int y_ld,
                                  int out_dim, int rank, int n_tok) {
    constexpr int kWg = 256;
    const size_t gn = ((size_t)out_dim + kWg - 1) / kWg * kWg;
    q->parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, gn), sycl::range<2>(1, kWg)),
                    [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                        const int t = (int)item.get_group(0);
                        const int o = (int)item.get_global_id(1);
                        if (o >= out_dim) return;
                        const float* tr = tmp + (size_t)t * (size_t)rank;
                        const uint16_t* br = b_eff_bf16 + (size_t)o * (size_t)rank;
                        float acc = 0.0f;
                        for (int r = 0; r < rank; ++r) acc = sycl::fma(tr[r], f32_from_bf16(br[r]), acc);
                        y[(size_t)t * (size_t)y_ld + (size_t)o] += acc;
                    });
}

void launch_workspace_combine_bf16w(sycl::queue* q, const float* anchor, const uint16_t* ns_bf16, const float* rms_a,
                                    const float* tmp, const uint16_t* entry_b_bf16, const float* gs_eff,
                                    const float* gm_eff, float* R_out, int n_embd, int hc, int hc_dim, int rank,
                                    int n_tok) {
    constexpr int kWg = 256;
    const size_t gn = ((size_t)hc_dim + kWg - 1) / kWg * kWg;
    q->parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, gn), sycl::range<2>(1, kWg)),
                    [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                        const int t = (int)item.get_group(0);
                        const int j = (int)item.get_global_id(1);
                        if (j >= hc_dim) return;
                        const int c = j / n_embd;
                        const size_t idx = (size_t)t * (size_t)hc_dim + (size_t)j;
                        const float a = anchor[idx];
                        const float s_hat = f32_from_bf16(ns_bf16[idx]) * rms_a[(size_t)t * (size_t)hc + (size_t)c];
                        const float* tr = tmp + (size_t)t * (size_t)rank;
                        const uint16_t* br = entry_b_bf16 + (size_t)j * (size_t)rank;
                        float delta = 0.0f;
                        for (int r = 0; r < rank; ++r) delta = sycl::fma(tr[r], f32_from_bf16(br[r]), delta);
                        R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta;
                    });
}

void launch_mixer_combine_bf16w(sycl::queue* q, const float* x, const float* tmp, const uint16_t* mix_b_bf16,
                                const float* g_eff, const float* dk_eff, float* R_out, int hc_dim, int rank,
                                int n_tok) {
    constexpr int kWg = 256;
    const size_t gn = ((size_t)hc_dim + kWg - 1) / kWg * kWg;
    q->parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)n_tok, gn), sycl::range<2>(1, kWg)),
                    [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(kSgSize)]] {
                        const int t = (int)item.get_group(0);
                        const int j = (int)item.get_global_id(1);
                        if (j >= hc_dim) return;
                        const size_t idx = (size_t)t * (size_t)hc_dim + (size_t)j;
                        const float xv = x[idx];
                        const float* tr = tmp + (size_t)t * (size_t)rank;
                        const uint16_t* br = mix_b_bf16 + (size_t)j * (size_t)rank;
                        float delta = 0.0f;
                        for (int r = 0; r < rank; ++r) delta = sycl::fma(tr[r], f32_from_bf16(br[r]), delta);
                        R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
                    });
}

// Dedicated Xe2 BF16 XMX K=16 accumulate kernel for rank-16 LoRA proj_b:
//   Y[M, N] += X[M, 16] @ W[N, 16]^T   (X, W in BF16; Y in FP32 with row stride ldy).
// xmx_gemm requires K % 32 == 0, so this handles K = 16 natively on hardware DPAS (8x16x16).
template <typename E>
inline auto xmx_global_ptr(const E* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
        const_cast<E*>(p));
}

template <bool CM, bool CN>
inline void xmx_k16_tile(sycl::sub_group sg, int sgid, const loop_bf16_t* X, const loop_bf16_t* W, float* Y, int64_t T,
                         int64_t N, int64_t ldy, int64_t wm0, int64_t wn0) {
    constexpr int TM = 8, TN = 16, TK = 16;
    constexpr int SGM = 4, SGN = 2;  // 32x32 per subgroup
    constexpr int MS = TM * SGM, NS = TN * SGN;
    const int64_t m0 = wm0 + (int64_t)(sgid / 2) * MS;
    const int64_t n0 = wn0 + (int64_t)(sgid % 2) * NS;

    int64_t bn[SGN];
    for (int j = 0; j < SGN; ++j) {
        bn[j] = CN ? sycl::min(n0 + (int64_t)j * TN, N - TN) : n0 + (int64_t)j * TN;
    }

    const auto gx = xmx_global_ptr(X);
    const auto gw = xmx_global_ptr(W);
    const auto gy = xmx_global_ptr(Y);

    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c[SGM][SGN];
    for (int i = 0; i < SGM; ++i) {
        for (int j = 0; j < SGN; ++j) {
            if constexpr (CM || CN) {
                ix::joint_matrix_load_checked(sg, c[i][j], gy, ldy, mx::layout::row_major, T, N, m0 + (int64_t)i * TM,
                                              n0 + (int64_t)j * TN);
            } else {
                mx::joint_matrix_load(sg, c[i][j], gy + (m0 + (int64_t)i * TM) * ldy + n0 + (int64_t)j * TN, ldy,
                                      mx::layout::row_major);
            }
        }
    }

    mx::joint_matrix<sycl::sub_group, loop_bf16_t, mx::use::a, TM, TK, mx::layout::row_major> a[SGM];
    mx::joint_matrix<sycl::sub_group, loop_bf16_t, mx::use::b, TK, TN, mx::layout::col_major> b[SGN];
    for (int i = 0; i < SGM; ++i) {
        if constexpr (CM) {
            ix::joint_matrix_load_checked(sg, a[i], gx, TK, T, TK, m0 + (int64_t)i * TM, 0);
        } else {
            mx::joint_matrix_load(sg, a[i], gx + (m0 + (int64_t)i * TM) * TK, TK);
        }
    }
    for (int j = 0; j < SGN; ++j) {
        mx::joint_matrix_load(sg, b[j], gw + bn[j] * TK, TK);
    }
    for (int i = 0; i < SGM; ++i) {
        for (int j = 0; j < SGN; ++j) {
            mx::joint_matrix_mad(sg, c[i][j], a[i], b[j], c[i][j]);
        }
    }

    for (int i = 0; i < SGM; ++i) {
        for (int j = 0; j < SGN; ++j) {
            if constexpr (CM || CN) {
                ix::joint_matrix_store_checked(sg, c[i][j], gy, ldy, mx::layout::row_major, T, N, m0 + (int64_t)i * TM,
                                               n0 + (int64_t)j * TN);
            } else {
                mx::joint_matrix_store(sg, c[i][j], gy + (m0 + (int64_t)i * TM) * ldy + n0 + (int64_t)j * TN, ldy,
                                       mx::layout::row_major);
            }
        }
    }
}

struct LoopXmxK16AddKernel {
    const loop_bf16_t* X;
    const loop_bf16_t* W;
    float* Y;
    int64_t T, N, ldy, nM, nN;
    void operator()(sycl::nd_item<1> it) const {
        constexpr int WM = 64, WN = 64;
        const auto sg = it.get_sub_group();
        const int64_t g = (int64_t)it.get_group(0);
        const int64_t tm = g / nN;
        const int64_t tn = g % nN;
        const int64_t wm0 = tm * WM, wn0 = tn * WN;
        const int sgid = (int)sg.get_group_linear_id();
        if (wm0 + WM <= T && wn0 + WN <= N) {
            xmx_k16_tile<false, false>(sg, sgid, X, W, Y, T, N, ldy, wm0, wn0);
        } else {
            xmx_k16_tile<true, true>(sg, sgid, X, W, Y, T, N, ldy, wm0, wn0);
        }
    }
    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<16>};
    }
};

inline bool xmx_k16_ok(const void* X, const void* W, const float* Y, int64_t N, int64_t ldy, sycl::queue* q) {
    const auto al = [](const void* p) { return ((uintptr_t)p & 63) == 0; };
    return N >= 16 && N % 16 == 0 && ldy >= N && ldy % 16 == 0 && al(X) && al(W) && al(Y) &&
           xmx_available(q, XmxType::bf16);
}

void launch_xmx_bf16_k16_add(sycl::queue* q, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                             int64_t ldy) {
    constexpr int WM = 64, WN = 64, NSG = 4;
    const int64_t nM = (T + WM - 1) / WM;
    const int64_t nN = (N + WN - 1) / WN;
    q->parallel_for(sycl::nd_range<1>((size_t)(nM * nN * NSG * 16), (size_t)(NSG * 16)),
                    LoopXmxK16AddKernel{reinterpret_cast<const loop_bf16_t*>(X),
                                        reinterpret_cast<const loop_bf16_t*>(W), Y, T, N, ldy, nM, nN});
}

// Skinny-N Xe2 BF16 XMX kernel for LoRA proj_a (N=16) and Workspace/Mixer proj_a (N=128):
//   Y[T, N] = (ACC ? Y : 0) + X[T, K] @ W[N, K]^T   (X, W BF16; Y FP32, ldy = N).
// Avoids xmx_gemm's WM=128, WN=256 tile waste (93.75% idle for N=16; only 2 WGs for T=256, N=128).
template <int WM, int WN, int NSGM, int NSGN, bool CM, bool ACC>
inline void xmx_skinny_tile(sycl::sub_group sg, int sgid, const loop_bf16_t* X, const loop_bf16_t* W, float* Y,
                            int64_t T, int64_t N, int64_t K, int64_t wm0, int64_t wn0) {
    constexpr int TM = 8, TN = 16, TK = 16;
    constexpr int MS = WM / NSGM, NS = WN / NSGN;
    constexpr int SGM = MS / TM, SGN = NS / TN;
    const int64_t m0 = wm0 + (int64_t)(sgid / NSGN) * MS;
    const int64_t n0 = wn0 + (int64_t)(sgid % NSGN) * NS;

    const auto gx = xmx_global_ptr(X);
    const auto gw = xmx_global_ptr(W);
    const auto gy = xmx_global_ptr(Y);

    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c[SGM][SGN];
    for (int i = 0; i < SGM; ++i) {
        for (int j = 0; j < SGN; ++j) {
            if constexpr (!ACC) {
                mx::joint_matrix_fill(sg, c[i][j], 0.0f);
            } else if constexpr (CM) {
                ix::joint_matrix_load_checked(sg, c[i][j], gy, N, mx::layout::row_major, T, N, m0 + (int64_t)i * TM,
                                              n0 + (int64_t)j * TN);
            } else {
                mx::joint_matrix_load(sg, c[i][j], gy + (m0 + (int64_t)i * TM) * N + n0 + (int64_t)j * TN, N,
                                      mx::layout::row_major);
            }
        }
    }

    for (int64_t k = 0; k < K; k += TK) {
        mx::joint_matrix<sycl::sub_group, loop_bf16_t, mx::use::a, TM, TK, mx::layout::row_major> a[SGM];
        mx::joint_matrix<sycl::sub_group, loop_bf16_t, mx::use::b, TK, TN, mx::layout::col_major> b[SGN];
        for (int i = 0; i < SGM; ++i) {
            if constexpr (CM) {
                ix::joint_matrix_load_checked(sg, a[i], gx, K, T, K, m0 + (int64_t)i * TM, k);
            } else {
                mx::joint_matrix_load(sg, a[i], gx + (m0 + (int64_t)i * TM) * K + k, K);
            }
        }
        for (int j = 0; j < SGN; ++j) {
            mx::joint_matrix_load(sg, b[j], gw + (n0 + (int64_t)j * TN) * K + k, K);
        }
        for (int i = 0; i < SGM; ++i) {
            for (int j = 0; j < SGN; ++j) {
                mx::joint_matrix_mad(sg, c[i][j], a[i], b[j], c[i][j]);
            }
        }
    }

    for (int i = 0; i < SGM; ++i) {
        for (int j = 0; j < SGN; ++j) {
            if constexpr (CM) {
                ix::joint_matrix_store_checked(sg, c[i][j], gy, N, mx::layout::row_major, T, N, m0 + (int64_t)i * TM,
                                               n0 + (int64_t)j * TN);
            } else {
                mx::joint_matrix_store(sg, c[i][j], gy + (m0 + (int64_t)i * TM) * N + n0 + (int64_t)j * TN, N,
                                       mx::layout::row_major);
            }
        }
    }
}

template <int WM, int WN, int NSGM, int NSGN, bool ACC>
struct LoopXmxSkinnyKernel {
    const loop_bf16_t* X;
    const loop_bf16_t* W;
    float* Y;
    int64_t T, N, K, nN;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int64_t g = (int64_t)it.get_group(0);
        const int64_t tm = g / nN;
        const int64_t tn = g % nN;
        const int64_t wm0 = tm * WM, wn0 = tn * WN;
        const int sgid = (int)sg.get_group_linear_id();
        if (wm0 + WM <= T) {
            xmx_skinny_tile<WM, WN, NSGM, NSGN, false, ACC>(sg, sgid, X, W, Y, T, N, K, wm0, wn0);
        } else {
            xmx_skinny_tile<WM, WN, NSGM, NSGN, true, ACC>(sg, sgid, X, W, Y, T, N, K, wm0, wn0);
        }
    }
    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<16>};
    }
};

inline bool xmx_skinny_ok(const void* X, const void* W, const float* Y, int64_t N, int64_t K, int64_t wn,
                          sycl::queue* q) {
    const auto al = [](const void* p) { return ((uintptr_t)p & 63) == 0; };
    return N >= wn && N % wn == 0 && K >= 32 && K % 32 == 0 && al(X) && al(W) && al(Y) &&
           xmx_available(q, XmxType::bf16);
}

template <int WM, int WN, int NSGM, int NSGN, bool ACC>
void launch_xmx_bf16_skinny(sycl::queue* q, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                            int64_t K) {
    constexpr int NSG = NSGM * NSGN;
    const int64_t nM = (T + WM - 1) / WM;
    const int64_t nN = N / WN;
    q->parallel_for(sycl::nd_range<1>((size_t)(nM * nN * NSG * 16), (size_t)(NSG * 16)),
                    LoopXmxSkinnyKernel<WM, WN, NSGM, NSGN, ACC>{reinterpret_cast<const loop_bf16_t*>(X),
                                                                 reinterpret_cast<const loop_bf16_t*>(W), Y, T, N, K,
                                                                 nN});
}

inline void dispatch_xmx_proj_a(sycl::queue* q, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                                int64_t K, bool accumulate) {
    if (N == 16 && !accumulate && xmx_skinny_ok(X, W, Y, N, K, 16, q)) {
        launch_xmx_bf16_skinny<32, 16, 2, 1, false>(q, X, W, Y, T, N, K);
    } else if (N >= 32 && N <= 128 && xmx_skinny_ok(X, W, Y, N, K, 32, q)) {
        if (accumulate)
            launch_xmx_bf16_skinny<32, 32, 2, 2, true>(q, X, W, Y, T, N, K);
        else
            launch_xmx_bf16_skinny<32, 32, 2, 2, false>(q, X, W, Y, T, N, K);
    } else {
        xmx_gemm(XmxType::bf16, X, W, Y, T, N, K, N, q, accumulate);
    }
}

// ================================ CHECKPOINT LOADING ================================

const char* target_suffix(LoopTarget t) {
    switch (t) {
        case LoopTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
        case LoopTarget::kGdnZ: return "linear_attn.in_proj_z";
        case LoopTarget::kGdnA: return "linear_attn.in_proj_a";
        case LoopTarget::kGdnB: return "linear_attn.in_proj_b";
        case LoopTarget::kGdnOut: return "linear_attn.out_proj";
        case LoopTarget::kQsaQ: return "self_attn.q_proj";
        case LoopTarget::kQsaK: return "self_attn.k_proj";
        case LoopTarget::kQsaV: return "self_attn.v_proj";
        case LoopTarget::kQsaO: return "self_attn.o_proj";
        case LoopTarget::kMoeGate: return "mlp.gate";
        case LoopTarget::kShGate: return "mlp.shared_expert.gate_proj";
        case LoopTarget::kShUp: return "mlp.shared_expert.up_proj";
        case LoopTarget::kShDown: return "mlp.shared_expert.down_proj";
        default: return "";
    }
}

void parse_sidecar_json(const std::string& safetensors_path, LoopAdapter& cfg, bool& per_pass_cond) {
    std::string jpath = safetensors_path;
    const size_t dot = jpath.rfind(".safetensors");
    if (dot != std::string::npos && dot + 12 == jpath.size()) jpath.replace(dot, 12, ".json");
    std::ifstream jf(jpath);
    if (!jf) return;
    std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
    JsonVal jroot;
    if (!parse_json(jtxt, jroot) || jroot.type != JsonVal::kObj) return;

    // ckpt_final.json nests config fields under "loop_config"; fall back to top-level for flat JSONs.
    const JsonVal* src = &jroot;
    auto it_lc = jroot.obj.find("loop_config");
    if (it_lc != jroot.obj.end() && it_lc->second.type == JsonVal::kObj) src = &it_lc->second;

    auto find_key = [&](const char* k) -> const JsonVal* {
        auto it = src->obj.find(k);
        if (it != src->obj.end()) return &it->second;
        if (src != &jroot) {
            auto it2 = jroot.obj.find(k);
            if (it2 != jroot.obj.end()) return &it2->second;
        }
        return nullptr;
    };
    auto get_int = [&](const char* k, int& dst) {
        const JsonVal* v = find_key(k);
        if (v && v->type == JsonVal::kNum) dst = (int)v->num;
    };
    auto get_flt = [&](const char* k, float& dst) {
        const JsonVal* v = find_key(k);
        if (v && v->type == JsonVal::kNum) dst = (float)v->num;
    };
    auto get_bool = [&](const char* k, bool& dst) {
        const JsonVal* v = find_key(k);
        if (v && v->type == JsonVal::kBool) dst = v->b;
    };
    auto get_str = [&](const char* k, std::string& dst) {
        const JsonVal* v = find_key(k);
        if (v && v->type == JsonVal::kStr) dst = v->str;
    };

    get_int("core_start", cfg.core_start);
    get_int("core_end", cfg.core_end);
    get_int("coda_lora_layers", cfg.coda_lora_layers);
    if (const JsonVal* v = find_key("t_max")) {
        if (v->type == JsonVal::kNum)
            cfg.t_max = (int)std::llround(v->num);
        else if (v->type == JsonVal::kNull)
            cfg.t_max = 0;  // explicit JSON null => unclamped pass conditioning (uses trained slot 2 at T=4)
    }
    get_flt("lora_alpha", cfg.lora_alpha);
    get_bool("per_pass_conditioning", per_pass_cond);
    get_str("mode", cfg.mode);
    get_str("loop_cd_ref", cfg.cd_ref);
}

bool upload_folded_lora(LoopAdapterStore& st, const std::map<std::string, HostTensor>& tensors,
                        const std::string& pfx, float lora_alpha, int p_idx, int rem_idx, bool per_pass, int max_slot,
                        LoopLoraPair& dst, std::string& err) {
    auto ita = tensors.find(pfx + ".lora_a");
    auto itb = tensors.find(pfx + ".lora_b");
    if (ita == tensors.end() || itb == tensors.end()) return true;  // absent is normal (e.g. GDN vs QSA)
    const HostTensor& ta = ita->second;
    const HostTensor& tb = itb->second;
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
        err = "loop_adapter: invalid LoRA shapes for " + pfx;
        return false;
    }
    const int rank = (int)ta.shape[0];
    const int in_dim = (int)ta.shape[1];
    const int out_dim = (int)tb.shape[0];
    if (rank <= 0 || rank > kMaxRank) {
        err = "loop_adapter: unsupported LoRA rank " + std::to_string(rank) + " for " + pfx;
        return false;
    }
    const float scale = (lora_alpha > 0.0f) ? (lora_alpha / (float)rank) : 1.0f;
    std::vector<float> gate((size_t)rank, 1.0f);
    if (per_pass && p_idx >= 0 && rem_idx >= 0) {
        auto itp = tensors.find(pfx + ".pass_delta");
        auto itr = tensors.find(pfx + ".rem_delta");
        if (itp != tensors.end() && itr != tensors.end() && itp->second.shape.size() == 2 &&
            itp->second.shape[1] == rank) {
            const int ns = (int)itp->second.shape[0];
            const int pi = clamp_slot(p_idx, ns, max_slot);
            const int ri = clamp_slot(rem_idx, ns, max_slot);
            for (int r = 0; r < rank; ++r) {
                gate[(size_t)r] += itp->second.data[(size_t)pi * (size_t)rank + (size_t)r] +
                                   itr->second.data[(size_t)ri * (size_t)rank + (size_t)r];
            }
        }
    }
    // Match CUDA reference (alesha-pro/Strata feat/looped-qwen4exp): GDN value-head LoRAs are uploaded directly
    // without head permutation because qwen4_exp GGUF and checkpoint share the same head layout.
    std::vector<float> b_eff((size_t)out_dim * (size_t)rank);
    for (int o = 0; o < out_dim; ++o) {
        for (int r = 0; r < rank; ++r) {
            b_eff[(size_t)o * (size_t)rank + (size_t)r] =
                tb.data[(size_t)o * (size_t)rank + (size_t)r] * (gate[(size_t)r] * scale);
        }
    }
    if (st.bf16_mode) {
        dst.a_bf16 = st.upload_bf16(ta.data, err);
        if (!dst.a_bf16) return false;
        dst.b_eff_bf16 = st.upload_bf16(b_eff, err);
        if (!dst.b_eff_bf16) return false;
    } else {
        dst.a = st.upload_f32(ta.data, err);
        if (!dst.a) return false;
        dst.b_eff = st.upload_f32(b_eff, err);
        if (!dst.b_eff) return false;
    }
    dst.in_dim = in_dim;
    dst.out_dim = out_dim;
    dst.rank = rank;
    return true;
}

bool upload_to_store(LoopAdapterStore& st, int dev, const std::map<std::string, HostTensor>& tensors, LoopAdapter& cfg,
                     bool per_pass_cond, std::string& err) {
    st.reset();
    st.device = dev;
    st.bf16_mode = cfg.bf16_mode;

    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            err = "loop_adapter: missing tensor '" + name + "'";
            return nullptr;
        }
        return &it->second;
    };

    const int num_passes = cfg.num_passes;
    const int extra_p = num_passes - 1;
    const int core_len = cfg.core_end - cfg.core_start;
    const int max_slot = (cfg.t_max >= 2) ? std::max(0, cfg.t_max - 2) : -1;

    // 1. WorkspaceEntry (shared norm_s, norm_a, entry_a, entry_b + per-pass gs_eff, gm_eff)
    {
        const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
        const HostTensor* na_w = req("workspace_entry.norm_a.weight");
        const HostTensor* ea = req("workspace_entry.entry_a");
        const HostTensor* eb = req("workspace_entry.entry_b");
        const HostTensor* gsb = req("workspace_entry.g_state_base");
        const HostTensor* gmb = req("workspace_entry.g_mix_base");
        if (!ns_w || !na_w || !ea || !eb || !gsb || !gmb) {
            st.reset();
            return false;
        }
        if ((int64_t)ns_w->data.size() != cfg.hc_dim || (int64_t)na_w->data.size() != cfg.hc_dim ||
            ea->shape.size() != 2 || ea->shape[1] != 2 * cfg.hc_dim || eb->shape.size() != 2 ||
            eb->shape[0] != cfg.hc_dim || eb->shape[1] != ea->shape[0]) {
            err = "loop_adapter: workspace_entry tensor shape mismatch";
            st.reset();
            return false;
        }
        cfg.entry_rank = (int)ea->shape[0];
        if (cfg.entry_rank <= 0 || cfg.entry_rank > kMaxRank) {
            err = "loop_adapter: workspace_entry rank " + std::to_string(cfg.entry_rank) + " out of range [1, " +
                  std::to_string(kMaxRank) + "]";
            st.reset();
            return false;
        }
        st.we.norm_s_w = st.upload_f32(ns_w->data, err);
        st.we.norm_a_w = st.upload_f32(na_w->data, err);
        if (st.bf16_mode) {
            // Split entry_a [rank, 2*hc_dim] into contiguous [rank, hc_dim] left & right halves for direct XMX GEMM.
            const size_t r_sz = (size_t)cfg.entry_rank;
            const size_t d_sz = (size_t)cfg.hc_dim;
            std::vector<float> ea_l(r_sz * d_sz), ea_r(r_sz * d_sz);
            for (size_t r = 0; r < r_sz; ++r) {
                std::memcpy(ea_l.data() + r * d_sz, ea->data.data() + r * 2 * d_sz, d_sz * sizeof(float));
                std::memcpy(ea_r.data() + r * d_sz, ea->data.data() + r * 2 * d_sz + d_sz, d_sz * sizeof(float));
            }
            st.we.entry_a_l_bf16 = st.upload_bf16(ea_l, err);
            st.we.entry_a_r_bf16 = st.upload_bf16(ea_r, err);
            st.we.entry_b_bf16 = st.upload_bf16(eb->data, err);
            if (!st.we.norm_s_w || !st.we.norm_a_w || !st.we.entry_a_l_bf16 || !st.we.entry_a_r_bf16 ||
                !st.we.entry_b_bf16) {
                st.reset();
                return false;
            }
        } else {
            st.we.entry_a = st.upload_f32(ea->data, err);
            st.we.entry_b = st.upload_f32(eb->data, err);
            if (!st.we.norm_s_w || !st.we.norm_a_w || !st.we.entry_a || !st.we.entry_b) {
                st.reset();
                return false;
            }
        }
        st.we.gs_eff.resize((size_t)extra_p, nullptr);
        st.we.gm_eff.resize((size_t)extra_p, nullptr);
        auto it_gsp = tensors.find("workspace_entry.g_state_pass");
        auto it_gsr = tensors.find("workspace_entry.g_state_rem");
        auto it_gmp = tensors.find("workspace_entry.g_mix_pass");
        auto it_gmr = tensors.find("workspace_entry.g_mix_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gs = gsb->data;
            std::vector<float> gm = gmb->data;
            if (per_pass_cond && it_gsp != tensors.end() && it_gsr != tensors.end() && it_gmp != tensors.end() &&
                it_gmr != tensors.end()) {
                const int nsl = (int)it_gsp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gs[(size_t)j] += it_gsp->second.data[(size_t)pi * (size_t)cfg.hc_dim + (size_t)j] +
                                     it_gsr->second.data[(size_t)ri * (size_t)cfg.hc_dim + (size_t)j];
                    gm[(size_t)j] += it_gmp->second.data[(size_t)pi * (size_t)cfg.hc_dim + (size_t)j] +
                                     it_gmr->second.data[(size_t)ri * (size_t)cfg.hc_dim + (size_t)j];
                }
            }
            for (float& v : gs) v = std::tanh(v);
            st.we.gs_eff[(size_t)p_idx] = st.upload_f32(gs, err);
            st.we.gm_eff[(size_t)p_idx] = st.upload_f32(gm, err);
            if (!st.we.gs_eff[(size_t)p_idx] || !st.we.gm_eff[(size_t)p_idx]) {
                st.reset();
                return false;
            }
        }
    }

    // 2. CrossPassMixers [core_len]
    st.mixers.resize((size_t)core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma = req(pfx + "mix_a");
        const HostTensor* mb = req(pfx + "mix_b");
        const HostTensor* gm = req(pfx + "gamma");
        const HostTensor* dk = req(pfx + "delta_kappa");
        if (!nw || !ma || !mb || !gm || !dk) {
            st.reset();
            return false;
        }
        if ((int64_t)nw->data.size() != cfg.hc_dim || ma->shape.size() != 2 || ma->shape[1] != cfg.hc_dim ||
            mb->shape.size() != 2 || mb->shape[0] != cfg.hc_dim || mb->shape[1] != ma->shape[0]) {
            err = "loop_adapter: mixer shape mismatch at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        const int mrank = (int)ma->shape[0];
        if (mrank <= 0 || mrank > kMaxRank) {
            err = "loop_adapter: mixer rank " + std::to_string(mrank) + " out of range [1, " +
                  std::to_string(kMaxRank) + "] at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        if (i == 0) {
            cfg.mixer_rank = mrank;
        } else if (mrank != cfg.mixer_rank) {
            err = "loop_adapter: non-uniform mixer rank at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        auto& mx = st.mixers[(size_t)i];
        mx.norm_w = st.upload_f32(nw->data, err);
        if (st.bf16_mode) {
            mx.mix_a_bf16 = st.upload_bf16(ma->data, err);
            mx.mix_b_bf16 = st.upload_bf16(mb->data, err);
            if (!mx.norm_w || !mx.mix_a_bf16 || !mx.mix_b_bf16) {
                st.reset();
                return false;
            }
        } else {
            mx.mix_a = st.upload_f32(ma->data, err);
            mx.mix_b = st.upload_f32(mb->data, err);
            if (!mx.norm_w || !mx.mix_a || !mx.mix_b) {
                st.reset();
                return false;
            }
        }
        mx.g_eff.resize((size_t)extra_p, nullptr);
        mx.dk_eff.resize((size_t)extra_p, nullptr);
        auto it_gp = tensors.find(pfx + "gamma_pass");
        auto it_gr = tensors.find(pfx + "gamma_rem");
        auto it_dp = tensors.find(pfx + "dkappa_pass");
        auto it_dr = tensors.find(pfx + "dkappa_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gv = gm->data;
            std::vector<float> dv = dk->data;
            if (per_pass_cond && it_gp != tensors.end() && it_gr != tensors.end() && it_dp != tensors.end() &&
                it_dr != tensors.end()) {
                const int nsl = (int)it_gp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gv[(size_t)j] += it_gp->second.data[(size_t)pi * (size_t)cfg.hc_dim + (size_t)j] +
                                     it_gr->second.data[(size_t)ri * (size_t)cfg.hc_dim + (size_t)j];
                    dv[(size_t)j] += it_dp->second.data[(size_t)pi * (size_t)cfg.hc_dim + (size_t)j] +
                                     it_dr->second.data[(size_t)ri * (size_t)cfg.hc_dim + (size_t)j];
                }
            }
            mx.g_eff[(size_t)p_idx] = st.upload_f32(gv, err);
            mx.dk_eff[(size_t)p_idx] = st.upload_f32(dv, err);
            if (!mx.g_eff[(size_t)p_idx] || !mx.dk_eff[(size_t)p_idx]) {
                st.reset();
                return false;
            }
        }
    }

    // 3. Core per-pass LoRAs
    const size_t n_tgt = (size_t)LoopTarget::kCount;
    st.core_loras.resize((size_t)extra_p * (size_t)core_len * n_tgt);
    int total_hooks = 0;
    int max_in_dim = (int)cfg.n_embd;
    for (int p = 1; p < num_passes; ++p) {
        const int p_idx = p - 1;
        const int rem_idx = num_passes - 1 - p;
        for (int i = 0; i < core_len; ++i) {
            const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
            for (int t = 0; t < (int)LoopTarget::kCount; ++t) {
                const char* suf = target_suffix((LoopTarget)t);
                if (!suf || !*suf) continue;
                LoopLoraPair& dst =
                    st.core_loras[((size_t)p_idx * (size_t)core_len + (size_t)i) * n_tgt + (size_t)t];
                if (!upload_folded_lora(st, tensors, lpfx + suf, cfg.lora_alpha, p_idx,
                                        rem_idx, per_pass_cond, max_slot, dst, err)) {
                    st.reset();
                    return false;
                }
                if (dst.valid()) {
                    ++total_hooks;
                    if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
                }
            }
        }
    }

    // 4. Coda LoRAs
    const int n_coda = std::min(cfg.coda_lora_layers, (int)(cfg.n_layers - cfg.core_end));
    cfg.coda_lora_layers = std::max(0, n_coda);
    st.coda_loras.resize((size_t)cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        for (int t = 0; t < (int)LoopTarget::kCount; ++t) {
            const char* suf = target_suffix((LoopTarget)t);
            if (!suf || !*suf) continue;
            LoopLoraPair& dst = st.coda_loras[(size_t)j * n_tgt + (size_t)t];
            if (!upload_folded_lora(st, tensors, cpfx + suf, cfg.lora_alpha, -1, -1, false,
                                    max_slot, dst, err)) {
                st.reset();
                return false;
            }
            if (dst.valid()) {
                ++total_hooks;
                if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
            }
        }
    }

    // 5. Fixed scratch buffers (zero token-path allocs)
    st.max_f16_in_dim = max_in_dim;
    if (st.bf16_mode) {
        st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t)kBf16TmpCap * kMaxRank * sizeof(float), err));
        st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev((size_t)kBf16TmpCap * kMaxRank * sizeof(float), err));
        st.d_lora_tmp_bf16 =
            static_cast<uint16_t*>(st.alloc_dev((size_t)kBf16TmpCap * kMaxRank * sizeof(uint16_t), err));
        st.d_sh_tmp_bf16 =
            static_cast<uint16_t*>(st.alloc_dev((size_t)kBf16TmpCap * kMaxRank * sizeof(uint16_t), err));
        st.d_ws_ns_bf16 =
            static_cast<uint16_t*>(st.alloc_dev((size_t)kChunkTok * (size_t)cfg.hc_dim * sizeof(uint16_t), err));
        st.d_ws_na_bf16 =
            static_cast<uint16_t*>(st.alloc_dev((size_t)kChunkTok * (size_t)cfg.hc_dim * sizeof(uint16_t), err));
        const size_t ws_delta_bytes =
            std::max<size_t>((size_t)kChunkTok * (size_t)cfg.hc_dim * sizeof(float),
                             (size_t)kChunkTok * (size_t)max_in_dim * sizeof(uint16_t));
        st.d_ws_delta = static_cast<float*>(st.alloc_dev(ws_delta_bytes, err));
        st.ws_delta_bf16_elems = ws_delta_bytes / sizeof(uint16_t);
        st.d_ws_rms = static_cast<float*>(st.alloc_dev((size_t)kChunkTok * (size_t)cfg.hc * sizeof(float), err));
        if (!st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_lora_tmp_bf16 || !st.d_sh_tmp_bf16 || !st.d_ws_ns_bf16 ||
            !st.d_ws_na_bf16 || !st.d_ws_delta || !st.d_ws_rms) {
            st.reset();
            return false;
        }
    } else {
        st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t)kChunkTok * kMaxRank * sizeof(float), err));
        st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev((size_t)kChunkTok * kMaxRank * sizeof(float), err));
        st.d_f16_tmp = static_cast<float*>(st.alloc_dev((size_t)kChunkTok * (size_t)max_in_dim * sizeof(float), err));
        st.d_ws_ns = static_cast<float*>(st.alloc_dev((size_t)kChunkTok * (size_t)cfg.hc_dim * sizeof(float), err));
        st.d_ws_na = static_cast<float*>(st.alloc_dev((size_t)kChunkTok * (size_t)cfg.hc_dim * sizeof(float), err));
        st.d_ws_rms = static_cast<float*>(st.alloc_dev((size_t)kChunkTok * (size_t)cfg.hc * sizeof(float), err));
        if (!st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_f16_tmp || !st.d_ws_ns || !st.d_ws_na || !st.d_ws_rms) {
            st.reset();
            return false;
        }
    }

    cfg.total_lora_hooks = total_hooks;
    cfg.vram_bytes = st.vram_bytes;
    st.ready = true;
    return true;
}

}  // namespace

const LoopAdapter& loop_adapter() { return g_pub; }

const LoopLoraPair* LoopAdapter::lora(int pass, int64_t layer, LoopTarget target) const {
    if (!loaded()) return nullptr;
    const LoopAdapterStore& st = current_store();
    if (!st.ready) return nullptr;
    const int ti = (int)target;
    if (ti < 0 || ti >= (int)LoopTarget::kCount) return nullptr;
    if (pass >= 1 && pass < num_passes && layer >= core_start && layer < core_end) {
        const size_t idx =
            ((size_t)(pass - 1) * (size_t)core_len() + (size_t)(layer - core_start)) * (size_t)LoopTarget::kCount +
            (size_t)ti;
        if (idx < st.core_loras.size() && st.core_loras[idx].valid()) return &st.core_loras[idx];
        return nullptr;
    }
    if (pass == 0 && layer >= core_end && layer < core_end + coda_lora_layers) {
        const size_t idx = (size_t)(layer - core_end) * (size_t)LoopTarget::kCount + (size_t)ti;
        if (idx < st.coda_loras.size() && st.coda_loras[idx].valid()) return &st.coda_loras[idx];
        return nullptr;
    }
    return nullptr;
}

void loop_adapter_free() {
    for (int d = 0; d < kMaxDevices; ++d) g_stores[d].reset();
    g_pub = LoopAdapter{};
}

static std::string g_coda_sel = "universal";

void loop_adapter_set_coda(const std::string& sel) {
    if (!sel.empty()) g_coda_sel = sel;
}

bool loop_adapter_load(const std::string& safetensors_path, int num_passes, float cd_omega, int64_t n_layers,
                       int64_t n_embd, int64_t hc, std::string& summary, std::string& err, bool cd_thinking,
                       int32_t think_start_id, int32_t think_end_id) {
    loop_adapter_free();
    if (num_passes < 1 || num_passes > 8) {
        err = "loop_adapter: --loop-passes must be in 1..8 (got " + std::to_string(num_passes) + ")";
        return false;
    }

    LoopAdapter cfg;
    cfg.num_passes = num_passes;
    cfg.cd_omega = cd_omega;
    cfg.cd_thinking = cd_thinking;
    cfg.think_start_id = think_start_id;
    cfg.think_end_id = think_end_id;
    cfg.coda_sel = g_coda_sel;
    cfg.n_layers = n_layers;
    cfg.n_embd = n_embd;
    cfg.hc = hc;
    cfg.hc_dim = n_embd * hc;
    cfg.bf16_mode = loop_bf16_env();
    cfg.ckpt_path = safetensors_path;
    bool per_pass_cond = true;

    parse_sidecar_json(safetensors_path, cfg, per_pass_cond);

    if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > n_layers) {
        err = "loop_adapter: invalid core range [" + std::to_string(cfg.core_start) + ", " +
              std::to_string(cfg.core_end) + ") for n_layers=" + std::to_string(n_layers);
        return false;
    }
    if (cfg.mode != "gated_workspace") {
        err = "loop_adapter: only mode='gated_workspace' is currently implemented (got '" + cfg.mode + "')";
        return false;
    }

    // T=1 pass-through mode: validate checkpoint header on host, allocate 0 bytes VRAM & 0 extra state slots,
    // and leave loaded() == false so execution is byte-identical to stock Strata.
    if (num_passes == 1) {
        if (!validate_safetensors_header(safetensors_path, err)) return false;
        cfg.is_loaded = false;
        cfg.vram_bytes = 0;
        g_pub = cfg;
        g_per_pass_cond = per_pass_cond;
        char buf[256];
        std::snprintf(buf, sizeof buf, "T=1 (pass-through: 0 extra slots, 0.0 MiB VRAM) core=[%d,%d) mode=%s",
                      cfg.core_start, cfg.core_end, cfg.mode.c_str());
        summary = buf;
        return true;
    }

    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(safetensors_path, tensors, err)) return false;

    const int dev = current_dev();
    if (!upload_to_store(g_stores[dev], dev, tensors, cfg, per_pass_cond, err)) return false;

    cfg.is_loaded = true;
    g_pub = cfg;
    g_per_pass_cond = per_pass_cond;

    char buf[256];
    std::snprintf(buf, sizeof buf, "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s dtype=%s cd_omega=%.3f vram=%.1f MiB",
                  cfg.num_passes, cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks,
                  cfg.mode.c_str(), cfg.bf16_mode ? "bf16-xmx" : "fp32", cfg.cd_omega,
                  (double)cfg.vram_bytes / (1024.0 * 1024.0));
    summary = buf;
    return true;
}

bool loop_adapter_replicate(std::string& err) {
    if (!g_pub.loaded()) return true;
    const int dev = current_dev();
    if (g_stores[dev].ready) return true;
    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(g_pub.ckpt_path, tensors, err)) return false;
    LoopAdapter cfg_copy = g_pub;
    return upload_to_store(g_stores[dev], dev, tensors, cfg_copy, g_per_pass_cond, err);
}

int64_t loop_extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_gdn = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) != (I - 1)) ++n_core_gdn;
    }
    return n_core_gdn * (int64_t)la.extra_passes();
}

int64_t loop_extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_qsa = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) == (I - 1)) ++n_core_qsa;
    }
    return n_core_qsa * (int64_t)la.extra_passes();
}

std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi,
                                          bool bypass) {
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    if (layer_lo < 0) layer_lo = 0;

    std::vector<int64_t> base_gdn((size_t)n_layers, -1);
    std::vector<int64_t> base_qsa((size_t)n_layers, -1);
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if ((l % I) == (I - 1))
            base_qsa[(size_t)l] = qi++;
        else
            base_gdn[(size_t)l] = gi++;
    }

    const LoopAdapter& la = g_pub;
    std::vector<LoopStep> out;
    if (!la.loaded() || bypass) {
        out.reserve((size_t)(layer_hi - layer_lo));
        for (int64_t l = layer_lo; l < layer_hi; ++l) {
            LoopStep s;
            s.layer = l;
            s.pass = 0;
            s.gdn_slot = base_gdn[(size_t)l];
            s.qsa_slot = base_qsa[(size_t)l];
            s.materialize_after = (l == n_layers - 1) || (l == layer_hi - 1 && layer_hi < n_layers);
            s.pending_before = (l > layer_lo);
            out.push_back(s);
        }
        return out;
    }

    // Extra slots in SessionState immediately follow this stage's base range [ord0, ord0 + base_range).
    int64_t next_extra_gdn = layer_hi - layer_hi / I;
    int64_t next_extra_qsa = layer_hi / I;
    // Prelude + Core pass 0
    for (int64_t l = layer_lo; l < std::min<int64_t>(layer_hi, (int64_t)la.core_end); ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t)l];
        s.qsa_slot = base_qsa[(size_t)l];
        s.save_anchor_before = (layer_lo == la.core_start && l == la.core_start);
        s.save_anchor_after = (l == la.core_start - 1 && layer_hi >= la.core_end);
        s.save_mprev_after = (l == la.core_end - 1 && layer_lo <= la.core_start);
        out.push_back(s);
    }
    // Extra passes p = 1..T-1 over [core_start, core_end)
    if (layer_lo <= la.core_start && layer_hi >= la.core_end) {
        for (int p = 1; p < la.num_passes; ++p) {
            for (int i = 0; i < la.core_len(); ++i) {
                const int64_t l = la.core_start + i;
                LoopStep s;
                s.layer = l;
                s.pass = p;
                s.core_step = i;
                if ((l % I) == (I - 1))
                    s.qsa_slot = next_extra_qsa++;
                else
                    s.gdn_slot = next_extra_gdn++;
                s.run_workspace_entry = (i == 0);
                s.run_cross_pass_mixer = true;
                s.save_mprev_after = (i == la.core_len() - 1);
                out.push_back(s);
            }
        }
    }
    // Coda [core_end, layer_hi)
    for (int64_t l = std::max<int64_t>(layer_lo, (int64_t)la.core_end); l < layer_hi; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t)l];
        s.qsa_slot = base_qsa[(size_t)l];
        out.push_back(s);
    }

    // Mark materialization and pending FFN write flags consistently across all step boundaries
    for (size_t idx = 0; idx < out.size(); ++idx) {
        LoopStep& cur = out[idx];
        const bool next_needs_r =
            (idx + 1 < out.size()) &&
            (out[idx + 1].run_workspace_entry || out[idx + 1].run_cross_pass_mixer || out[idx + 1].save_anchor_before);
        const bool stage_exit = (idx + 1 == out.size() && layer_hi < n_layers);
        cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || stage_exit || cur.save_anchor_after ||
                                cur.save_mprev_after || next_needs_r;
        cur.pending_before = (idx > 0) && !out[idx - 1].materialize_after;
    }
    return out;
}

bool loop_split_cyclic(const std::vector<int64_t>& stage_begin) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return false;
    for (size_t i = 1; i < stage_begin.size(); ++i)
        if (stage_begin[i] > la.core_start && stage_begin[i] < la.core_end) return true;
    return false;
}

std::vector<LoopVisit> build_loop_itinerary(int64_t n_layers, int64_t qsa_interval,
                                            const std::vector<int64_t>& stage_begin) {
    std::vector<LoopVisit> visits;
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || stage_begin.empty() || stage_begin[0] != 0) return visits;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    const int64_t A = la.core_start, B = la.core_end;
    const int P = la.num_passes;
    const int S = (int)stage_begin.size();
    auto is_q = [&](int64_t l) { return (l % I) == (I - 1); };
    auto owner_of = [&](int64_t l) {
        int o = 0;
        while (o + 1 < S && l >= stage_begin[(size_t)o + 1]) ++o;
        return o;
    };
    auto stage_end = [&](int o) { return o + 1 < S ? stage_begin[(size_t)o + 1] : n_layers; };
    auto F = [&](bool q, int64_t x) { return q ? x / I : x - x / I; };
    std::vector<int64_t> rank((size_t)n_layers, 0), h_g((size_t)S, 0), h_q((size_t)S, 0);
    for (int64_t l = A; l < B; ++l) {
        const int o = owner_of(l);
        rank[(size_t)l] = is_q(l) ? h_q[(size_t)o]++ : h_g[(size_t)o]++;
    }
    auto base_step = [&](int64_t l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        if (is_q(l))
            s.qsa_slot = F(true, l);
        else
            s.gdn_slot = F(false, l);
        return s;
    };
    std::vector<LoopStep> order;
    for (int64_t l = 0; l < B; ++l) order.push_back(base_step(l));
    for (int p = 1; p < P; ++p)
        for (int64_t l = A; l < B; ++l) {
            const int o = owner_of(l);
            const bool q = is_q(l);
            LoopStep s;
            s.layer = l;
            s.pass = p;
            s.core_step = (int)(l - A);
            const int64_t slot =
                F(q, stage_end(o)) + (int64_t)(p - 1) * (q ? h_q[(size_t)o] : h_g[(size_t)o]) + rank[(size_t)l];
            if (q)
                s.qsa_slot = slot;
            else
                s.gdn_slot = slot;
            s.run_workspace_entry = l == A;
            s.run_cross_pass_mixer = true;
            order.push_back(s);
        }
    for (int64_t l = B; l < n_layers; ++l) order.push_back(base_step(l));
    if (A > 0 && owner_of(A - 1) == owner_of(A))
        order[(size_t)A - 1].save_anchor_after = true;
    else
        order[(size_t)A].save_anchor_before = true;
    for (LoopStep& s : order)
        if (s.layer == B - 1) s.save_mprev_after = true;
    for (const LoopStep& s : order) {
        const int o = owner_of(s.layer);
        if (visits.empty() || visits.back().owner != o) {
            visits.emplace_back();
            visits.back().owner = o;
        }
        visits.back().steps.push_back(s);
    }
    const int last_core_owner = owner_of(B - 1);
    std::vector<bool> seen((size_t)S, false);
    for (size_t j = 0; j < visits.size(); ++j) {
        LoopVisit& v = visits[j];
        v.embed = j == 0;
        v.head = j + 1 == visits.size();
        v.owner_first = !seen[(size_t)v.owner];
        seen[(size_t)v.owner] = true;
        const LoopStep& first = v.steps.front();
        if (first.pass >= 1) {
            if (first.run_workspace_entry)
                v.mprev_in = 1;
            else if (v.owner != last_core_owner) {
                v.mprev_in = 2;
                visits[j - 1].mprev_out = true;
            }
        }
        for (const LoopStep& s : v.steps) v.ple = v.ple || (s.layer == 1 && s.pass == 0);
        for (size_t i = 0; i < v.steps.size(); ++i) {
            LoopStep& cur = v.steps[i];
            const bool next_needs_r = i + 1 < v.steps.size() &&
                                      (v.steps[i + 1].run_workspace_entry || v.steps[i + 1].run_cross_pass_mixer ||
                                       v.steps[i + 1].save_anchor_before);
            const bool exit = i + 1 == v.steps.size() && !v.head;
            cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || exit || cur.save_anchor_after ||
                                    cur.save_mprev_after || next_needs_r;
            cur.pending_before = i > 0 && !v.steps[i - 1].materialize_after;
        }
    }
    std::fill(seen.begin(), seen.end(), false);
    for (size_t j = visits.size(); j-- > 0;) {
        visits[j].owner_last = !seen[(size_t)visits[j].owner];
        seen[(size_t)visits[j].owner] = true;
    }
    return visits;
}

void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    sycl::queue* q = resolve_queue(stream);
    const int hc_dim = (int)la.hc_dim;
    const int n_embd = (int)la.n_embd;
    const int hc = (int)la.hc;
    const int rank = la.entry_rank;
    const bool use_gemm = (n_tok >= kGemmMinTok);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* a_ptr = anchor + (size_t)t0 * (size_t)hc_dim;
        const float* s_ptr = m_prev + (size_t)t0 * (size_t)hc_dim;
        float* o_ptr = R_out + (size_t)t0 * (size_t)hc_dim;

        if (st.bf16_mode) {
            launch_grouped_rmsnorm_bf16(q, s_ptr, st.we.norm_s_w, st.d_ws_ns_bf16, nullptr, n_embd, hc, nt, kRmsEps);
            launch_grouped_rmsnorm_bf16(q, a_ptr, st.we.norm_a_w, st.d_ws_na_bf16, st.d_ws_rms, n_embd, hc, nt,
                                        kRmsEps);
            if (use_gemm) {
                dispatch_xmx_proj_a(q, st.d_ws_ns_bf16, st.we.entry_a_l_bf16, st.d_lora_tmp, nt, rank, hc_dim, false);
                dispatch_xmx_proj_a(q, st.d_ws_na_bf16, st.we.entry_a_r_bf16, st.d_lora_tmp, nt, rank, hc_dim, true);
                launch_f32_to_bf16_rows(q, st.d_lora_tmp, rank, st.d_lora_tmp_bf16, rank, nt);
                xmx_gemm(XmxType::bf16, st.d_lora_tmp_bf16, st.we.entry_b_bf16, st.d_ws_delta, nt, hc_dim, rank, hc_dim,
                         q, false);
                launch_workspace_combine_delta_bf16ns(q, a_ptr, st.d_ws_ns_bf16, st.d_ws_rms, st.d_ws_delta,
                                                      st.we.gs_eff[(size_t)pass_idx], st.we.gm_eff[(size_t)pass_idx],
                                                      o_ptr, n_embd, hc, hc_dim, nt);
            } else {
                launch_workspace_proj_a_bf16w(q, st.d_ws_ns_bf16, st.d_ws_na_bf16, st.we.entry_a_l_bf16,
                                              st.we.entry_a_r_bf16, st.d_lora_tmp, hc_dim, rank, nt);
                launch_workspace_combine_bf16w(q, a_ptr, st.d_ws_ns_bf16, st.d_ws_rms, st.d_lora_tmp,
                                               st.we.entry_b_bf16, st.we.gs_eff[(size_t)pass_idx],
                                               st.we.gm_eff[(size_t)pass_idx], o_ptr, n_embd, hc, hc_dim, rank, nt);
            }
            continue;
        }

        launch_grouped_rmsnorm(q, s_ptr, st.we.norm_s_w, st.d_ws_ns, nullptr, n_embd, hc, nt, kRmsEps);
        launch_grouped_rmsnorm(q, a_ptr, st.we.norm_a_w, st.d_ws_na, st.d_ws_rms, n_embd, hc, nt, kRmsEps);
        if (use_gemm) {
            // entry_a is [rank, 2*hc_dim] row-major; split into left/right halves with ldb = 2*hc_dim
            sgemm_nt_sycl(q, st.d_ws_ns, hc_dim, st.we.entry_a, 2 * hc_dim, st.d_lora_tmp, rank, nt, rank, hc_dim,
                          false);
            sgemm_nt_sycl(q, st.d_ws_na, hc_dim, st.we.entry_a + hc_dim, 2 * hc_dim, st.d_lora_tmp, rank, nt, rank,
                          hc_dim, true);
            // Reuse st.d_ws_na as delta [nt, hc_dim] = tmp @ entry_b^T
            sgemm_nt_sycl(q, st.d_lora_tmp, rank, st.we.entry_b, rank, st.d_ws_na, hc_dim, nt, hc_dim, rank, false);
            launch_workspace_combine_delta(q, a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_ws_na,
                                           st.we.gs_eff[(size_t)pass_idx], st.we.gm_eff[(size_t)pass_idx], o_ptr,
                                           n_embd, hc, hc_dim, nt);
        } else {
            launch_workspace_proj_a(q, st.d_ws_ns, st.d_ws_na, st.we.entry_a, st.d_lora_tmp, hc_dim, rank, nt);
            launch_workspace_combine(q, a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_lora_tmp, st.we.entry_b,
                                     st.we.gs_eff[(size_t)pass_idx], st.we.gm_eff[(size_t)pass_idx], o_ptr, n_embd, hc,
                                     hc_dim, rank, nt);
        }
    }
    if (!stream) q->wait();
}

void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    sycl::queue* q = resolve_queue(stream);
    const auto& mx = st.mixers[(size_t)core_step];
    const int hc_dim = (int)la.hc_dim;
    const int n_embd = (int)la.n_embd;
    const int hc = (int)la.hc;
    const int rank = la.mixer_rank;
    const bool use_gemm = (n_tok >= kGemmMinTok);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* x_ptr = x + (size_t)t0 * (size_t)hc_dim;
        const float* mp_ptr = m_prev + (size_t)t0 * (size_t)hc_dim;
        float* o_ptr = R_out + (size_t)t0 * (size_t)hc_dim;

        if (st.bf16_mode) {
            launch_grouped_rmsnorm_bf16(q, mp_ptr, mx.norm_w, st.d_ws_ns_bf16, nullptr, n_embd, hc, nt, kRmsEps);
            if (use_gemm) {
                dispatch_xmx_proj_a(q, st.d_ws_ns_bf16, mx.mix_a_bf16, st.d_lora_tmp, nt, rank, hc_dim, false);
                launch_f32_to_bf16_rows(q, st.d_lora_tmp, rank, st.d_lora_tmp_bf16, rank, nt);
                xmx_gemm(XmxType::bf16, st.d_lora_tmp_bf16, mx.mix_b_bf16, st.d_ws_delta, nt, hc_dim, rank, hc_dim, q,
                         false);
                launch_mixer_combine_delta(q, x_ptr, st.d_ws_delta, mx.g_eff[(size_t)pass_idx],
                                           mx.dk_eff[(size_t)pass_idx], o_ptr, hc_dim, nt);
            } else {
                launch_lora_proj_a_bf16_bf16w(q, st.d_ws_ns_bf16, hc_dim, mx.mix_a_bf16, st.d_lora_tmp, hc_dim, rank,
                                              nt);
                launch_mixer_combine_bf16w(q, x_ptr, st.d_lora_tmp, mx.mix_b_bf16, mx.g_eff[(size_t)pass_idx],
                                           mx.dk_eff[(size_t)pass_idx], o_ptr, hc_dim, rank, nt);
            }
            continue;
        }

        launch_grouped_rmsnorm(q, mp_ptr, mx.norm_w, st.d_ws_ns, nullptr, n_embd, hc, nt, kRmsEps);
        if (use_gemm) {
            sgemm_nt_sycl(q, st.d_ws_ns, hc_dim, mx.mix_a, hc_dim, st.d_lora_tmp, rank, nt, rank, hc_dim, false);
            sgemm_nt_sycl(q, st.d_lora_tmp, rank, mx.mix_b, rank, st.d_ws_na, hc_dim, nt, hc_dim, rank, false);
            launch_mixer_combine_delta(q, x_ptr, st.d_ws_na, mx.g_eff[(size_t)pass_idx], mx.dk_eff[(size_t)pass_idx],
                                       o_ptr, hc_dim, nt);
        } else {
            launch_lora_proj_a_f32(q, st.d_ws_ns, hc_dim, mx.mix_a, st.d_lora_tmp, hc_dim, rank, nt);
            launch_mixer_combine(q, x_ptr, st.d_lora_tmp, mx.mix_b, mx.g_eff[(size_t)pass_idx],
                                 mx.dk_eff[(size_t)pass_idx], o_ptr, hc_dim, rank, nt);
        }
    }
    if (!stream) q->wait();
}

void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target, int n_tok,
                   void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    sycl::queue* q = resolve_queue(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    const bool use_gemm = (n_tok >= kGemmMinTok);

    if (st.bf16_mode) {
        uint16_t* tmp_bf16 = is_sh ? st.d_sh_tmp_bf16 : st.d_lora_tmp_bf16;
        uint16_t* x_stage = reinterpret_cast<uint16_t*>(st.d_ws_delta);
        int chunk = kChunkTok;
        if (use_gemm && lp->in_dim > 0) {
            chunk = std::min(kBf16TmpCap, (int)(st.ws_delta_bf16_elems / (size_t)lp->in_dim));
            if (chunk >= 128) chunk = (chunk / 128) * 128;
            if (chunk < 1) chunk = 1;
        }
        for (int t0 = 0; t0 < n_tok; t0 += chunk) {
            const int nt = std::min(chunk, n_tok - t0);
            const float* xp = x + (size_t)t0 * (size_t)x_ld;
            float* yp = y + (size_t)t0 * (size_t)y_ld;
            if (use_gemm) {
                launch_f32_to_bf16_rows(q, xp, x_ld, x_stage, lp->in_dim, nt);
                dispatch_xmx_proj_a(q, x_stage, lp->a_bf16, tmp, nt, lp->rank, lp->in_dim, false);
                if (lp->rank == 16 && xmx_k16_ok(tmp_bf16, lp->b_eff_bf16, yp, lp->out_dim, y_ld, q)) {
                    launch_f32_to_bf16_rows(q, tmp, lp->rank, tmp_bf16, lp->rank, nt);
                    launch_xmx_bf16_k16_add(q, tmp_bf16, lp->b_eff_bf16, yp, nt, lp->out_dim, y_ld);
                } else if (xmx_gemm_ok(tmp_bf16, lp->b_eff_bf16, yp, lp->out_dim, lp->rank, y_ld) &&
                           xmx_available(q, XmxType::bf16)) {
                    launch_f32_to_bf16_rows(q, tmp, lp->rank, tmp_bf16, lp->rank, nt);
                    xmx_gemm(XmxType::bf16, tmp_bf16, lp->b_eff_bf16, yp, nt, lp->out_dim, lp->rank, y_ld, q, true);
                } else {
                    launch_lora_proj_b_add_bf16w(q, tmp, lp->b_eff_bf16, yp, y_ld, lp->out_dim, lp->rank, nt);
                }
            } else {
                launch_lora_proj_a_f32_bf16w(q, xp, x_ld, lp->a_bf16, tmp, lp->in_dim, lp->rank, nt);
                launch_lora_proj_b_add_bf16w(q, tmp, lp->b_eff_bf16, yp, y_ld, lp->out_dim, lp->rank, nt);
            }
        }
        if (!stream) q->wait();
        return;
    }

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t)t0 * (size_t)x_ld;
        float* yp = y + (size_t)t0 * (size_t)y_ld;
        if (use_gemm) {
            sgemm_nt_sycl(q, xp, x_ld, lp->a, lp->in_dim, tmp, lp->rank, nt, lp->rank, lp->in_dim, false);
            sgemm_nt_sycl(q, tmp, lp->rank, lp->b_eff, lp->rank, yp, y_ld, nt, lp->out_dim, lp->rank, true);
        } else {
            launch_lora_proj_a_f32(q, xp, x_ld, lp->a, tmp, lp->in_dim, lp->rank, nt);
            launch_lora_proj_b_add(q, tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank, nt);
        }
    }
    if (!stream) q->wait();
}

void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                       int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    sycl::queue* q = resolve_queue(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;

    if (st.bf16_mode) {
        const bool use_gemm = (n_tok >= kGemmMinTok);
        uint16_t* tmp_bf16 = is_sh ? st.d_sh_tmp_bf16 : st.d_lora_tmp_bf16;
        uint16_t* x_stage = reinterpret_cast<uint16_t*>(st.d_ws_delta);
        int chunk = kChunkTok;
        if (use_gemm && lp->in_dim > 0) {
            chunk = std::min(kBf16TmpCap, (int)(st.ws_delta_bf16_elems / (size_t)lp->in_dim));
            if (chunk >= 128) chunk = (chunk / 128) * 128;
            if (chunk < 1) chunk = 1;
        }
        for (int t0 = 0; t0 < n_tok; t0 += chunk) {
            const int nt = std::min(chunk, n_tok - t0);
            const uint16_t* xp = x_f16 + (size_t)t0 * (size_t)x_ld;
            float* yp = y + (size_t)t0 * (size_t)y_ld;
            if (use_gemm) {
                launch_f16_to_bf16_rows(q, xp, x_ld, x_stage, lp->in_dim, nt);
                dispatch_xmx_proj_a(q, x_stage, lp->a_bf16, tmp, nt, lp->rank, lp->in_dim, false);
                if (lp->rank == 16 && xmx_k16_ok(tmp_bf16, lp->b_eff_bf16, yp, lp->out_dim, y_ld, q)) {
                    launch_f32_to_bf16_rows(q, tmp, lp->rank, tmp_bf16, lp->rank, nt);
                    launch_xmx_bf16_k16_add(q, tmp_bf16, lp->b_eff_bf16, yp, nt, lp->out_dim, y_ld);
                } else if (xmx_gemm_ok(tmp_bf16, lp->b_eff_bf16, yp, lp->out_dim, lp->rank, y_ld) &&
                           xmx_available(q, XmxType::bf16)) {
                    launch_f32_to_bf16_rows(q, tmp, lp->rank, tmp_bf16, lp->rank, nt);
                    xmx_gemm(XmxType::bf16, tmp_bf16, lp->b_eff_bf16, yp, nt, lp->out_dim, lp->rank, y_ld, q, true);
                } else {
                    launch_lora_proj_b_add_bf16w(q, tmp, lp->b_eff_bf16, yp, y_ld, lp->out_dim, lp->rank, nt);
                }
            } else {
                launch_lora_proj_a_f16_bf16w(q, xp, x_ld, lp->a_bf16, tmp, lp->in_dim, lp->rank, nt);
                launch_lora_proj_b_add_bf16w(q, tmp, lp->b_eff_bf16, yp, y_ld, lp->out_dim, lp->rank, nt);
            }
        }
        if (!stream) q->wait();
        return;
    }

    const bool use_gemm = (n_tok >= kGemmMinTok && st.d_f16_tmp != nullptr && lp->in_dim <= st.max_f16_in_dim);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t)t0 * (size_t)x_ld;
        float* yp = y + (size_t)t0 * (size_t)y_ld;
        if (use_gemm) {
            launch_f16_to_f32_rows(q, xp, x_ld, st.d_f16_tmp, lp->in_dim, nt);
            sgemm_nt_sycl(q, st.d_f16_tmp, lp->in_dim, lp->a, lp->in_dim, tmp, lp->rank, nt, lp->rank, lp->in_dim,
                          false);
            sgemm_nt_sycl(q, tmp, lp->rank, lp->b_eff, lp->rank, yp, y_ld, nt, lp->out_dim, lp->rank, true);
        } else {
            launch_lora_proj_a_f16(q, xp, x_ld, lp->a, tmp, lp->in_dim, lp->rank, nt);
            launch_lora_proj_b_add(q, tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank, nt);
        }
    }
    if (!stream) q->wait();
}

void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a, float* gate_out,
                          float* beta_out, int hv, int n_tok, void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    sycl::queue* q = resolve_queue(stream);
    launch_gdn_ab_epilogue(q, alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok);
    if (!stream) q->wait();
}

void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || omega == 0.0f || n_tok <= 0) return;
    sycl::queue* q = resolve_queue(stream);
    launch_loop_cd_hidden(q, m_cur, m_ref, R_out, omega, (int)la.n_embd, (int)la.hc, n_tok);
    if (!stream) q->wait();
}

void loop_cd_hidden_per_tok(const float* m_cur, const float* m_ref, float* R_out, const float* omega_per_tok,
                            int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || omega_per_tok == nullptr || n_tok <= 0) return;
    sycl::queue* q = resolve_queue(stream);
    launch_loop_cd_hidden_per_tok(q, m_cur, m_ref, R_out, omega_per_tok, (int)la.n_embd, (int)la.hc, n_tok);
    if (!stream) q->wait();
}

void loop_lora_add_gated(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                         int n_tok, void* stream, const float* flag) {
    (void)flag;
    loop_lora_add(x, x_ld, y, y_ld, pass, layer, target, n_tok, stream);
}

}  // namespace strata::kernels
