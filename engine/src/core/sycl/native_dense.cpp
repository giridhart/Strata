#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include "strata/core/native_dense.hpp"
#include "strata/core/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <set>
#include <thread>
#include <vector>

namespace strata::core {
namespace {

int g_layer_lb = -1, g_layer_le = -1;  // set_layer_range; -1: every layer
bool in_range(const std::string& name) {
    if (g_layer_lb < 0 || name.rfind("blk.", 0) != 0) return true;
    const int l = std::atoi(name.c_str() + 4);
    return l >= g_layer_lb && l < g_layer_le;
}

inline sycl::queue& default_queue() {
    static sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order()};
    return q;
}

uint16_t half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - e);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t)(sign | h);
    }
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t h = ((uint32_t)e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t)(sign | h);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int32_t exp = (int32_t)((h >> 10) & 0x1fu);
    uint32_t mant = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3ffu;
            u = sign | ((uint32_t)(exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((uint32_t)(exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// #4741: quantize an unquantized BF16 (type 30), F16 (type 1), or F32 (type 0) dense projection to Q8_0
// using ggml's reference rounding so verify/prefill native dispatchers can serve it natively.
std::vector<uint8_t> q8_0_of_float(const void* src, uint32_t ggml_type, uint64_t n) {
    std::vector<uint8_t> out((size_t)(n / 32 * 34));
    const uint64_t nb = n / 32;
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            float v[32], amax = 0.0f;
            if (ggml_type == 30) {
                const uint16_t* x = static_cast<const uint16_t*>(src) + b * 32;
                for (int j = 0; j < 32; ++j) {
                    const uint32_t u = (uint32_t)x[j] << 16;
                    std::memcpy(&v[j], &u, 4);
                    amax = (std::max)(amax, std::fabs(v[j]));
                }
            } else if (ggml_type == 1) {
                const uint16_t* x = static_cast<const uint16_t*>(src) + b * 32;
                for (int j = 0; j < 32; ++j) {
                    v[j] = f16_to_f32(x[j]);
                    amax = (std::max)(amax, std::fabs(v[j]));
                }
            } else {
                const float* x = static_cast<const float*>(src) + b * 32;
                for (int j = 0; j < 32; ++j) {
                    v[j] = x[j];
                    amax = (std::max)(amax, std::fabs(v[j]));
                }
            }
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* o = out.data() + b * 34;
            const uint16_t hb = half_bits(d);
            std::memcpy(o, &hb, 2);
            for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t)(int8_t)std::lround(v[j] * id);
        }
    };
    const unsigned nt = (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
    for (auto& th : pool) th.join();
    return out;
}

bool float_as_q8_0(const strata::TensorInfo& tensor, const WeightRef& ref) {
    const bool ok_type = (tensor.type == 30 && ref.kind == WeightKind::Bf16InF32) ||
                         (tensor.type == 1 && (ref.kind == WeightKind::F16InF32 || ref.kind == WeightKind::Verbatim)) ||
                         (tensor.type == 0 && ref.kind == WeightKind::F32);
    return ok_type && tensor.name != "blk.1.ple_key.weight" && tensor.shape.size() == 2 && !ref.quantized() &&
           ref.ne0 > 0 && ref.ne0 <= INT_MAX && ref.ne1 > 0 && ref.ne1 <= INT_MAX && ref.ne0 % 32 == 0 &&
           tensor.shape[0] == (uint64_t)ref.ne0 && tensor.shape[1] == (uint64_t)ref.ne1;
}

bool eligible(const strata::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    // Match the native PLE kernel: Q2_0, IQ3_XXS, IQ4_XS and Q8_0 (UD-Q4_K_XL). Other keys retain the packed BF16
    // fallback.
    if (name == "blk.1.ple_key.weight")
        return include_ple_key && (tensor.type == 42 || tensor.type == 18 || tensor.type == 23 || tensor.type == 8);
    static const char* suffixes[] = {".attn_qkv.weight",      ".attn_gate.weight",      ".ssm_out.weight",
                                     ".attn_q.weight",        ".attn_k.weight",         ".attn_v.weight",
                                     ".attn_output.weight",   ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight",
                                     ".ffn_down_shexp.weight"};
    for (const char* suffix : suffixes)
        if (name.ends_with(suffix)) return true;
    return false;
}
struct DeviceFree {
    void operator()(void* p) const {
        if (p) sycl::free(p, default_queue());
    }
};
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    DevicePtr data;
};
}  // namespace

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key, std::set<std::string>& out,
                               std::string& err) {
    try {
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors())
                if (eligible(tensor, include_ple_key) && strata::kernels::native_mmvq_supported(tensor.type) &&
                    tensor.shape.size() == 2)
                    out.insert(tensor.name);
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

void NativeDense::set_layer_range(int lb, int le) {
    g_layer_lb = lb;
    g_layer_le = le;
}

bool NativeDense::keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip, std::string& err) {
    const std::string key = "blk.1.ple_key.weight";
    if (!skip.count(key)) return true;
    int code_bits = -1;
    if (!WeightTable::index_code_bits(pack_dir, key, code_bits, err)) return false;
    if (code_bits == 0) skip.erase(key);
    return true;
}

NativeDense::~NativeDense() {
    auto& q = default_queue();
    if (scratch_) sycl::free(scratch_, q);
    for (void* p : weights_)
        if (p) sycl::free(p, q);
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key, int64_t layer_lo, int64_t layer_hi) try {
    auto outside = [&](const std::string& name) {  // a blk.<l>. tensor of another stage's layers
        if (layer_hi < 0 || name.rfind("blk.", 0) != 0) return false;
        const long l = std::strtol(name.c_str() + 4, nullptr, 10);
        return l < layer_lo || l >= layer_hi;
    };
    if (scratch_ || !weights_.empty()) {
        err = "native dense: already loaded";
        return false;
    }
    if (shards.empty()) {
        err = "native dense: at least one GGUF shard is required";
        return false;
    }
    try {
        std::vector<Pending> pending;
        std::set<std::string> seen;
        int max_in = 0;
        uint64_t total = 0;
        uint64_t split_count = 0, split_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (gguf.get("general.architecture")) {
                err = strata::check_architecture(gguf);
                if (!err.empty()) return false;
                have_architecture = true;
                if (count && number && tensors && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors->u;
                }
            } else if (!have_architecture || !split_count || !count || !number || !tensors || count->u != split_count ||
                       number->u == 0 || number->u >= split_count || tensors->u != split_tensors) {
                err =
                    "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number";
                return false;
            }
            std::vector<uint64_t> offsets;
            for (const auto& tensor : gguf.tensors())
                offsets.push_back(tensor.offset);
            std::sort(offsets.begin(), offsets.end());
            if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                err = "native dense: tensor payload offsets overlap";
                return false;
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            for (const auto& tensor : gguf.tensors()) {
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !strata::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t)block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name;
                    return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    /*
                    DPCT1007:250: Migration of std::numeric_limits::max is not
                    supported.
                    */
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name;
                        return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t)block_elements;
                /*
                DPCT1007:251: Migration of std::numeric_limits::max is not
                supported.
                */
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t)block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name;
                    return false;
                }
                const uint64_t bytes = blocks * (uint64_t)block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name;
                    return false;
                }
                const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                if (next != offsets.end() && bytes > *next - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name;
                    return false;
                }
            }
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || outside(tensor.name)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                if (!seen.insert(tensor.name).second) {
                    err = "native dense: duplicate tensor " + tensor.name;
                    return false;
                }
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name;
                    return false;
                }
                auto& ref = found->second;
                if (ref.native_data) {
                    err = "native dense: override already attached";
                    return false;
                }
                if (float_as_q8_0(tensor, ref)) {  // #4741: an unquantized BF16/F16/F32 projection served as Q8_0
                    const uint64_t n = (uint64_t)ref.ne0 * (uint64_t)ref.ne1;
                    const std::vector<uint8_t> q8 = q8_0_of_float(gguf.tensor_data(tensor), tensor.type, n);
                    void* allocation = sycl::malloc_device(q8.size(), default_queue());
                    if (!allocation) {
                        err = "native dense upload " + tensor.name + ": allocation failed";
                        return false;
                    }
                    DevicePtr data(allocation);
                    default_queue().memcpy(data.get(), q8.data(), q8.size()).wait_and_throw();
                    max_in = (std::max)(max_in, (int)ref.ne0);
                    total += q8.size();
                    std::fprintf(stderr, "native dense: %s is %s in the file: served as Q8_0 like its siblings (#4741)\n",
                                 tensor.name.c_str(),
                                 tensor.type == 30 ? "BF16" : tensor.type == 1 ? "F16" : "F32");
                    pending.push_back(Pending{&ref, 8, (uint64_t)q8.size(), std::move(data)});
                    continue;
                }
                if (!strata::kernels::native_mmvq_supported(tensor.type)) {
                    std::fprintf(stderr, "native dense: WARNING: %s has unsupported GGUF type %u; skipped\n",
                                 tensor.name.c_str(), (unsigned)tensor.type);
                    continue;
                }
                // #326: the pack keeps an unquantized (--compat-bf16) key, which the PLE reads from the arena
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 || ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 ||
                    ref.ne1 > INT_MAX || tensor.shape[0] != (uint64_t)ref.ne0 || tensor.shape[1] != (uint64_t)ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name;
                    return false;
                }
                const auto bytes = strata::kernels::native_mmvq_weight_bytes(tensor.type, (int)ref.ne0, (int)ref.ne1);
                void* allocation = sycl::malloc_device(bytes, default_queue());
                if (!allocation) {
                    err = "native dense upload " + tensor.name + ": allocation failed";
                    return false;
                }
                DevicePtr data(allocation);
                default_queue().memcpy(data.get(), gguf.tensor_data(tensor), bytes).wait_and_throw();
                max_in = (std::max)(max_in, (int)ref.ne0);
                total += bytes;
                pending.push_back(Pending{&ref, (int)tensor.type, bytes, std::move(data)});
            }
        }
        if (pending.empty()) {
            err = "native dense: no supported GDN/QSA matrices in supplied shards";
            return false;
        }
        void* allocation = sycl::malloc_device(strata::kernels::native_q8_1_bytes(max_in), default_queue());
        if (!allocation) {
            err = "native dense scratch: allocation failed";
            return false;
        }
        DevicePtr scratch(allocation);
        // All checks and allocations finish before publishing any reference.
        weights_.reserve(pending.size());
        for (auto& item : pending) {
            item.ref->native_data = item.data.get();
            item.ref->native_type = item.type;
            item.ref->native_q8_1 = scratch.get();
            weights_.push_back(item.data.release());
        }
        scratch_ = scratch.release();
        bytes_ = total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
} catch (const std::exception& exc) {
    err = std::string("native dense: ") + exc.what();
    return false;
}
}  // namespace strata::core
