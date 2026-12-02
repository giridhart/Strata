// engine/perf/sycl/perf_loop_adapter.cpp
// Google Benchmark suite for SYCL Looped-Qwen3.8-Flash-Next (--loop-adapter) kernels on Intel Arc (Xe2):
//   - Compares default FP32 vs opt-in STRATA_LOOP_BF16=1 (XMX joint_matrix prefill + BF16 GEMV decode)
//   - Covers HCWorkspaceEntry, HCCrossPassMixer, LoopLoraAdd (QsaQ FP32 & GdnOut FP16), and LoopCD-Hidden
//   - Self-contained: generates a synthetic Flash-Next safetensors checkpoint in /tmp (no external files needed).
// MIT License - Copyright (c) 2026 Strata contributors

#include <benchmark/benchmark.h>
#include <sycl/sycl.hpp>

#include "strata/core/device.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/loop_adapter.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::kernels;

namespace {

constexpr int64_t kNLayers = 48;
constexpr int64_t kNEmbd = 2560;
constexpr int64_t kHc = 4;
constexpr int64_t kHcDim = kNEmbd * kHc;  // 10240
constexpr int kCoreStart = 16;
constexpr int kCoreEnd = 17;  // single physical core step with full Flash-Next dimensions for fast synthetic load
constexpr int kEntryRank = 128;
constexpr int kMixerRank = 128;
constexpr int kLoraRank = 32;
constexpr int kNSlots = 4;

struct SynTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

static std::vector<float> make_vals(size_t n, uint64_t seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        uint64_t z = seed + i * 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= (z >> 31);
        v[i] = (((float)(z & 0xffffffu) / (float)0x1000000u) - 0.5f) * 0.1f;
    }
    return v;
}

static bool write_syn_safetensors(const std::string& path, const std::map<std::string, SynTensor>& tensors) {
    std::vector<uint8_t> blob;
    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    for (const auto& [name, t] : tensors) {
        if (!first) hdr << ",";
        first = false;
        const size_t off0 = blob.size();
        if (t.dtype == "F32") {
            const size_t nb = t.data.size() * 4;
            blob.resize(off0 + nb);
            std::memcpy(blob.data() + off0, t.data.data(), nb);
        } else if (t.dtype == "BF16") {
            const size_t nb = t.data.size() * 2;
            blob.resize(off0 + nb);
            auto* dst = reinterpret_cast<uint16_t*>(blob.data() + off0);
            for (size_t i = 0; i < t.data.size(); ++i) dst[i] = bf16_from_f32(t.data[i]);
        }
        const size_t off1 = blob.size();
        hdr << "\"" << name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i) hdr << ",";
            hdr << t.shape[i];
        }
        hdr << "],\"data_offsets\":[" << off0 << "," << off1 << "]}";
    }
    hdr << "}";
    const std::string hstr = hdr.str();
    const uint64_t hlen = hstr.size();
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hstr.data(), (std::streamsize)hlen);
    f.write(reinterpret_cast<const char*>(blob.data()), (std::streamsize)blob.size());
    return (bool)f;
}

struct LoopPerfFixture {
    std::string ckpt_path;
    std::string json_path;
    int loaded_mode = -1;  // 0=FP32, 1=BF16

    LoopPerfFixture() {
        ckpt_path = "/tmp/strata_perf_loop_adapter_syn.safetensors";
        json_path = "/tmp/strata_perf_loop_adapter_syn.json";

        std::map<std::string, SynTensor> T;
        // Workspace entry (full Flash-Next dims: hc_dim=10240, entry_rank=128)
        T["workspace_entry.norm_s.weight"] = {"F32", {kHcDim}, std::vector<float>(kHcDim, 1.0f)};
        T["workspace_entry.norm_a.weight"] = {"F32", {kHcDim}, std::vector<float>(kHcDim, 1.0f)};
        T["workspace_entry.entry_a"] = {"BF16", {kEntryRank, 2 * kHcDim}, make_vals((size_t)kEntryRank * 2 * kHcDim, 1)};
        T["workspace_entry.entry_b"] = {"BF16", {kHcDim, kEntryRank}, make_vals((size_t)kHcDim * kEntryRank, 2)};
        T["workspace_entry.g_state_base"] = {"F32", {kHcDim}, std::vector<float>(kHcDim, 0.5f)};
        T["workspace_entry.g_state_pass"] = {"F32", {kNSlots, kHcDim}, std::vector<float>((size_t)kNSlots * kHcDim, 0.05f)};
        T["workspace_entry.g_state_rem"] = {"F32", {kNSlots, kHcDim}, std::vector<float>((size_t)kNSlots * kHcDim, 0.05f)};
        T["workspace_entry.g_mix_base"] = {"F32", {kHcDim}, std::vector<float>(kHcDim, 0.5f)};
        T["workspace_entry.g_mix_pass"] = {"F32", {kNSlots, kHcDim}, std::vector<float>((size_t)kNSlots * kHcDim, 0.05f)};
        T["workspace_entry.g_mix_rem"] = {"F32", {kNSlots, kHcDim}, std::vector<float>((size_t)kNSlots * kHcDim, 0.05f)};

        // Cross-pass mixer (step 0, hc_dim=10240, mixer_rank=128)
        T["core_steps.0.mixer.norm.weight"] = {"F32", {kHcDim}, std::vector<float>(kHcDim, 1.0f)};
        T["core_steps.0.mixer.mix_a"] = {"BF16", {kMixerRank, kHcDim}, make_vals((size_t)kMixerRank * kHcDim, 3)};
        T["core_steps.0.mixer.mix_b"] = {"BF16", {kHcDim, kMixerRank}, make_vals((size_t)kHcDim * kMixerRank, 4)};
        T["core_steps.0.mixer.gamma"] = {"F32", {kHcDim}, std::vector<float>(kHcDim, 0.5f)};
        T["core_steps.0.mixer.gamma_pass"] = {"F32", {kNSlots, kHcDim}, std::vector<float>((size_t)kNSlots * kHcDim, 0.05f)};
        T["core_steps.0.mixer.gamma_rem"] = {"F32", {kNSlots, kHcDim}, std::vector<float>((size_t)kNSlots * kHcDim, 0.05f)};
        T["core_steps.0.mixer.delta_kappa"] = {"F32", {kHcDim}, std::vector<float>(kHcDim, 0.2f)};
        T["core_steps.0.mixer.dkappa_pass"] = {"F32", {kNSlots, kHcDim}, std::vector<float>((size_t)kNSlots * kHcDim, 0.02f)};
        T["core_steps.0.mixer.dkappa_rem"] = {"F32", {kNSlots, kHcDim}, std::vector<float>((size_t)kNSlots * kHcDim, 0.02f)};

        // Core LoRAs on step 0 (layer 16, pass 1): QsaQ (in=2560, out=8192, r=32) & GdnOut (in=4096, out=2560, r=32)
        T["core_steps.0.layer.self_attn.q_proj.lora_a"] = {"BF16", {kLoraRank, kNEmbd}, make_vals((size_t)kLoraRank * kNEmbd, 5)};
        T["core_steps.0.layer.self_attn.q_proj.lora_b"] = {"BF16", {8192, kLoraRank}, make_vals((size_t)8192 * kLoraRank, 6)};
        T["core_steps.0.layer.self_attn.q_proj.pass_delta"] = {"F32", {kNSlots, kLoraRank}, std::vector<float>((size_t)kNSlots * kLoraRank, 0.1f)};
        T["core_steps.0.layer.self_attn.q_proj.rem_delta"] = {"F32", {kNSlots, kLoraRank}, std::vector<float>((size_t)kNSlots * kLoraRank, 0.1f)};

        T["core_steps.0.layer.linear_attn.out_proj.lora_a"] = {"BF16", {kLoraRank, 4096}, make_vals((size_t)kLoraRank * 4096, 7)};
        T["core_steps.0.layer.linear_attn.out_proj.lora_b"] = {"BF16", {kNEmbd, kLoraRank}, make_vals((size_t)kNEmbd * kLoraRank, 8)};
        T["core_steps.0.layer.linear_attn.out_proj.pass_delta"] = {"F32", {kNSlots, kLoraRank}, std::vector<float>((size_t)kNSlots * kLoraRank, 0.1f)};
        T["core_steps.0.layer.linear_attn.out_proj.rem_delta"] = {"F32", {kNSlots, kLoraRank}, std::vector<float>((size_t)kNSlots * kLoraRank, 0.1f)};

        write_syn_safetensors(ckpt_path, T);
        std::ofstream jf(json_path);
        jf << "{\n"
           << "  \"version\": 3,\n"
           << "  \"arch\": \"qwen4_exp\",\n"
           << "  \"loop_config\": {\n"
           << "    \"core_start\": " << kCoreStart << ",\n"
           << "    \"core_end\": " << kCoreEnd << ",\n"
           << "    \"coda_lora_layers\": 0,\n"
           << "    \"lora_alpha\": 32.0,\n"
           << "    \"per_pass_conditioning\": true,\n"
           << "    \"mode\": \"gated_workspace\",\n"
           << "    \"t_max\": 3\n"
           << "  }\n"
           << "}\n";
    }

    ~LoopPerfFixture() {
        loop_adapter_free();
        std::error_code ec;
        std::filesystem::remove(ckpt_path, ec);
        std::filesystem::remove(json_path, ec);
    }

    bool ensure_mode(int mode, std::string& err) {
        if (loaded_mode == mode && loop_adapter().loaded()) return true;
        loop_adapter_free();
        if (mode == 1) setenv("STRATA_LOOP_BF16", "1", 1);
        else setenv("STRATA_LOOP_BF16", "0", 1);
        std::string summary;
        if (!loop_adapter_load(ckpt_path, 2, 0.25f, kNLayers, kNEmbd, kHc, summary, err)) {
            loaded_mode = -1;
            return false;
        }
        loaded_mode = mode;
        return true;
    }
};

static LoopPerfFixture& fixture() {
    static LoopPerfFixture f;
    return f;
}

static sycl::queue& perf_queue() {
    static sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
    return q;
}

static void BM_LoopWorkspaceEntry(benchmark::State& state) {
    const int T = (int)state.range(0);
    const int mode = (int)state.range(1);
    std::string err;
    if (!fixture().ensure_mode(mode, err)) {
        state.SkipWithError(err.c_str());
        return;
    }
    auto& q = perf_queue();
    float* d_a = sycl::malloc_device<float>((size_t)T * kHcDim, q);
    float* d_m = sycl::malloc_device<float>((size_t)T * kHcDim, q);
    float* d_o = sycl::malloc_device<float>((size_t)T * kHcDim, q);
    q.memset(d_a, 0x3c, (size_t)T * kHcDim * sizeof(float));
    q.memset(d_m, 0x3b, (size_t)T * kHcDim * sizeof(float));
    q.wait();

    for (int w = 0; w < 5; ++w) loop_workspace_entry(d_a, d_m, d_o, 0, T, &q);
    q.wait();

    // Down [128 x 20480] + Up [10240 x 128]
    const size_t w_elems = (size_t)kEntryRank * (2 * kHcDim + kHcDim);
    const size_t w_bytes = w_elems * (mode == 1 ? 2 : 4);
    const size_t act_bytes = (size_t)T * 3 * kHcDim * 4;
    const double flops = 2.0 * (double)T * (double)w_elems;

    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        loop_workspace_entry(d_a, d_m, d_o, 0, T, &q);
        q.wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    const double bytes = (double)(w_bytes + act_bytes);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * bytes / 1e9, benchmark::Counter::kIsRate);
    state.counters["TFLOP/s"] = benchmark::Counter((double)state.iterations() * flops / 1e12, benchmark::Counter::kIsRate);

    sycl::free(d_a, q);
    sycl::free(d_m, q);
    sycl::free(d_o, q);
}

static void BM_LoopCrossPassMixer(benchmark::State& state) {
    const int T = (int)state.range(0);
    const int mode = (int)state.range(1);
    std::string err;
    if (!fixture().ensure_mode(mode, err)) {
        state.SkipWithError(err.c_str());
        return;
    }
    auto& q = perf_queue();
    float* d_x = sycl::malloc_device<float>((size_t)T * kHcDim, q);
    float* d_m = sycl::malloc_device<float>((size_t)T * kHcDim, q);
    float* d_o = sycl::malloc_device<float>((size_t)T * kHcDim, q);
    q.memset(d_x, 0x3c, (size_t)T * kHcDim * sizeof(float));
    q.memset(d_m, 0x3b, (size_t)T * kHcDim * sizeof(float));
    q.wait();

    for (int w = 0; w < 5; ++w) loop_cross_pass_mixer(d_x, d_m, d_o, 0, 0, T, &q);
    q.wait();

    const size_t w_elems = (size_t)kMixerRank * (2 * kHcDim + kHcDim);
    const size_t w_bytes = w_elems * (mode == 1 ? 2 : 4);
    const size_t act_bytes = (size_t)T * 3 * kHcDim * 4;
    const double flops = 2.0 * (double)T * (double)w_elems;

    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        loop_cross_pass_mixer(d_x, d_m, d_o, 0, 0, T, &q);
        q.wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    const double bytes = (double)(w_bytes + act_bytes);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * bytes / 1e9, benchmark::Counter::kIsRate);
    state.counters["TFLOP/s"] = benchmark::Counter((double)state.iterations() * flops / 1e12, benchmark::Counter::kIsRate);

    sycl::free(d_x, q);
    sycl::free(d_m, q);
    sycl::free(d_o, q);
}

static void BM_LoopLoraAdd_QsaQ(benchmark::State& state) {
    const int T = (int)state.range(0);
    const int mode = (int)state.range(1);
    std::string err;
    if (!fixture().ensure_mode(mode, err)) {
        state.SkipWithError(err.c_str());
        return;
    }
    auto& q = perf_queue();
    constexpr int in_d = (int)kNEmbd, out_d = 8192;
    float* d_x = sycl::malloc_device<float>((size_t)T * in_d, q);
    float* d_y = sycl::malloc_device<float>((size_t)T * out_d, q);
    q.memset(d_x, 0x3c, (size_t)T * in_d * sizeof(float));
    q.memset(d_y, 0, (size_t)T * out_d * sizeof(float));
    q.wait();

    for (int w = 0; w < 5; ++w) loop_lora_add(d_x, in_d, d_y, out_d, 1, 16, LoopTarget::kQsaQ, T, &q);
    q.wait();

    const size_t w_elems = (size_t)kLoraRank * (in_d + out_d);
    const size_t w_bytes = w_elems * (mode == 1 ? 2 : 4);
    const size_t act_bytes = (size_t)T * (in_d + 2 * out_d) * 4;
    const double flops = 2.0 * (double)T * (double)w_elems;

    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        loop_lora_add(d_x, in_d, d_y, out_d, 1, 16, LoopTarget::kQsaQ, T, &q);
        q.wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    const double bytes = (double)(w_bytes + act_bytes);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * bytes / 1e9, benchmark::Counter::kIsRate);
    state.counters["TFLOP/s"] = benchmark::Counter((double)state.iterations() * flops / 1e12, benchmark::Counter::kIsRate);

    sycl::free(d_x, q);
    sycl::free(d_y, q);
}

static void BM_LoopLoraAddF16_GdnOut(benchmark::State& state) {
    const int T = (int)state.range(0);
    const int mode = (int)state.range(1);
    std::string err;
    if (!fixture().ensure_mode(mode, err)) {
        state.SkipWithError(err.c_str());
        return;
    }
    auto& q = perf_queue();
    constexpr int in_d = 4096, out_d = (int)kNEmbd;
    uint16_t* d_x = sycl::malloc_device<uint16_t>((size_t)T * in_d, q);
    float* d_y = sycl::malloc_device<float>((size_t)T * out_d, q);
    q.memset(d_x, 0x38, (size_t)T * in_d * sizeof(uint16_t));
    q.memset(d_y, 0, (size_t)T * out_d * sizeof(float));
    q.wait();

    for (int w = 0; w < 5; ++w) loop_lora_add_f16(d_x, in_d, d_y, out_d, 1, 16, LoopTarget::kGdnOut, T, &q);
    q.wait();

    const size_t w_elems = (size_t)kLoraRank * (in_d + out_d);
    const size_t w_bytes = w_elems * (mode == 1 ? 2 : 4);
    const size_t act_bytes = (size_t)T * (in_d * 2 + 2 * out_d * 4);
    const double flops = 2.0 * (double)T * (double)w_elems;

    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        loop_lora_add_f16(d_x, in_d, d_y, out_d, 1, 16, LoopTarget::kGdnOut, T, &q);
        q.wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    const double bytes = (double)(w_bytes + act_bytes);
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * bytes / 1e9, benchmark::Counter::kIsRate);
    state.counters["TFLOP/s"] = benchmark::Counter((double)state.iterations() * flops / 1e12, benchmark::Counter::kIsRate);

    sycl::free(d_x, q);
    sycl::free(d_y, q);
}

static void BM_LoopCdHidden(benchmark::State& state) {
    const int T = (int)state.range(0);
    std::string err;
    if (!fixture().ensure_mode(0, err)) {
        state.SkipWithError(err.c_str());
        return;
    }
    auto& q = perf_queue();
    float* d_cur = sycl::malloc_device<float>((size_t)T * kHcDim, q);
    float* d_ref = sycl::malloc_device<float>((size_t)T * kHcDim, q);
    float* d_out = sycl::malloc_device<float>((size_t)T * kHcDim, q);
    q.memset(d_cur, 0x3c, (size_t)T * kHcDim * sizeof(float));
    q.memset(d_ref, 0x3b, (size_t)T * kHcDim * sizeof(float));
    q.wait();

    for (int w = 0; w < 5; ++w) loop_cd_hidden(d_cur, d_ref, d_out, 0.25f, T, &q);
    q.wait();

    const double bytes = (double)((size_t)T * 3 * kHcDim * sizeof(float));
    for (auto _ : state) {
        auto t0 = std::chrono::steady_clock::now();
        loop_cd_hidden(d_cur, d_ref, d_out, 0.25f, T, &q);
        q.wait();
        auto t1 = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }
    state.counters["GB/s"] = benchmark::Counter((double)state.iterations() * bytes / 1e9, benchmark::Counter::kIsRate);

    sycl::free(d_cur, q);
    sycl::free(d_ref, q);
    sycl::free(d_out, q);
}

// Args: {T (tokens), mode (0=FP32, 1=BF16-XMX)}
BENCHMARK(BM_LoopWorkspaceEntry)
    ->Args({1, 0})->Args({1, 1})
    ->Args({16, 0})->Args({16, 1})
    ->Args({64, 0})->Args({64, 1})
    ->Args({256, 0})->Args({256, 1})
    ->UseManualTime()->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_LoopCrossPassMixer)
    ->Args({1, 0})->Args({1, 1})
    ->Args({16, 0})->Args({16, 1})
    ->Args({64, 0})->Args({64, 1})
    ->Args({256, 0})->Args({256, 1})
    ->UseManualTime()->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_LoopLoraAdd_QsaQ)
    ->Args({1, 0})->Args({1, 1})
    ->Args({16, 0})->Args({16, 1})
    ->Args({64, 0})->Args({64, 1})
    ->Args({256, 0})->Args({256, 1})
    ->UseManualTime()->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_LoopLoraAddF16_GdnOut)
    ->Args({1, 0})->Args({1, 1})
    ->Args({16, 0})->Args({16, 1})
    ->Args({64, 0})->Args({64, 1})
    ->Args({256, 0})->Args({256, 1})
    ->UseManualTime()->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_LoopCdHidden)
    ->Arg(1)->Arg(16)->Arg(64)->Arg(256)
    ->UseManualTime()->Unit(benchmark::kMicrosecond);

}  // namespace

int main(int argc, char** argv) {
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    const auto dev = perf_queue().get_device();
    benchmark::AddCustomContext("sycl_device", dev.get_info<sycl::info::device::name>());
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
