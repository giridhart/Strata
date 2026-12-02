// src/kernels/sycl/loop_adapter_parity.cpp - Comprehensive Xe2/SYCL unit & numerical parity tests
// for Looped-Qwen3.8-Flash-Next (loop_adapter, SessionState slot isolation, and all SYCL kernels).
#include <sycl/sycl.hpp>

#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/loop_adapter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace strata::kernels;

struct ScopedEnvVar {
    std::string name;
    bool had_prev = false;
    std::string prev;
    ScopedEnvVar(const char* n, const char* val) : name(n) {
        if (const char* cur = std::getenv(n)) {
            had_prev = true;
            prev = cur;
        }
        if (val)
            setenv(n, val, 1);
        else
            unsetenv(n);
    }
    ~ScopedEnvVar() {
        if (had_prev)
            setenv(name.c_str(), prev.c_str(), 1);
        else
            unsetenv(name.c_str());
    }
};

struct TestTensor {
    std::string dtype;  // "F32", "BF16", "F16"
    std::vector<int64_t> shape;
    std::vector<float> f32;
};

float det_val(uint64_t seed) {
    // SplitMix64 -> [-0.5, 0.5]
    seed += 0x9e3779b97f4a7c15ull;
    seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ull;
    seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebull;
    seed = seed ^ (seed >> 31);
    return ((float)(seed & 0xFFFFFFu) / (float)0x1000000u) - 0.5f;
}

std::vector<float> make_vec(size_t n, uint64_t seed, float scale = 0.25f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = det_val(seed + i * 1315423911ull) * scale;
    return v;
}

bool write_safetensors(const std::string& path, const std::map<std::string, TestTensor>& tensors) {
    std::vector<uint8_t> blob;
    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    for (const auto& [name, t] : tensors) {
        if (!first) hdr << ",";
        first = false;
        const size_t off0 = blob.size();
        if (t.dtype == "F32") {
            const size_t nb = t.f32.size() * 4;
            blob.resize(off0 + nb);
            std::memcpy(blob.data() + off0, t.f32.data(), nb);
        } else if (t.dtype == "BF16") {
            const size_t nb = t.f32.size() * 2;
            blob.resize(off0 + nb);
            auto* dst = reinterpret_cast<uint16_t*>(blob.data() + off0);
            for (size_t i = 0; i < t.f32.size(); ++i) dst[i] = bf16_from_f32(t.f32[i]);
        } else if (t.dtype == "F16") {
            const size_t nb = t.f32.size() * 2;
            blob.resize(off0 + nb);
            auto* dst = reinterpret_cast<uint16_t*>(blob.data() + off0);
            for (size_t i = 0; i < t.f32.size(); ++i) dst[i] = f16_from_f32(t.f32[i]);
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
    std::string hstr = hdr.str();
    const uint64_t hlen = hstr.size();
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hstr.data(), (std::streamsize)hlen);
    f.write(reinterpret_cast<const char*>(blob.data()), (std::streamsize)blob.size());
    return (bool)f;
}

bool check_close(const char* label, const std::vector<float>& got, const std::vector<float>& ref, float atol,
                 float rtol) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL [%s]: size mismatch got=%zu ref=%zu\n", label, got.size(), ref.size());
        return false;
    }
    float max_abs = 0.0f, max_rel = 0.0f;
    size_t worst_i = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::fprintf(stderr, "FAIL [%s]: non-finite output at idx=%zu (%f)\n", label, i, got[i]);
            return false;
        }
        const float diff = std::fabs(got[i] - ref[i]);
        const float denom = std::max(std::fabs(ref[i]), 1e-6f);
        const float rel = diff / denom;
        if (diff > max_abs) {
            max_abs = diff;
            worst_i = i;
        }
        if (rel > max_rel) max_rel = rel;
        if (diff > atol + rtol * std::fabs(ref[i])) {
            std::fprintf(stderr, "FAIL [%s]: idx=%zu got=%.7f ref=%.7f abs=%.3e rel=%.3e\n", label, i, got[i], ref[i],
                         diff, rel);
            return false;
        }
    }
    std::printf("  PASS [%-42s] max_abs=%.2e max_rel=%.2e (n=%zu)\n", label, max_abs, max_rel, got.size());
    (void)worst_i;
    return true;
}

// CPU FP64 reference implementations
void cpu_grouped_rmsnorm(const float* x, const float* w, float* out, float* rms_out, int n_tok, int hc, int n_embd) {
    for (int t = 0; t < n_tok; ++t) {
        for (int c = 0; c < hc; ++c) {
            double s2 = 0.0;
            const size_t base = ((size_t)t * hc + c) * n_embd;
            for (int i = 0; i < n_embd; ++i) s2 += (double)x[base + i] * (double)x[base + i];
            const double ms = s2 / (double)n_embd + 1e-6;
            const double inv = 1.0 / std::sqrt(ms);
            if (rms_out) rms_out[(size_t)t * hc + c] = (float)std::sqrt(ms);
            for (int i = 0; i < n_embd; ++i) out[base + i] = (float)((double)x[base + i] * inv * (double)w[(size_t)c * n_embd + i]);
        }
    }
}

void cpu_workspace_entry(const std::vector<float>& anchor, const std::vector<float>& m_prev,
                         const std::vector<float>& norm_s_w, const std::vector<float>& norm_a_w,
                         const std::vector<float>& entry_a, const std::vector<float>& entry_b,
                         const std::vector<float>& gs_eff, const std::vector<float>& gm_eff, int n_tok, int hc,
                         int n_embd, int rank, std::vector<float>& out) {
    const int hc_dim = hc * n_embd;
    std::vector<float> ns((size_t)n_tok * hc_dim), na((size_t)n_tok * hc_dim), rms_a((size_t)n_tok * hc);
    cpu_grouped_rmsnorm(m_prev.data(), norm_s_w.data(), ns.data(), nullptr, n_tok, hc, n_embd);
    cpu_grouped_rmsnorm(anchor.data(), norm_a_w.data(), na.data(), rms_a.data(), n_tok, hc, n_embd);
    out.resize((size_t)n_tok * hc_dim);
    for (int t = 0; t < n_tok; ++t) {
        std::vector<double> tmp(rank, 0.0);
        for (int r = 0; r < rank; ++r) {
            double acc = 0.0;
            for (int k = 0; k < hc_dim; ++k) {
                acc += (double)ns[(size_t)t * hc_dim + k] * (double)entry_a[(size_t)r * (2 * hc_dim) + k];
                acc += (double)na[(size_t)t * hc_dim + k] * (double)entry_a[(size_t)r * (2 * hc_dim) + hc_dim + k];
            }
            tmp[r] = acc;
        }
        for (int j = 0; j < hc_dim; ++j) {
            double delta = 0.0;
            for (int r = 0; r < rank; ++r) delta += tmp[r] * (double)entry_b[(size_t)j * rank + r];
            const int c = j / n_embd;
            const size_t idx = (size_t)t * hc_dim + j;
            const double a = anchor[idx];
            const double s_hat = (double)ns[idx] * (double)rms_a[(size_t)t * hc + c];
            out[idx] = (float)(a + (double)gs_eff[j] * (s_hat - a) + (double)gm_eff[j] * delta);
        }
    }
}

void cpu_cross_pass_mixer(const std::vector<float>& x, const std::vector<float>& m_prev,
                          const std::vector<float>& norm_w, const std::vector<float>& mix_a,
                          const std::vector<float>& mix_b, const std::vector<float>& g_eff,
                          const std::vector<float>& dk_eff, int n_tok, int hc, int n_embd, int rank,
                          std::vector<float>& out) {
    const int hc_dim = hc * n_embd;
    std::vector<float> ns((size_t)n_tok * hc_dim);
    cpu_grouped_rmsnorm(m_prev.data(), norm_w.data(), ns.data(), nullptr, n_tok, hc, n_embd);
    out.resize((size_t)n_tok * hc_dim);
    for (int t = 0; t < n_tok; ++t) {
        std::vector<double> tmp(rank, 0.0);
        for (int r = 0; r < rank; ++r) {
            double acc = 0.0;
            for (int k = 0; k < hc_dim; ++k) acc += (double)ns[(size_t)t * hc_dim + k] * (double)mix_a[(size_t)r * hc_dim + k];
            tmp[r] = acc;
        }
        for (int j = 0; j < hc_dim; ++j) {
            double delta = 0.0;
            for (int r = 0; r < rank; ++r) delta += tmp[r] * (double)mix_b[(size_t)j * rank + r];
            const size_t idx = (size_t)t * hc_dim + j;
            const double xv = x[idx];
            out[idx] = (float)(xv + (double)dk_eff[j] * xv + (double)g_eff[j] * delta);
        }
    }
}

void cpu_lora_add(const std::vector<float>& x, int x_ld, std::vector<float>& y, int y_ld,
                  const std::vector<float>& a, const std::vector<float>& b_eff, int n_tok, int in_dim, int out_dim,
                  int rank) {
    for (int t = 0; t < n_tok; ++t) {
        std::vector<double> tmp(rank, 0.0);
        for (int r = 0; r < rank; ++r) {
            double acc = 0.0;
            for (int k = 0; k < in_dim; ++k) acc += (double)x[(size_t)t * x_ld + k] * (double)a[(size_t)r * in_dim + k];
            tmp[r] = acc;
        }
        for (int o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int r = 0; r < rank; ++r) acc += tmp[r] * (double)b_eff[(size_t)o * rank + r];
            y[(size_t)t * y_ld + o] = (float)((double)y[(size_t)t * y_ld + o] + acc);
        }
    }
}

strata::core::ModelGeometry qwen38_geometry() {
    strata::core::ModelGeometry g;
    g.n_layers = 48;
    g.n_embd = 2560;
    g.hc = 4;
    g.hc_lr = 320;
    g.qsa_interval = 4;
    g.ssm_state_size = 128;
    g.ssm_v_heads = 48;
    g.ssm_k_heads = 16;
    g.ssm_conv_channels = 10240;
    g.ssm_value_dim = 6144;
    g.ssm_d_conv = 4;
    g.n_head = 24;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.n_expert = 512;
    g.n_ff = 640;
    return g;
}

bool test_synthetic_end_to_end(sycl::queue& q) {
    std::printf("\n=== Test 1: Synthetic checkpoint loader, schedule, T=1 pass-through & all SYCL kernels ===\n");
    const std::string dir = "/tmp/strata_loop_parity_test";
    std::filesystem::create_directories(dir);
    const std::string ckpt = dir + "/syn.safetensors";
    const std::string meta = dir + "/syn.json";

    constexpr int64_t n_layers = 8;
    constexpr int core_start = 2, core_end = 6, coda_layers = 2;
    constexpr int64_t n_embd = 64, hc = 4, hc_dim = n_embd * hc;
    constexpr int entry_rank = 32, mixer_rank = 24, lora_rank = 16;
    constexpr float lora_alpha = 32.0f;
    constexpr int n_slots = 4;

    // Write nested loop_config JSON (matching ckpt_final.json structure)
    {
        std::ofstream jf(meta);
        jf << "{\n"
           << "  \"version\": 3,\n"
           << "  \"arch\": \"qwen4_exp\",\n"
           << "  \"loop_config\": {\n"
           << "    \"core_start\": " << core_start << ",\n"
           << "    \"core_end\": " << core_end << ",\n"
           << "    \"coda_lora_layers\": " << coda_layers << ",\n"
           << "    \"lora_alpha\": " << lora_alpha << ",\n"
           << "    \"per_pass_conditioning\": true,\n"
           << "    \"mode\": \"gated_workspace\",\n"
           << "    \"t_max\": null\n"
           << "  }\n"
           << "}\n";
    }

    std::map<std::string, TestTensor> tensors;
    uint64_t seed = 1001;
    auto add = [&](const std::string& name, const std::string& dt, std::vector<int64_t> sh, float sc = 0.25f) {
        size_t n = 1;
        for (int64_t d : sh) n *= (size_t)d;
        tensors[name] = TestTensor{dt, std::move(sh), make_vec(n, seed, sc)};
        seed += 9973;
    };

    // Mix F32, BF16, F16 in synthetic checkpoint to test all three safetensors decoders
    add("workspace_entry.norm_s.weight", "F32", {hc_dim}, 1.0f);
    add("workspace_entry.norm_a.weight", "F32", {hc_dim}, 1.0f);
    add("workspace_entry.entry_a", "F32", {entry_rank, 2 * hc_dim});
    add("workspace_entry.entry_b", "F32", {hc_dim, entry_rank});
    add("workspace_entry.g_state_base", "F32", {hc_dim}, 0.5f);
    add("workspace_entry.g_state_pass", "F32", {n_slots, hc_dim}, 0.1f);
    add("workspace_entry.g_state_rem", "F32", {n_slots, hc_dim}, 0.1f);
    add("workspace_entry.g_mix_base", "F32", {hc_dim}, 0.5f);
    add("workspace_entry.g_mix_pass", "F32", {n_slots, hc_dim}, 0.1f);
    add("workspace_entry.g_mix_rem", "F32", {n_slots, hc_dim}, 0.1f);

    for (int i = 0; i < core_end - core_start; ++i) {
        const std::string mp = "core_steps." + std::to_string(i) + ".mixer.";
        add(mp + "norm.weight", "F32", {hc_dim}, 1.0f);
        add(mp + "mix_a", "F32", {mixer_rank, hc_dim});
        add(mp + "mix_b", "F32", {hc_dim, mixer_rank});
        add(mp + "gamma", "F32", {hc_dim}, 0.5f);
        add(mp + "gamma_pass", "F32", {n_slots, hc_dim}, 0.1f);
        add(mp + "gamma_rem", "F32", {n_slots, hc_dim}, 0.1f);
        add(mp + "delta_kappa", "F32", {hc_dim}, 0.2f);
        add(mp + "dkappa_pass", "F32", {n_slots, hc_dim}, 0.05f);
        add(mp + "dkappa_rem", "F32", {n_slots, hc_dim}, 0.05f);

        const std::string lp = "core_steps." + std::to_string(i) + ".layer.";
        const std::string dt = (i == 0) ? "F32" : ((i == 1) ? "BF16" : "F16");
        add(lp + "linear_attn.in_proj_qkv.lora_a", dt, {lora_rank, n_embd});
        add(lp + "linear_attn.in_proj_qkv.lora_b", dt, {128, lora_rank});
        add(lp + "linear_attn.in_proj_qkv.pass_delta", "F32", {n_slots, lora_rank}, 0.2f);
        add(lp + "linear_attn.in_proj_qkv.rem_delta", "F32", {n_slots, lora_rank}, 0.2f);
        add(lp + "mlp.gate.lora_a", "F32", {lora_rank, n_embd});
        add(lp + "mlp.gate.lora_b", "F32", {48, lora_rank});
        add(lp + "mlp.gate.pass_delta", "F32", {n_slots, lora_rank}, 0.2f);
        add(lp + "mlp.gate.rem_delta", "F32", {n_slots, lora_rank}, 0.2f);
        add(lp + "mlp.shared_expert.down_proj.lora_a", "F32", {lora_rank, 96});
        add(lp + "mlp.shared_expert.down_proj.lora_b", "F32", {n_embd, lora_rank});
        add(lp + "mlp.shared_expert.down_proj.pass_delta", "F32", {n_slots, lora_rank}, 0.2f);
        add(lp + "mlp.shared_expert.down_proj.rem_delta", "F32", {n_slots, lora_rank}, 0.2f);
    }
    for (int j = 0; j < coda_layers; ++j) {
        const std::string cp = "coda." + std::to_string(j) + ".";
        add(cp + "mlp.gate.lora_a", "F32", {lora_rank, n_embd});
        add(cp + "mlp.gate.lora_b", "F32", {48, lora_rank});
    }

    if (!write_safetensors(ckpt, tensors)) {
        std::fprintf(stderr, "FAIL: could not write synthetic safetensors\n");
        return false;
    }

    // 1A: T=1 pass-through must validate header, allocate 0 VRAM, 0 extra slots, stock schedule
    std::string sum, err;
    if (!loop_adapter_load(ckpt, 1, 0.0f, n_layers, n_embd, hc, sum, err)) {
        std::fprintf(stderr, "FAIL: T=1 load failed: %s\n", err.c_str());
        return false;
    }
    if (loop_adapter().loaded() || loop_adapter().vram_bytes != 0 ||
        loop_extra_gdn_slots(0, n_layers, 4) != 0 || loop_extra_qsa_slots(0, n_layers, 4) != 0) {
        std::fprintf(stderr, "FAIL: T=1 must allocate 0 VRAM and 0 extra slots\n");
        return false;
    }
    const auto sched_t1 = build_loop_schedule(n_layers, 4, 0, n_layers);
    if ((int64_t)sched_t1.size() != n_layers) {
        std::fprintf(stderr, "FAIL: T=1 schedule length %zu != %lld\n", sched_t1.size(), (long long)n_layers);
        return false;
    }
    std::printf("  PASS [T=1 pass-through: %s]\n", sum.c_str());

    // 1B: Load T=2
    if (!loop_adapter_load(ckpt, 2, 0.15f, n_layers, n_embd, hc, sum, err)) {
        std::fprintf(stderr, "FAIL: T=2 load failed: %s\n", err.c_str());
        return false;
    }
    std::printf("  PASS [T=2 load: %s]\n", sum.c_str());
    if (!loop_adapter().loaded() || loop_adapter().core_start != core_start || loop_adapter().core_end != core_end ||
        loop_adapter().coda_lora_layers != coda_layers) {
        std::fprintf(stderr, "FAIL: nested loop_config JSON fields were not parsed\n");
        return false;
    }

    // Verify schedule & disjoint slots for T=2
    const auto sched = build_loop_schedule(n_layers, 4, 0, n_layers);
    if (sched.size() != (size_t)(n_layers + (core_end - core_start))) {
        std::fprintf(stderr, "FAIL: T=2 schedule size=%zu expected=%d\n", sched.size(),
                     (int)(n_layers + (core_end - core_start)));
        return false;
    }
    if (!sched[1].save_anchor_after || !sched[5].save_mprev_after || !sched[6].run_workspace_entry ||
        !sched[6].run_cross_pass_mixer || !sched[9].save_mprev_after) {
        std::fprintf(stderr, "FAIL: schedule checkpoint/mixer flags mismatch\n");
        return false;
    }
    // Pass 1 GDN/QSA slots must never alias pass 0 slots
    if (sched[6].gdn_slot < 6 || sched[7].qsa_slot < 2) {
        std::fprintf(stderr, "FAIL: pass 1 state slots alias pass 0 (gdn=%lld qsa=%lld)\n",
                     (long long)sched[6].gdn_slot, (long long)sched[7].qsa_slot);
        return false;
    }

    // Prepare folded host references for T=2 (p=1 -> p_idx=0, rem_idx=0)
    auto gs_eff = tensors["workspace_entry.g_state_base"].f32;
    auto gm_eff = tensors["workspace_entry.g_mix_base"].f32;
    for (int j = 0; j < hc_dim; ++j) {
        gs_eff[j] = std::tanh(gs_eff[j] + tensors["workspace_entry.g_state_pass"].f32[j] +
                              tensors["workspace_entry.g_state_rem"].f32[j]);
        gm_eff[j] += tensors["workspace_entry.g_mix_pass"].f32[j] + tensors["workspace_entry.g_mix_rem"].f32[j];
    }

    auto mx_g = tensors["core_steps.0.mixer.gamma"].f32;
    auto mx_dk = tensors["core_steps.0.mixer.delta_kappa"].f32;
    for (int j = 0; j < hc_dim; ++j) {
        mx_g[j] += tensors["core_steps.0.mixer.gamma_pass"].f32[j] + tensors["core_steps.0.mixer.gamma_rem"].f32[j];
        mx_dk[j] += tensors["core_steps.0.mixer.dkappa_pass"].f32[j] + tensors["core_steps.0.mixer.dkappa_rem"].f32[j];
    }

    // Test across BOTH small-batch (1, 3) and tiled-GEMM (8, 19, 260) token counts!
    for (int n_tok : {1, 3, 8, 19, 260}) {
        const auto h_anchor = make_vec((size_t)n_tok * hc_dim, 5000 + n_tok, 1.0f);
        const auto h_mprev = make_vec((size_t)n_tok * hc_dim, 6000 + n_tok, 1.0f);
        const auto h_x = make_vec((size_t)n_tok * hc_dim, 7000 + n_tok, 1.0f);

        float* d_a = sycl::malloc_device<float>(h_anchor.size(), q);
        float* d_m = sycl::malloc_device<float>(h_mprev.size(), q);
        float* d_x = sycl::malloc_device<float>(h_x.size(), q);
        float* d_o = sycl::malloc_device<float>(h_anchor.size(), q);
        q.memcpy(d_a, h_anchor.data(), h_anchor.size() * 4);
        q.memcpy(d_m, h_mprev.data(), h_mprev.size() * 4);
        q.memcpy(d_x, h_x.data(), h_x.size() * 4).wait();

        // WorkspaceEntry (separate output + in-place alias test)
        std::vector<float> ref_ws, got_ws(h_anchor.size());
        cpu_workspace_entry(h_anchor, h_mprev, tensors["workspace_entry.norm_s.weight"].f32,
                            tensors["workspace_entry.norm_a.weight"].f32, tensors["workspace_entry.entry_a"].f32,
                            tensors["workspace_entry.entry_b"].f32, gs_eff, gm_eff, n_tok, hc, n_embd, entry_rank,
                            ref_ws);
        loop_workspace_entry(d_a, d_m, d_o, 0, n_tok, &q);
        q.memcpy(got_ws.data(), d_o, got_ws.size() * 4).wait();
        if (!check_close(("workspace_entry n_tok=" + std::to_string(n_tok)).c_str(), got_ws, ref_ws, 2e-5f, 2e-5f))
            return false;

        // In-place alias: R_out == m_prev
        loop_workspace_entry(d_a, d_m, d_m, 0, n_tok, &q);
        q.memcpy(got_ws.data(), d_m, got_ws.size() * 4).wait();
        if (!check_close(("workspace_entry_inplace n_tok=" + std::to_string(n_tok)).c_str(), got_ws, ref_ws, 2e-5f,
                         2e-5f))
            return false;
        q.memcpy(d_m, h_mprev.data(), h_mprev.size() * 4).wait();

        // CrossPassMixer (in-place R_out == x)
        std::vector<float> ref_mx, got_mx(h_x.size());
        cpu_cross_pass_mixer(h_x, h_mprev, tensors["core_steps.0.mixer.norm.weight"].f32,
                             tensors["core_steps.0.mixer.mix_a"].f32, tensors["core_steps.0.mixer.mix_b"].f32, mx_g,
                             mx_dk, n_tok, hc, n_embd, mixer_rank, ref_mx);
        loop_cross_pass_mixer(d_x, d_m, d_x, 0, 0, n_tok, &q);
        q.memcpy(got_mx.data(), d_x, got_mx.size() * 4).wait();
        if (!check_close(("cross_pass_mixer n_tok=" + std::to_string(n_tok)).c_str(), got_mx, ref_mx, 2e-5f, 2e-5f))
            return false;

        // LoopCD-Hidden (omega = 0.15)
        std::vector<float> ref_cd(h_x.size()), got_cd(h_x.size());
        for (int t = 0; t < n_tok; ++t) {
            for (int c = 0; c < hc; ++c) {
                double sc = 0.0, sb = 0.0;
                const size_t base = ((size_t)t * hc + c) * n_embd;
                for (int i = 0; i < n_embd; ++i) {
                    const double cv = h_anchor[base + i];
                    const double bv = cv + 0.15 * (cv - (double)h_mprev[base + i]);
                    sc += cv * cv;
                    sb += bv * bv;
                }
                const double scale = std::sqrt(sc / n_embd + 1e-6) / std::sqrt(sb / n_embd + 1e-6);
                for (int i = 0; i < n_embd; ++i) {
                    const double cv = h_anchor[base + i];
                    ref_cd[base + i] = (float)((cv + 0.15 * (cv - (double)h_mprev[base + i])) * scale);
                }
            }
        }
        loop_cd_hidden(d_a, d_m, d_o, 0.15f, n_tok, &q);
        q.memcpy(got_cd.data(), d_o, got_cd.size() * 4).wait();
        if (!check_close(("loop_cd_hidden n_tok=" + std::to_string(n_tok)).c_str(), got_cd, ref_cd, 2e-5f, 2e-5f))
            return false;

        // LoRA add FP32 with padded strides (x_ld > in_dim, y_ld > out_dim) to verify bounds safety!
        const int x_ld = (int)n_embd + 13;
        const int y_ld = 128 + 11;
        const auto h_lx = make_vec((size_t)n_tok * x_ld, 8000 + n_tok, 1.0f);
        auto h_ly_ref = make_vec((size_t)n_tok * y_ld, 9000 + n_tok, 1.0f);
        std::vector<float> h_ly_got = h_ly_ref;

        // Fold b_eff for core_steps.0 (layer = 2, pass = 1, kGdnQkv)
        const auto& ta = tensors["core_steps.0.layer.linear_attn.in_proj_qkv.lora_a"].f32;
        const auto& tb = tensors["core_steps.0.layer.linear_attn.in_proj_qkv.lora_b"].f32;
        const auto& pd = tensors["core_steps.0.layer.linear_attn.in_proj_qkv.pass_delta"].f32;
        const auto& rd = tensors["core_steps.0.layer.linear_attn.in_proj_qkv.rem_delta"].f32;
        std::vector<float> b_eff(128 * lora_rank);
        const float sc = lora_alpha / (float)lora_rank;
        for (int o = 0; o < 128; ++o)
            for (int r = 0; r < lora_rank; ++r) b_eff[o * lora_rank + r] = tb[o * lora_rank + r] * (1.0f + pd[r] + rd[r]) * sc;
        cpu_lora_add(h_lx, x_ld, h_ly_ref, y_ld, ta, b_eff, n_tok, (int)n_embd, 128, lora_rank);

        float* d_lx = sycl::malloc_device<float>(h_lx.size(), q);
        float* d_ly = sycl::malloc_device<float>(h_ly_got.size(), q);
        q.memcpy(d_lx, h_lx.data(), h_lx.size() * 4);
        q.memcpy(d_ly, h_ly_got.data(), h_ly_got.size() * 4).wait();
        loop_lora_add(d_lx, x_ld, d_ly, y_ld, 1, 2, LoopTarget::kGdnQkv, n_tok, &q);
        q.memcpy(h_ly_got.data(), d_ly, h_ly_got.size() * 4).wait();
        if (!check_close(("lora_add_f32_strided n_tok=" + std::to_string(n_tok)).c_str(), h_ly_got, h_ly_ref, 2e-5f,
                         2e-5f))
            return false;

        // LoRA add FP16 (shared_expert down_proj: in_dim=96, out_dim=64, padded strides)
        const int f16_x_ld = 96 + 7;
        const int f16_y_ld = (int)n_embd + 5;
        const auto h_fx_f32 = make_vec((size_t)n_tok * f16_x_ld, 10000 + n_tok, 1.0f);
        std::vector<uint16_t> h_fx_u16(h_fx_f32.size());
        std::vector<float> h_fx_round(h_fx_f32.size());
        for (size_t i = 0; i < h_fx_f32.size(); ++i) {
            h_fx_u16[i] = f16_from_f32(h_fx_f32[i]);
            h_fx_round[i] = f32_from_f16(h_fx_u16[i]);
        }
        auto h_fy_ref = make_vec((size_t)n_tok * f16_y_ld, 11000 + n_tok, 1.0f);
        std::vector<float> h_fy_got = h_fy_ref;
        const auto& sa = tensors["core_steps.0.layer.mlp.shared_expert.down_proj.lora_a"].f32;
        const auto& sb = tensors["core_steps.0.layer.mlp.shared_expert.down_proj.lora_b"].f32;
        const auto& spd = tensors["core_steps.0.layer.mlp.shared_expert.down_proj.pass_delta"].f32;
        const auto& srd = tensors["core_steps.0.layer.mlp.shared_expert.down_proj.rem_delta"].f32;
        std::vector<float> sb_eff(n_embd * lora_rank);
        for (int o = 0; o < n_embd; ++o)
            for (int r = 0; r < lora_rank; ++r)
                sb_eff[o * lora_rank + r] = sb[o * lora_rank + r] * (1.0f + spd[r] + srd[r]) * sc;
        cpu_lora_add(h_fx_round, f16_x_ld, h_fy_ref, f16_y_ld, sa, sb_eff, n_tok, 96, (int)n_embd, lora_rank);

        uint16_t* d_fx = sycl::malloc_device<uint16_t>(h_fx_u16.size(), q);
        float* d_fy = sycl::malloc_device<float>(h_fy_got.size(), q);
        q.memcpy(d_fx, h_fx_u16.data(), h_fx_u16.size() * 2);
        q.memcpy(d_fy, h_fy_got.data(), h_fy_got.size() * 4).wait();
        loop_lora_add_f16(d_fx, f16_x_ld, d_fy, f16_y_ld, 1, 2, LoopTarget::kShDown, n_tok, &q);
        q.memcpy(h_fy_got.data(), d_fy, h_fy_got.size() * 4).wait();
        if (!check_close(("lora_add_f16_strided n_tok=" + std::to_string(n_tok)).c_str(), h_fy_got, h_fy_ref, 2e-5f,
                         2e-5f))
            return false;

        // Coda LoRA (layer 6, pass 0, kMoeGate: out_dim=48, non-multiple of 32!)
        auto h_cy_ref = make_vec((size_t)n_tok * 48, 12000 + n_tok, 1.0f);
        std::vector<float> h_cy_got = h_cy_ref;
        const auto& ca = tensors["coda.0.mlp.gate.lora_a"].f32;
        const auto& cb = tensors["coda.0.mlp.gate.lora_b"].f32;
        std::vector<float> cb_eff(48 * lora_rank);
        for (size_t i = 0; i < cb_eff.size(); ++i) cb_eff[i] = cb[i] * sc;
        cpu_lora_add(h_lx, x_ld, h_cy_ref, 48, ca, cb_eff, n_tok, (int)n_embd, 48, lora_rank);
        float* d_cy = sycl::malloc_device<float>(h_cy_got.size(), q);
        q.memcpy(d_cy, h_cy_got.data(), h_cy_got.size() * 4).wait();
        loop_lora_add(d_lx, x_ld, d_cy, 48, 0, 6, LoopTarget::kMoeGate, n_tok, &q);
        q.memcpy(h_cy_got.data(), d_cy, h_cy_got.size() * 4).wait();
        if (!check_close(("coda_lora_out48 n_tok=" + std::to_string(n_tok)).c_str(), h_cy_got, h_cy_ref, 2e-5f, 2e-5f))
            return false;

        sycl::free(d_a, q);
        sycl::free(d_m, q);
        sycl::free(d_x, q);
        sycl::free(d_o, q);
        sycl::free(d_lx, q);
        sycl::free(d_ly, q);
        sycl::free(d_fx, q);
        sycl::free(d_fy, q);
        sycl::free(d_cy, q);
    }

    // Test GDN a/b epilogue (including large > 20.0f softplus threshold and negative values)
    {
        const int hv = 48, n_tok = 17;
        auto h_alpha = make_vec(n_tok * hv, 13001, 4.0f);
        auto h_beta = make_vec(n_tok * hv, 13002, 4.0f);
        auto h_dt = make_vec(hv, 13003, 2.0f);
        auto h_sa = make_vec(hv, 13004, 1.0f);
        h_alpha[0] = 25.0f;  // exercise linear branch a > 20
        h_alpha[1] = -25.0f;
        std::vector<float> ref_g(n_tok * hv), ref_b(n_tok * hv), got_g(n_tok * hv), got_b(n_tok * hv);
        for (int i = 0; i < n_tok * hv; ++i) {
            const int h = i % hv;
            const double a = (double)h_alpha[i] + (double)h_dt[h];
            const double sp = (a > 20.0) ? a : std::log1p(std::exp(a));
            ref_g[i] = (float)(sp * (double)h_sa[h]);
            ref_b[i] = (float)(1.0 / (1.0 + std::exp(-(double)h_beta[i])));
        }
        float* d_al = sycl::malloc_device<float>(h_alpha.size(), q);
        float* d_be = sycl::malloc_device<float>(h_beta.size(), q);
        float* d_dt = sycl::malloc_device<float>(hv, q);
        float* d_sa = sycl::malloc_device<float>(hv, q);
        float* d_go = sycl::malloc_device<float>(n_tok * hv, q);
        float* d_bo = sycl::malloc_device<float>(n_tok * hv, q);
        q.memcpy(d_al, h_alpha.data(), h_alpha.size() * 4);
        q.memcpy(d_be, h_beta.data(), h_beta.size() * 4);
        q.memcpy(d_dt, h_dt.data(), hv * 4);
        q.memcpy(d_sa, h_sa.data(), hv * 4).wait();
        loop_gdn_ab_epilogue(d_al, d_be, d_dt, d_sa, d_go, d_bo, hv, n_tok, &q);
        q.memcpy(got_g.data(), d_go, got_g.size() * 4);
        q.memcpy(got_b.data(), d_bo, got_b.size() * 4).wait();
        if (!check_close("gdn_ab_epilogue gate", got_g, ref_g, 1e-5f, 1e-5f)) return false;
        if (!check_close("gdn_ab_epilogue beta", got_b, ref_b, 1e-5f, 1e-5f)) return false;
        sycl::free(d_al, q);
        sycl::free(d_be, q);
        sycl::free(d_dt, q);
        sycl::free(d_sa, q);
        sycl::free(d_go, q);
        sycl::free(d_bo, q);
    }

    // Verify needs_m0() gating: cd_omega=0.15 with cd_ref=="pass0" -> true; cd_omega==0 -> false
    if (!loop_adapter().needs_m0()) {
        std::fprintf(stderr, "FAIL: needs_m0() should be true when cd_omega=0.15 and cd_ref=pass0\n");
        return false;
    }
    if (!loop_adapter_load(ckpt, 2, 0.0f, n_layers, n_embd, hc, sum, err) || loop_adapter().needs_m0()) {
        std::fprintf(stderr, "FAIL: needs_m0() should be false when cd_omega == 0\n");
        return false;
    }

    // Synthetic BF16 mode parity check (n_tok in {1, 8, 19, 260}, both aligned and strided outputs)
    {
        ScopedEnvVar bf16_env("STRATA_LOOP_BF16", "1");
        if (!loop_adapter_load(ckpt, 2, 0.0f, n_layers, n_embd, hc, sum, err)) {
            std::fprintf(stderr, "FAIL: synthetic BF16 load failed: %s\n", err.c_str());
            return false;
        }
        if (!loop_adapter().bf16_mode) {
            std::fprintf(stderr, "FAIL: expected bf16_mode=true when STRATA_LOOP_BF16=1\n");
            return false;
        }
        std::printf("  PASS [synthetic BF16 load: %s]\n", sum.c_str());
        for (int n_tok : {1, 8, 19, 260}) {
            const auto h_anchor = make_vec((size_t)n_tok * hc_dim, 5000 + n_tok, 1.0f);
            const auto h_mprev = make_vec((size_t)n_tok * hc_dim, 6000 + n_tok, 1.0f);
            const auto h_x = make_vec((size_t)n_tok * hc_dim, 7000 + n_tok, 1.0f);
            float* d_a = sycl::aligned_alloc_device<float>(64, h_anchor.size(), q);
            float* d_m = sycl::aligned_alloc_device<float>(64, h_mprev.size(), q);
            float* d_x = sycl::aligned_alloc_device<float>(64, h_x.size(), q);
            float* d_o = sycl::aligned_alloc_device<float>(64, h_anchor.size(), q);
            q.memcpy(d_a, h_anchor.data(), h_anchor.size() * 4);
            q.memcpy(d_m, h_mprev.data(), h_mprev.size() * 4);
            q.memcpy(d_x, h_x.data(), h_x.size() * 4).wait();

            std::vector<float> ref_ws(h_anchor.size()), got_ws(h_anchor.size());
            cpu_workspace_entry(h_anchor, h_mprev, tensors["workspace_entry.norm_s.weight"].f32,
                                tensors["workspace_entry.norm_a.weight"].f32, tensors["workspace_entry.entry_a"].f32,
                                tensors["workspace_entry.entry_b"].f32, gs_eff, gm_eff, n_tok, (int)hc, (int)n_embd,
                                entry_rank, ref_ws);
            loop_workspace_entry(d_a, d_m, d_o, 0, n_tok, &q);
            q.memcpy(got_ws.data(), d_o, got_ws.size() * 4).wait();
            if (!check_close(("bf16 workspace_entry n=" + std::to_string(n_tok)).c_str(), got_ws, ref_ws, 2e-2f,
                             2e-2f))
                return false;

            std::vector<float> ref_mx(h_anchor.size()), got_mx(h_anchor.size());
            cpu_cross_pass_mixer(h_x, h_mprev, tensors["core_steps.0.mixer.norm.weight"].f32,
                                 tensors["core_steps.0.mixer.mix_a"].f32, tensors["core_steps.0.mixer.mix_b"].f32, mx_g,
                                 mx_dk, n_tok, (int)hc, (int)n_embd, mixer_rank, ref_mx);
            loop_cross_pass_mixer(d_x, d_m, d_o, 0, 0, n_tok, &q);
            q.memcpy(got_mx.data(), d_o, got_mx.size() * 4).wait();
            if (!check_close(("bf16 cross_pass_mixer n=" + std::to_string(n_tok)).c_str(), got_mx, ref_mx, 2e-2f,
                             2e-2f))
                return false;

            // Aligned LoRA out_dim=48 (coda) and strided out_dim=128
            const int x_ld = (int)n_embd;
            const auto h_lx = make_vec((size_t)n_tok * x_ld, 8000 + n_tok, 1.0f);
            auto h_cy_ref = make_vec((size_t)n_tok * 48, 12000 + n_tok, 1.0f);
            std::vector<float> h_cy_got = h_cy_ref;
            const float sc = lora_alpha / (float)lora_rank;
            const auto& ca = tensors["coda.0.mlp.gate.lora_a"].f32;
            const auto& cb = tensors["coda.0.mlp.gate.lora_b"].f32;
            std::vector<float> cb_eff(48 * lora_rank);
            for (size_t i = 0; i < cb_eff.size(); ++i) cb_eff[i] = cb[i] * sc;
            cpu_lora_add(h_lx, x_ld, h_cy_ref, 48, ca, cb_eff, n_tok, (int)n_embd, 48, lora_rank);
            float* d_lx = sycl::aligned_alloc_device<float>(64, h_lx.size(), q);
            float* d_cy = sycl::aligned_alloc_device<float>(64, h_cy_got.size(), q);
            q.memcpy(d_lx, h_lx.data(), h_lx.size() * 4);
            q.memcpy(d_cy, h_cy_got.data(), h_cy_got.size() * 4).wait();
            loop_lora_add(d_lx, x_ld, d_cy, 48, 0, 6, LoopTarget::kMoeGate, n_tok, &q);
            q.memcpy(h_cy_got.data(), d_cy, h_cy_got.size() * 4).wait();
            if (!check_close(("bf16 coda_lora_out48 n=" + std::to_string(n_tok)).c_str(), h_cy_got, h_cy_ref, 2e-2f,
                             2e-2f))
                return false;

            sycl::free(d_a, q);
            sycl::free(d_m, q);
            sycl::free(d_x, q);
            sycl::free(d_o, q);
            sycl::free(d_lx, q);
            sycl::free(d_cy, q);
        }
    }

    loop_adapter_free();
    std::filesystem::remove_all(dir);
    return true;
}

bool test_real_checkpoint_and_session(sycl::queue& q, const std::string& ckpt_path) {
    std::printf("\n=== Test 2: Real checkpoint + SessionState/state_layers isolation (%s) ===\n", ckpt_path.c_str());
    const auto g = qwen38_geometry();
    const int64_t max_cells = 256;
    const int64_t K = 10;

    loop_adapter_free();
    const uint64_t base_sess_bytes = strata::core::session_bytes(g, max_cells, K, 0, g.n_layers);

    // 2A: T=1 pass-through on real checkpoint
    std::string sum, err;
    if (!loop_adapter_load(ckpt_path, 1, 0.0f, g.n_layers, g.n_embd, g.hc, sum, err)) {
        std::fprintf(stderr, "FAIL: real ckpt T=1 failed: %s\n", err.c_str());
        return false;
    }
    const uint64_t t1_sess_bytes = strata::core::session_bytes(g, max_cells, K, 0, g.n_layers);
    if (t1_sess_bytes != base_sess_bytes || loop_adapter().vram_bytes != 0) {
        std::fprintf(stderr, "FAIL: T=1 changed session_bytes (%llu vs %llu) or allocated VRAM (%zu)\n",
                     (unsigned long long)t1_sess_bytes, (unsigned long long)base_sess_bytes,
                     loop_adapter().vram_bytes);
        return false;
    }
    std::printf("  PASS [real ckpt T=1: %s, session=%llu B (0 extra)]\n", sum.c_str(),
                (unsigned long long)t1_sess_bytes);

    // 2B: T=2 on real checkpoint
    if (!loop_adapter_load(ckpt_path, 2, 0.0f, g.n_layers, g.n_embd, g.hc, sum, err)) {
        std::fprintf(stderr, "FAIL: real ckpt T=2 failed: %s\n", err.c_str());
        return false;
    }
    std::printf("  PASS [real ckpt T=2: %s]\n", sum.c_str());
    const auto& la = loop_adapter();
    if (la.core_start != 16 || la.core_end != 32 || la.coda_lora_layers != 8 || la.entry_rank != 128 ||
        la.mixer_rank != 128 || la.total_lora_hooks != 210) {
        std::fprintf(stderr, "FAIL: unexpected real ckpt metadata (core=[%d,%d) coda=%d er=%d mr=%d hooks=%d)\n",
                     la.core_start, la.core_end, la.coda_lora_layers, la.entry_rank, la.mixer_rank,
                     la.total_lora_hooks);
        return false;
    }

    // Verify 64-step schedule & slot isolation
    const auto sched = build_loop_schedule(g.n_layers, g.qsa_interval, 0, g.n_layers);
    if (sched.size() != 64 || loop_extra_gdn_slots(0, g.n_layers, g.qsa_interval) != 12 ||
        loop_extra_qsa_slots(0, g.n_layers, g.qsa_interval) != 4) {
        std::fprintf(stderr, "FAIL: unexpected T=2 schedule/slots (steps=%zu extra_gdn=%lld extra_qsa=%lld)\n",
                     sched.size(), (long long)loop_extra_gdn_slots(0, g.n_layers, g.qsa_interval),
                     (long long)loop_extra_qsa_slots(0, g.n_layers, g.qsa_interval));
        return false;
    }
    std::printf("  PASS [T=2 schedule: 64 steps, +12 GDN slots (36..47), +4 QSA slots (12..15)]\n");

    // Verify real SessionState allocation + conversation_session_sizes on Xe2 GPU
    const uint64_t t2_sess_bytes = strata::core::session_bytes(g, max_cells, K, 0, g.n_layers);
    if (t2_sess_bytes <= base_sess_bytes) {
        std::fprintf(stderr, "FAIL: T=2 session_bytes did not grow\n");
        return false;
    }
    void* sbuf = sycl::malloc_device(t2_sess_bytes, q);
    if (!sbuf) {
        std::fprintf(stderr, "FAIL: could not allocate SessionState (%llu MiB)\n",
                     (unsigned long long)(t2_sess_bytes >> 20));
        return false;
    }
    strata::core::SessionState ss;
    const uint64_t used = strata::core::session_init(g, max_cells, K, sbuf, ss, 0, g.n_layers);
    if (used == 0 || ss.gdn_alloc != 48 || ss.qsa_alloc != 16) {
        std::fprintf(stderr, "FAIL: session_init gdn_alloc=%lld qsa_alloc=%lld\n", (long long)ss.gdn_alloc,
                     (long long)ss.qsa_alloc);
        return false;
    }
    strata::core::ConversationStateSizes csizes;
    if (!strata::core::conversation_session_sizes(g, ss, csizes, err)) {
        std::fprintf(stderr, "FAIL: conversation_session_sizes rejected T=2 session: %s\n", err.c_str());
        return false;
    }
    // Check slot isolation: write distinct sentinel values into pass-0 GDN slot 12 (layer 16) vs pass-1 GDN slot 36
    const uint64_t gdn_floats = (uint64_t)g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t)g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const float v0 = 1.25f, v1 = -3.75f;
    float r0 = 0.0f, r1 = 0.0f;
    q.memcpy(ss.gdn_state + 12 * gdn_floats, &v0, 4);
    q.memcpy(ss.gdn_state + 36 * gdn_floats, &v1, 4);
    q.memcpy(&r0, ss.gdn_state + 12 * gdn_floats, 4);
    q.memcpy(&r1, ss.gdn_state + 36 * gdn_floats, 4).wait();
    if (r0 != v0 || r1 != v1) {
        std::fprintf(stderr, "FAIL: GDN pass-0/pass-1 state aliasing detected\n");
        return false;
    }
    strata::core::session_release(ss);
    delete[] ss.qsa_states;
    ss.qsa_states = nullptr;
    sycl::free(sbuf, q);
    std::printf("  PASS [SessionState T=2: gdn_alloc=48 qsa_alloc=16 (+%.1f MiB at max_cells=%lld), isolated]\n",
                (double)(t2_sess_bytes - base_sess_bytes) / (1024.0 * 1024.0), (long long)max_cells);

    // 2C: Small-batch (n_tok=1) vs Tiled-GEMM (n_tok=16) consistency check at FULL 10240 / 12288 dims on real weights!
    // Feed the EXACT same row replicated 16 times into tiled GEMM and compare against n_tok=1 custom kernel!
    const int64_t hc_dim = g.hc * g.n_embd;  // 10240
    const int batch_n = 16;
    const auto row_a = make_vec((size_t)hc_dim, 20001, 0.5f);
    const auto row_m = make_vec((size_t)hc_dim, 20002, 0.5f);
    const auto row_x = make_vec((size_t)hc_dim, 20003, 0.5f);
    std::vector<float> bat_a((size_t)batch_n * hc_dim), bat_m((size_t)batch_n * hc_dim),
        bat_x((size_t)batch_n * hc_dim);
    for (int t = 0; t < batch_n; ++t) {
        std::memcpy(bat_a.data() + (size_t)t * hc_dim, row_a.data(), (size_t)hc_dim * 4);
        std::memcpy(bat_m.data() + (size_t)t * hc_dim, row_m.data(), (size_t)hc_dim * 4);
        std::memcpy(bat_x.data() + (size_t)t * hc_dim, row_x.data(), (size_t)hc_dim * 4);
    }

    float* d_ra = sycl::malloc_device<float>((size_t)hc_dim, q);
    float* d_rm = sycl::malloc_device<float>((size_t)hc_dim, q);
    float* d_rx = sycl::malloc_device<float>((size_t)hc_dim, q);
    float* d_ro = sycl::malloc_device<float>((size_t)hc_dim, q);
    float* d_ba = sycl::malloc_device<float>(bat_a.size(), q);
    float* d_bm = sycl::malloc_device<float>(bat_m.size(), q);
    float* d_bx = sycl::malloc_device<float>(bat_x.size(), q);
    float* d_bo = sycl::malloc_device<float>(bat_a.size(), q);
    q.memcpy(d_ra, row_a.data(), row_a.size() * 4);
    q.memcpy(d_rm, row_m.data(), row_m.size() * 4);
    q.memcpy(d_rx, row_x.data(), row_x.size() * 4);
    q.memcpy(d_ba, bat_a.data(), bat_a.size() * 4);
    q.memcpy(d_bm, bat_m.data(), bat_m.size() * 4);
    q.memcpy(d_bx, bat_x.data(), bat_x.size() * 4).wait();

    std::vector<float> got1((size_t)hc_dim), got16(bat_a.size()), got16_last((size_t)hc_dim);
    loop_workspace_entry(d_ra, d_rm, d_ro, 0, 1, &q);
    loop_workspace_entry(d_ba, d_bm, d_bo, 0, batch_n, &q);
    q.memcpy(got1.data(), d_ro, got1.size() * 4);
    q.memcpy(got16.data(), d_bo, got16.size() * 4).wait();
    std::memcpy(got16_last.data(), got16.data() + (size_t)(batch_n - 1) * hc_dim, (size_t)hc_dim * 4);
    if (!check_close("real_ckpt workspace_entry (n=1 vs n=16)", got16_last, got1, 2e-5f, 2e-5f)) return false;

    loop_cross_pass_mixer(d_rx, d_rm, d_ro, 0, 5, 1, &q);
    loop_cross_pass_mixer(d_bx, d_bm, d_bo, 0, 5, batch_n, &q);
    q.memcpy(got1.data(), d_ro, got1.size() * 4);
    q.memcpy(got16.data(), d_bo, got16.size() * 4).wait();
    std::memcpy(got16_last.data(), got16.data() + (size_t)(batch_n - 1) * hc_dim, (size_t)hc_dim * 4);
    if (!check_close("real_ckpt cross_pass_mixer (n=1 vs n=16)", got16_last, got1, 2e-5f, 2e-5f)) return false;

    // Test real-shape QSA Q LoRA [2560 -> 12288] (layer 19, pass 1) and GDN Out F16 LoRA [6144 -> 2560] (layer 16, pass 1)
    {
        const int out_q = 12288;
        float* d_y1 = sycl::malloc_device<float>(out_q, q);
        float* d_y16 = sycl::malloc_device<float>((size_t)batch_n * out_q, q);
        q.memset(d_y1, 0, out_q * 4);
        q.memset(d_y16, 0, (size_t)batch_n * out_q * 4).wait();
        loop_lora_add(d_rx, (int)g.n_embd, d_y1, out_q, 1, 19, LoopTarget::kQsaQ, 1, &q);
        loop_lora_add(d_bx, (int)hc_dim, d_y16, out_q, 1, 19, LoopTarget::kQsaQ, batch_n, &q);
        std::vector<float> q1(out_q), q16((size_t)batch_n * out_q), q16_r(out_q);
        q.memcpy(q1.data(), d_y1, q1.size() * 4);
        q.memcpy(q16.data(), d_y16, q16.size() * 4).wait();
        std::memcpy(q16_r.data(), q16.data() + (size_t)(batch_n - 1) * out_q, (size_t)out_q * 4);
        if (!check_close("real_ckpt kQsaQ [2560->12288] n=1 vs 16", q16_r, q1, 2e-5f, 2e-5f)) return false;
        sycl::free(d_y1, q);
        sycl::free(d_y16, q);
    }
    {
        const int in_d = 6144, out_d = 2560;
        std::vector<uint16_t> f16_1(in_d), f16_16((size_t)batch_n * in_d);
        for (int i = 0; i < in_d; ++i) f16_1[i] = f16_from_f32(row_x[i]);
        for (int t = 0; t < batch_n; ++t)
            std::memcpy(f16_16.data() + (size_t)t * in_d, f16_1.data(), (size_t)in_d * 2);
        uint16_t* d_x1 = sycl::malloc_device<uint16_t>(in_d, q);
        uint16_t* d_x16 = sycl::malloc_device<uint16_t>(f16_16.size(), q);
        float* d_y1 = sycl::malloc_device<float>(out_d, q);
        float* d_y16 = sycl::malloc_device<float>((size_t)batch_n * out_d, q);
        q.memcpy(d_x1, f16_1.data(), in_d * 2);
        q.memcpy(d_x16, f16_16.data(), f16_16.size() * 2);
        q.memset(d_y1, 0, out_d * 4);
        q.memset(d_y16, 0, (size_t)batch_n * out_d * 4).wait();
        loop_lora_add_f16(d_x1, in_d, d_y1, out_d, 1, 16, LoopTarget::kGdnOut, 1, &q);
        loop_lora_add_f16(d_x16, in_d, d_y16, out_d, 1, 16, LoopTarget::kGdnOut, batch_n, &q);
        std::vector<float> o1(out_d), o16((size_t)batch_n * out_d), o16_r(out_d);
        q.memcpy(o1.data(), d_y1, o1.size() * 4);
        q.memcpy(o16.data(), d_y16, o16.size() * 4).wait();
        std::memcpy(o16_r.data(), o16.data() + (size_t)(batch_n - 1) * out_d, (size_t)out_d * 4);
        if (!check_close("real_ckpt kGdnOut_f16 [6144->2560] 1v16", o16_r, o1, 2e-5f, 2e-5f)) return false;
        sycl::free(d_x1, q);
        sycl::free(d_x16, q);
        sycl::free(d_y1, q);
        sycl::free(d_y16, q);
    }

    // 2D: Verify T=3 loads cleanly, parses loop_cd_ref="prev" & t_max=0 (unclamped), and pass 1 vs pass 2 are distinct
    if (!loop_adapter_load(ckpt_path, 3, 0.0f, g.n_layers, g.n_embd, g.hc, sum, err)) {
        std::fprintf(stderr, "FAIL: real ckpt T=3 failed: %s\n", err.c_str());
        return false;
    }
    if (loop_adapter().cd_ref != "prev" || loop_adapter().t_max != 0) {
        std::fprintf(stderr, "FAIL: expected cd_ref='prev' and t_max=0, got cd_ref='%s' t_max=%d\n",
                     loop_adapter().cd_ref.c_str(), loop_adapter().t_max);
        return false;
    }
    std::printf("  PASS [real ckpt T=3: %s, cd_ref=%s, t_max=%d]\n", sum.c_str(), loop_adapter().cd_ref.c_str(),
                loop_adapter().t_max);
    std::vector<float> ws_p1((size_t)hc_dim), ws_p2((size_t)hc_dim), ws_p3((size_t)hc_dim);
    loop_workspace_entry(d_ra, d_rm, d_ro, 0, 1, &q);
    q.memcpy(ws_p1.data(), d_ro, ws_p1.size() * 4).wait();
    loop_workspace_entry(d_ra, d_rm, d_ro, 1, 1, &q);
    q.memcpy(ws_p2.data(), d_ro, ws_p2.size() * 4).wait();
    float max_pdiff = 0.0f;
    for (size_t i = 0; i < ws_p1.size(); ++i) max_pdiff = std::max(max_pdiff, std::fabs(ws_p1[i] - ws_p2[i]));
    if (max_pdiff < 1e-6f) {
        std::fprintf(stderr, "FAIL: T=3 pass 1 and pass 2 workspace outputs are identical (per-pass conditioning broken)\n");
        return false;
    }
    std::printf("  PASS [T=3 per-pass conditioning distinct: max_diff=%.3e]\n", max_pdiff);

    // 2E: Verify T=4 uses trained pass-conditioning slot 2 (not clamped to slot 1 when JSON has "t_max": null)
    if (!loop_adapter_load(ckpt_path, 4, 0.0f, g.n_layers, g.n_embd, g.hc, sum, err)) {
        std::fprintf(stderr, "FAIL: real ckpt T=4 failed: %s\n", err.c_str());
        return false;
    }
    loop_workspace_entry(d_ra, d_rm, d_ro, 1, 1, &q);
    q.memcpy(ws_p2.data(), d_ro, ws_p2.size() * 4).wait();
    loop_workspace_entry(d_ra, d_rm, d_ro, 2, 1, &q);
    q.memcpy(ws_p3.data(), d_ro, ws_p3.size() * 4).wait();
    float max_p23 = 0.0f;
    for (size_t i = 0; i < ws_p2.size(); ++i) max_p23 = std::max(max_p23, std::fabs(ws_p2[i] - ws_p3[i]));
    if (max_p23 < 1e-6f) {
        std::fprintf(stderr, "FAIL: T=4 pass 2 and pass 3 workspace outputs are identical (slot 2 clamped away)\n");
        return false;
    }
    std::printf("  PASS [T=4 trained slot-2 conditioning distinct: %s, max_diff(p2,p3)=%.3e]\n", sum.c_str(), max_p23);

    // 2F: Real checkpoint BF16 XMX parity, VRAM reduction, needs_m0() gating, and T=2048 prefill speedup benchmark!
    {
        // Reload T=2 FP32 reference first (also verify needs_m0()==false even with cd_omega=0.15 since cd_ref=="prev")
        if (!loop_adapter_load(ckpt_path, 2, 0.15f, g.n_layers, g.n_embd, g.hc, sum, err)) {
            std::fprintf(stderr, "FAIL: real ckpt T=2 FP32 reload failed: %s\n", err.c_str());
            return false;
        }
        if (loop_adapter().needs_m0()) {
            std::fprintf(stderr, "FAIL: real ckpt has cd_ref=prev so needs_m0() must be false\n");
            return false;
        }
        const uint64_t fp32_vram = loop_adapter().vram_bytes;

        const int bn = 64;  // hits full WM=64 tiles in LoopXmxK16AddKernel and xmx_gemm
        const int out_q = 12288, hv = 48, ab_ld = 96, in_out = 6144, out_d = 2560;
        const auto m_a = make_vec((size_t)bn * hc_dim, 30001, 0.5f);
        const auto m_m = make_vec((size_t)bn * hc_dim, 30002, 0.5f);
        const auto m_x = make_vec((size_t)bn * hc_dim, 30003, 0.5f);
        const auto m_q_init = make_vec((size_t)bn * out_q, 30004, 0.25f);
        const auto m_ab_init = make_vec((size_t)bn * ab_ld, 30005, 0.25f);
        const auto m_go_init = make_vec((size_t)bn * out_d, 30006, 0.25f);
        std::vector<uint16_t> m_f16((size_t)bn * in_out);
        for (size_t i = 0; i < m_f16.size(); ++i) m_f16[i] = f16_from_f32(m_x[i % m_x.size()]);

        float* d_ma = sycl::aligned_alloc_device<float>(64, m_a.size(), q);
        float* d_mm = sycl::aligned_alloc_device<float>(64, m_m.size(), q);
        float* d_mx = sycl::aligned_alloc_device<float>(64, m_x.size(), q);
        float* d_mo = sycl::aligned_alloc_device<float>(64, m_a.size(), q);
        float* d_mq = sycl::aligned_alloc_device<float>(64, m_q_init.size(), q);
        float* d_mab = sycl::aligned_alloc_device<float>(64, m_ab_init.size(), q);
        float* d_mgo = sycl::aligned_alloc_device<float>(64, m_go_init.size(), q);
        uint16_t* d_mf16 = sycl::aligned_alloc_device<uint16_t>(64, m_f16.size(), q);
        q.memcpy(d_ma, m_a.data(), m_a.size() * 4);
        q.memcpy(d_mm, m_m.data(), m_m.size() * 4);
        q.memcpy(d_mx, m_x.data(), m_x.size() * 4);
        q.memcpy(d_mf16, m_f16.data(), m_f16.size() * 2).wait();

        auto run_ops = [&](std::vector<float>& o_ws, std::vector<float>& o_mx, std::vector<float>& o_q,
                           std::vector<float>& o_ab, std::vector<float>& o_go, int nt) {
            o_ws.resize((size_t)nt * hc_dim);
            o_mx.resize((size_t)nt * hc_dim);
            o_q.resize((size_t)nt * out_q);
            o_ab.resize((size_t)nt * ab_ld);
            o_go.resize((size_t)nt * out_d);
            loop_workspace_entry(d_ma, d_mm, d_mo, 0, nt, &q);
            q.memcpy(o_ws.data(), d_mo, o_ws.size() * 4).wait();
            loop_cross_pass_mixer(d_mx, d_mm, d_mo, 0, 5, nt, &q);
            q.memcpy(o_mx.data(), d_mo, o_mx.size() * 4).wait();
            q.memcpy(d_mq, m_q_init.data(), o_q.size() * 4).wait();
            loop_lora_add(d_mx, (int)g.n_embd, d_mq, out_q, 1, 19, LoopTarget::kQsaQ, nt, &q);
            q.memcpy(o_q.data(), d_mq, o_q.size() * 4).wait();
            q.memcpy(d_mab, m_ab_init.data(), o_ab.size() * 4).wait();
            loop_lora_add(d_mx, (int)g.n_embd, d_mab, ab_ld, 1, 16, LoopTarget::kGdnA, nt, &q);
            loop_lora_add(d_mx, (int)g.n_embd, d_mab + hv, ab_ld, 1, 16, LoopTarget::kGdnB, nt, &q);
            q.memcpy(o_ab.data(), d_mab, o_ab.size() * 4).wait();
            q.memcpy(d_mgo, m_go_init.data(), o_go.size() * 4).wait();
            loop_lora_add_f16(d_mf16, in_out, d_mgo, out_d, 1, 16, LoopTarget::kGdnOut, nt, &q);
            q.memcpy(o_go.data(), d_mgo, o_go.size() * 4).wait();
        };

        std::vector<float> fp_ws1, fp_mx1, fp_q1, fp_ab1, fp_go1;
        std::vector<float> fp_ws64, fp_mx64, fp_q64, fp_ab64, fp_go64;
        run_ops(fp_ws1, fp_mx1, fp_q1, fp_ab1, fp_go1, 1);
        run_ops(fp_ws64, fp_mx64, fp_q64, fp_ab64, fp_go64, bn);

        // Benchmark T=2048 full-pass adapter prefill (FP32)
        const int bench_T = 2048;
        float* d_b1 = sycl::aligned_alloc_device<float>(64, (size_t)bench_T * 12288, q);
        float* d_b2 = sycl::aligned_alloc_device<float>(64, (size_t)bench_T * 10240, q);
        float* d_b3 = sycl::aligned_alloc_device<float>(64, (size_t)bench_T * 10240, q);
        uint16_t* d_bf = sycl::aligned_alloc_device<uint16_t>(64, (size_t)bench_T * 6144, q);
        q.memset(d_b1, 0, (size_t)bench_T * 12288 * 4);
        q.memset(d_b2, 0, (size_t)bench_T * 10240 * 4);
        q.memset(d_b3, 0, (size_t)bench_T * 10240 * 4);
        q.memset(d_bf, 0, (size_t)bench_T * 6144 * 2).wait();

        auto bench_prefill_pass = [&](double& ws_mx_ms, double& lora_ms) -> double {
            const auto run_ws_mx = [&]() {
                loop_workspace_entry(d_b2, d_b3, d_b1, 0, bench_T, &q);
                for (int cs = 0; cs < 16; ++cs) loop_cross_pass_mixer(d_b2, d_b3, d_b1, 0, cs, bench_T, &q);
                q.wait();
            };
            const auto run_loras = [&]() {
                for (int cs = 0; cs < 16; ++cs) {
                    const int64_t l = 16 + cs;
                    if (((l + 1) % g.qsa_interval) == 0) {
                        loop_lora_add(d_b2, 2560, d_b1, 12288, 1, l, LoopTarget::kQsaQ, bench_T, &q);
                        loop_lora_add(d_b2, 2560, d_b1, 1024, 1, l, LoopTarget::kQsaK, bench_T, &q);
                        loop_lora_add(d_b2, 2560, d_b1, 1024, 1, l, LoopTarget::kQsaV, bench_T, &q);
                        loop_lora_add_f16(d_bf, 6144, d_b1, 2560, 1, l, LoopTarget::kQsaO, bench_T, &q);
                    } else {
                        loop_lora_add(d_b2, 2560, d_b1, 10240, 1, l, LoopTarget::kGdnQkv, bench_T, &q);
                        loop_lora_add(d_b2, 2560, d_b1, 6144, 1, l, LoopTarget::kGdnZ, bench_T, &q);
                        loop_lora_add(d_b2, 2560, d_b1, 96, 1, l, LoopTarget::kGdnA, bench_T, &q);
                        loop_lora_add(d_b2, 2560, d_b1 + 48, 96, 1, l, LoopTarget::kGdnB, bench_T, &q);
                        loop_lora_add_f16(d_bf, 6144, d_b1, 2560, 1, l, LoopTarget::kGdnOut, bench_T, &q);
                    }
                    loop_lora_add(d_b2, 2560, d_b1, 512, 1, l, LoopTarget::kMoeGate, bench_T, &q);
                    loop_lora_add(d_b2, 2560, d_b1, 640, 1, l, LoopTarget::kShGate, bench_T, &q);
                    loop_lora_add(d_b2, 2560, d_b1, 640, 1, l, LoopTarget::kShUp, bench_T, &q);
                    loop_lora_add_f16(d_bf, 640, d_b1, 2560, 1, l, LoopTarget::kShDown, bench_T, &q);
                }
                q.wait();
            };
            run_ws_mx();
            run_loras();  // warmup
            const auto t0 = std::chrono::steady_clock::now();
            run_ws_mx();
            const auto t1 = std::chrono::steady_clock::now();
            run_loras();
            const auto t2 = std::chrono::steady_clock::now();
            ws_mx_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            lora_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            return ws_mx_ms + lora_ms;
        };
        double fp32_ws_ms = 0.0, fp32_lora_ms = 0.0;
        const double fp32_ms = bench_prefill_pass(fp32_ws_ms, fp32_lora_ms);

        // Now load with STRATA_LOOP_BF16=1 and verify VRAM, parity, and speedup
        {
            ScopedEnvVar bf16_env("STRATA_LOOP_BF16", "1");
            if (!loop_adapter_load(ckpt_path, 2, 0.0f, g.n_layers, g.n_embd, g.hc, sum, err)) {
                std::fprintf(stderr, "FAIL: real ckpt T=2 BF16 load failed: %s\n", err.c_str());
                return false;
            }
            if (!loop_adapter().bf16_mode) {
                std::fprintf(stderr, "FAIL: expected bf16_mode=true on real ckpt\n");
                return false;
            }
            const uint64_t bf16_vram = loop_adapter().vram_bytes;
            if (bf16_vram >= fp32_vram * 6 / 10) {
                std::fprintf(stderr, "FAIL: expected BF16 VRAM < 60%% of FP32 (got %.1f vs %.1f MiB)\n",
                             (double)bf16_vram / (1024.0 * 1024.0), (double)fp32_vram / (1024.0 * 1024.0));
                return false;
            }
            std::printf("  PASS [real ckpt T=2 BF16: %s (VRAM %.1f -> %.1f MiB, -%.1f MiB)]\n", sum.c_str(),
                        (double)fp32_vram / (1024.0 * 1024.0), (double)bf16_vram / (1024.0 * 1024.0),
                        (double)(fp32_vram - bf16_vram) / (1024.0 * 1024.0));

            std::vector<float> bf_ws1, bf_mx1, bf_q1, bf_ab1, bf_go1;
            std::vector<float> bf_ws64, bf_mx64, bf_q64, bf_ab64, bf_go64;
            run_ops(bf_ws1, bf_mx1, bf_q1, bf_ab1, bf_go1, 1);
            run_ops(bf_ws64, bf_mx64, bf_q64, bf_ab64, bf_go64, bn);

            if (!check_close("bf16 vs fp32 workspace_entry (n=1)", bf_ws1, fp_ws1, 2e-2f, 2e-2f)) return false;
            if (!check_close("bf16 vs fp32 cross_pass_mixer (n=1)", bf_mx1, fp_mx1, 2e-2f, 2e-2f)) return false;
            if (!check_close("bf16 vs fp32 kQsaQ (n=1)", bf_q1, fp_q1, 2e-2f, 2e-2f)) return false;
            if (!check_close("bf16 vs fp32 kGdnA+B (n=1)", bf_ab1, fp_ab1, 2e-2f, 2e-2f)) return false;
            if (!check_close("bf16 vs fp32 kGdnOut_f16 (n=1)", bf_go1, fp_go1, 2e-2f, 2e-2f)) return false;

            if (!check_close("bf16-xmx vs fp32 workspace_entry (n=64)", bf_ws64, fp_ws64, 2e-2f, 2e-2f)) return false;
            if (!check_close("bf16-xmx vs fp32 cross_pass_mixer (n=64)", bf_mx64, fp_mx64, 2e-2f, 2e-2f)) return false;
            if (!check_close("bf16-xmx vs fp32 kQsaQ K16 (n=64)", bf_q64, fp_q64, 2e-2f, 2e-2f)) return false;
            if (!check_close("bf16-xmx vs fp32 kGdnA+B K16 (n=64)", bf_ab64, fp_ab64, 2e-2f, 2e-2f)) return false;
            if (!check_close("bf16-xmx vs fp32 kGdnOut_f16 K16 (n=64)", bf_go64, fp_go64, 2e-2f, 2e-2f)) return false;

            double bf16_ws_ms = 0.0, bf16_lora_ms = 0.0;
            const double bf16_ms = bench_prefill_pass(bf16_ws_ms, bf16_lora_ms);
            std::printf(
                "  BENCH [T=%d full-pass adapter prefill: FP32=%.1f ms (ws+mx=%.1f, lora=%.1f) vs "
                "BF16-XMX=%.1f ms (ws+mx=%.1f, lora=%.1f) -> %.2fx speedup]\n",
                bench_T, fp32_ms, fp32_ws_ms, fp32_lora_ms, bf16_ms, bf16_ws_ms, bf16_lora_ms,
                fp32_ms / std::max(bf16_ms, 1e-6));
        }

        sycl::free(d_ma, q);
        sycl::free(d_mm, q);
        sycl::free(d_mx, q);
        sycl::free(d_mo, q);
        sycl::free(d_mq, q);
        sycl::free(d_mab, q);
        sycl::free(d_mgo, q);
        sycl::free(d_mf16, q);
        sycl::free(d_b1, q);
        sycl::free(d_b2, q);
        sycl::free(d_b3, q);
        sycl::free(d_bf, q);
    }

    sycl::free(d_ra, q);
    sycl::free(d_rm, q);
    sycl::free(d_rx, q);
    sycl::free(d_ro, q);
    sycl::free(d_ba, q);
    sycl::free(d_bm, q);
    sycl::free(d_bx, q);
    sycl::free(d_bo, q);
    loop_adapter_free();
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string ckpt_path;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--ckpt" && i + 1 < argc) ckpt_path = argv[++i];
    }
    if (ckpt_path.empty()) {
        if (const char* env = std::getenv("STRATA_TEST_LOOP_ADAPTER")) {
            if (*env && std::filesystem::exists(env)) ckpt_path = env;
        }
    }

    sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
    std::printf("loop_adapter_parity: running on SYCL device '%s'\n",
                q.get_device().get_info<sycl::info::device::name>().c_str());

    if (!test_synthetic_end_to_end(q)) return 1;
    if (!ckpt_path.empty()) {
        if (!test_real_checkpoint_and_session(q, ckpt_path)) return 1;
    } else {
        std::printf("\n(skipping real ckpt test: pass --ckpt <ckpt_final.safetensors> to run it)\n");
    }
    std::printf("\nALL LOOP ADAPTER SYCL PARITY TESTS PASSED.\n");
    return 0;
}
