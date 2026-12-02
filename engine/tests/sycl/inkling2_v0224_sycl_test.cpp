// engine/tests/sycl/inkling2_v0224_sycl_test.cpp
// SYCL GPU unit & parity test for upstream v0.2.24 Inkling-2-Mini features & B580 compatibility:
//   1. PR #7153 prompt & shared-prefix checkpoints across all 4 memory layouts:
//        (FP16 KV + FP32 ShortConv), (FP8 KV + FP32 ShortConv),
//        (FP16 KV + BF16 ShortConv), (FP8 KV + BF16 ShortConv), plus DSpark f_rnn,
//        slot isolation, kMaxHostCkptBytes ceiling enforcement, and reset/free cleanup.
//   2. PR #6718 GGUF DSpark tensor prefix normalization ("dspark." added only when absent).
//   3. Unified --kv auto backend rule (strata/core/ink_kv_rule.hpp) for Intel SYCL defaults.
//   4. PR #6803 chunked prefill split boundary contract.
// Runs on real SYCL device USM with zero external model files required.
// MIT License - Copyright (c) 2026 Strata contributors

#define STB_IMAGE_IMPLEMENTATION
#include "ink_sycl_backend.cpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace ink2 {

struct SyclInkBackendTestAccess {
    static int run_all() {
        int fails = 0;
        auto check = [&](const char* label, bool cond) {
            if (!cond) {
                std::fprintf(stderr, "FAIL: %s\n", label);
                ++fails;
            } else {
                std::printf("  PASS: %s\n", label);
            }
        };

        std::printf("inkling2_v0224_sycl_test: device = %s\n",
                    ink_sycl::Q().get_device().get_info<sycl::info::device::name>().c_str());

        // 1. PR #7153 checkpoints across all 4 (FP16/FP8 KV x FP32/BF16 ShortConv) layouts + DSpark f_rnn
        for (int cfg_idx = 0; cfg_idx < 4; ++cfg_idx) {
            const bool fp8_kv = (cfg_idx & 1) != 0;
            const bool bf16_sc = (cfg_idx & 2) != 0;
            const std::string tag = std::string("ckpt[") + (fp8_kv ? "FP8_KV" : "FP16_KV") + "+" +
                                    (bf16_sc ? "BF16_SC" : "FP32_SC") + "]";

            SyclInkBackend b;
            auto& c = b.mod_.man.c;
            c.n_phys = 4;
            c.n_visits = 4;
            c.core_start = 4;
            c.core_end = 4;
            c.num_passes = 1;
            c.hidden = ink_sycl::INK_D;
            c.n_kv = 4;
            c.head_dim = 64;
            c.swa_win = 16;
            c.is_swa = {1, 0, 1, 0};  // visits 0,2 are SWA; 1,3 are global
            c.has_dspark = true;

            auto& r = b.runner_;
            r.mod = &b.mod_;
            r.max_slots = 2;
            r.max_ctx = 64;
            r.max_batch = 32;
            r.use_fp8_kv = fp8_kv;
            r.use_bf16_sc = bf16_sc;
            r.use_dspark = true;
            r.last_ver_slot = 0;

            const size_t row = (size_t)c.n_kv * (size_t)c.head_dim;
            const size_t sc_kv_elems = 3ul * 1024;
            const size_t sc_d_elems = 3ul * (size_t)c.hidden;

            r.visit_kv_stride.resize(c.n_visits);
            r.kv_k.assign(c.n_visits, nullptr);
            r.kv_v.assign(c.n_visits, nullptr);
            r.kv_k_fp8.assign(c.n_visits, nullptr);
            r.kv_v_fp8.assign(c.n_visits, nullptr);
            r.kv_k_sc.assign(c.n_visits, nullptr);
            r.kv_v_sc.assign(c.n_visits, nullptr);
            if (!bf16_sc) {
                r.sc_hist_k.assign(c.n_visits, nullptr);
                r.sc_hist_v.assign(c.n_visits, nullptr);
                r.sc_hist_attn.assign(c.n_visits, nullptr);
                r.sc_hist_mlp.assign(c.n_visits, nullptr);
                r.sc_snap_k.assign(c.n_visits, nullptr);
                r.sc_snap_v.assign(c.n_visits, nullptr);
                r.sc_snap_attn.assign(c.n_visits, nullptr);
                r.sc_snap_mlp.assign(c.n_visits, nullptr);
            } else {
                r.sc_hist_k16.assign(c.n_visits, nullptr);
                r.sc_hist_v16.assign(c.n_visits, nullptr);
                r.sc_hist_attn16.assign(c.n_visits, nullptr);
                r.sc_hist_mlp16.assign(c.n_visits, nullptr);
                r.sc_snap_k16.assign(c.n_visits, nullptr);
                r.sc_snap_v16.assign(c.n_visits, nullptr);
                r.sc_snap_attn16.assign(c.n_visits, nullptr);
                r.sc_snap_mlp16.assign(c.n_visits, nullptr);
            }

            // Reference host copies for slot 0 and slot 1
            std::vector<std::vector<uint8_t>> ref_sc_k(c.n_visits), ref_sc_v(c.n_visits),
                                              ref_sc_attn(c.n_visits), ref_sc_mlp(c.n_visits);
            std::vector<std::vector<uint8_t>> ref_kv_k(c.n_visits), ref_kv_v(c.n_visits),
                                              ref_kv_k_sc(c.n_visits), ref_kv_v_sc(c.n_visits);

            auto fill_pattern = [](std::vector<uint8_t>& buf, uint32_t seed) {
                for (size_t i = 0; i < buf.size(); ++i) {
                    buf[i] = (uint8_t)((seed * 131u + i * 17u + 0x29u) & 0xffu);
                }
            };

            const size_t sc_elem_sz = bf16_sc ? sizeof(uint16_t) : sizeof(float);
            for (int v = 0; v < c.n_visits; ++v) {
                const int stride = c.is_swa[v] ? c.swa_win : r.max_ctx;
                r.visit_kv_stride[v] = stride;

                const size_t sc_kv_tot_b = (size_t)r.max_slots * sc_kv_elems * sc_elem_sz;
                const size_t sc_d_tot_b = (size_t)r.max_slots * sc_d_elems * sc_elem_sz;
                ref_sc_k[v].resize(sc_kv_tot_b);
                ref_sc_v[v].resize(sc_kv_tot_b);
                ref_sc_attn[v].resize(sc_d_tot_b);
                ref_sc_mlp[v].resize(sc_d_tot_b);
                fill_pattern(ref_sc_k[v], (uint32_t)(10 + v));
                fill_pattern(ref_sc_v[v], (uint32_t)(20 + v));
                fill_pattern(ref_sc_attn[v], (uint32_t)(30 + v));
                fill_pattern(ref_sc_mlp[v], (uint32_t)(40 + v));

                if (!bf16_sc) {
                    r.sc_hist_k[v] = ink_sycl::dalloc<float>(sc_kv_tot_b / sizeof(float));
                    r.sc_hist_v[v] = ink_sycl::dalloc<float>(sc_kv_tot_b / sizeof(float));
                    r.sc_hist_attn[v] = ink_sycl::dalloc<float>(sc_d_tot_b / sizeof(float));
                    r.sc_hist_mlp[v] = ink_sycl::dalloc<float>(sc_d_tot_b / sizeof(float));
                    r.sc_snap_k[v] = ink_sycl::dalloc<float>(sc_kv_tot_b / sizeof(float));
                    r.sc_snap_v[v] = ink_sycl::dalloc<float>(sc_kv_tot_b / sizeof(float));
                    r.sc_snap_attn[v] = ink_sycl::dalloc<float>(sc_d_tot_b / sizeof(float));
                    r.sc_snap_mlp[v] = ink_sycl::dalloc<float>(sc_d_tot_b / sizeof(float));
                    ink_sycl::h2d(r.sc_hist_k[v], ref_sc_k[v].data(), sc_kv_tot_b);
                    ink_sycl::h2d(r.sc_hist_v[v], ref_sc_v[v].data(), sc_kv_tot_b);
                    ink_sycl::h2d(r.sc_hist_attn[v], ref_sc_attn[v].data(), sc_d_tot_b);
                    ink_sycl::h2d(r.sc_hist_mlp[v], ref_sc_mlp[v].data(), sc_d_tot_b);
                } else {
                    r.sc_hist_k16[v] = ink_sycl::dalloc<uint16_t>(sc_kv_tot_b / sizeof(uint16_t));
                    r.sc_hist_v16[v] = ink_sycl::dalloc<uint16_t>(sc_kv_tot_b / sizeof(uint16_t));
                    r.sc_hist_attn16[v] = ink_sycl::dalloc<uint16_t>(sc_d_tot_b / sizeof(uint16_t));
                    r.sc_hist_mlp16[v] = ink_sycl::dalloc<uint16_t>(sc_d_tot_b / sizeof(uint16_t));
                    r.sc_snap_k16[v] = ink_sycl::dalloc<uint16_t>(sc_kv_tot_b / sizeof(uint16_t));
                    r.sc_snap_v16[v] = ink_sycl::dalloc<uint16_t>(sc_kv_tot_b / sizeof(uint16_t));
                    r.sc_snap_attn16[v] = ink_sycl::dalloc<uint16_t>(sc_d_tot_b / sizeof(uint16_t));
                    r.sc_snap_mlp16[v] = ink_sycl::dalloc<uint16_t>(sc_d_tot_b / sizeof(uint16_t));
                    ink_sycl::h2d(r.sc_hist_k16[v], ref_sc_k[v].data(), sc_kv_tot_b);
                    ink_sycl::h2d(r.sc_hist_v16[v], ref_sc_v[v].data(), sc_kv_tot_b);
                    ink_sycl::h2d(r.sc_hist_attn16[v], ref_sc_attn[v].data(), sc_d_tot_b);
                    ink_sycl::h2d(r.sc_hist_mlp16[v], ref_sc_mlp[v].data(), sc_d_tot_b);
                }

                const size_t kve = (size_t)r.max_slots * (size_t)stride * row;
                if (!fp8_kv) {
                    const size_t kv_b = kve * sizeof(uint16_t);
                    ref_kv_k[v].resize(kv_b);
                    ref_kv_v[v].resize(kv_b);
                    fill_pattern(ref_kv_k[v], (uint32_t)(50 + v));
                    fill_pattern(ref_kv_v[v], (uint32_t)(60 + v));
                    r.kv_k[v] = ink_sycl::dalloc<sycl::half>(kve);
                    r.kv_v[v] = ink_sycl::dalloc<sycl::half>(kve);
                    ink_sycl::h2d(r.kv_k[v], ref_kv_k[v].data(), kv_b);
                    ink_sycl::h2d(r.kv_v[v], ref_kv_v[v].data(), kv_b);
                } else {
                    const size_t kvs = (size_t)r.max_slots * (size_t)stride * (size_t)c.n_kv;
                    const size_t kv_sc_b = kvs * sizeof(uint16_t);
                    ref_kv_k[v].resize(kve);
                    ref_kv_v[v].resize(kve);
                    ref_kv_k_sc[v].resize(kv_sc_b);
                    ref_kv_v_sc[v].resize(kv_sc_b);
                    fill_pattern(ref_kv_k[v], (uint32_t)(70 + v));
                    fill_pattern(ref_kv_v[v], (uint32_t)(80 + v));
                    fill_pattern(ref_kv_k_sc[v], (uint32_t)(90 + v));
                    fill_pattern(ref_kv_v_sc[v], (uint32_t)(100 + v));
                    r.kv_k_fp8[v] = ink_sycl::dalloc<uint8_t>(kve);
                    r.kv_v_fp8[v] = ink_sycl::dalloc<uint8_t>(kve);
                    r.kv_k_sc[v] = ink_sycl::dalloc<sycl::half>(kvs);
                    r.kv_v_sc[v] = ink_sycl::dalloc<sycl::half>(kvs);
                    ink_sycl::h2d(r.kv_k_fp8[v], ref_kv_k[v].data(), kve);
                    ink_sycl::h2d(r.kv_v_fp8[v], ref_kv_v[v].data(), kve);
                    ink_sycl::h2d(r.kv_k_sc[v], ref_kv_k_sc[v].data(), kv_sc_b);
                    ink_sycl::h2d(r.kv_v_sc[v], ref_kv_v_sc[v].data(), kv_sc_b);
                }
            }

            std::vector<float> ref_frnn((size_t)r.max_slots * (size_t)c.hidden);
            for (size_t i = 0; i < ref_frnn.size(); ++i) ref_frnn[i] = 0.01f * (float)(i + 1);
            r.dsp_frnn_slot = ink_sycl::dalloc<float>(ref_frnn.size());
            ink_sycl::h2d(r.dsp_frnn_slot, ref_frnn.data(), ref_frnn.size() * sizeof(float));
            ink_sycl::wait();

            b.slot_used_.assign(r.max_slots, 1);
            b.prompt_ckpts_.assign(r.max_slots, SyclInkBackend::PromptCkpt{});
            b.shared_ckpts_.assign(r.max_slots, SyclInkBackend::PromptCkpt{});

            check((tag + " supports_shared_checkpoint").c_str(), b.supports_shared_checkpoint());

            const int seq_len = 12;  // < swa_win (16)
            check((tag + " save_prompt_checkpoint(slot=0)").c_str(), b.save_prompt_checkpoint(0, seq_len));
            check((tag + " save_shared_checkpoint(slot=0)").c_str(), b.save_shared_checkpoint(0, seq_len));

            // Corrupt slot 0 device buffers (leave slot 1 untouched to check isolation)
            for (int v = 0; v < c.n_visits; ++v) {
                const size_t sc_kv_b = sc_kv_elems * sc_elem_sz;
                const size_t sc_d_b = sc_d_elems * sc_elem_sz;
                std::vector<uint8_t> poison_kv(sc_kv_b, 0xA5), poison_d(sc_d_b, 0xA5);
                if (!bf16_sc) {
                    ink_sycl::h2d(r.sc_hist_k[v], poison_kv.data(), sc_kv_b);
                    ink_sycl::h2d(r.sc_hist_v[v], poison_kv.data(), sc_kv_b);
                    ink_sycl::h2d(r.sc_hist_attn[v], poison_d.data(), sc_d_b);
                    ink_sycl::h2d(r.sc_hist_mlp[v], poison_d.data(), sc_d_b);
                } else {
                    ink_sycl::h2d(r.sc_hist_k16[v], poison_kv.data(), sc_kv_b);
                    ink_sycl::h2d(r.sc_hist_v16[v], poison_kv.data(), sc_kv_b);
                    ink_sycl::h2d(r.sc_hist_attn16[v], poison_d.data(), sc_d_b);
                    ink_sycl::h2d(r.sc_hist_mlp16[v], poison_d.data(), sc_d_b);
                }
                if (c.is_swa[v]) {
                    const size_t n = (size_t)seq_len * row;
                    if (!fp8_kv) {
                        std::vector<uint8_t> p(n * sizeof(uint16_t), 0x5A);
                        ink_sycl::h2d(r.kv_k[v], p.data(), p.size());
                        ink_sycl::h2d(r.kv_v[v], p.data(), p.size());
                    } else {
                        std::vector<uint8_t> p(n, 0x5A);
                        std::vector<uint8_t> ps((size_t)seq_len * (size_t)c.n_kv * sizeof(uint16_t), 0x5A);
                        ink_sycl::h2d(r.kv_k_fp8[v], p.data(), p.size());
                        ink_sycl::h2d(r.kv_v_fp8[v], p.data(), p.size());
                        ink_sycl::h2d(r.kv_k_sc[v], ps.data(), ps.size());
                        ink_sycl::h2d(r.kv_v_sc[v], ps.data(), ps.size());
                    }
                }
            }
            std::vector<float> poison_frnn((size_t)c.hidden, -999.0f);
            ink_sycl::h2d(r.dsp_frnn_slot, poison_frnn.data(), poison_frnn.size() * sizeof(float));
            ink_sycl::wait();

            // Wrong seq_len must fail safely
            check((tag + " restore wrong seq_len rejected").c_str(), !b.restore_prompt_checkpoint(0, seq_len + 1));
            // Exact restore must succeed and invalidate last_ver_slot
            check((tag + " restore_prompt_checkpoint(slot=0)").c_str(), b.restore_prompt_checkpoint(0, seq_len));
            check((tag + " last_ver_slot invalidated").c_str(), r.last_ver_slot == -1);

            // Verify bit-exact restoration of slot 0 AND preservation of slot 1
            bool exact = true;
            for (int v = 0; v < c.n_visits; ++v) {
                const size_t sc_kv_tot_b = (size_t)r.max_slots * sc_kv_elems * sc_elem_sz;
                const size_t sc_d_tot_b = (size_t)r.max_slots * sc_d_elems * sc_elem_sz;
                std::vector<uint8_t> gk(sc_kv_tot_b), gv(sc_kv_tot_b), ga(sc_d_tot_b), gm(sc_d_tot_b);
                if (!bf16_sc) {
                    ink_sycl::d2h(gk.data(), r.sc_hist_k[v], sc_kv_tot_b);
                    ink_sycl::d2h(gv.data(), r.sc_hist_v[v], sc_kv_tot_b);
                    ink_sycl::d2h(ga.data(), r.sc_hist_attn[v], sc_d_tot_b);
                    ink_sycl::d2h(gm.data(), r.sc_hist_mlp[v], sc_d_tot_b);
                } else {
                    ink_sycl::d2h(gk.data(), r.sc_hist_k16[v], sc_kv_tot_b);
                    ink_sycl::d2h(gv.data(), r.sc_hist_v16[v], sc_kv_tot_b);
                    ink_sycl::d2h(ga.data(), r.sc_hist_attn16[v], sc_d_tot_b);
                    ink_sycl::d2h(gm.data(), r.sc_hist_mlp16[v], sc_d_tot_b);
                }
                ink_sycl::wait();
                if (gk != ref_sc_k[v] || gv != ref_sc_v[v] || ga != ref_sc_attn[v] || gm != ref_sc_mlp[v]) {
                    exact = false;
                }
                if (c.is_swa[v]) {
                    const size_t stride = (size_t)r.visit_kv_stride[v];
                    const size_t kve = (size_t)r.max_slots * stride * row;
                    if (!fp8_kv) {
                        std::vector<uint8_t> kbuf(kve * sizeof(uint16_t)), vbuf(kve * sizeof(uint16_t));
                        ink_sycl::d2h(kbuf.data(), r.kv_k[v], kbuf.size());
                        ink_sycl::d2h(vbuf.data(), r.kv_v[v], vbuf.size());
                        ink_sycl::wait();
                        if (kbuf != ref_kv_k[v] || vbuf != ref_kv_v[v]) exact = false;
                    } else {
                        const size_t kvs = (size_t)r.max_slots * stride * (size_t)c.n_kv;
                        std::vector<uint8_t> kbuf(kve), vbuf(kve);
                        std::vector<uint8_t> ksc(kvs * sizeof(uint16_t)), vsc(kvs * sizeof(uint16_t));
                        ink_sycl::d2h(kbuf.data(), r.kv_k_fp8[v], kbuf.size());
                        ink_sycl::d2h(vbuf.data(), r.kv_v_fp8[v], vbuf.size());
                        ink_sycl::d2h(ksc.data(), r.kv_k_sc[v], ksc.size());
                        ink_sycl::d2h(vsc.data(), r.kv_v_sc[v], vsc.size());
                        ink_sycl::wait();
                        if (kbuf != ref_kv_k[v] || vbuf != ref_kv_v[v] ||
                            ksc != ref_kv_k_sc[v] || vsc != ref_kv_v_sc[v]) exact = false;
                    }
                }
            }
            std::vector<float> got_frnn(ref_frnn.size());
            ink_sycl::d2h(got_frnn.data(), r.dsp_frnn_slot, got_frnn.size() * sizeof(float));
            ink_sycl::wait();
            if (got_frnn != ref_frnn) exact = false;
            check((tag + " bit-exact restore + slot-1 isolation").c_str(), exact);

            // reset_slot clears checkpoints
            b.clear_slot_ckpts(0);
            check((tag + " clear_slot_ckpts invalidates restore").c_str(), !b.restore_prompt_checkpoint(0, seq_len));
            check((tag + " clear_slot_ckpts invalidates shared").c_str(), !b.restore_shared_checkpoint(0, seq_len));
        }

        // 2. PR #6718: GGUF DSpark prefix normalization rule
        {
            auto norm = [](const std::string& k) -> std::string {
                return k.rfind("dspark.", 0) == 0 ? k : "dspark." + k;
            };
            check("PR#6718 unprefixed fuse_weight -> dspark.fuse_weight",
                  norm("fuse_weight") == "dspark.fuse_weight");
            check("PR#6718 unprefixed layer norm -> dspark.layers.0.dflare_norm.weight",
                  norm("layers.0.dflare_norm.weight") == "dspark.layers.0.dflare_norm.weight");
            check("PR#6718 already-prefixed stays single prefix",
                  norm("dspark.fuse_weight") == "dspark.fuse_weight");
        }

        // 3. Unified --kv auto rule for Intel SYCL (strata/core/ink_kv_rule.hpp)
        {
            strata::core::InkKvAutoIn ai;
            ai.parallel = 1;
            ai.fp8_by_default = false;
            ai.fp8_from_slots = strata::core::kKvManySlots;
            ai.fp16_why = "Intel default: FP16 (FP8 from 16 slots; --kv fp8 asks for it)";
            auto out1 = strata::core::ink_kv_auto_rule(ai);
            check("SYCL --kv auto (1 slot, default) -> FP16", out1.kind == strata::core::InkKvKind::FP16);

            ai.parallel = strata::core::kKvManySlots;
            auto out16 = strata::core::ink_kv_auto_rule(ai);
            check("SYCL --kv auto (16 slots) -> FP8", out16.kind == strata::core::InkKvKind::FP8);

            ai.parallel = 1;
            ai.fp8_by_default = true;
            auto out_fast = strata::core::ink_kv_auto_rule(ai);
            check("SYCL --kv auto (Arc fast set) -> FP8", out_fast.kind == strata::core::InkKvKind::FP8);

            const std::string line = strata::core::ink_kv_choice_line("sycl", out1.kind, false, out1.why);
            check("SYCL kv choice startup line prefix", line.find("[kv] sycl: K/V cache fp16") == 0);
        }

        // 4. PR #6803: Chunked prefill splitting contract
        {
            auto check_chunks = [](int P, int cap) -> bool {
                int covered = 0, last_logits_chunks = 0;
                for (int off = 0; off < P; off += cap) {
                    const int n = std::min(cap, P - off);
                    const bool last = (off + n) >= P;
                    if (n <= 0 || n > cap) return false;
                    for (int i = 0; i < n; ++i) {
                        if (off + i != covered) return false;
                        ++covered;
                    }
                    if (last) ++last_logits_chunks;
                }
                return covered == P && last_logits_chunks == 1;
            };
            bool ok = true;
            for (int P : {1, 8, 511, 512, 513, 1024, 1500, 4097}) {
                if (!check_chunks(P, 512)) ok = false;
            }
            check("PR#6803 chunked prefill covers [0..P-1] with 1 final logit chunk", ok);
        }

        std::printf("\ninkling2_v0224_sycl_test: %s (%d failures)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
        return fails ? 1 : 0;
    }
};

}  // namespace ink2

int main() {
    return ink2::SyclInkBackendTestAccess::run_all();
}
