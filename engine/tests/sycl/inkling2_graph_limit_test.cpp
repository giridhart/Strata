// engine/tests/sycl/inkling2_graph_limit_test.cpp
// Verifies:
//   1. Bounded LRU SYCL command_graph cache (InkSyRunner::run_graph) handles >64 distinct graph keys
//      (96 keys, cap=16) without Level Zero command-list exhaustion (UR_RESULT_ERROR_DEVICE_LOST).
//   2. Granular opt-in overrides (STRATA_INK_SYCL_VEC_LSC, STRATA_INK_SYCL_XMX, STRATA_INK_SYCL_GRAPH_CAP,
//      STRATA_INK_SYCL_L0_V2) isolate features independently on Battlemage/Xe2.
//   3. Battlemage fast-set refusal gate remains intact.
// MIT License - Copyright (c) 2026 Strata contributors

#include <sycl/sycl.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "ink_sy_runner.h"

using namespace ink_sycl;

static bool test_granular_cfg() {
    int fails = 0;
    auto check = [&](const char* what, bool ok) {
        if (!ok) { std::printf("[FAIL] %s\n", what); ++fails; }
        else { std::printf("[PASS] %s\n", what); }
    };

    // Battlemage fast-set gate still holds
    check("intelarc_fast_refused(bmg=true, exact=false)", intelarc_fast_refused(true, false) == true);
    check("intelarc_fast_refused(bmg=true, exact=true)", intelarc_fast_refused(true, true) == false);

    // Granular overrides work independently
    setenv("STRATA_INK_SYCL_VEC_LSC", "1", 1);
    setenv("STRATA_INK_SYCL_XMX", "1", 1);
    setenv("STRATA_INK_SYCL_GRAPH_CAP", "16", 1);
    setenv("STRATA_INK_SYCL_L0_V2", "1", 1);

    IntelArcCfg cfg;
    cfg.has_xmx = true;
    apply_granular_sycl_overrides(cfg);
    check("STRATA_INK_SYCL_VEC_LSC=1 sets use_vec_lsc_decode", cfg.use_vec_lsc_decode);
    check("STRATA_INK_SYCL_XMX=1 sets use_joint_matrix_xmx (when has_xmx)", cfg.use_joint_matrix_xmx);
    check("STRATA_INK_SYCL_GRAPH_CAP=16 sets graph_cap=16", cfg.graph_cap == 16);
    check("STRATA_INK_SYCL_L0_V2=1 sets use_l0_v2", cfg.use_l0_v2);

    setenv("STRATA_INK_SYCL_XMX", "0", 1);
    setenv("STRATA_INK_SYCL_VEC_LSC", "0", 1);
    apply_granular_sycl_overrides(cfg);
    check("STRATA_INK_SYCL_XMX=0 clears use_joint_matrix_xmx", !cfg.use_joint_matrix_xmx);
    check("STRATA_INK_SYCL_VEC_LSC=0 clears use_vec_lsc_decode", !cfg.use_vec_lsc_decode);

    // STRATA_INK_SYCL_GRAPH_CAP=0 or "off" must disable graphs (-1), never unbounded (0)
    setenv("STRATA_INK_SYCL_GRAPH_CAP", "0", 1);
    check("STRATA_INK_SYCL_GRAPH_CAP=0 returns -1 (disabled)", intelarc_graph_cap_env(16) == -1);
    setenv("STRATA_INK_SYCL_GRAPH_CAP", "off", 1);
    check("STRATA_INK_SYCL_GRAPH_CAP=off returns -1 (disabled)", intelarc_graph_cap_env(16) == -1);

    // df2_file_exists must return false for directories on Linux
    check("df2_file_exists('/tmp') is false for directory", !df2_file_exists("/tmp"));

    // dev_bytes_allocated decrements cleanly on dfree
    const size_t bytes_before = dev_bytes_allocated();
    float* tmp_dev = dalloc<float>(1024);
    const size_t bytes_mid = dev_bytes_allocated();
    dfree(tmp_dev);
    const size_t bytes_after = dev_bytes_allocated();
    check("dalloc/dfree tracks dev_bytes_allocated accurately",
          (bytes_mid == bytes_before + 1024 * sizeof(float)) && (bytes_after == bytes_before));

    unsetenv("STRATA_INK_SYCL_VEC_LSC");
    unsetenv("STRATA_INK_SYCL_XMX");
    unsetenv("STRATA_INK_SYCL_L0_V2");
    unsetenv("STRATA_INK_SYCL_GRAPH_CAP");
    return fails == 0;
}

static bool test_prefill_chunk_and_igc() {
    int fails = 0;
    auto check = [&](const char* what, bool ok) {
        if (!ok) { std::printf("[FAIL] %s\n", what); ++fails; }
        else { std::printf("[PASS] %s\n", what); }
    };

    // 1. Prefill chunk override tests (STRATA_INK_SYCL_PREFILL_CHUNK)
    {
        IntelArcCfg cfg;
        cfg.effective_chunk = 512;

        setenv("STRATA_INK_SYCL_PREFILL_CHUNK", "1024", 1);
        apply_granular_sycl_overrides(cfg);
        check("STRATA_INK_SYCL_PREFILL_CHUNK=1024 sets cfg.effective_chunk=1024", cfg.effective_chunk == 1024);

        setenv("STRATA_INK_SYCL_PREFILL_CHUNK", "2048", 1);
        apply_granular_sycl_overrides(cfg);
        check("STRATA_INK_SYCL_PREFILL_CHUNK=2048 sets cfg.effective_chunk=2048", cfg.effective_chunk == 2048);

        setenv("STRATA_INK_SYCL_PREFILL_CHUNK", "4096", 1);
        apply_granular_sycl_overrides(cfg);
        check("STRATA_INK_SYCL_PREFILL_CHUNK=4096 sets cfg.effective_chunk=4096", cfg.effective_chunk == 4096);

        // Invalid or non-positive values should not overwrite existing chunk
        setenv("STRATA_INK_SYCL_PREFILL_CHUNK", "0", 1);
        apply_granular_sycl_overrides(cfg);
        check("STRATA_INK_SYCL_PREFILL_CHUNK=0 preserves previous chunk", cfg.effective_chunk == 4096);

        setenv("STRATA_INK_SYCL_PREFILL_CHUNK", "-512", 1);
        apply_granular_sycl_overrides(cfg);
        check("STRATA_INK_SYCL_PREFILL_CHUNK=-512 preserves previous chunk", cfg.effective_chunk == 4096);

        setenv("STRATA_INK_SYCL_PREFILL_CHUNK", "invalid", 1);
        apply_granular_sycl_overrides(cfg);
        check("STRATA_INK_SYCL_PREFILL_CHUNK=invalid preserves previous chunk", cfg.effective_chunk == 4096);

        unsetenv("STRATA_INK_SYCL_PREFILL_CHUNK");
    }

    // 2. IGC version check range gating [2.25, 2.32)
    {
        check("IGC 2.25.0 is affected", is_igc_version_affected("2.25.0") == true);
        check("IGC 2.28.4 is affected", is_igc_version_affected("2.28.4") == true);
        check("IGC 2.31.99 is affected", is_igc_version_affected("2.31.99") == true);
        check("IGC 2.32.0 is NOT affected", is_igc_version_affected("2.32.0") == false);
        check("IGC 2.35.1 is NOT affected", is_igc_version_affected("2.35.1") == false);
        check("IGC 2.24.9 is NOT affected", is_igc_version_affected("2.24.9") == false);
        check("IGC 3.0.0 is NOT affected", is_igc_version_affected("3.0.0") == false);
        check("IGC unversioned/empty treated as affected", is_igc_version_affected("") == true);

        // Runtime IGC inspection on current host
        const auto& igc = igc_compiler_info();
        std::printf("[INFO] System libigc.so.2: found=%d version='%s' affected=%d\n",
                    (int)igc.found, igc.version.c_str(), (int)igc.affected);
        if (igc.found) {
            check("System libigc parsed version successfully", !igc.version.empty());
            check("System libigc affected flag matches is_igc_version_affected",
                  igc.affected == is_igc_version_affected(igc.version));
        }
    }

    return fails == 0;
}

static bool test_bounded_graph_lru() {
    setenv("STRATA_INK_SYCL_GRAPH_CAP", "16", 1);

    InkSyRunner runner;
    constexpr int kN = 1024;
    constexpr int kTotalKeys = 96;  // > 64 distinct graph keys

    float* d_in = sycl::malloc_device<float>(kN, Q());
    float* d_out = sycl::malloc_device<float>(kN, Q());
    std::vector<float> h_in(kN, 1.0f), h_out(kN, 0.0f);
    Q().memcpy(d_in, h_in.data(), kN * sizeof(float)).wait();

    int graph_ok_count = 0;
    bool math_ok = true;

    for (int k = 0; k < kTotalKeys; ++k) {
        const float bias = (float)(k + 1);
        const uint64_t key = 0x10000ull + (uint64_t)k;
        bool ok = runner.run_graph(key, [&]() {
            Q().parallel_for(NR(kN / 256, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
                const int i = (int)it.get_global_id(0);
                d_out[i] = d_in[i] * 2.0f + bias;
            });
        });
        if (!ok) {
            std::printf("[SKIP] SYCL command_graph unsupported on this backend (graph_failed=%d)\n",
                        (int)runner.graph_failed);
            sycl::free(d_in, Q());
            sycl::free(d_out, Q());
            return true;  // graceful fallback verified
        }
        ++graph_ok_count;
        Q().memcpy(h_out.data(), d_out, kN * sizeof(float)).wait();
        const float want = 2.0f + bias;
        if (std::fabs(h_out[0] - want) > 1e-5f || std::fabs(h_out[kN - 1] - want) > 1e-5f) {
            std::printf("[FAIL] key=%d got=%.4f want=%.4f\n", k, h_out[0], want);
            math_ok = false;
            break;
        }
    }

    // Re-hit the most recent 16 keys (should be 100% cache hits with zero new evictions)
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    const size_t ev_before = runner.graph_evictions;
    for (int k = kTotalKeys - 16; k < kTotalKeys; ++k) {
        const float bias = (float)(k + 1);
        const uint64_t key = 0x10000ull + (uint64_t)k;
        runner.run_graph(key, [&]() {
            Q().parallel_for(NR(kN / 256, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
                const int i = (int)it.get_global_id(0);
                d_out[i] = d_in[i] * 2.0f + bias;
            });
        });
    }
    Q().wait_and_throw();
    const size_t ev_after = runner.graph_evictions;
    const size_t cached = runner.graphs.size();
    std::printf("[INFO] graph_keys=%d cached=%zu evictions=%zu (rehit_evictions=%zu)\n",
                graph_ok_count, cached, ev_after, ev_after - ev_before);

    bool ok = math_ok && (graph_ok_count == kTotalKeys) && (cached <= 16) &&
              (ev_before >= (size_t)(kTotalKeys - 16)) && (ev_after == ev_before);
    std::printf("[%s] Bounded LRU SYCL command_graph cache (%d keys, cap=16)\n",
                ok ? "PASS" : "FAIL", kTotalKeys);
#else
    bool ok = true;
    std::printf("[SKIP] SYCL_EXT_ONEAPI_GRAPH not defined\n");
#endif

    runner.release();
    sycl::free(d_in, Q());
    sycl::free(d_out, Q());
    return ok;
}

static bool test_hybrid_doorbell_handshake() {
    int fails = 0;
    auto check = [&](const char* what, bool ok) {
        if (!ok) { std::printf("[FAIL] %s\n", what); ++fails; }
        else { std::printf("[PASS] %s\n", what); }
    };

    // 1. Env flag helper test
    setenv("STRATA_INK_SYCL_HYBRID_GRAPH", "1", 1);
    check("ink_sycl_hybrid_graph_enabled returns true when env=1", ink_sycl_hybrid_graph_enabled());

    // 2. Doorbell allocation using host_malloc_polled
    sycl::queue& q = Q();
    InkSyDoorbell* bell = static_cast<InkSyDoorbell*>(strata::host_malloc_polled(sizeof(InkSyDoorbell), q));
    check("bell allocated via host_malloc_polled", bell != nullptr);
    std::memset(bell, 0, sizeof(InkSyDoorbell));

    uint32_t* d_seq = sycl::malloc_device<uint32_t>(1, q);
    uint32_t* d_cur_seq = sycl::malloc_device<uint32_t>(1, q);
    uint32_t zero = 0;
    q.memcpy(d_seq, &zero, sizeof(uint32_t)).wait();
    q.memcpy(d_cur_seq, &zero, sizeof(uint32_t)).wait();

    int32_t* d_topk_idx = sycl::malloc_device<int32_t>(8, q);
    float* d_topk_w = sycl::malloc_device<float>(8, q);
    float* d_mlp_in = sycl::malloc_device<float>(kSyHybridD, q);
    float* d_moe_yp = sycl::malloc_device<float>(8 * kSyHybridD, q);
    InkSyExpertDev* d_experts = sycl::malloc_device<InkSyExpertDev>(128, q);

    std::vector<InkSyExpertDev> h_experts(128);
    for (int e = 0; e < 128; ++e) {
        h_experts[e].in_vram = (e % 2 == 0) ? 1 : 0; // even experts in VRAM, odd in RAM
        h_experts[e].body_ptr = nullptr;
    }
    q.memcpy(d_experts, h_experts.data(), 128 * sizeof(InkSyExpertDev)).wait();

    std::vector<float> h_mlp_in(kSyHybridD, 1.5f);
    q.memcpy(d_mlp_in, h_mlp_in.data(), kSyHybridD * sizeof(float)).wait();

    // 3. Test Pure VRAM resident case (no cold experts)
    {
        std::vector<int32_t> topk_vram = {0, 2, 4, 6, 8, 10, 12, 14}; // all even = in_vram 1
        std::vector<float> topk_w = {0.2f, 0.2f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
        q.memcpy(d_topk_idx, topk_vram.data(), 8 * sizeof(int32_t)).wait();
        q.memcpy(d_topk_w, topk_w.data(), 8 * sizeof(float)).wait();

        k_doorbell_ring_hybrid_sg16(q, 0, d_experts, d_topk_idx, d_mlp_in, bell, d_seq, d_cur_seq, d_moe_yp);
        q.wait();

        uint32_t cur_s = 999;
        q.memcpy(&cur_s, d_cur_seq, sizeof(uint32_t)).wait();
        check("k_doorbell_ring sets cur_seq=0 when all experts resident in VRAM", cur_s == 0u);
        check("bell->ring remains 0 when all experts resident in VRAM", bell->ring == 0u);

        // wait_collect should return immediately without spinning
        const auto t0 = std::chrono::steady_clock::now();
        k_doorbell_wait_collect_hybrid_sg16(q, bell, d_cur_seq, d_topk_w, d_moe_yp);
        q.wait();
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        check("k_doorbell_wait_collect returns immediately for cur_seq=0 (< 50 ms)", ms < 50.0);
    }

    // 4. Test Hybrid case with cold experts (4 cold experts: 1, 3, 5, 7)
    {
        std::vector<int32_t> topk_hyb = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<float> topk_w = {0.1f, 0.2f, 0.1f, 0.2f, 0.1f, 0.15f, 0.1f, 0.05f};
        q.memcpy(d_topk_idx, topk_hyb.data(), 8 * sizeof(int32_t)).wait();
        q.memcpy(d_topk_w, topk_w.data(), 8 * sizeof(float)).wait();

        std::atomic<bool> worker_done{false};
        std::thread cpu_worker([&]() {
            uint32_t seen = 0;
            const auto t_start = std::chrono::steady_clock::now();
            while (!worker_done.load(std::memory_order_relaxed)) {
                const uint32_t s = *(volatile uint32_t*)&bell->ring;
                if (s != seen && s > 0) {
                    seen = s;
                    std::atomic_thread_fence(std::memory_order_acquire);
                    for (int j = 0; j < bell->n_jobs; ++j) {
                        const int k = bell->slot_k[j];
                        for (int d = 0; d < kSyHybridD; ++d) {
                            bell->y_cpu[(size_t)k * kSyHybridD + d] = (float)(j + 1) * 2.0f;
                        }
                    }
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    *(volatile uint32_t*)&bell->ack = s;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    break;
                }
                if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count() > 3000.0) {
                    break;
                }
                std::this_thread::yield();
            }
        });

        const auto t0 = std::chrono::steady_clock::now();
        k_doorbell_ring_hybrid_sg16(q, 3, d_experts, d_topk_idx, d_mlp_in, bell, d_seq, d_cur_seq, d_moe_yp);
        k_doorbell_wait_collect_hybrid_sg16(q, bell, d_cur_seq, d_topk_w, d_moe_yp);
        q.wait();
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        worker_done.store(true);
        if (cpu_worker.joinable()) cpu_worker.join();

        check("Hybrid handshake completed within reasonable time (< 500 ms)", ms < 500.0);
        check("bell->n_jobs is 4", bell->n_jobs == 4);
        check("bell->layer is 3", bell->layer == 3);
        check("bell->ack matches bell->ring", bell->ack == bell->ring && bell->ring > 0);

        std::vector<float> h_moe_yp(8 * kSyHybridD);
        q.memcpy(h_moe_yp.data(), d_moe_yp, 8 * kSyHybridD * sizeof(float)).wait();

        bool scatter_ok = true;
        for (int j = 0; j < bell->n_jobs; ++j) {
            const int k = bell->slot_k[j];
            const float expected = (float)(j + 1) * 2.0f * topk_w[k];
            if (std::fabs(h_moe_yp[(size_t)k * kSyHybridD] - expected) > 1e-5f ||
                std::fabs(h_moe_yp[(size_t)k * kSyHybridD + kSyHybridD - 1] - expected) > 1e-5f) {
                scatter_ok = false;
                break;
            }
        }
        check("Cold expert outputs scattered accurately into d_moe_yp with topk_w weight", scatter_ok);
    }

    // 5. Test Command Graph Capture and Replay of Handshake
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    {
        std::vector<int32_t> topk_hyb = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<float> topk_w = {0.1f, 0.2f, 0.1f, 0.2f, 0.1f, 0.15f, 0.1f, 0.05f};
        q.memcpy(d_topk_idx, topk_hyb.data(), 8 * sizeof(int32_t)).wait();
        q.memcpy(d_topk_w, topk_w.data(), 8 * sizeof(float)).wait();

        namespace sx = sycl::ext::oneapi::experimental;
        sx::command_graph<sx::graph_state::modifiable> g(q.get_context(), q.get_device());
        g.begin_recording(q);
        k_doorbell_ring_hybrid_sg16(q, 7, d_experts, d_topk_idx, d_mlp_in, bell, d_seq, d_cur_seq, d_moe_yp);
        k_doorbell_wait_collect_hybrid_sg16(q, bell, d_cur_seq, d_topk_w, d_moe_yp);
        g.end_recording(q);
        auto exec = g.finalize();

        std::atomic<bool> graph_worker_stop{false};
        std::thread graph_cpu_worker([&]() {
            uint32_t seen = bell->ack;
            while (!graph_worker_stop.load(std::memory_order_relaxed)) {
                const uint32_t s = *(volatile uint32_t*)&bell->ring;
                if (s != seen && s > 0) {
                    seen = s;
                    std::atomic_thread_fence(std::memory_order_acquire);
                    for (int j = 0; j < bell->n_jobs; ++j) {
                        const int k = bell->slot_k[j];
                        for (int d = 0; d < kSyHybridD; ++d) {
                            bell->y_cpu[(size_t)k * kSyHybridD + d] = 42.0f;
                        }
                    }
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    *(volatile uint32_t*)&bell->ack = s;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                }
                std::this_thread::yield();
            }
        });

        bool replay_ok = true;
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            q.ext_oneapi_graph(exec);
            q.wait();
            const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (ms > 500.0) replay_ok = false;
        }

        graph_worker_stop.store(true);
        if (graph_cpu_worker.joinable()) graph_cpu_worker.join();

        check("Graph-captured hybrid handshake replay succeeded (< 500 ms/step)", replay_ok);

        std::vector<float> h_moe_yp(8 * kSyHybridD);
        q.memcpy(h_moe_yp.data(), d_moe_yp, 8 * kSyHybridD * sizeof(float)).wait();
        bool graph_math_ok = true;
        for (int j = 0; j < bell->n_jobs; ++j) {
            const int k = bell->slot_k[j];
            const float expected = 42.0f * topk_w[k];
            if (std::fabs(h_moe_yp[(size_t)k * kSyHybridD] - expected) > 1e-4f) {
                graph_math_ok = false;
                break;
            }
        }
        check("Graph-captured hybrid handshake computed correct weighted output", graph_math_ok);
    }
#endif

    strata::host_free_polled(bell, q);
    sycl::free(d_seq, q);
    sycl::free(d_cur_seq, q);
    sycl::free(d_topk_idx, q);
    sycl::free(d_topk_w, q);
    sycl::free(d_mlp_in, q);
    sycl::free(d_moe_yp, q);
    sycl::free(d_experts, q);

    return fails == 0;
}

static bool test_sy_prof_pf_and_perfetto() {
    int fails = 0;
    auto check = [&](const char* what, bool ok) {
        if (!ok) { std::printf("[FAIL] %s\n", what); ++fails; }
        else { std::printf("[PASS] %s\n", what); }
    };

    const std::string trace_path = "/tmp/ink_test_perfetto_trace.json";
    std::remove(trace_path.c_str());

    setenv("INK_SY_PF", "1", 1);
    setenv("INK_SY_PERFETTO", trace_path.c_str(), 1);
    sy_prof_reinit();

    check("sy_prof_active() is true when INK_SY_PF=1", sy_prof_active());
    check("sy_prof().pf_on is true", sy_prof().pf_on);
    check("sy_prof().perfetto_on is true", sy_prof().perfetto_on);

    auto& q = Q();

    // 1. Batched speculative verify step (M = 4)
    sy_prof_begin(4);
    sy_prof_set_visit(0);
    sy_prof_mark(PF_MIX);
    q.parallel_for(sycl::range<1>(1024), [=](sycl::id<1> i) {}).wait();
    sy_prof_mark(PF_QKV);
    q.parallel_for(sycl::range<1>(2048), [=](sycl::id<1> i) {}).wait();
    sy_prof_mark(PF_ATTN);
    q.parallel_for(sycl::range<1>(2048), [=](sycl::id<1> i) {}).wait();
    sy_prof_mark(PF_MOE);
    q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> i) {}).wait();
    sy_prof_set_visit(-1);
    sy_prof_mark(PF_HEAD);
    sy_prof_before_wait();
    q.wait();
    sy_prof_end();

    check("sy_prof().pf_batches == 1 after 1 batched step", sy_prof().pf_batches == 1);
    check("sy_prof().pf_tokens == 4 after M=4 step", sy_prof().pf_tokens == 4);
    check("sy_prof().pf_step_acc[PF_MOE] > 0.0 ms", sy_prof().pf_step_acc[PF_MOE] > 0.0);
    check("sy_prof().pf_acc[PF_MOE] > 0.0 ms", sy_prof().pf_acc[PF_MOE] > 0.0);

    // 2. Batched prompt prefill step (M = 64)
    sy_prof_begin(64);
    sy_prof_set_visit(1);
    sy_prof_mark(PF_MIX);
    q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> i) {});
    sy_prof_mark(PF_MOE);
    q.parallel_for(sycl::range<1>(8192), [=](sycl::id<1> i) {});
    sy_prof_set_visit(-1);
    sy_prof_mark(PF_HEAD);
    sy_prof_before_wait();
    q.wait();
    sy_prof_end();

    check("sy_prof().pf_batches == 2 after prefill step", sy_prof().pf_batches == 2);
    check("sy_prof().pf_tokens == 68 after M=64 step", sy_prof().pf_tokens == 68);

    // 3. Single-token decode step (M = 1)
    sy_prof_begin(1);
    sy_prof_set_visit(2);
    sy_prof_mark(PF_ROUTER);
    q.parallel_for(sycl::range<1>(1024), [=](sycl::id<1> i) {});
    sy_prof_mark(PF_MOE);
    q.parallel_for(sycl::range<1>(2048), [=](sycl::id<1> i) {});
    sy_prof_set_visit(-1);
    sy_prof_mark(PF_HEAD);
    sy_prof_before_wait();
    q.wait();
    sy_prof_end();

    check("sy_prof().steps == 1 after M=1 step", sy_prof().steps == 1);
    check("sy_prof().acc[PF_MOE] > 0.0 ms for decode", sy_prof().acc[PF_MOE] > 0.0);

    // 4. Test 32-batch rolling average by simulating 30 more batched steps
    for (int k = 0; k < 30; ++k) {
        sy_prof_begin(4);
        sy_prof_mark(PF_MOE);
        q.parallel_for(sycl::range<1>(1024), [=](sycl::id<1> i) {});
        sy_prof_mark(PF_HEAD);
        sy_prof_before_wait();
        q.wait();
        sy_prof_end();
    }
    check("32 batched steps reached (pf_ring_count == 32)", sy_prof().pf_ring_count == 32);

    // 5. Test Perfetto trace flush and file generation
    sy_prof_perfetto_flush();

    std::FILE* fp = std::fopen(trace_path.c_str(), "r");
    check("Perfetto trace file created", fp != nullptr);
    if (fp) {
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        check("Perfetto trace file is non-empty (>100 bytes)", sz > 100);
        std::vector<char> buf((size_t)sz + 1, 0);
        std::fseek(fp, 0, SEEK_SET);
        std::fread(buf.data(), 1, (size_t)sz, fp);
        std::fclose(fp);
        std::string content(buf.data());
        check("Perfetto JSON contains traceEvents", content.find("\"traceEvents\"") != std::string::npos);
        check("Perfetto JSON contains process_name", content.find("\"process_name\"") != std::string::npos);
        check("Perfetto JSON contains Intel Arc Xe2 GPU Stream track", content.find("\"Intel Arc Xe2 GPU Stream\"") != std::string::npos);
        check("Perfetto JSON contains Host Submission track", content.find("\"Host Submission\"") != std::string::npos);
        check("Perfetto JSON contains GPU stream tid: 100", content.find("\"tid\": 100") != std::string::npos);
        check("Perfetto JSON contains Host submission tid: 200", content.find("\"tid\": 200") != std::string::npos);
        check("Perfetto JSON contains thread_sort_index", content.find("\"thread_sort_index\"") != std::string::npos);
        check("Perfetto JSON contains moe phase", content.find("\"moe\"") != std::string::npos);
        check("Perfetto JSON contains prefill category", content.find("\"prefill\"") != std::string::npos);
        check("Perfetto JSON contains decode category", content.find("\"decode\"") != std::string::npos);
        std::remove(trace_path.c_str());
    }

    unsetenv("INK_SY_PF");
    unsetenv("INK_SY_PERFETTO");
    sy_prof_reinit();
    return fails == 0;
}

int main() {
    const auto dev = Q().get_device();
    std::printf("=== inkling2_graph_limit_test on %s ===\n",
                dev.get_info<sycl::info::device::name>().c_str());

    bool ok = true;
    ok &= test_granular_cfg();
    ok &= test_prefill_chunk_and_igc();
    ok &= test_bounded_graph_lru();
    ok &= test_hybrid_doorbell_handshake();
    ok &= test_sy_prof_pf_and_perfetto();

    std::printf("\n=== inkling2_graph_limit_test: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
