// src/q4lite/sycl/port/q4_sy_serve.hpp - `strata-q4-lite --serve` for SYCL (Strata line protocol over Q4Engine).
#pragma once

#include "q4_engine.hpp"
#include "q4_mtp.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <io.h>
#define Q4_DUP _dup
#define Q4_DUP2 _dup2
#define Q4_FDOPEN _fdopen
#define Q4_FILENO _fileno
#else
#include <unistd.h>
#define Q4_DUP dup
#define Q4_DUP2 dup2
#define Q4_FDOPEN fdopen
#define Q4_FILENO fileno
#endif

namespace strata::q4lite {

struct SyServeCfg {
    int max_ctx = 8192;
    int chunk = 256;
    std::string model_base;
    std::string tier = "A";
    int loop_passes = 0;
    int layers = 40;
    int vocab = 248320;
    std::vector<int> eos = {248046, 248044};
    int vram_ranks = 0;
    int host_ranks = 0;
    double h2d_mb_per_tok = 0.0;
    MtpEngine* mtp = nullptr;
    int spec_k = 2;
};

namespace sy_serve_detail {

inline FILE* g_proto_out = nullptr;

inline void redirect_stdout_to_stderr() {
    if (g_proto_out) return;
    std::fflush(stdout);
    const int fd = Q4_DUP(Q4_FILENO(stdout));
    if (fd >= 0) {
        Q4_DUP2(Q4_FILENO(stderr), Q4_FILENO(stdout));
        g_proto_out = Q4_FDOPEN(fd, "w");
    }
}

inline void proto(const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    FILE* o = g_proto_out ? g_proto_out : stdout;
    std::fputs(buf, o);
    std::fputc('\n', o);
    std::fflush(o);
}

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class LineInput {
    struct State {
        std::atomic<bool> stop{false};
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> q;
        bool eof = false;
    };
    std::shared_ptr<State> st_ = std::make_shared<State>();

public:
    std::atomic<bool>& stop = st_->stop;
    void start() {
        std::thread([st = st_] {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") {
                    st->stop.store(true);
                    continue;
                }
                const bool quit = (line == "QUIT");
                {
                    std::lock_guard<std::mutex> lk(st->mu);
                    st->q.push_back(std::move(line));
                }
                st->cv.notify_one();
                if (quit) break;
            }
            {
                std::lock_guard<std::mutex> lk(st->mu);
                st->eof = true;
            }
            st->cv.notify_all();
        }).detach();
    }

    bool wait_next(std::string& out) {
        std::unique_lock<std::mutex> lk(st_->mu);
        st_->cv.wait(lk, [&] { return !st_->q.empty() || st_->eof; });
        if (st_->q.empty()) return false;
        out = std::move(st_->q.front());
        st_->q.pop_front();
        return true;
    }
};

struct GenReq {
    int max_new = 128;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    uint64_t seed = 42;
    float pen_repeat = 1.0f;
    float pen_freq = 0.0f;
    float pen_present = 0.0f;
    int pen_last_n = 64;
    int pen_from = 0;
    std::vector<int> ids;
};

inline bool parse_gen(const std::string& line, GenReq& req, std::string& err) {
    std::istringstream ss(line);
    std::string cmd;
    if (!(ss >> cmd) || cmd != "GEN") { err = "expected GEN"; return false; }
    if (!(ss >> req.max_new) || req.max_new < 0) { err = "bad max_new"; return false; }
    std::string tok;
    std::string ids_tok;
    while (ss >> tok) {
        const size_t eq = tok.find('=');
        if (eq != std::string::npos) {
            const std::string k = tok.substr(0, eq);
            const std::string v = tok.substr(eq + 1);
            if (k == "temperature") req.temperature = std::strtof(v.c_str(), nullptr);
            else if (k == "top_p") req.top_p = std::strtof(v.c_str(), nullptr);
            else if (k == "top_k") req.top_k = std::atoi(v.c_str());
            else if (k == "min_p") req.min_p = std::strtof(v.c_str(), nullptr);
            else if (k == "seed") req.seed = std::strtoull(v.c_str(), nullptr, 10);
            else if (k == "penalty_repeat") req.pen_repeat = std::strtof(v.c_str(), nullptr);
            else if (k == "penalty_freq") req.pen_freq = std::strtof(v.c_str(), nullptr);
            else if (k == "penalty_present") req.pen_present = std::strtof(v.c_str(), nullptr);
            else if (k == "penalty_last_n") req.pen_last_n = std::atoi(v.c_str());
            else if (k == "pen_from") req.pen_from = std::atoi(v.c_str());
            else if (k == "image") { err = "image: vision serve not wired in sycl port yet"; return false; }
        } else {
            ids_tok = tok;
        }
    }
    if (ids_tok.empty()) { err = "missing prompt ids"; return false; }
    std::stringstream is(ids_tok);
    std::string item;
    while (std::getline(is, item, ',')) {
        if (!item.empty()) req.ids.push_back(std::atoi(item.c_str()));
    }
    if (req.ids.empty()) { err = "empty prompt ids"; return false; }
    return true;
}

inline int sample_logits(std::vector<float>& lg, const GenReq& req, const std::vector<int>& history, std::mt19937_64& rng,
                         bool& nonfinite) {
    const int V = static_cast<int>(lg.size());
    nonfinite = false;
    for (int i = 0; i < V; ++i) {
        if (!std::isfinite(lg[i])) { nonfinite = true; return 0; }
    }
    // Apply repetition / frequency / presence penalties on recent window
    if (req.pen_last_n > 0 && (req.pen_repeat != 1.0f || req.pen_freq != 0.0f || req.pen_present != 0.0f)) {
        const int hlen = static_cast<int>(history.size());
        const int start = std::max(req.pen_from, hlen - req.pen_last_n);
        std::unordered_map<int, int> counts;
        for (int i = std::max(0, start); i < hlen; ++i) counts[history[i]]++;
        for (const auto& kv : counts) {
            if (kv.first < 0 || kv.first >= V) continue;
            float& v = lg[kv.first];
            if (req.pen_repeat != 1.0f) v = (v > 0.0f) ? (v / req.pen_repeat) : (v * req.pen_repeat);
            v -= req.pen_freq * static_cast<float>(kv.second) + req.pen_present;
        }
    }
    if (req.temperature <= 0.0f) {
        int best = 0;
        float bv = lg[0];
        for (int i = 1; i < V; ++i) {
            if (lg[i] > bv) { bv = lg[i]; best = i; }
        }
        return best;
    }
    const float inv_t = 1.0f / req.temperature;
    int k = (req.top_k > 0 && req.top_k < V) ? req.top_k : V;
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    if (k < V) {
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return lg[a] > lg[b]; });
        idx.resize(k);
    } else {
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    }
    const float m = lg[idx[0]];
    std::vector<double> probs(idx.size());
    double sum = 0.0;
    for (size_t i = 0; i < idx.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(lg[idx[i]] - m) * inv_t);
        sum += probs[i];
    }
    if (sum <= 0.0) return idx[0];
    for (double& p : probs) p /= sum;

    size_t keep = probs.size();
    if (req.min_p > 0.0f) {
        const double thr = probs[0] * req.min_p;
        while (keep > 1 && probs[keep - 1] < thr) --keep;
    }
    if (req.top_p > 0.0f && req.top_p < 1.0f) {
        double acc = 0.0;
        size_t cut = 1;
        for (size_t i = 0; i < keep; ++i) {
            acc += probs[i];
            cut = i + 1;
            if (acc >= req.top_p) break;
        }
        keep = cut;
    }
    double rsum = 0.0;
    for (size_t i = 0; i < keep; ++i) rsum += probs[i];
    std::uniform_real_distribution<double> uni(0.0, rsum);
    double u = uni(rng);
    for (size_t i = 0; i < keep; ++i) {
        u -= probs[i];
        if (u <= 0.0) return idx[i];
    }
    return idx[keep - 1];
}

}  // namespace sy_serve_detail

inline int run_serve_sycl(Q4Engine& eng, const SyServeCfg& cfg) {
    using namespace sy_serve_detail;
    redirect_stdout_to_stderr();

    auto is_eos = [&](int t) {
        for (int e : cfg.eos) if (t == e) return true;
        return false;
    };

    proto("INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=sycl model=%s layers=%d vocab=%d chunk=%d session_reuse=1 tier=%s vram_ranks=%d host_ranks=%d spec=%s images=0 loop=%d",
          cfg.model_base.c_str(), cfg.layers, cfg.vocab, cfg.chunk, cfg.tier.c_str(),
          cfg.vram_ranks, cfg.host_ranks, cfg.mtp ? "mtp" : "off", cfg.loop_passes);
    proto("READY %d stop", cfg.max_ctx);

    LineInput in;
    in.start();

    std::vector<int> resident;
    std::string line;
    while (in.wait_next(line)) {
        if (line.empty()) continue;
        if (line == "QUIT") break;
        if (line == "RESET") {
            eng.reset();
            resident.clear();
            proto("OK");
            continue;
        }
        GenReq req;
        std::string perr;
        if (!parse_gen(line, req, perr)) {
            proto("ERR %s", perr.c_str());
            continue;
        }
        in.stop.store(false);
        const int P = static_cast<int>(req.ids.size());
        if (P >= cfg.max_ctx) {
            proto("ERR prompt length %d exceeds max_ctx %d", P, cfg.max_ctx);
            continue;
        }

        // Prefix reuse check: only valid if new prompt strictly extends resident prefix (recurrent state cannot rewind).
        int reused = 0;
        if (!resident.empty() && static_cast<int>(resident.size()) < P) {
            bool match = true;
            for (size_t i = 0; i < resident.size(); ++i) {
                if (resident[i] != req.ids[i]) { match = false; break; }
            }
            if (match) reused = static_cast<int>(resident.size());
        }
        if (reused == 0) {
            eng.reset();
            resident.clear();
        } else {
            proto("RESUME %d", reused);
        }

        const bool greedy_fast = (req.temperature <= 0.0f && req.pen_repeat == 1.0f &&
                                  req.pen_freq == 0.0f && req.pen_present == 0.0f);
        std::mt19937_64 rng(req.seed);
        std::vector<int> history = req.ids;
        std::string err;

        const double t_pf0 = now_s();
        int done = reused;
        int first_tok = 0;
        bool cancelled = false;
        bool nonfinite = false;
        while (done < P) {
            if (in.stop.load()) { cancelled = true; break; }
            const int n = std::min(cfg.chunk, P - done);
            const bool last = (done + n == P);
            const double tc0 = now_s();
            if (last && req.max_new > 0) {
                if (greedy_fast) {
                    std::vector<int> top1;
                    if (!eng.forward_top1(req.ids.data() + done, n, top1, err)) {
                        proto("ERR forward: %s", err.c_str());
                        return 1;
                    }
                    first_tok = top1.back();
                } else {
                    std::vector<float> lg;
                    if (!eng.forward(req.ids.data() + done, n, 1, &lg, err)) {
                        proto("ERR forward: %s", err.c_str());
                        return 1;
                    }
                    first_tok = sample_logits(lg, req, history, rng, nonfinite);
                }
            } else {
                if (!eng.forward(req.ids.data() + done, n, 0, nullptr, err)) {
                    proto("ERR forward: %s", err.c_str());
                    return 1;
                }
            }
            const double cms = (now_s() - tc0) * 1000.0;
            done += n;
            proto("PP %d %d %.1f %.1f", done, P, cms, n / std::max(1e-9, cms / 1000.0));
        }
        const double pf_ms = (now_s() - t_pf0) * 1000.0;
        if (cancelled) {
            resident.clear();
            eng.reset();
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", P, pf_ms, reused);
            continue;
        }
        resident.assign(req.ids.begin(), req.ids.end());

        int made = 0;
        const char* reason = "length";
        const double t_dec0 = now_s();
        if (nonfinite) {
            reason = "nonfinite";
        } else if (req.max_new > 0) {
            int tok = first_tok;
            proto("T %d", tok);
            history.push_back(tok);
            ++made;
            if (is_eos(tok)) {
                reason = "stop";
            } else {
                std::vector<int> top1;
                std::vector<float> lg;
                while (made < req.max_new && eng.pos() + 1 < cfg.max_ctx) {
                    if (in.stop.load()) { reason = "cancel"; break; }
                    resident.push_back(tok);
                    if (greedy_fast) {
                        if (!eng.forward_top1(&tok, 1, top1, err)) {
                            proto("ERR forward: %s", err.c_str());
                            return 1;
                        }
                        tok = top1[0];
                    } else {
                        if (!eng.forward(&tok, 1, 1, &lg, err)) {
                            proto("ERR forward: %s", err.c_str());
                            return 1;
                        }
                        tok = sample_logits(lg, req, history, rng, nonfinite);
                        if (nonfinite) { reason = "nonfinite"; break; }
                    }
                    proto("T %d", tok);
                    history.push_back(tok);
                    ++made;
                    if (is_eos(tok)) { reason = "stop"; break; }
                }
            }
        }
        const double dec_ms = (now_s() - t_dec0) * 1000.0;
        const double pf_tps = (P - reused) / std::max(1e-9, pf_ms / 1000.0);
        const double dec_tps = std::max(0, made - 1) / std::max(1e-9, dec_ms / 1000.0);
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=%.2f ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.1f",
              cfg.h2d_mb_per_tok, dec_tps, pf_tps);
        proto("DONE %d %d %.1f %.1f %s 0 0 %d 0 0", made, P, pf_ms, dec_ms, reason, reused);
    }
    return 0;
}

}  // namespace strata::q4lite
