// include/strata/prefill/xmx_dense_gemm_table.hpp - pure-C++ dispatch table parser and matcher for
// STRATA_XMX_GEMM_TABLE / STRATA_XMX_GEMM_MODE (no SYCL headers required, so unit tests run on CPU).
//
// Table format (one rule per non-empty, non-'#' line; first matching rule wins):
//   <dtype> <N> <K> <T_min> <T_max> <kernel>
//
//   dtype  : f16 | fp16 | bf16 | * | any
//   N, K   : positive integer, or * | any | -1 (wildcard)
//   T_min  : non-negative integer
//   T_max  : integer >= T_min, or * | any (unbounded)
//   kernel : mkl | esimd16 | esimd | esimd32 | pk | jm | ours | plain | auto
#pragma once

#include <cctype>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace strata::prefill::xmxd {

enum class Elem { f16, bf16 };

enum class Kernel {
    auto_,
    mkl,
    esimd16,
    esimd32,
    pk,
    jm,
    plain,
};

struct DispatchRule {
    int dtype = -1;     // -1 = any, 0 = f16, 1 = bf16
    int64_t N = -1;     // -1 = any
    int64_t K = -1;     // -1 = any
    int64_t t_min = 0;
    int64_t t_max = 0;
    Kernel kernel = Kernel::auto_;
};

inline const char* kernel_name(Kernel k) {
    switch (k) {
        case Kernel::auto_:   return "auto";
        case Kernel::mkl:     return "mkl";
        case Kernel::esimd16: return "esimd16";
        case Kernel::esimd32: return "esimd32";
        case Kernel::pk:      return "pk";
        case Kernel::jm:      return "jm";
        case Kernel::plain:   return "plain";
    }
    return "auto";
}

namespace detail {

inline std::string to_lower_ascii(const char* s) {
    std::string out;
    if (!s) return out;
    out.reserve(std::strlen(s));
    for (; *s; ++s) out.push_back((char) std::tolower((unsigned char) *s));
    return out;
}

inline bool parse_dim_token(const std::string& tok, bool allow_wildcard, bool allow_zero, int64_t& out) {
    const std::string lo = to_lower_ascii(tok.c_str());
    if (allow_wildcard && (lo == "*" || lo == "any" || lo == "-1")) {
        out = -1;
        return true;
    }
    if (tok.empty()) return false;
    char* end = nullptr;
    const long long v = std::strtoll(tok.c_str(), &end, 10);
    if (!end || *end != '\0') return false;
    if (allow_zero ? (v < 0) : (v <= 0)) return false;
    out = (int64_t) v;
    return true;
}

}  // namespace detail

inline bool parse_kernel_name(const char* s, Kernel& out) {
    const std::string lo = detail::to_lower_ascii(s);
    if (lo == "auto" || lo == "table")                 { out = Kernel::auto_;   return true; }
    if (lo == "mkl" || lo == "onemkl")                 { out = Kernel::mkl;     return true; }
    if (lo == "esimd16" || lo == "esimd")              { out = Kernel::esimd16; return true; }
    if (lo == "esimd32")                               { out = Kernel::esimd32; return true; }
    if (lo == "pk")                                    { out = Kernel::pk;      return true; }
    if (lo == "jm" || lo == "ours" || lo == "xmx")     { out = Kernel::jm;      return true; }
    if (lo == "plain")                                 { out = Kernel::plain;   return true; }
    return false;
}

inline bool parse_dispatch_rule(const char* line, DispatchRule& out) {
    if (!line) return false;
    std::string clean(line);
    const size_t hash = clean.find('#');
    if (hash != std::string::npos) clean.resize(hash);

    std::istringstream iss(clean);
    std::string dt_s, n_s, k_s, t0_s, t1_s, kern_s, extra;
    if (!(iss >> dt_s >> n_s >> k_s >> t0_s >> t1_s >> kern_s)) return false;
    if (iss >> extra) return false;

    const std::string dt_lo = detail::to_lower_ascii(dt_s.c_str());
    int dt = -1;
    if (dt_lo == "f16" || dt_lo == "fp16")        dt = 0;
    else if (dt_lo == "bf16")                     dt = 1;
    else if (dt_lo == "*" || dt_lo == "any")      dt = -1;
    else return false;

    int64_t rn = -1, rk = -1, t0 = 0, t1 = 0;
    if (!detail::parse_dim_token(n_s, true, false, rn)) return false;
    if (!detail::parse_dim_token(k_s, true, false, rk)) return false;
    if (!detail::parse_dim_token(t0_s, false, true, t0)) return false;
    const std::string t1_lo = detail::to_lower_ascii(t1_s.c_str());
    if (t1_lo == "*" || t1_lo == "any") {
        t1 = std::numeric_limits<int64_t>::max();
    } else {
        if (!detail::parse_dim_token(t1_s, false, true, t1)) return false;
    }
    if (t1 < t0) return false;

    Kernel k = Kernel::auto_;
    if (!parse_kernel_name(kern_s.c_str(), k)) return false;

    out = DispatchRule{dt, rn, rk, t0, t1, k};
    return true;
}

inline std::vector<DispatchRule> load_dispatch_table(const char* path, bool* opened = nullptr) {
    std::vector<DispatchRule> rules;
    if (opened) *opened = false;
    if (!path || path[0] == '\0') return rules;
    std::ifstream f(path);
    if (!f) return rules;
    if (opened) *opened = true;
    std::string line;
    while (std::getline(f, line)) {
        DispatchRule r;
        if (parse_dispatch_rule(line.c_str(), r)) rules.push_back(r);
    }
    return rules;
}

inline Kernel match_dispatch_rules(const std::vector<DispatchRule>& rules, Elem e, int64_t N, int64_t T, int64_t K) {
    const int want_dt = (e == Elem::bf16) ? 1 : 0;
    for (const auto& r : rules) {
        if (r.dtype != -1 && r.dtype != want_dt) continue;
        if (r.N != -1 && r.N != N) continue;
        if (r.K != -1 && r.K != K) continue;
        if (T >= r.t_min && T <= r.t_max) return r.kernel;
    }
    return Kernel::auto_;
}

}  // namespace strata::prefill::xmxd
