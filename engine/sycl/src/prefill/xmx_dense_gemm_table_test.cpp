// CPU-only unit test for STRATA_XMX_GEMM_TABLE parsing and matching (no GPU needed).
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "strata/prefill/xmx_dense_gemm_table.hpp"

using namespace strata::prefill::xmxd;

static int bad = 0;
#define CHECK(cond, what) do { if (!(cond)) { std::printf("FAIL: %s\n", what); ++bad; } } while (0)

int main() {
    // 1. Kernel name parsing & aliases (case-insensitive)
    Kernel k = Kernel::auto_;
    CHECK(parse_kernel_name("mkl", k) && k == Kernel::mkl, "mkl");
    CHECK(parse_kernel_name("oneMKL", k) && k == Kernel::mkl, "oneMKL alias");
    CHECK(parse_kernel_name("esimd16", k) && k == Kernel::esimd16, "esimd16");
    CHECK(parse_kernel_name("esimd", k) && k == Kernel::esimd16, "esimd alias");
    CHECK(parse_kernel_name("ESIMD32", k) && k == Kernel::esimd32, "ESIMD32 case");
    CHECK(parse_kernel_name("pk", k) && k == Kernel::pk, "pk");
    CHECK(parse_kernel_name("jm", k) && k == Kernel::jm, "jm");
    CHECK(parse_kernel_name("ours", k) && k == Kernel::jm, "ours alias");
    CHECK(parse_kernel_name("plain", k) && k == Kernel::plain, "plain");
    CHECK(parse_kernel_name("auto", k) && k == Kernel::auto_, "auto");
    CHECK(!parse_kernel_name("bogus", k), "reject unknown kernel");

    // 2. Single-line rule parsing
    DispatchRule r;
    CHECK(parse_dispatch_rule("bf16 8192 2048 1 384 esimd16", r) &&
          r.dtype == 1 && r.N == 8192 && r.K == 2048 && r.t_min == 1 && r.t_max == 384 && r.kernel == Kernel::esimd16,
          "basic bf16 rule");
    CHECK(parse_dispatch_rule("  fp16 * -1 64 * pk  # inline comment", r) &&
          r.dtype == 0 && r.N == -1 && r.K == -1 && r.t_min == 64 &&
          r.t_max == std::numeric_limits<int64_t>::max() && r.kernel == Kernel::pk,
          "wildcards + inline comment");
    CHECK(parse_dispatch_rule("* any any 0 999999 ours", r) &&
          r.dtype == -1 && r.N == -1 && r.K == -1 && r.kernel == Kernel::jm,
          "any wildcards + ours alias");
    CHECK(!parse_dispatch_rule("# comment only", r), "reject comment");
    CHECK(!parse_dispatch_rule("   ", r), "reject blank");
    CHECK(!parse_dispatch_rule("bf16 8192 2048 512 128 esimd16", r), "reject t_max < t_min");
    CHECK(!parse_dispatch_rule("bf16 0 2048 1 128 esimd16", r), "reject N == 0");
    CHECK(!parse_dispatch_rule("bf16 8192 2048 1 128 esimd16 extra", r), "reject extra trailing token");
    CHECK(!parse_dispatch_rule("int8 8192 2048 1 128 esimd16", r), "reject invalid dtype");

    // 3. Matching order (first rule wins)
    std::vector<DispatchRule> rules;
    const char* lines[] = {
        "# Qwen4 test table",
        "bf16 8192 2048 1 384 esimd16",
        "bf16 8192 2048 385 1536 esimd32",
        "bf16 8192 2048 1537 * mkl",
        "f16  1024 2048 1 999999 pk",
        "*    *    *    1 64 jm",
    };
    for (const char* line : lines) {
        if (parse_dispatch_rule(line, r)) rules.push_back(r);
    }
    CHECK(rules.size() == 5, "parsed 5 rules");
    CHECK(match_dispatch_rules(rules, Elem::bf16, 8192, 64, 2048) == Kernel::esimd16, "specific beats wildcard");
    CHECK(match_dispatch_rules(rules, Elem::bf16, 8192, 384, 2048) == Kernel::esimd16, "inclusive t_max");
    CHECK(match_dispatch_rules(rules, Elem::bf16, 8192, 385, 2048) == Kernel::esimd32, "inclusive t_min");
    CHECK(match_dispatch_rules(rules, Elem::bf16, 8192, 4096, 2048) == Kernel::mkl, "unbounded t_max");
    CHECK(match_dispatch_rules(rules, Elem::f16, 1024, 2048, 2048) == Kernel::pk, "f16 exact match");
    CHECK(match_dispatch_rules(rules, Elem::f16, 256, 32, 2048) == Kernel::jm, "wildcard fallback");
    CHECK(match_dispatch_rules(rules, Elem::f16, 256, 128, 2048) == Kernel::auto_, "unmatched -> auto");

    // 4. File load round-trip
    const std::string tmp_path = "xmx_dense_gemm_table_test_tmp.txt";
    {
        std::ofstream f(tmp_path);
        f << "# test table\n";
        f << "bf16 256 8192 1 4096 esimd16\n";
        f << "bad line here\n";
        f << "f16 8192 256 1 * esimd32\n";
    }
    bool opened = false;
    auto loaded = load_dispatch_table(tmp_path.c_str(), &opened);
    std::remove(tmp_path.c_str());
    CHECK(opened && loaded.size() == 2, "file load ignores malformed line");
    CHECK(match_dispatch_rules(loaded, Elem::bf16, 256, 1024, 8192) == Kernel::esimd16, "file rule 1");
    CHECK(match_dispatch_rules(loaded, Elem::f16, 8192, 4096, 256) == Kernel::esimd32, "file rule 2");

    bool missing_opened = true;
    auto missing = load_dispatch_table("nonexistent_xmx_table_file_12345.txt", &missing_opened);
    CHECK(!missing_opened && missing.empty(), "missing file returns opened=false");

    if (bad == 0) std::printf("xmx_dense_gemm_table_test: all OK\n");
    return bad == 0 ? 0 : 1;
}
