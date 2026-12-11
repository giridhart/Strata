#!/usr/bin/env python3
"""Interleaved end-to-end A/B benchmark harness for Qwen4-35B-A3B on Intel Arc B580 (upstream SYCL engine).

Compares stock upstream dense GEMM (oneMKL) vs STRATA_DENSE_XMX=1 vs STRATA_XMX_GEMM_TABLE=<path>
(and optional per-kernel modes or decode switches), verifies greedy output token parity against the
baseline arm, and summarizes median prefill/decode tok/s and TTFT across interleaved rounds.

Example:
  python3 engine/sycl/tools/ab_qwen4_b580.py \
    --strata /path/to/build/strata \
    --pack /path/to/pack \
    --native /path/to/GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    --table /path/to/q4_xmx_gemm_table.txt \
    --prompt-tokens 4096 --max-new 64 --rounds 3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Env vars cleared from the inherited environment before each arm so stale exports cannot bias A/B runs.
CLEAN_ENV_KEYS = (
    "STRATA_DENSE_XMX",
    "STRATA_XMX_GEMM_TABLE",
    "STRATA_XMX_GEMM_MODE",
    "STRATA_XMX_GEMM_VERBOSE",
    "STRATA_DENSE_GEMM_ESIMD",
    "STRATA_DENSE_GEMM_PK",
    "STRATA_DENSE_GEMM_PLAIN",
    "STRATA_VERIFY_NO_HOST",
    "STRATA_VERIFY_DEVICE_PLAN",
    "STRATA_VERIFY_QDEDUP",
    "STRATA_LFUSE",
    "STRATA_QFUSE",
    "STRATA_ONE_TOKEN_COMMIT",
)

RE_OUTPUT = re.compile(r"^output\s*:\s*(.*)$", re.MULTILINE)
RE_PREFILL = re.compile(
    r"^prefill\s+(\d+)\s+tokens\s+in\s+([0-9.]+)\s+ms\s+->\s+([0-9.]+)\s+tok/s"
    r"(?:\s+\(time to first token\s+([0-9.]+)\s+ms\))?",
    re.MULTILINE,
)
RE_DECODE = re.compile(
    r"^decode\s+(\d+)\s+tokens\s+in\s+([0-9.]+)\s+ms\s+->\s+([0-9.]+)\s+tok/s",
    re.MULTILINE,
)
RE_TABLE_LOADED = re.compile(r"strata xmx_dense_gemm: loaded (\d+) dispatch rules from (.+)")
RE_PREFILL_TIMING = re.compile(r"(prefill timing:[^\n]+)")


@dataclass
class Arm:
    name: str
    env: Dict[str, str] = field(default_factory=dict)


@dataclass
class RunResult:
    arm: str
    round_idx: int
    returncode: int
    wall_s: float
    prefill_tokens: int = 0
    prefill_ms: float = 0.0
    prefill_tps: float = 0.0
    ttft_ms: float = 0.0
    decode_tokens: int = 0
    decode_ms: float = 0.0
    decode_tps: float = 0.0
    output_tokens: List[int] = field(default_factory=list)
    table_rules_loaded: Optional[int] = None
    prefill_timing_line: str = ""
    stderr_tail: str = ""


def parse_custom_arm(spec: str) -> Arm:
    if ":" not in spec:
        return Arm(name=spec.strip(), env={})
    name, rest = spec.split(":", 1)
    env: Dict[str, str] = {}
    for item in rest.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"Invalid --arm env pair '{item}' (expected KEY=VAL)")
        k, v = item.split("=", 1)
        env[k.strip()] = v.strip()
    return Arm(name=name.strip(), env=env)


def build_arms(args: argparse.Namespace) -> List[Arm]:
    if args.arm:
        return [parse_custom_arm(s) for s in args.arm]

    arms: List[Arm] = []
    if args.suite in ("gemm", "all"):
        arms.append(Arm("stock_mkl", {}))
        arms.append(Arm("dense_xmx", {"STRATA_DENSE_XMX": "1"}))
        if args.table:
            tbl = str(Path(args.table).resolve())
            arms.append(Arm("xmx_table", {"STRATA_XMX_GEMM_TABLE": tbl}))
            if args.table_no_mkl:
                arms.append(Arm("xmx_table_nomkl", {"STRATA_DENSE_XMX": "1", "STRATA_XMX_GEMM_TABLE": tbl}))
        if args.all_modes:
            for mode in ("esimd16", "esimd32", "pk", "jm"):
                arms.append(Arm(f"mode_{mode}", {"STRATA_XMX_GEMM_MODE": mode}))

    if args.suite in ("decode", "all"):
        base_env: Dict[str, str] = {}
        if args.table and args.suite == "decode":
            base_env["STRATA_XMX_GEMM_TABLE"] = str(Path(args.table).resolve())
        if args.suite == "decode":
            arms.append(Arm("stock_decode", dict(base_env)))
        arms.append(Arm("qdedup", {**base_env, "STRATA_VERIFY_QDEDUP": "1"}))
        arms.append(Arm("lfuse_qfuse", {**base_env, "STRATA_LFUSE": "1", "STRATA_QFUSE": "1"}))
        arms.append(Arm("one_tok_commit", {**base_env, "STRATA_ONE_TOKEN_COMMIT": "1"}))
        arms.append(
            Arm(
                "decode_combo",
                {
                    **base_env,
                    "STRATA_VERIFY_QDEDUP": "1",
                    "STRATA_LFUSE": "1",
                    "STRATA_QFUSE": "1",
                    "STRATA_ONE_TOKEN_COMMIT": "1",
                },
            )
        )
    return arms


def make_synthetic_tokens(n_tokens: int) -> str:
    """Deterministic, varied token ID sequence inside Qwen's regular vocab range (no special tokens)."""
    # LCG over [1000, 31000) so the prompt is non-periodic (avoids trivial suffix-draft collapse).
    x = 123456789
    toks: List[str] = []
    for _ in range(n_tokens):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        toks.append(str(1000 + (x % 30000)))
    return ",".join(toks)


def find_expert_profile(pack_dir: str) -> str:
    pack = Path(pack_dir)
    for base in (pack, pack.parent):
        for name in ("profile.bin", "profile.json", "expert_profile.bin", "expert_profile.json"):
            cand = base / name
            if cand.is_file():
                return str(cand)
    return ""


def build_command(args: argparse.Namespace, tokens_file: str, expert_profile: str, eff_spec: int) -> List[str]:
    cmd = [
        str(args.strata),
        "--pack", str(args.pack),
        "--tokens-file", tokens_file,
        "--max-new", str(args.max_new),
        "--max-context", str(args.max_context),
        "--prefill", str(args.prefill),
        "--kv", args.kv,
        "--ple-io", args.ple_io,
        "--greedy",
    ]
    if args.native:
        cmd.extend(["--native", str(args.native)])
    if args.ple_gguf:
        cmd.extend(["--ple-gguf", str(args.ple_gguf)])
    if args.expert_cache and args.expert_cache != "0":
        cmd.extend(["--expert-cache", str(args.expert_cache)])
    if expert_profile:
        cmd.extend(["--expert-profile", expert_profile])
    if eff_spec >= 2:
        cmd.extend(["--spec", str(eff_spec)])
    if args.stream_experts:
        cmd.append("--stream-experts")
    if args.pool_workers > 0:
        cmd.extend(["--pool-workers", str(args.pool_workers)])
    for extra in args.extra_arg:
        cmd.append(extra)
    return cmd


def run_once(cmd: List[str], arm: Arm, round_idx: int, timing: bool, timeout_s: int) -> RunResult:
    env = os.environ.copy()
    for k in CLEAN_ENV_KEYS:
        env.pop(k, None)
    env.setdefault("SYCL_CACHE_PERSISTENT", "1")
    if timing:
        env["STRATA_PREFILL_TIMING"] = "1"
        env["STRATA_DECODE_TIMING"] = "1"
    env.update(arm.env)

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
    )
    wall = time.monotonic() - t0
    res = RunResult(arm=arm.name, round_idx=round_idx, returncode=proc.returncode, wall_s=wall)

    out_m = RE_OUTPUT.search(proc.stdout)
    if out_m:
        raw = out_m.group(1).strip()
        if raw:
            res.output_tokens = [int(x) for x in raw.split()]

    pf_m = RE_PREFILL.search(proc.stdout)
    if pf_m:
        res.prefill_tokens = int(pf_m.group(1))
        res.prefill_ms = float(pf_m.group(2))
        res.prefill_tps = float(pf_m.group(3))
        res.ttft_ms = float(pf_m.group(4)) if pf_m.group(4) else 0.0

    dc_m = RE_DECODE.search(proc.stdout)
    if dc_m:
        res.decode_tokens = int(dc_m.group(1))
        res.decode_ms = float(dc_m.group(2))
        res.decode_tps = float(dc_m.group(3))

    tbl_m = RE_TABLE_LOADED.search(proc.stderr)
    if tbl_m:
        res.table_rules_loaded = int(tbl_m.group(1))

    pt_m = RE_PREFILL_TIMING.search(proc.stderr)
    if pt_m:
        res.prefill_timing_line = pt_m.group(1).strip()

    if proc.returncode != 0:
        lines = proc.stderr.strip().splitlines()
        res.stderr_tail = "\n".join(lines[-15:])
    return res


def token_parity_label(ref: List[int], got: List[int]) -> str:
    if not ref or not got:
        return "n/a"
    if ref == got:
        return f"EXACT ({len(got)}/{len(ref)})"
    n = min(len(ref), len(got))
    first_diff = next((i for i in range(n) if ref[i] != got[i]), n)
    return f"prefix {first_diff}/{len(ref)} (diff@{first_diff})"


def print_summary(arms: List[Arm], results: List[RunResult]) -> None:
    by_arm: Dict[str, List[RunResult]] = {a.name: [] for a in arms}
    for r in results:
        by_arm[r.arm].append(r)

    base_name = arms[0].name
    base_ok = [r for r in by_arm[base_name] if r.returncode == 0]
    base_pf = statistics.median([r.prefill_tps for r in base_ok if r.prefill_tps > 0]) if base_ok else 0.0
    base_dc = statistics.median([r.decode_tps for r in base_ok if r.decode_tps > 0]) if base_ok else 0.0
    base_tokens = base_ok[0].output_tokens if base_ok else []

    print("\n================ A/B SUMMARY (median across rounds) ================")
    header = (
        f"{'arm':<18} {'ok':>4} {'prefill tok/s':>14} {'vs base':>8} "
        f"{'decode tok/s':>13} {'vs base':>8} {'TTFT ms':>9}  {'greedy parity'}"
    )
    print(header)
    print("-" * len(header))
    for a in arms:
        runs = by_arm[a.name]
        ok = [r for r in runs if r.returncode == 0]
        if not ok:
            print(f"{a.name:<18} {f'0/{len(runs)}':>4} {'FAILED':>14}")
            continue
        pf_med = statistics.median([r.prefill_tps for r in ok if r.prefill_tps > 0]) if any(r.prefill_tps > 0 for r in ok) else 0.0
        dc_med = statistics.median([r.decode_tps for r in ok if r.decode_tps > 0]) if any(r.decode_tps > 0 for r in ok) else 0.0
        ttft_med = statistics.median([r.ttft_ms for r in ok if r.ttft_ms > 0]) if any(r.ttft_ms > 0 for r in ok) else 0.0
        pf_rel = f"{(pf_med / base_pf) - 1.0:+.1%}" if base_pf > 0 and pf_med > 0 else "  -"
        dc_rel = f"{(dc_med / base_dc) - 1.0:+.1%}" if base_dc > 0 and dc_med > 0 else "  -"
        if a.name == base_name:
            pf_rel = "base"
            dc_rel = "base"
        parity = "baseline" if a.name == base_name else token_parity_label(base_tokens, ok[0].output_tokens)
        print(
            f"{a.name:<18} {f'{len(ok)}/{len(runs)}':>4} "
            f"{pf_med:14.1f} {pf_rel:>8} "
            f"{dc_med:13.2f} {dc_rel:>8} "
            f"{ttft_med:9.1f}  {parity}"
        )


def main() -> int:
    p = argparse.ArgumentParser(description="Interleaved Qwen4 B580 A/B benchmark for STRATA_XMX_GEMM_TABLE")
    p.add_argument("--strata", required=True, help="Path to compiled SYCL strata binary")
    p.add_argument("--pack", required=True, help="Path to pack directory")
    p.add_argument("--native", default="", help="Path to native GGUF shard 1 (for IQ packs)")
    p.add_argument("--ple-gguf", default="", help="Optional PLE GGUF path")
    p.add_argument("--table", default="", help="Path to STRATA_XMX_GEMM_TABLE file")
    p.add_argument("--table-no-mkl", action="store_true", help="Also add a STRATA_DENSE_XMX=1 + table arm")
    p.add_argument("--suite", choices=("gemm", "decode", "all"), default="gemm", help="Preset arm suite")
    p.add_argument("--all-modes", action="store_true", help="Also benchmark forced esimd16/esimd32/pk/jm arms")
    p.add_argument(
        "--arm",
        action="append",
        default=[],
        help="Custom arm 'NAME:K1=V1,K2=V2' (repeatable; overrides --suite when specified)",
    )
    p.add_argument("--tokens-file", default="", help="Pre-tokenized prompt file (commas or whitespace)")
    p.add_argument("--prompt-tokens", type=int, default=4096, help="Synthetic prompt length if --tokens-file omitted")
    p.add_argument("--max-new", type=int, default=64, help="Tokens to decode per run (default: 64)")
    p.add_argument("--max-context", type=int, default=65536, help="KV cache context capacity (default: 65536)")
    p.add_argument("--prefill", type=int, default=4096, help="Prefill chunk size (default: 4096)")
    p.add_argument("--kv", default="int8", choices=("fp16", "int8", "k8v4", "q4_0"), help="KV format (default: int8)")
    p.add_argument("--ple-io", default="ram", choices=("ram", "mmap", "direct"), help="PLE I/O mode (default: ram)")
    p.add_argument("--expert-cache", default="auto", help="VRAM expert cache size or 'auto' (default: auto; '0' = off)")
    p.add_argument("--expert-profile", default="", help="Path to expert profile (profile.bin/json; auto-detected if beside --pack)")
    p.add_argument("--spec", type=int, default=2, help="Speculative verify width (default: 2; requires --expert-profile)")
    p.add_argument("--pool-workers", type=int, default=0, help="CPU pool workers (0 = auto)")
    p.add_argument("--no-stream-experts", dest="stream_experts", action="store_false", help="Omit --stream-experts")
    p.set_defaults(stream_experts=True)
    p.add_argument("--extra-arg", action="append", default=[], help="Extra flag forwarded verbatim to strata")
    p.add_argument("--rounds", type=int, default=3, help="Interleaved A/B rounds (default: 3)")
    p.add_argument("--warmup-round", action="store_true", help="Run 1 uncounted warmup pass of the first arm")
    p.add_argument("--no-timing", action="store_true", help="Do not set STRATA_PREFILL_TIMING / STRATA_DECODE_TIMING")
    p.add_argument("--timeout", type=int, default=600, help="Per-run timeout in seconds (default: 600)")
    p.add_argument("--json", default="", help="Optional path to save full JSON results")
    p.add_argument("--dry-run", action="store_true", help="Print commands and arm env overrides without running")
    args = p.parse_args()

    arms = build_arms(args)
    if not arms:
        print("No arms configured.", file=sys.stderr)
        return 2

    tmp_tok_file: Optional[str] = None
    tokens_file = args.tokens_file
    if not tokens_file:
        fd, tmp_tok_file = tempfile.mkstemp(prefix="strata_ab_tokens_", suffix=".txt")
        with os.fdopen(fd, "w") as f:
            f.write(make_synthetic_tokens(args.prompt_tokens))
        tokens_file = tmp_tok_file

    expert_profile = args.expert_profile or find_expert_profile(args.pack)
    eff_spec = args.spec
    if eff_spec >= 2 and (not expert_profile or args.expert_cache == "0"):
        print(
            "WARNING: --spec >= 2 requires --expert-profile and --expert-cache (not found under --pack); "
            "omitting --spec for this run. Pass --expert-profile /path/to/profile.bin (or .json) to benchmark --spec.",
            file=sys.stderr,
        )
        eff_spec = 0

    try:
        cmd = build_command(args, tokens_file, expert_profile, eff_spec)
        print(f"Command : {' '.join(cmd)}")
        print(f"Arms    : {', '.join(a.name for a in arms)}")
        print(f"Rounds  : {args.rounds} (interleaved)\n")

        if args.dry_run:
            for a in arms:
                env_str = " ".join(f"{k}={v}" for k, v in a.env.items()) or "(stock defaults)"
                print(f"  [{a.name}] {env_str}")
            return 0

        if args.warmup_round:
            print(f"[warmup] {arms[0].name} ...", flush=True)
            w = run_once(cmd, arms[0], 0, timing=False, timeout_s=args.timeout)
            print(f"  done rc={w.returncode} wall={w.wall_s:.1f}s pf={w.prefill_tps:.1f} dc={w.decode_tps:.2f} tok/s\n", flush=True)

        results: List[RunResult] = []
        for r_idx in range(1, args.rounds + 1):
            for a in arms:
                print(f"[round {r_idx}/{args.rounds}] {a.name} ...", end=" ", flush=True)
                res = run_once(cmd, a, r_idx, timing=not args.no_timing, timeout_s=args.timeout)
                results.append(res)
                if res.returncode != 0:
                    print(f"FAILED (rc={res.returncode}, {res.wall_s:.1f}s)")
                    if res.stderr_tail:
                        print(res.stderr_tail, file=sys.stderr)
                else:
                    tbl_note = f" rules={res.table_rules_loaded}" if res.table_rules_loaded is not None else ""
                    print(
                        f"pf={res.prefill_tps:.1f} tok/s ({res.prefill_ms:.0f} ms)  "
                        f"dc={res.decode_tps:.2f} tok/s ({res.decode_ms:.0f} ms)  "
                        f"ttft={res.ttft_ms:.0f} ms{tbl_note}",
                        flush=True,
                    )
                    if res.prefill_timing_line:
                        print(f"    {res.prefill_timing_line}", flush=True)

        print_summary(arms, results)

        if args.json:
            payload = {
                "cmd": cmd,
                "arms": [{"name": a.name, "env": a.env} for a in arms],
                "results": [
                    {
                        "arm": r.arm,
                        "round": r.round_idx,
                        "returncode": r.returncode,
                        "wall_s": r.wall_s,
                        "prefill_tokens": r.prefill_tokens,
                        "prefill_ms": r.prefill_ms,
                        "prefill_tps": r.prefill_tps,
                        "ttft_ms": r.ttft_ms,
                        "decode_tokens": r.decode_tokens,
                        "decode_ms": r.decode_ms,
                        "decode_tps": r.decode_tps,
                        "output_tokens": r.output_tokens,
                        "table_rules_loaded": r.table_rules_loaded,
                        "prefill_timing_line": r.prefill_timing_line,
                    }
                    for r in results
                ],
            }
            Path(args.json).write_text(json.dumps(payload, indent=2) + "\n")
            print(f"\nSaved JSON report to {args.json}")

        return 0 if all(r.returncode == 0 for r in results) else 1
    finally:
        if tmp_tok_file and os.path.exists(tmp_tok_file):
            os.remove(tmp_tok_file)


if __name__ == "__main__":
    raise SystemExit(main())
