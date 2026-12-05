#!/usr/bin/env python3
"""Analyze bench_results/b580_esimd_select_*.log produced by run_b580_esimd_select.sh.

Parses AOT/JIT sections, BF16/FP16 blocks, all 13 Qwen3.8-Flash-Next shapes,
48-layer weighted totals, and beta=1.0 accumulate checks, then compares single
kernels and simple practical dispatch policies against the OracleHybrid bound.

Usage:
    python3 engine/perf/sycl/analyze_esimd_select.py [path/to/log] [--json] [--markdown]
    (If no log path is given, automatically picks the latest bench_results/b580_esimd_select_*.log.)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


KERNELS = ("Ours", "ESIMD16x32", "ESIMD32x32", "Packed-B")


@dataclass
class ShapeRow:
    name: str
    N: int
    K: int
    calls: int
    ms: Dict[str, float]
    tf: Dict[str, float]
    winner: str
    max_err: float


@dataclass
class AccRow:
    name: str
    N: int
    K: int
    ms: Dict[str, float]
    max_err: float


@dataclass
class TBlock:
    T: int
    rows: List[ShapeRow] = field(default_factory=list)
    weighted_ms: Dict[str, float] = field(default_factory=dict)
    oracle_ms: float = 0.0


@dataclass
class RunSection:
    mode: str          # e.g. "AOT (bmg-g21)" or "JIT (spir64)"
    dtype: str         # "BF16" or "FP16"
    device: str = ""
    native_path: str = ""
    iters: int = 0
    blocks: List[TBlock] = field(default_factory=list)
    acc_rows: List[AccRow] = field(default_factory=list)
    bad_shapes: int = 0


RE_MODE = re.compile(r"^#\s+BUILD\s+&\s+RUN:\s+(.+?)\s*$")
RE_DEV = re.compile(r"^perf_esimd_dense_gemm:\s+device\s*=\s*(.+?)(?:\s*\|\s*preset\s*=.*)?$")
RE_DTYPE = re.compile(
    r"^(?:Qwen3\.8-Flash-Next|Qwen4-35B-A3B\s*\([^)]*\))\s+Dense GEMM Selector\s*\|\s*Dtype:\s*(\w+)\s*\|\s*native xmx_gemm path:\s*(\w+)\s*\|\s*iters=(\d+)"
)
RE_T = re.compile(r"^---\s+Prompt\s*/\s*Chunk Length T\s*=\s*(\d+)")
RE_ROW = re.compile(
    r"^([A-Za-z0-9_/() -]{1,18}?)\s+(\d+)\s+(\d+)\s+(\d+)\s*\|\s*"
    r"([\d.]+)ms\s+([\d.]+)TF\s*\|\s*"
    r"([\d.]+)ms\s+([\d.]+)TF\s*\|\s*"
    r"([\d.]+)ms\s+([\d.]+)TF\s*\|\s*"
    r"([\d.]+)ms\s+([\d.]+)TF\s*\|\s*"
    r"(\S+)\s*\|\s*([0-9eE+./-]+)"
)
RE_TOTAL = re.compile(
    r"^(?:40|48)-LAYER WEIGHTED TOTAL\s*\(T=(\d+)\):\s*"
    r"Ours=\s*([\d.]+)ms\s*\|\s*"
    r"ESIMD16x32=\s*([\d.]+)ms.*?\|\s*"
    r"ESIMD32x32=\s*([\d.]+)ms.*?\|\s*"
    r"Packed-B=\s*([\d.]+)ms.*?\|\s*"
    r"OracleHybrid=\s*([\d.]+)ms"
)
RE_ACC = re.compile(
    r"^([A-Za-z0-9_/() -]{1,20}?)\s+(\d+)\s+(\d+)\s*\|\s*"
    r"Ours=\s*([\d.]+)ms\s*\|\s*ES16x32=\s*([\d.]+)ms\s*\|\s*"
    r"ES32x32=\s*([\d.]+)ms\s*\|\s*PkB=\s*([\d.]+)ms\s*\|\s*MaxErr=([0-9eE+./-]+)"
)
RE_RESULT = re.compile(r"^RESULT:\s+(ALL OK|FAILED)\s*\((\d+)\s+bad shapes\)")


def parse_max_err(err_str: str) -> float:
    vals = []
    for tok in err_str.split("/"):
        try:
            vals.append(float(tok))
        except ValueError:
            pass
    return max(vals) if vals else 0.0


def parse_log(path: Path) -> Tuple[Dict[str, str], List[RunSection]]:
    meta: Dict[str, str] = {}
    sections: List[RunSection] = []
    cur_mode = "UNKNOWN"
    cur_device = ""
    cur_sec: Optional[RunSection] = None
    cur_block: Optional[TBlock] = None

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.rstrip("\r\n")
        if line.startswith("SUMMARY OF 48-LAYER WEIGHTED TOTALS"):
            break
        for key in ("Timestamp", "Git HEAD", "Compiler", "ocloc", "Mode", "Benchmark"):
            if line.startswith(f"{key} ") and ":" in line:
                meta[key] = line.split(":", 1)[1].strip()

        m = RE_MODE.match(line)
        if m:
            cur_mode = m.group(1).strip()
            cur_sec = None
            cur_block = None
            continue

        m = RE_DEV.match(line)
        if m:
            cur_device = m.group(1).strip()
            continue

        m = RE_DTYPE.match(line)
        if m:
            cur_sec = RunSection(
                mode=cur_mode,
                dtype=m.group(1),
                device=cur_device,
                native_path=m.group(2),
                iters=int(m.group(3)),
            )
            sections.append(cur_sec)
            cur_block = None
            continue

        if cur_sec is None:
            continue

        m = RE_T.match(line)
        if m:
            cur_block = TBlock(T=int(m.group(1)))
            cur_sec.blocks.append(cur_block)
            continue

        m = RE_ROW.match(line)
        if m and cur_block is not None:
            name = m.group(1).strip()
            ms = {
                "Ours": float(m.group(5)),
                "ESIMD16x32": float(m.group(7)),
                "ESIMD32x32": float(m.group(9)),
                "Packed-B": float(m.group(11)),
            }
            tf = {
                "Ours": float(m.group(6)),
                "ESIMD16x32": float(m.group(8)),
                "ESIMD32x32": float(m.group(10)),
                "Packed-B": float(m.group(12)),
            }
            cur_block.rows.append(
                ShapeRow(
                    name=name,
                    N=int(m.group(2)),
                    K=int(m.group(3)),
                    calls=int(m.group(4)),
                    ms=ms,
                    tf=tf,
                    winner=m.group(13).strip(),
                    max_err=parse_max_err(m.group(14)),
                )
            )
            continue

        m = RE_TOTAL.match(line)
        if m and cur_block is not None and int(m.group(1)) == cur_block.T:
            cur_block.weighted_ms = {
                "Ours": float(m.group(2)),
                "ESIMD16x32": float(m.group(3)),
                "ESIMD32x32": float(m.group(4)),
                "Packed-B": float(m.group(5)),
            }
            cur_block.oracle_ms = float(m.group(6))
            continue

        m = RE_ACC.match(line)
        if m:
            cur_sec.acc_rows.append(
                AccRow(
                    name=m.group(1).strip(),
                    N=int(m.group(2)),
                    K=int(m.group(3)),
                    ms={
                        "Ours": float(m.group(4)),
                        "ESIMD16x32": float(m.group(5)),
                        "ESIMD32x32": float(m.group(6)),
                        "Packed-B": float(m.group(7)),
                    },
                    max_err=parse_max_err(m.group(8)),
                )
            )
            continue

        m = RE_RESULT.match(line)
        if m:
            cur_sec.bad_shapes = int(m.group(2))
            continue

    # Backfill weighted_ms if a truncated log lacked the summary line
    for sec in sections:
        for blk in sec.blocks:
            if not blk.weighted_ms and blk.rows:
                blk.weighted_ms = {
                    k: sum(r.ms[k] * r.calls for r in blk.rows) for k in KERNELS
                }
                blk.oracle_ms = sum(min(r.ms.values()) * r.calls for r in blk.rows)

    return meta, sections


def eval_policies(sec: RunSection) -> List[Tuple[str, Dict[int, float], float]]:
    """Evaluate simple, implementable dispatch policies across all T blocks in a section."""
    policies = [
        ("Always Ours (baseline)", lambda T, r: "Ours"),
        ("Always ESIMD16x32 (upstream)", lambda T, r: "ESIMD16x32"),
        ("Always ESIMD32x32", lambda T, r: "ESIMD32x32"),
        ("Always Packed-B 128", lambda T, r: "Packed-B"),
        (
            "Hybrid A: ESIMD16x32 if N<=640 else Ours",
            lambda T, r: "ESIMD16x32" if r.N <= 640 else "Ours",
        ),
        (
            "Hybrid B: ESIMD32x32 if N<=640 else Ours",
            lambda T, r: "ESIMD32x32" if r.N <= 640 else "Ours",
        ),
        (
            "Hybrid C: ESIMD16x32 if (N<=640 or T<=128) else Ours",
            lambda T, r: "ESIMD16x32" if (r.N <= 640 or T <= 128) else "Ours",
        ),
        (
            "Hybrid D: ESIMD16x32 if N<=640, Packed-B if K>=6144, else Ours",
            lambda T, r: "ESIMD16x32" if r.N <= 640 else ("Packed-B" if r.K >= 6144 else "Ours"),
        ),
        (
            "Hybrid E: ESIMD32x32 if N<=640, Packed-B if K>=6144, else Ours",
            lambda T, r: "ESIMD32x32" if r.N <= 640 else ("Packed-B" if r.K >= 6144 else "Ours"),
        ),
        (
            "Hybrid F: ESIMD16x32 if K<=2560 else Packed-B",
            lambda T, r: "ESIMD16x32" if r.K <= 2560 else "Packed-B",
        ),
        (
            "Hybrid G: ESIMD32x32 if T>=128 else ESIMD16x32",
            lambda T, r: "ESIMD32x32" if T >= 128 else "ESIMD16x32",
        ),
        (
            "Hybrid H: ESIMD16x32 if (N<=2560 and T>=256) else Ours",
            lambda T, r: "ESIMD16x32" if (r.N <= 2560 and T >= 256) else "Ours",
        ),
        (
            "Hybrid I (B580): ESIMD16x32 if T<=256, ESIMD32x32 if N<=640, else Ours",
            lambda T, r: "ESIMD16x32" if T <= 256 else ("ESIMD32x32" if r.N <= 640 else "Ours"),
        ),
    ]

    results: List[Tuple[str, Dict[int, float], float]] = []
    for label, fn in policies:
        per_t: Dict[int, float] = {}
        ratios: List[float] = []
        for blk in sec.blocks:
            tot = sum(r.ms[fn(blk.T, r)] * r.calls for r in blk.rows)
            per_t[blk.T] = tot
            ours_tot = blk.weighted_ms.get("Ours", 0.0)
            if tot > 0 and ours_tot > 0:
                ratios.append(ours_tot / tot)
        # Geometric mean speedup vs Ours across all T
        geomean = 1.0
        for x in ratios:
            geomean *= x
        geomean = geomean ** (1.0 / len(ratios)) if ratios else 0.0
        results.append((label, per_t, geomean))

    # Add OracleHybrid reference
    oracle_per_t = {blk.T: blk.oracle_ms for blk in sec.blocks}
    oracle_ratios = [
        blk.weighted_ms["Ours"] / blk.oracle_ms
        for blk in sec.blocks
        if blk.oracle_ms > 0 and blk.weighted_ms.get("Ours", 0.0) > 0
    ]
    ogm = 1.0
    for x in oracle_ratios:
        ogm *= x
    ogm = ogm ** (1.0 / len(oracle_ratios)) if oracle_ratios else 0.0
    results.append(("OracleHybrid (upper bound)", oracle_per_t, ogm))
    return results


def recommend(sec: RunSection, policies: List[Tuple[str, Dict[int, float], float]], min_gain_pct: float = 5.0) -> str:
    # Focus on prefill-relevant T >= 512 if present, otherwise all T
    prefill_ts = [b.T for b in sec.blocks if b.T >= 512]
    eval_ts = prefill_ts if prefill_ts else [b.T for b in sec.blocks]
    if not eval_ts:
        return "No T blocks parsed."

    min_ratio = 1.0 + min_gain_pct / 100.0

    def total_for(per_t: Dict[int, float]) -> float:
        return sum(per_t[t] for t in eval_ts)

    ours_tot = total_for(policies[0][1])
    oracle_tot = total_for(policies[-1][1])

    # Filtered Oracle: only switch away from Ours on a shape if gain >= min_gain_pct
    filt_oracle_tot = 0.0
    for blk in sec.blocks:
        if blk.T not in eval_ts:
            continue
        for r in blk.rows:
            best_ms = min(r.ms.values())
            use_ms = best_ms if (best_ms > 0 and r.ms["Ours"] / best_ms >= min_ratio) else r.ms["Ours"]
            filt_oracle_tot += use_ms * r.calls

    single = policies[0:4]
    hybrids = policies[4:-1]
    best_single = min(single, key=lambda p: total_for(p[1]))
    best_hybrid = min(hybrids, key=lambda p: total_for(p[1]))

    bs_tot = total_for(best_single[1])
    bh_tot = total_for(best_hybrid[1])

    bs_vs_ours = ours_tot / bs_tot if bs_tot > 0 else 0.0
    bh_vs_ours = ours_tot / bh_tot if bh_tot > 0 else 0.0
    bh_vs_bs = bs_tot / bh_tot if bh_tot > 0 else 0.0

    lines = [
        f"Prefill focus T={eval_ts} (noise threshold: ignore gains < {min_gain_pct:.1f}%):",
        f"  - Baseline (Ours)      : {ours_tot:.1f}ms (1.00x)",
        f"  - Best single kernel   : {best_single[0]} -> {bs_tot:.1f}ms ({bs_vs_ours:.2f}x vs Ours, {oracle_tot / bs_tot * 100:.1f}% of Oracle)",
        f"  - Best simple hybrid   : {best_hybrid[0]} -> {bh_tot:.1f}ms ({bh_vs_ours:.2f}x vs Ours, {oracle_tot / bh_tot * 100:.1f}% of Oracle)",
        f"  - FilteredOracle (>={min_gain_pct:.0f}%): {filt_oracle_tot:.1f}ms ({ours_tot / filt_oracle_tot:.2f}x vs Ours)",
        f"  - Raw OracleHybrid     : {oracle_tot:.1f}ms ({ours_tot / oracle_tot:.2f}x vs Ours)",
    ]

    if bh_vs_ours >= min_ratio and bh_vs_bs >= min_ratio:
        lines.append(
            f"  => RECOMMENDATION: Port HYBRID policy ({best_hybrid[0]}): beats best single kernel by {(bh_vs_bs - 1.0) * 100:.1f}% and Ours by {(bh_vs_ours - 1.0) * 100:.1f}% (>= {min_gain_pct:.1f}% threshold)."
        )
    elif bs_vs_ours >= min_ratio and not best_single[0].startswith("Always Ours"):
        lines.append(
            f"  => RECOMMENDATION: Port SINGLE kernel ({best_single[0]}): {bs_vs_ours:.2f}x faster than Ours (>= {min_gain_pct:.1f}%), and hybrid adds < {min_gain_pct:.1f}%."
        )
    elif ours_tot / filt_oracle_tot >= min_ratio:
        lines.append(
            f"  => RECOMMENDATION: Keep Ours as default, or build custom hybrid for shapes with >= {min_gain_pct:.1f}% gain (FilteredOracle is {ours_tot / filt_oracle_tot:.2f}x vs Ours)."
        )
    else:
        lines.append(
            f"  => RECOMMENDATION: Keep our native xmx_gemm (Ours) as default; no kernel or policy beats Ours by >= {min_gain_pct:.1f}%."
        )
    return "\n".join(lines)


def print_report(path: Path, meta: Dict[str, str], sections: List[RunSection], markdown: bool = False, min_gain_pct: float = 5.0) -> None:
    print(f"=== Qwen3.8-Flash-Next Dense GEMM Analysis: {path} ===")
    for k in ("Timestamp", "Git HEAD", "Compiler", "Mode"):
        if k in meta:
            print(f"  {k:<10}: {meta[k]}")
    if sections and sections[0].device:
        print(f"  {'Device':<10}: {sections[0].device}")
    print()

    if not sections:
        print("ERROR: No benchmark sections found in log.")
        return

    # 1. Executive 48-layer weighted table
    print("## 1. 48-Layer Weighted Dense GEMM Totals (ms, speedup vs Ours)")
    hdr = f"{'Mode':<16} {'Dtype':<5} {'T':>5} | {'Ours':>9} | {'ESIMD16x32':>16} | {'ESIMD32x32':>16} | {'Packed-B':>16} | {'OracleHybrid':>16} | {'BestSingle':<11}"
    if markdown:
        print("| Mode | Dtype | T | Ours (ms) | ESIMD16x32 | ESIMD32x32 | Packed-B | OracleHybrid | BestSingle |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---|")
    else:
        print(hdr)
        print("-" * len(hdr))

    for sec in sections:
        for blk in sec.blocks:
            o = blk.weighted_ms.get("Ours", 0.0)
            e16 = blk.weighted_ms.get("ESIMD16x32", 0.0)
            e32 = blk.weighted_ms.get("ESIMD32x32", 0.0)
            pk = blk.weighted_ms.get("Packed-B", 0.0)
            orc = blk.oracle_ms
            best_k = min(KERNELS, key=lambda k: blk.weighted_ms.get(k, 1e18))
            fmt = lambda v: f"{v:6.1f}ms ({o / v:4.2f}x)" if v > 0 else "n/a"
            if markdown:
                print(
                    f"| {sec.mode} | {sec.dtype} | {blk.T} | {o:.1f} | {fmt(e16)} | {fmt(e32)} | {fmt(pk)} | {fmt(orc)} | **{best_k}** |"
                )
            else:
                print(
                    f"{sec.mode:<16} {sec.dtype:<5} {blk.T:>5} | {o:7.1f}ms | {fmt(e16):>16} | {fmt(e32):>16} | {fmt(pk):>16} | {fmt(orc):>16} | {best_k:<11}"
                )

    # 2. AOT vs JIT comparison if both modes present for same dtype
    by_dtype: Dict[str, Dict[str, RunSection]] = {}
    for sec in sections:
        by_dtype.setdefault(sec.dtype, {})[sec.mode] = sec
    aot_jit_printed = False
    for dtype, mode_map in by_dtype.items():
        aot_keys = [k for k in mode_map if k.upper().startswith("AOT")]
        jit_keys = [k for k in mode_map if k.upper().startswith("JIT")]
        if aot_keys and jit_keys:
            if not aot_jit_printed:
                print("\n## 2. AOT vs JIT Speedup (48-Layer Weighted, JIT_ms / AOT_ms)")
                aot_jit_printed = True
            s_aot = mode_map[aot_keys[0]]
            s_jit = mode_map[jit_keys[0]]
            jit_by_t = {b.T: b for b in s_jit.blocks}
            print(f"  Dtype {dtype} ({s_aot.mode} vs {s_jit.mode}):")
            for b_aot in s_aot.blocks:
                b_jit = jit_by_t.get(b_aot.T)
                if not b_jit:
                    continue
                parts = []
                for k in KERNELS:
                    va, vj = b_aot.weighted_ms.get(k, 0.0), b_jit.weighted_ms.get(k, 0.0)
                    parts.append(f"{k}={vj / va:.2f}x" if va > 0 and vj > 0 else f"{k}=n/a")
                print(f"    T={b_aot.T:>4}: " + " | ".join(parts))

    # 3. Per-section shape winner matrix + policy comparison + recommendation
    for sec in sections:
        print(f"\n## Section: {sec.mode} | {sec.dtype} (bad_shapes={sec.bad_shapes})")
        if not sec.blocks:
            continue
        ts = [b.T for b in sec.blocks]
        # Shape winner matrix across T (ignoring < min_gain_pct noise vs Ours)
        min_ratio = 1.0 + min_gain_pct / 100.0
        shape_order = [(r.name, r.N, r.K, r.calls) for r in sec.blocks[0].rows]
        print(f"  Per-Shape Winners (Winner @ best TF, speedup vs Ours; '~Ours' = within {min_gain_pct:.1f}% noise floor):")
        t_hdr = " | ".join(f"{'T=' + str(t):^22}" for t in ts)
        print(f"  {'Projection':<16} {'NxK':>11} {'x48L':>4} | {t_hdr}")
        print("  " + "-" * (37 + 25 * len(ts)))
        for name, N, K, calls in shape_order:
            cells = []
            for blk in sec.blocks:
                r = next((x for x in blk.rows if x.name == name), None)
                if r is None:
                    cells.append(f"{'-':^22}")
                else:
                    best_k = min(KERNELS, key=lambda k: r.ms[k])
                    sp = r.ms["Ours"] / r.ms[best_k] if r.ms[best_k] > 0 else 0.0
                    if best_k != "Ours" and sp < min_ratio:
                        short_k = "~Our"
                    else:
                        short_k = {"Ours": "Ours", "ESIMD16x32": "ES16", "ESIMD32x32": "ES32", "Packed-B": "PkB"}[best_k]
                    cells.append(f"{short_k:<4} {r.tf[best_k]:4.1f}TF ({sp:4.2f}x)")
            print(f"  {name:<16} {f'{N}x{K}':>11} {calls:>4} | " + " | ".join(f"{c:<22}" for c in cells))

        # Accumulate parity/speed
        if sec.acc_rows:
            print("\n  Accumulate (beta=1.0, T=512):")
            for a in sec.acc_rows:
                best_k = min(KERNELS, key=lambda k: a.ms[k])
                sp = a.ms["Ours"] / a.ms[best_k] if a.ms[best_k] > 0 else 0.0
                win_lbl = f"~Ours (within {min_gain_pct:.0f}%)" if (best_k != "Ours" and sp < min_ratio) else f"{best_k} ({sp:.2f}x)"
                print(
                    f"    {a.name:<18} ({a.N}x{a.K}): Ours={a.ms['Ours']:.2f}ms | ES16={a.ms['ESIMD16x32']:.2f}ms | "
                    f"ES32={a.ms['ESIMD32x32']:.2f}ms | PkB={a.ms['Packed-B']:.2f}ms | Best={win_lbl} | MaxErr={a.max_err:.1e}"
                )

        # Dispatch policy comparison
        policies = eval_policies(sec)
        print("\n  Dispatch Policy Comparison (48-layer weighted total ms, GeoMean speedup vs Ours):")
        pt_hdr = " | ".join(f"{'T=' + str(t):>8}" for t in ts)
        print(f"  {'Policy':<72} | {pt_hdr} | {'GeoMean':>7}")
        print("  " + "-" * (84 + 11 * len(ts)))
        for label, per_t, gm in policies:
            vals = " | ".join(f"{per_t[t]:6.1f}ms" for t in ts)
            print(f"  {label:<72} | {vals} | {gm:6.2f}x")

        print()
        print(recommend(sec, policies, min_gain_pct=min_gain_pct))


def emit_dispatch_table(
    out_path: Path,
    log_path: Path,
    meta: Dict[str, str],
    sections: List[RunSection],
    min_gain_pct: float = 5.0,
    mode_filter: str = "auto",
) -> int:
    """Emit a per-shape dispatch table readable by STRATA_XMX_GEMM_TABLE in xmx_gemm.cpp."""
    # Choose one section per dtype (prefer AOT over JIT when mode_filter == 'auto')
    by_dtype: Dict[str, List[RunSection]] = {}
    for sec in sections:
        by_dtype.setdefault(sec.dtype.lower(), []).append(sec)

    chosen: List[RunSection] = []
    for dt in ("bf16", "fp16"):
        cands = by_dtype.get(dt, [])
        if not cands:
            continue
        if mode_filter == "aot":
            cands = [s for s in cands if s.mode.upper().startswith("AOT")]
        elif mode_filter == "jit":
            cands = [s for s in cands if s.mode.upper().startswith("JIT")]
        else:
            aot = [s for s in cands if s.mode.upper().startswith("AOT")]
            if aot:
                cands = aot
        if cands:
            chosen.append(cands[0])

    if not chosen:
        print(f"ERROR: No sections matched --mode-filter={mode_filter} for --emit-table.", file=sys.stderr)
        return 0

    min_ratio = 1.0 + min_gain_pct / 100.0
    kernel_map = {"Ours": "jm", "ESIMD16x32": "esimd16", "ESIMD32x32": "esimd32"}
    compiled_kernels = ("Ours", "ESIMD16x32", "ESIMD32x32")

    lines: List[str] = [
        "# Strata XMX dense GEMM per-shape dispatch table",
        f"# Generated by analyze_esimd_select.py from {log_path.name}",
        f"# Device       : {chosen[0].device or 'unknown'}",
        f"# Build mode   : {', '.join(f'{s.dtype}={s.mode}' for s in chosen)}",
        f"# Noise floor  : {min_gain_pct:.1f}% (stays on 'jm' unless ESIMD beats 'jm' by >= {min_gain_pct:.1f}%)",
        "# Usage        : STRATA_XMX_GEMM_TABLE=<this_file> strata ...",
        "# Format       : <dtype> <N> <K> <T_min> <T_max> <kernel>   # kernel in {jm, esimd16, esimd32}",
        "",
    ]

    rule_count = 0
    notes: List[str] = []

    for sec in chosen:
        dt_tok = "bf16" if sec.dtype.upper() == "BF16" else "f16"
        blocks = sorted(sec.blocks, key=lambda b: b.T)
        if not blocks:
            continue
        ts = [b.T for b in blocks]
        # Build midpoint T ranges covering [1, 99999999]
        t_ranges: List[Tuple[int, int]] = []
        for idx, t in enumerate(ts):
            lo = 1 if idx == 0 else ((ts[idx - 1] + t) // 2 + 1)
            hi = 99999999 if idx == len(ts) - 1 else ((t + ts[idx + 1]) // 2)
            t_ranges.append((lo, hi))

        lines.append(f"# --- {sec.dtype} ({sec.mode}) measured T={ts} ---")
        shape_order = [(r.name, r.N, r.K) for r in blocks[0].rows]
        for name, N, K in shape_order:
            # Pick best compiled kernel per measured T (subject to noise floor vs Ours)
            picks: List[Tuple[int, int, str, float]] = []
            for blk, (lo, hi) in zip(blocks, t_ranges):
                r = next((x for x in blk.rows if x.N == N and x.K == K), None)
                if r is None:
                    continue
                ours_ms = r.ms["Ours"]
                best_k = min(compiled_kernels, key=lambda k: r.ms[k])
                best_ms = r.ms[best_k]
                sp = (ours_ms / best_ms) if best_ms > 0 else 1.0
                if best_k != "Ours" and sp < min_ratio:
                    best_k = "Ours"
                    sp = 1.0
                picks.append((lo, hi, kernel_map[best_k], sp))
                # Record note if Packed-B significantly beat all compiled kernels
                pk_ms = r.ms.get("Packed-B", 0.0)
                if pk_ms > 0 and best_ms / pk_ms >= min_ratio:
                    notes.append(
                        f"# NOTE: {dt_tok} {name} ({N}x{K}) at T={blk.T}: Packed-B ({pk_ms:.2f}ms) beat {best_k} ({best_ms:.2f}ms) by {best_ms / pk_ms:.2f}x"
                    )

            # Merge adjacent T ranges with the same kernel
            merged: List[Tuple[int, int, str]] = []
            for lo, hi, kern, _ in picks:
                if merged and merged[-1][2] == kern:
                    merged[-1] = (merged[-1][0], hi, kern)
                else:
                    merged.append((lo, hi, kern))

            for lo, hi, kern in merged:
                lines.append(f"{dt_tok:<4} {N:>6} {K:>6} {lo:>6} {hi:>8} {kern:<8} # {name}")
                rule_count += 1
        lines.append("")

    if notes:
        lines.append("# Shapes where Packed-B beat compiled kernels by >= noise floor:")
        lines.extend(notes)
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return rule_count


def find_latest_log() -> Optional[Path]:
    candidates = sorted(
        glob.glob("bench_results/b580_esimd_select_*.log"),
        key=os.path.getmtime,
        reverse=True,
    )
    return Path(candidates[0]) if candidates else None


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze Strata Qwen3.8-Flash-Next ESIMD dense GEMM logs.")
    ap.add_argument("log", nargs="?", help="Path to b580_esimd_select_*.log (default: latest in bench_results/)")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON summary")
    ap.add_argument("--markdown", action="store_true", help="Format top-level summary table as GitHub Markdown")
    ap.add_argument("--min-gain", type=float, default=5.0, help="Ignore speedups below this %% as noise (default: 5.0)")
    ap.add_argument("--emit-table", metavar="PATH", help="Write engine-readable dispatch table for STRATA_XMX_GEMM_TABLE")
    ap.add_argument(
        "--mode-filter",
        choices=("auto", "aot", "jit"),
        default="auto",
        help="Build mode to use for --emit-table (default: auto = prefer AOT over JIT)",
    )
    args = ap.parse_args()

    log_path = Path(args.log) if args.log else find_latest_log()
    if log_path is None or not log_path.exists():
        print("ERROR: No log file specified and no bench_results/b580_esimd_select_*.log found.", file=sys.stderr)
        return 2

    meta, sections = parse_log(log_path)
    if args.emit_table:
        out_p = Path(args.emit_table)
        n_rules = emit_dispatch_table(out_p, log_path, meta, sections, min_gain_pct=args.min_gain, mode_filter=args.mode_filter)
        print(f"Wrote {n_rules} dispatch rules to {out_p} (use: STRATA_XMX_GEMM_TABLE={out_p})")
    if args.json:
        payload = {
            "log": str(log_path),
            "meta": meta,
            "sections": [
                {
                    "mode": s.mode,
                    "dtype": s.dtype,
                    "device": s.device,
                    "native_path": s.native_path,
                    "iters": s.iters,
                    "bad_shapes": s.bad_shapes,
                    "blocks": [
                        {
                            "T": b.T,
                            "weighted_ms": b.weighted_ms,
                            "oracle_ms": b.oracle_ms,
                            "rows": [
                                {
                                    "name": r.name,
                                    "N": r.N,
                                    "K": r.K,
                                    "calls": r.calls,
                                    "ms": r.ms,
                                    "tf": r.tf,
                                    "winner": r.winner,
                                    "max_err": r.max_err,
                                }
                                for r in b.rows
                            ],
                        }
                        for b in s.blocks
                    ],
                }
                for s in sections
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        print_report(log_path, meta, sections, markdown=args.markdown, min_gain_pct=args.min_gain)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
