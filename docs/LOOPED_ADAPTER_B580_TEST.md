# Looped Qwen3.8-Flash-Next (`--loop-adapter`) — Intel Arc B580 Testing Guide

Validation commands for the SYCL port of `alesha-pro/Looped-Qwen3.8-Flash-Next` (`feat/sycl-looped-qwen4exp`) on the target **Intel Arc B580 (12 GB VRAM) + 125 GB RAM** machine.

---

## 0. Prerequisites & Paths

Set these variables once in your shell to match your local model and adapter paths:

```bash
export MODEL_PACK=/path/to/pack
export MODEL_NATIVE=/path/to/Qwen3.8-Flash-Next-00001-of-00004.gguf
export MODEL_PLE=/path/to/Qwen3.8-Flash-Next-00004-of-00004.gguf
export EXPERT_PROFILE=/path/to/expert-profile.bin
export MTP_DIR=/path/to/mtp
export LOOP_CKPT=/path/to/looped-adapter/ckpt_final.safetensors
```

Ensure `ckpt_final.json` sits next to `ckpt_final.safetensors` in the same directory.

---

## 1. Build on Target B580 Machine

### Option A: Standard JIT SPIR-V Build (portable across Xe2)

```bash
./tools/build_sycl.sh -r strata loop_adapter_parity
export STRATA_BIN=./build_sycl/strata
export PARITY_BIN=./build_sycl/loop_adapter_parity
```

### Option B: Battlemage AOT Build (`bmg`, eliminates cold JIT startup)

```bash
AOT_BMG=1 ./tools/build_sycl.sh -r strata loop_adapter_parity
export STRATA_BIN=./build_sycl/strata
export PARITY_BIN=./build_sycl/loop_adapter_parity
```

### Verify SYCL Kernel & Real Checkpoint Parity on B580 (No Base Model Needed)

```bash
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
ONEAPI_DEVICE_SELECTOR=level_zero:0 IGC_EnableGEPSimplification=0 \
  "$PARITY_BIN" --ckpt "$LOOP_CKPT"
```

Expected output:
- `ALL LOOP ADAPTER SYCL PARITY TESTS PASSED.`
- `real ckpt T=1`: `0 extra slots, 0.0 MiB VRAM`
- `real ckpt T=2`: `core=[16,32) coda=8 hooks=210 dtype=fp32 vram=271.6 MiB`
- `real ckpt T=2 BF16`: `dtype=bf16-xmx vram=145.2 MiB (-126.4 MiB)` and a `T=2048` FP32 vs BF16-XMX prefill benchmark line
- `SessionState T=2`: `gdn_alloc=48 qsa_alloc=16`, isolated

---

## 2. Shared B580 Environment & Flags

Export your verified B580 environment (with corrected `STRATA_VERIFY_GRAPH_CHUNK` and `STRATA_SYCL_GRAPH_OPT` spellings):

```bash
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1

export ONEAPI_DEVICE_SELECTOR=level_zero:0
export IGC_EnableGEPSimplification=0
export SYCL_CACHE_PERSISTENT=1

export STRATA_COPY_ENGINE=1
export STRATA_PARTIAL_PIN_GIB=48
export STRATA_ATTN_MERGE_ACTIVE=1
export STRATA_MMVQ_DECODE_256GRF=0
export STRATA_B6_MMVQ_ROWS=1
export STRATA_VERIFY_GRAPH=split
export STRATA_VERIFY_GRAPH_CHUNK=4
export STRATA_Q2_BITPLANE=1
export STRATA_EXP_MODE=0
export STRATA_IQ_DT_W=11
export STRATA_MTP_SYCL_PRIO=1
export STRATA_PREFILL_LAYER_MAJOR=1
export STRATA_ROUTE_RESIDENT_RANKS=3-9
export STRATA_ROUTE_BUDGET=0.10
export STRATA_ROUTE_BUDGET_TAIL=0.25
export STRATA_LAYER_LIVE=1
export STRATA_LAYER_SHARE=0.5
export STRATA_TAIL_WEIGHT_FROM=3
export STRATA_PREFILL_CPU_SHARE=auto
export STRATA_PREFILL_CPU_SHARE_MAX=4096
export STRATA_COMMIT_BATCH=1
export STRATA_VERIFY_QDEDUP=1
export STRATA_XE2_KQ=1
export STRATA_SYCL_GRAPH_OPT=1
export STRATA_FUSE_WAIT=1

# Optional: BF16 adapter weights + Xe2 BF16 XMX prefill (default off = FP32)
# Cuts T=2 adapter VRAM from 271.6 MiB -> 145.2 MiB (-126.4 MiB) and speeds up adapter prefill
# (measured 2.56x faster at T=2048 on Intel(R) Graphics [0x64a0]: 1014.3 ms -> 396.2 ms, max_abs <= 1.30e-4 vs FP32).
export STRATA_LOOP_BF16=1
```

> **Notes:**
> - `STRATA_VERIFY_GRAPH=split` is required for `STRATA_VERIFY_GRAPH_CHUNK=4` and `STRATA_SYCL_GRAPH_OPT=1` to take effect (without it, `verify_graph_mode()` defaults to `Direct` eager submission). To benchmark direct eager mode instead, unset `STRATA_VERIFY_GRAPH` or set `STRATA_VERIFY_GRAPH=0`.
> - When `--loop-adapter` is active with `T >= 2`, the engine automatically disables `STRATA_PREFILL_LAYER_MAJOR` and `STRATA_COMMIT_BATCH` internally so every recurrent pass uses its own isolated GDN/QSA state slots. You do not need to unset them manually.
> - The unused `R_m0` scratch buffer is automatically skipped whenever `--loop-cd-omega 0` or `cd_ref == "prev"` (saves 160 MiB of borrowed prefill scratch at `--prefill 4096`). Combined with `STRATA_LOOP_BF16=1` (`-126.4 MiB`), `T=2` frees **286.4 MiB** of VRAM vs FP32+`R_m0`.

Common CLI arguments (with `STRATA_LOOP_BF16=1`, `T=2` adds ~145 MiB adapter + ~357–373 MiB extra GDN/QSA state; adjust `--expert-cache` down slightly from `1536` to e.g. `1200`–`1280` if VRAM is tight on 12 GB):

```bash
COMMON_ARGS=(
  --pack "$MODEL_PACK"
  --native "$MODEL_NATIVE"
  --ple-gguf "$MODEL_PLE"
  --expert-profile "$EXPERT_PROFILE"
  --resident-experts
  --max-context 261144
  --kv int8
  --kv-resident 20480
  --prefill 4096
  --mtp "$MTP_DIR"
  --mtp-window 8192
  --spec 4
  --spec-min-p 0.5
  --spec-tree 3
  --pool-workers 26
  --ple-io ram
  --pcie-frac 0.2
  --temperature 0
  --seed 42
  --max-new 512
)
```

---

## 3. Phase 4A: `T=1` Byte-Identical Parity Check (Stock vs `--loop-passes 1`)

Prepare a deterministic token-ID prompt file (or pass `--tokens` directly):

```bash
# Replace with your prompt token IDs (e.g. a multi-step coding/reasoning prompt)
export PROMPT_FILE=/path/to/prompt_tokens.txt
```

### Run 1: Stock Baseline (No `--loop-adapter`)

```bash
"$STRATA_BIN" "${COMMON_ARGS[@]}" \
  --expert-cache 1536 \
  --tokens-file "$PROMPT_FILE" \
  > /tmp/strata_stock.out 2> /tmp/strata_stock.err
```

### Run 2: `--loop-adapter` with `--loop-passes 1` (Pass-Through)

```bash
"$STRATA_BIN" "${COMMON_ARGS[@]}" \
  --expert-cache 1536 \
  --loop-adapter "$LOOP_CKPT" \
  --loop-passes 1 \
  --tokens-file "$PROMPT_FILE" \
  > /tmp/strata_t1.out 2> /tmp/strata_t1.err
```

### Verify Identical Output Tokens & Zero Extra VRAM

```bash
grep -E "loop adapter|session|prefill|decode|tok/s" /tmp/strata_stock.err /tmp/strata_t1.err
diff -u /tmp/strata_stock.out /tmp/strata_t1.out && echo "PASS: T=1 output is byte-identical to stock!"
```

Expected:
- `strata_t1.err` logs: `loop adapter loaded (T=1 (pass-through: 0 extra slots, 0.0 MiB VRAM) ...)`
- `diff -u /tmp/strata_stock.out /tmp/strata_t1.out` exits `0` (identical tokens).
- Prefill and decode `tok/s` match stock within normal run-to-run noise.

---

## 4. Phase 4B: `T=2` Looped Sanity Check & Benchmark

### Run 3: Standard Greedy Decode (No MTP / No Speculative Tree — Cleanest Sanity Check)

First verify `T=2` without MTP drafting or speculative tree rollback (`--spec 2` is required by `--native`, while omitting `--mtp` and `--spec-tree` keeps pure 1-token-per-step greedy decode):

```bash
"$STRATA_BIN" \
  --pack "$MODEL_PACK" \
  --native "$MODEL_NATIVE" \
  --ple-gguf "$MODEL_PLE" \
  --expert-profile "$EXPERT_PROFILE" \
  --expert-cache 1200 \
  --resident-experts \
  --max-context 261144 \
  --kv int8 \
  --kv-resident 20480 \
  --prefill 4096 \
  --spec 2 \
  --pool-workers 26 \
  --ple-io ram \
  --pcie-frac 0.2 \
  --temperature 0 \
  --seed 42 \
  --max-new 512 \
  --loop-adapter "$LOOP_CKPT" \
  --loop-passes 2 \
  --tokens-file "$PROMPT_FILE" \
  > /tmp/strata_t2_greedy.out 2> /tmp/strata_t2_greedy.err
```

### Run 4: Full B580 Profile (`T=2` + `--spec 4 --spec-tree 3`)

```bash
"$STRATA_BIN" "${COMMON_ARGS[@]}" \
  --expert-cache 1200 \
  --loop-adapter "$LOOP_CKPT" \
  --loop-passes 2 \
  --tokens-file "$PROMPT_FILE" \
  > /tmp/strata_t2_spec.out 2> /tmp/strata_t2_spec.err
```

### Verify `T=2` Results

```bash
# 1. Greedy vs Spec-Tree output parity at temp=0 (should produce identical tokens)
diff -u /tmp/strata_t2_greedy.out /tmp/strata_t2_spec.out && echo "PASS: T=2 spec-tree matches greedy!"

# 2. Check for NaNs / non-finite guard triggers / OOMs
grep -iE "nan|inf|nonfinite|oom|failed|error|loop adapter|prefill|decode|tok/s" /tmp/strata_t2_greedy.err /tmp/strata_t2_spec.err
```

What to record from the logs:
1. **No NaNs, infinities, or repetition loops** in `/tmp/strata_t2_greedy.out` and `/tmp/strata_t2_spec.out`.
2. **Extra VRAM:** Compare reported adapter VRAM (`~271.6 MiB`) + session delta (`+12 GDN` + `+4 QSA` slots) against stock (`T=1`). Total extra VRAM should sit in the ~465–641 MiB budget (with `--kv int8 --kv-resident 20480`). If `--expert-cache 1536` fits cleanly without spilling, test `--expert-cache 1536` too; otherwise `1200`–`1280` preserves full resident headroom.
3. **Throughput:** Record prefill `tok/s` and decode `tok/s` for `T=1` vs `T=2` (expected theoretical compute ratio ~`48 / 64 = 0.75x` on dense/expert passes).
4. **Reasoning output:** Verify coherent multi-step reasoning and total thinking tokens generated.

---

## 5. Optional: `T=3` & `LoopCD-Hidden` Check

```bash
"$STRATA_BIN" "${COMMON_ARGS[@]}" \
  --expert-cache 1024 \
  --loop-adapter "$LOOP_CKPT" \
  --loop-passes 3 \
  --loop-cd-omega 0.15 \
  --tokens-file "$PROMPT_FILE" \
  > /tmp/strata_t3.out 2> /tmp/strata_t3.err
```

---

## 6. Optional: Serving Mode (`--serve` + OpenAI/Anthropic HTTP Server)

`strata --serve` speaks the stdin/stdout engine protocol used by `terminal/serve/server.py` (it does not take `--port`). To serve over HTTP on port `8080`, add `"--loop-adapter", "/path/to/ckpt_final.safetensors", "--loop-passes", "2"` (and `--expert-cache 1200`) to your engine `strata.json` `"args"` list, then launch:

```bash
PYTHONPATH=terminal python3 -m serve.server \
  --engine strata \
  --config /path/to/strata.json \
  --port 8080
```
