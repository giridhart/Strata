# Arc B580 (`bmg_g21`) Hang Diagnosis: `k_jm_gemm_mx8_sg16` under `STRATA_INK_SYCL_XMX=1`

> **Status:** Unconfirmed static analysis + non-debugger isolation protocol (repro observed on Arc B580 `bmg_g21`, oneAPI 2026.1.1, NEO 25.35, `IGC_EnableGEPSimplification=0`, `N=201024, K=2304, M=64`).

**Symptom:** Running with `STRATA_INK_SYCL_XMX=1` hangs in `k_jm_gemm_mx8_sg16` (native SG16 `joint_matrix` FP16 DPAS over `MX8` weights at `N=201024, K=2304, M=64`); the host spins forever in `Q().wait_and_throw()`, while the equivalent INT8 `joint_matrix` kernel (`k_jm_gemm_q8row_s8_sg16`) passes.

---

## 1. Code-Level Differences vs. `k_jm_gemm_q8row_s8_sg16`

First, note the tile geometry at `N=201024, M=64` with `32x64` tiles:
- `M = 64 = 2 * 32` → `m_base + 32 <= M` is `true` for every workgroup.
- `N = 201024 = 3141 * 64` → `n_base + 64 <= N` is `true` for every workgroup.
- There are **zero ragged tiles** at this shape.

Now compare the epilogue of the two kernels in [ink_sy_intelarc_xmx.h](../engine/src/inkling2/sycl/ink_sy_intelarc_xmx.h):

- **`k_jm_gemm_q8row_s8_sg16` (passes, [lines 287–297](../engine/src/inkling2/sycl/ink_sy_intelarc_xmx.h#L287-L297)):** **Unconditionally** stores `c0, c1` into SLM `sC` (`stride = 64`), calls an **unconditional** `sycl::group_barrier`, and copies `sC` to `Y_f32` with plain scalar stores. It **never** calls `joint_matrix_store` directly to global memory.
- **`k_jm_gemm_mx8_sg16` (hangs, [lines 504–519](../engine/src/inkling2/sycl/ink_sy_intelarc_xmx.h#L504-L519)):** Uses a **branched epilogue**:
  ```cpp
  if (m_base + 32 <= M && n_base + 64 <= N) {
      auto pY = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
          Y_f32 + (size_t)(m_base + sg_m * 8) * N + (n_base + sg_n * 32));
      jm::joint_matrix_store(sg, c0, pY, (size_t)N, jm::layout::row_major);
      jm::joint_matrix_store(sg, c1, pY + 16, (size_t)N, jm::layout::row_major);
  } else {
      auto pS = sC.template get_multi_ptr<sycl::access::decorated::no>() + sg_m * 8 * 64 + sg_n * 32;
      jm::joint_matrix_store(sg, c0, pS, 64, jm::layout::row_major);
      jm::joint_matrix_store(sg, c1, pS + 16, 64, jm::layout::row_major);
      sycl::group_barrier(it.get_group());   // barrier ONLY in else arm
      for (int idx = tid; idx < 32 * 64; idx += 128) { ... }
  }
  ```

This exposes three concrete failure mechanisms on `bmg_g21` AOT (oneAPI 2026.1.1 + NEO 25.35 + `IGC_EnableGEPSimplification=0`):

1. **Conditional `group_barrier` inside `else` (IGC CFG / barrier miscompile):** Even though `m_base + 32 <= M && n_base + 64 <= N` is workgroup-uniform, placing `group_barrier` in only one arm of an `if/else` after `joint_matrix_store` is a known IGC hazard on Xe2. IGC's barrier/CFG structurizer can hoist or mis-predicate the `send.gtwy` barrier across subgroups so some subgroups wait at a barrier others skip.
2. **Global `joint_matrix_store` with 804 KB pitch (`N = 201024`, `stride_bytes = 804,096`):** Every workgroup at `N=201024, M=64` takes the `if` branch, lowering to Xe2 LSC 2D block store (`store_block2d`) or wide strided store with an 804,096-byte pitch across a 51.5 MB output buffer. On NEO 25.35 / `bmg_g21` AOT with `IGC_EnableGEPSimplification=0`, a bad 2D block descriptor or address-calculation miscompile can stall the LSC/CCS engine.
3. **FP16 `use::b` `layout::row_major` `joint_matrix_load` from SLM `sB` ([lines 481–486](../engine/src/inkling2/sycl/ink_sy_intelarc_xmx.h#L481-L486)):** Unlike `k_jm_gemm_q8row_s8_sg16` (which packs `sB` into `layout::ext_intel_packed`), `k_jm_gemm_mx8_sg16` asks IGC to lower a `half` `row_major` `use::b` load from local memory (triggering IGC's SLM-to-VNNI repacking pass inside the 144-iteration K-loop).

**Why `Q().wait_and_throw()` spins forever instead of throwing `UR_RESULT_ERROR_DEVICE_LOST`:** On Linux `xe` KMD + NEO 25.35, a barrier deadlock parks EU threads at `send.gtwy` without raising a memory fault; if `xe` KMD's `job_timeout_ms` is long/disabled or preemption keeps succeeding, `zeCommandQueueSynchronize` waits indefinitely.

---

## 2. How to Distinguish IGC Miscompile vs. Barrier Deadlock Without a GPU Debugger

Run these 5 deterministic isolation checks (each takes under 1 minute):

### Check 1: Power & `dmesg` While Hung
While `Q().wait_and_throw()` is spinning, run in another terminal:
```bash
dmesg -T | tail -n 30
cat /sys/class/drm/card*/device/hwmon/hwmon*/power1_average 2>/dev/null
cat /sys/class/drm/card*/gt/gt0/rps_act_freq_mhz 2>/dev/null
```
- **High power + max boost clock (no `dmesg` fault):** Tight infinite loop (IGC loop-counter miscompile).
- **Low/idle power + hung engine (no page fault, eventual `Timedout job`):** Barrier deadlock (EUs parked on `send.gtwy`) or stalled LSC/2D-block send.
- **Immediate `xe ... Page fault` / `GPU HANG` in `dmesg`:** Invalid global pointer or 2D block descriptor in `joint_matrix_store`.

### Check 2: Shape Bisection
Test `k_jm_gemm_mx8_sg16` on three shapes:
- `N=2304, K=2304, M=64` (small pitch, 0 ragged tiles)
- `N=2304, K=2304, M=48` (small pitch, forces ragged `else` branch)
- `N=201024, K=2304, M=64` (804 KB pitch, 0 ragged tiles)

**Interpretation:**
- Only `N=201024` hangs → 804 KB pitch / global `joint_matrix_store` / 64-bit GEP issue (not a logical barrier deadlock).
- `N=2304, M=64` also hangs → kernel-wide IGC miscompile (K-loop `joint_matrix_load` or conditional epilogue barrier).

### Check 3: Force Unconditional SLM `sC` Epilogue
In `k_jm_gemm_mx8_sg16` ([lines 504–519](../engine/src/inkling2/sycl/ink_sy_intelarc_xmx.h#L504-L519)), remove the `if (m_base + 32 <= M && n_base + 64 <= N)` branch and always run the `sC` SLM store + unconditional `group_barrier` + scalar `Y_f32` copy (identical to `k_jm_gemm_q8row_s8_sg16`).
- If the hang disappears → confirmed epilogue bug (and fixed cleanly, since `32x64` SLM store + coalesced `float` global copy adds negligible cost).

### Check 4: AOT (`bmg_g21`) vs. JIT (`spir64`) and `IGC_EnableGEPSimplification` Toggle
Run the exact same repro with:
1. `TARGET_MODE=jit` (`spir64`) vs. `AOT_DEVICE=bmg_g21`
2. `IGC_EnableGEPSimplification=0` vs. `1`

**Interpretation:**
- If **JIT passes** and **AOT hangs** (or `GEP=1` passes and `GEP=0` hangs) → **IGC compiler miscompile**, because SYCL source barrier semantics are identical.
- If **all** combinations hang at the same shape → source-level synchronization or out-of-bounds bug.

### Check 5: Static GEN ISA Dump
Dump the compiled Xe2 ISA without needing a GPU debugger:
```bash
mkdir -p /tmp/igc_dump
IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=/tmp/igc_dump \
  IGC_EnableGEPSimplification=0 ./your_mx8_repro
```
In `/tmp/igc_dump/*k_jm_gemm_mx8_sg16*.asm`:
- Grep for `sync.bar` / `send.gtwy` to check if a barrier appears inside a predicated/divergent block or if barrier counts differ between the `if` and `else` paths.
- Grep for `store_block2d` / `send.ugm` to inspect the pitch and offset register calculations for `N=201024`.

---

## 3. Recommended Immediate Fix

Replace the branched epilogue in `k_jm_gemm_mx8_sg16` (and `k_jm_gemm_bf16_sg16`) with the unconditional SLM `sC` epilogue used by `k_jm_gemm_q8row_s8_sg16`. That eliminates both the conditional `group_barrier` and the 804 KB-pitch global `joint_matrix_store` in one change.
