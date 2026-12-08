# Intel Arc B580 (12 GB): Testing Qwen4-35B-A3B (`GSQ-RCO-IQ3_S` vs `UD-Q4_K_XL`)

This guide covers manually downloading, preparing, building, serving, and benchmarking **only** the two recommended Qwen4-35B-A3B GGUF builds for an **Intel Arc B580 (12 GB VRAM, Xe2 `bmg_g21`)** using the hybrid GPU + CPU `strata` (`-DSTRATA_GEOMETRY=q4_lite`) SYCL engine:

1. **ISTA-DASLab `GSQ-RCO-IQ3_S`** (3.50 bpw, 16.61 GB shard 1 + 21.76 GB Q8_0 PLE) — smaller expert footprint, so more of the 10,240 experts stay in 12 GB VRAM.
2. **Unsloth `UD-Q4_K_XL`** (24.72 GB shard 1 + 11.52 GB IQ4_NL PLE) — Control 0.1.78's default Intel Arc build, measured 97.69% Top-1 / 0.0153 Mean KL vs BF16 (36-probe golden suite).

> **Intel Arc 0.1.78 rules applied in this guide (do not change these for partial-VRAM B580 runs):**
> - **No MTP / DFlash2 drafter (`--spec 2` lookup only):** on Intel Arc 0.1.78, speculative verify with a drafter is not lossless when experts spill out of VRAM (`GATE-INTEL`, Arc Pro B70 partial-VRAM `UD-Q6_K_XL`: MTP matched 1/64 greedy tokens vs 64/64 with `--spec 2` lookup).
> - **No `--kv-resident`:** on Intel Arc, `--kv-resident` changed answers from token 1 and ran 15% slower on B70 (`GATE-INTEL`). Qwen4 only has 10 full-attention layers, so `--kv int8` uses ~0.32 GiB at 32K, ~0.64 GiB at 64K, and ~2.6 GiB at 256K.
> - **No fabricated speed targets:** Qwen4-35B-A3B decode tok/s has not been measured on Arc B580 in this repo yet; use Section 7 to measure both builds side by side on your machine.

---

## 1. Prerequisites & Disk Budget

- **GPU:** Intel Arc B580 (`intel_gpu_bmg_g21`, 12 GB GDDR6) on Linux with Level Zero driver.
- **Compiler:** Intel oneAPI DPC++/C++ (`icx`, `icpx`, `ocloc` for AOT):
  ```sh
  source /opt/intel/oneapi/setvars.sh --force
  ```
- **System RAM:** 64 GB+ recommended (128 GB gives headroom for both PLE tables and cold experts in RAM).
- **Disk space (for keeping both models prepared side by side):**
  - `GSQ-RCO-IQ3_S`: ~38.4 GB download + ~18.0 GB prepared trunk/pack (~56.5 GB total).
  - `UD-Q4_K_XL`: ~36.2 GB download + ~25.0 GB prepared trunk/pack (~61.5 GB total).
  - Total if keeping both: ~118 GB free disk space.

Choose a data root (used in all commands below):

```sh
export QWEN4_DIR=/data/qwen4
mkdir -p "${QWEN4_DIR}/gsq-iq3_s" "${QWEN4_DIR}/ud-q4_k_xl" "${QWEN4_DIR}/ple"
```

---

## 2. Manual Model Downloads (Pinned Revisions & SHA-256)

All URLs below use the exact pinned Hugging Face commits and SHA-256 hashes from [terminal/strata_control/qwen4_family.py](../terminal/strata_control/qwen4_family.py). `curl -C -` resumes interrupted downloads cleanly.

### 2A. Download `GSQ-RCO-IQ3_S` (ISTA-DASLab)

1. **Shard 1 — model weights** (`16,613,949,728` bytes, 16.61 GB):
   ```sh
   curl -fL -C - --retry 5 --retry-delay 5 \
     -o "${QWEN4_DIR}/gsq-iq3_s/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf" \
     "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
   ```

2. **Shard 2 — Q8_0 PLE / n-gram table** (`21,760,487,616` bytes, 21.76 GB; byte-identical to ISTA's `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`):
   ```sh
   curl -fL -C - --retry 5 --retry-delay 5 \
     -o "${QWEN4_DIR}/ple/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf" \
     "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
   ```

   > *(Optional, 128 GB RAM hosts only)* If you specifically want ISTA's full BF16 PLE table (`40,960,917,696` bytes, 40.96 GB, SHA-256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`) instead of Q8_0:
   > ```sh
   > curl -fL -C - --retry 5 --retry-delay 5 \
   >   -o "${QWEN4_DIR}/ple/Qwen4-35B-A3B-ngram-BF16.gguf" \
   >   "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
   > ```

### 2B. Download `UD-Q4_K_XL` (Unsloth)

1. **Shard 1 — model weights** (`24,719,106,144` bytes, 24.72 GB):
   ```sh
   curl -fL -C - --retry 5 --retry-delay 5 \
     -o "${QWEN4_DIR}/ud-q4_k_xl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
     "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
   ```

2. **Shard 2 — IQ4_NL PLE / n-gram table** (`11,520,258,240` bytes, 11.52 GB):
   ```sh
   curl -fL -C - --retry 5 --retry-delay 5 \
     -o "${QWEN4_DIR}/ple/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" \
     "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
   ```

### 2C. Verify All Downloaded Files (SHA-256)

```sh
sha256sum -c <<EOF
4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6  ${QWEN4_DIR}/gsq-iq3_s/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e  ${QWEN4_DIR}/ple/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8  ${QWEN4_DIR}/ud-q4_k_xl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  ${QWEN4_DIR}/ple/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
EOF
```

### 2D. Official Tokenizer Files (Recommended)

`iq_pack.py` exports a `tokenizer/` folder from each GGUF automatically, or you can fetch the pinned official Hugging Face tokenizer files from `Qwen/Qwen4-35B-A3B` (matching `setup.py` byte for byte) and share one `tokenizer/` directory between both builds:

```sh
mkdir -p "${QWEN4_DIR}/tokenizer-hf"
BASE_TOK="https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
for f in tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json; do
  curl -fL -C - --retry 5 --retry-delay 5 -o "${QWEN4_DIR}/tokenizer-hf/${f}" "${BASE_TOK}/${f}"
done

sha256sum -c <<EOF
acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e  ${QWEN4_DIR}/tokenizer-hf/tokenizer.json
316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9  ${QWEN4_DIR}/tokenizer-hf/tokenizer_config.json
33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0  ${QWEN4_DIR}/tokenizer-hf/chat_template.jinja
fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc  ${QWEN4_DIR}/tokenizer-hf/generation_config.json
EOF

PYTHONPATH=terminal/tools python3 -c \
  "import strata_tokenizer; strata_tokenizer.extract_hf('${QWEN4_DIR}/tokenizer-hf', '${QWEN4_DIR}', pre='qwen35')"
```

This writes `${QWEN4_DIR}/tokenizer/` (`vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json`, `chat_template.jinja`).

---

## 3. Prepare the Trunk Views & Packs

Run these from the Strata repository root. Each model needs:
1. A 40-block trunk GGUF (`qwen4_split_gguf.py` splits merged attention/SSM/HC tensors and drops `blk.40` without re-quantizing).
2. A Strata pack directory (`iq_pack.py --compat-bf16`).

### 3A. Prepare `GSQ-RCO-IQ3_S`

```sh
python3 terminal/tools/qwen4_split_gguf.py \
  --gguf "${QWEN4_DIR}/gsq-iq3_s/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf" \
  --out  "${QWEN4_DIR}/gsq-iq3_s/trunk40.gguf"

python3 terminal/tools/iq_pack.py \
  --gguf "${QWEN4_DIR}/gsq-iq3_s/trunk40.gguf" \
  --out  "${QWEN4_DIR}/gsq-iq3_s/pack" \
  --compat-bf16
```

### 3B. Prepare `UD-Q4_K_XL`

```sh
python3 terminal/tools/qwen4_split_gguf.py \
  --gguf "${QWEN4_DIR}/ud-q4_k_xl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
  --out  "${QWEN4_DIR}/ud-q4_k_xl/trunk40.gguf"

python3 terminal/tools/iq_pack.py \
  --gguf "${QWEN4_DIR}/ud-q4_k_xl/trunk40.gguf" \
  --out  "${QWEN4_DIR}/ud-q4_k_xl/pack" \
  --compat-bf16
```

### 3C. Copy the Calibrated STRP Expert Profile

Use the calibrated 40×256 STRP v1 ranking shipped in the repo so the hottest experts stay resident in your 12 GB B580 VRAM:

```sh
cp terminal/data/qwen4_strp_ranks.bin "${QWEN4_DIR}/expert-profile-40x256.bin"
```

---

## 4. Build `strata` (`q4_lite`) for Arc B580 & Generate the GEMM Table

Build into a dedicated `build_q4exp_sycl` directory so it does not overwrite an existing `build_sycl` (Flash-Next) build.

### 4A. Build the Production Binary (AOT `bmg_g21`)

```sh
source /opt/intel/oneapi/setvars.sh --force

cmake -S engine -B build_q4exp_sycl -G Ninja \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_SYCL=ON \
  -DSTRATA_TARGET_XE2=ON \
  -DSTRATA_XMX_SG16=ON \
  -DSTRATA_AOT_BMG=ON \
  -DSTRATA_AOT_DEVICE=bmg_g21 \
  -DCMAKE_CXX_FLAGS="-DSTRATA_XMX_SG16=1" \
  -DSTRATA_BUILD_INKLING=OFF \
  -DSTRATA_BUILD_PERF=ON \
  -DSTRATA_BUILD_TESTS=OFF

cmake --build build_q4exp_sycl --target strata -j"$(nproc)"
```

Verify the binary built cleanly:

```sh
./build_q4exp_sycl/strata --info
```

### 4B. Generate the B580 Dense GEMM Table (`q4exp_xmx_gemm_table.txt`)

Run the B580 dense GEMM sweep once on the target B580 machine (only builds `q4_lite` perf binaries, skipping `strata-q4-lite`):

```sh
cmake --build build_q4exp_sycl --target perf_esimd_dense_gemm -j"$(nproc)"

mkdir -p bench_results/qwen4_b580
ONEAPI_DEVICE_SELECTOR=level_zero:0 \
SYCL_CACHE_PERSISTENT=1 \
SYCL_UR_USE_LEVEL_ZERO_V2=1 \
  ./build_q4exp_sycl/perf_esimd_dense_gemm both 10 standard q4_lite \
  | tee bench_results/qwen4_b580/q4exp_dense_gemm.log

python3 engine/perf/sycl/analyze_esimd_select.py \
  bench_results/qwen4_b580/q4exp_dense_gemm.log \
  --emit-table bench_results/qwen4_b580/q4exp_xmx_gemm_table.txt \
  | tee bench_results/qwen4_b580/q4exp_dense_summary.log
```

*(Alternatively, `./tools/tune_b580_qwen4.sh --target b580` runs the full sweep for both `strata` and `strata-q4-lite`.)*

---

## 5. Server Config JSON Files (Both Models)

Replace `/path/to/Strata` with your actual repo path (e.g. `pwd`) and adjust `--pool-workers` to your CPU's fast/physical worker count (e.g. `26` on your target host; start with `auto` or your known Flash-Next value and test ±4 threads).

### Config 1: `b580-qwen4-gsq-iq3_s.json`

```json
{
  "arch": "qwen4exp_q4_lite",
  "backend": "sycl",
  "model_name": "qwen4-35b-a3b-gsq-rco-iq3_s",
  "exe": "/path/to/Strata/build_q4exp_sycl/strata",
  "tokenizer": "/data/qwen4/tokenizer",
  "gpu": [0],
  "args": [
    "--pack", "/data/qwen4/gsq-iq3_s/pack",
    "--native", "/data/qwen4/gsq-iq3_s/trunk40.gguf",
    "--native-dense-gguf", "/data/qwen4/gsq-iq3_s/trunk40.gguf",
    "--ple-gguf", "/data/qwen4/ple/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf",
    "--expert-profile", "/data/qwen4/expert-profile-40x256.bin",
    "--expert-cache", "auto",
    "--kv", "int8",
    "--prefill", "4096",
    "--max-context", "65536",
    "--spec", "2",
    "--pool-workers", "26",
    "--vram-reserve-mib", "768"
  ],
  "effort": "high",
  "env": {
    "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
    "SYCL_CACHE_PERSISTENT": "1",
    "SYCL_UR_USE_LEVEL_ZERO_V2": "1",
    "STRATA_GR_ESIMD_2D": "auto",
    "STRATA_XMX_GEMM_TABLE": "/path/to/Strata/bench_results/qwen4_b580/q4exp_xmx_gemm_table.txt"
  }
}
```

### Config 2: `b580-qwen4-ud-q4_k_xl.json`

```json
{
  "arch": "qwen4exp_q4_lite",
  "backend": "sycl",
  "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
  "exe": "/path/to/Strata/build_q4exp_sycl/strata",
  "tokenizer": "/data/qwen4/tokenizer",
  "gpu": [0],
  "args": [
    "--pack", "/data/qwen4/ud-q4_k_xl/pack",
    "--native", "/data/qwen4/ud-q4_k_xl/trunk40.gguf",
    "--native-dense-gguf", "/data/qwen4/ud-q4_k_xl/trunk40.gguf",
    "--ple-gguf", "/data/qwen4/ple/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    "--expert-profile", "/data/qwen4/expert-profile-40x256.bin",
    "--expert-cache", "auto",
    "--kv", "int8",
    "--prefill", "4096",
    "--max-context", "65536",
    "--spec", "2",
    "--pool-workers", "26",
    "--vram-reserve-mib", "768"
  ],
  "effort": "high",
  "env": {
    "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
    "SYCL_CACHE_PERSISTENT": "1",
    "SYCL_UR_USE_LEVEL_ZERO_V2": "1",
    "STRATA_GR_ESIMD_2D": "auto",
    "STRATA_XMX_GEMM_TABLE": "/path/to/Strata/bench_results/qwen4_b580/q4exp_xmx_gemm_table.txt"
  }
}
```

> **Notes on flags:**
> - `--native-dense-gguf` must point to `trunk40.gguf` (otherwise `--ple-gguf` is added to the dense tensor list and refused on duplicate tensors).
> - Keep `"qwen4_mtp"` omitted and `--spec 2` set (lookup drafting only; no MTP drafter while spilling out of 12 GB VRAM on Intel Arc).
> - Do **not** add `--kv-resident`. If you want longer context (`131072` or `262144`), raise `--max-context` directly (at 262K, `--kv int8` is ~2.6 GiB).
> - If you did not run Section 2D, point `"tokenizer"` to `/data/qwen4/gsq-iq3_s/pack/tokenizer` or `/data/qwen4/ud-q4_k_xl/pack/tokenizer`.

---

## 6. Start the Server & Run a Quick Smoke Check

Start one model at a time on `127.0.0.1:8080`:

```sh
source /opt/intel/oneapi/setvars.sh --force

PYTHONPATH=terminal python3 -m serve.server \
  --engine strata \
  --config b580-qwen4-gsq-iq3_s.json \
  --host 127.0.0.1 \
  --port 8080
```

Check the startup log for:
1. `strata xmx_gemm: loaded N dispatch rules from ...` (confirms your B580 table loaded).
2. The VRAM expert cache count reported by `--expert-cache auto` (compare how many of the 10,240 experts stay in VRAM for `GSQ-RCO-IQ3_S` vs `UD-Q4_K_XL`).

Run a deterministic (`temperature: 0`) sanity check in another shell:

```sh
curl -s http://127.0.0.1:8080/health

curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-gsq-rco-iq3_s",
    "messages": [{"role": "user", "content": "Write a Python function to check if a number is prime, and explain its time complexity in two sentences."}],
    "max_tokens": 256,
    "temperature": 0
  }'
```

---

## 7. Side-by-Side Benchmark (`GSQ-RCO-IQ3_S` vs `UD-Q4_K_XL`)

Use `terminal/tools/strata_bench.py` to measure chat decode, 4K/16K prefill, and multi-turn agent decode on both builds and print a side-by-side comparison table.

1. **Benchmark `GSQ-RCO-IQ3_S`** (with no other server running on port 8080):
   ```sh
   source /opt/intel/oneapi/setvars.sh --force

   python3 terminal/tools/strata_bench.py \
     --config b580-qwen4-gsq-iq3_s.json \
     --runs 3 \
     --out bench_results/b580-gsq-iq3_s
   ```

2. **Benchmark `UD-Q4_K_XL` and compare against `GSQ-RCO-IQ3_S`:**
   ```sh
   python3 terminal/tools/strata_bench.py \
     --config b580-qwen4-ud-q4_k_xl.json \
     --runs 3 \
     --out bench_results/b580-ud-q4_k_xl \
     --compare bench_results/b580-gsq-iq3_s
   ```

3. *(Optional)* Add `--long` to include a ~32K-token prompt test, or `--think` to benchmark with thinking enabled (default suite turns thinking off).

### What to Compare When Picking Your Daily Driver

- **Decode tok/s** (chat + agent turn): check whether both hit your 40–50 tok/s target and compare the VRAM expert cache hit rate in the engine logs.
- **Prompt prefill tok/s** (4K / 16K / 32K): check how well your B580 `q4exp_xmx_gemm_table.txt` holds up on longer prompts.
- **Output quality on your own coding/reasoning prompts:** run the same 3–5 real prompts at `temperature: 0` against both models (especially multi-file code edits and tool-calling turns if you use `opencode`).

---

## 8. Troubleshooting

- **Multiple Intel GPUs (iGPU + discrete Arc B580):** run `sycl-ls` to find the Level Zero index of the Arc B580, then update `"gpu": [<idx>]` and `"ONEAPI_DEVICE_SELECTOR": "level_zero:<idx>"`.
- **VRAM pressure / desktop display on the B580:** raise `--vram-reserve-mib` from `768` to `1280` or `1536`, or lower `--prefill` from `4096` to `2048`.
- **CPU expert bottleneck during decode:** test `--pool-workers` at `16`, `22`, `26`, and `auto` — too many workers on hyperthreaded or hybrid P/E CPUs can hurt RAM-bandwidth-bound expert decode.
- **Confirming the GEMM table helps:** temporarily replace `"STRATA_XMX_GEMM_TABLE"` with `"STRATA_XMX_GEMM_MODE": "jm"` and compare 4K/16K prompt tok/s.
