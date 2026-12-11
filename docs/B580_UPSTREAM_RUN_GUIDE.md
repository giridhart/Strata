# Intel Arc B580 (12 GB VRAM) — Upstream Build, Minimal Config, Vision & MCP Guide

This guide covers building and running **Qwen4-35B-A3B (`q4_lite`)** and **Qwen3.8-Flash-Next (`flash_next`)** on an **Intel Arc B580 (12 GB VRAM, `bmg-g21`, Linux Level Zero, 125 GB host RAM)** using the `b580-qwen4-upstream` branch.

It uses upstream's built-in auto-tuning (stock oneMKL dense GEMMs, auto-calibrated int8/FP16 MoE crossover `STRATA_PREFILL_MMQ=auto`, `--expert-cache auto`, `--prefill auto`, `--expert-profile-save`) with **256K context**, optional **vision**, and the ported **MCP + Code Mode + Plotly UI + `/v1/runtime`** server stack.

---

## 1. Build (AOT `bmg-g21`)

Model geometry is compiled into the `strata` binary, so keep separate build folders for Qwen4 and Flash-Next.

```bash
git fetch origin
git checkout b580-qwen4-upstream
source /opt/intel/oneapi/setvars.sh --force
```

### Qwen4-35B-A3B (`q4_lite`: 40 layers, `n_embd=2048`, 256 experts)

```bash
cmake -S engine/sycl -B build_q4_b580 -G Ninja \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_SYCL_AOT=bmg-g21

cmake --build build_q4_b580 --target strata -j$(nproc)
```

### Qwen3.8-Flash-Next (`flash_next`: 48 layers, `n_embd=2560`, 512 experts)

```bash
cmake -S engine/sycl -B build_fn_b580 -G Ninja \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_SYCL_AOT=bmg-g21

cmake --build build_fn_b580 --target strata -j$(nproc)
```

> **Note:** On Linux, builds link oneMKL (`-qmkl=sequential`) by default, which is recommended (benchmarking on Arc B580 showed oneMKL wins nearly all dense shapes at `T >= 256`). If your local oneAPI compiler and oneMKL versions mismatch (`libsycl.so` ABI error at link), pass `-DSTRATA_SYCL_NO_ONEMKL=ON` or source a matched compiler+oneMKL pair.

---

## 2. Vision Files (`mmproj`) — Download & Verify

Each model family requires **its own** `mmproj` file (`n_embd = 2048` for Qwen4 vs `2560` for Flash-Next — do not mix them). Both models reuse the same `strata-vision` binary.

### Qwen4-35B-A3B (`mmproj-BF16.gguf`, 861 MiB)

```bash
curl -fL --retry 3 -o /PATH/TO/qwen4/mmproj-BF16.gguf \
  "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/mmproj-BF16.gguf"

sha256sum /PATH/TO/qwen4/mmproj-BF16.gguf
# Expected: db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e
```

### Qwen3.8-Flash-Next (`mmproj-Qwen3.8-Flash-Next-BF16.gguf`, 866 MiB)

```bash
curl -fL --retry 3 -o /PATH/TO/flash_next/mmproj-Qwen3.8-Flash-Next-BF16.gguf \
  "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/mmproj-Qwen3.8-Flash-Next-BF16.gguf"

sha256sum /PATH/TO/flash_next/mmproj-Qwen3.8-Flash-Next-BF16.gguf
# Expected: b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0
```

Keep `"gpu": false` in the `"vision"` block on a 12 GB Arc B580 so the vision encoder runs on CPU and never takes VRAM away from the expert cache.

---

## 3. Minimal 256K Configs

### A. Qwen4-35B-A3B (`strata_q4.json`)

```json
{
  "exe": "/PATH/TO/build_q4_b580/strata",
  "args": [
    "--pack", "/PATH/TO/qwen4/pack",
    "--native", "/PATH/TO/qwen4/trunk40.gguf",
    "--ple-gguf", "/PATH/TO/qwen4/Qwen4-35B-A3B-UD-Q6_K_XL_-00002-of-00002.gguf",
    "--expert-profile", "/PATH/TO/qwen4/profile.bin",
    "--expert-profile-save", "/PATH/TO/qwen4/profile.bin",
    "--expert-cache", "auto",
    "--stream-experts",
    "--ple-io", "ram",
    "--max-context", "262144",
    "--kv", "int8",
    "--kv-resident", "20480",
    "--prefill", "auto",
    "--spec", "2",
    "--vision"
  ],
  "tokenizer": "/PATH/TO/qwen4/pack/tokenizer",
  "model_name": "qwen4-35b-a3b",
  "vision": {
    "exe": "/PATH/TO/strata-vision",
    "mmproj": "/PATH/TO/qwen4/mmproj-BF16.gguf",
    "model": "/PATH/TO/qwen4/trunk40.gguf",
    "gpu": false,
    "max_tokens": 1024
  }
}
```

> **Notes:**
> - If you do not have an existing `profile.bin` yet, remove `"--expert-profile"` and set `"--prefill", "4096"`; keep `"--expert-profile-save"` so the server builds one automatically while you chat.
> - Omit `"--vision"` and the `"vision"` block if you do not need image input.
> - On a 12 GB B580 with 125 GB RAM, `--kv int8 --kv-resident 20480` keeps full 256K KV in pinned host RAM while leaving ~2.9 GiB more VRAM for resident experts and keeping Battlemage's ESIMD int8 prompt attention active.

### B. Qwen3.8-Flash-Next (`strata_fn.json`)

```json
{
  "exe": "/PATH/TO/build_fn_b580/strata",
  "args": [
    "--pack", "/PATH/TO/flash_next/pack",
    "--native", "/PATH/TO/flash_next/Qwen3.8-Flash-Next-00001-of-00002.gguf",
    "--expert-profile", "/PATH/TO/flash_next/profile.bin",
    "--expert-profile-save", "/PATH/TO/flash_next/profile.bin",
    "--expert-cache", "auto",
    "--stream-experts",
    "--ple-io", "ram",
    "--max-context", "262144",
    "--kv", "int8",
    "--kv-resident", "20480",
    "--prefill", "auto",
    "--spec", "2",
    "--vision"
  ],
  "tokenizer": "/PATH/TO/flash_next/pack/tokenizer",
  "model_name": "qwen3.8-flash-next",
  "vision": {
    "exe": "/PATH/TO/strata-vision",
    "mmproj": "/PATH/TO/flash_next/mmproj-Qwen3.8-Flash-Next-BF16.gguf",
    "model": "/PATH/TO/flash_next/Qwen3.8-Flash-Next-00001-of-00002.gguf",
    "gpu": false,
    "max_tokens": 1024
  }
}
```

*(If you use the Flash-Next MTP drafter, add `"--mtp", "/PATH/TO/flash_next/mtp"` and change `"--spec"` to `"4"`.)*

---

## 4. Optional: Enabling MCP, Code Mode & Interactive Plotly Charts

Add these blocks to `strata_q4.json` or `strata_fn.json` to enable the ported Code Mode sandboxes (`run_python` / `run_javascript` / hybrid `"both"`), interactive Plotly charts in the web UI, and built-in MCP tool servers (`terminal/tools/mcp_*.py`):

```json
  "mcp_servers": {
    "math":     { "command": "uv", "args": ["run", "-q", "python", "terminal/tools/mcp_math.py"] },
    "symbolic": { "command": "uv", "args": ["run", "-q", "--with", "sympy", "--with", "pint", "python", "terminal/tools/mcp_symbolic.py"] },
    "logic":    { "command": "uv", "args": ["run", "-q", "--with", "z3-solver", "python", "terminal/tools/mcp_logic.py"] },
    "linter":   { "command": "uv", "args": ["run", "-q", "python", "terminal/tools/mcp_linter.py"] },
    "devtools": { "command": "uv", "args": ["run", "-q", "--with", "python-dateutil", "python", "terminal/tools/mcp_devtools.py"] }
  },
  "mcp": {
    "codemode": true,
    "codemode_lang": "both",
    "timeout_s": 30.0,
    "max_result_chars": 10000,
    "max_rounds": 8
  }
```

- Set `"codemode_lang"` to `"python"`, `"javascript"` (QuickJS), or `"both"` (hybrid — exposes both `run_python` and `run_javascript`).
- In `run_python`, calling `render_interactive_plot(fig)` on a Plotly figure renders an interactive chart directly in the web chat UI.
- **`uv` support:** `run_python` automatically detects `uv` on `PATH` and uses `uv run -q --with ...` whenever the model requests extra PyPI packages (e.g. `plotly`, `pandas`, `numpy`). The `uv run -q --with ...` entries above install and cache each MCP tool's dependencies automatically (`mcp_symbolic` needs `sympy` + `pint`, `mcp_logic` needs `z3-solver`, `mcp_devtools` needs `python-dateutil`; `mcp_math` and `mcp_linter` are stdlib-only). If you prefer plain `"command": "python3"`, install `sympy pint z3-solver python-dateutil quickjs` into your venv once.
- Runtime telemetry is available at `GET http://127.0.0.1:8095/v1/runtime`.

---

## 5. Run Commands (Local `127.0.0.1:8095`)

Always clear `STRATA_VERIFY_NO_HOST` and `STRATA_VERIFY_DEVICE_PLAN` from the environment — on Qwen4 `GSQ-RCO-IQ3_S` on Arc B580, both caused output corruption in testing, whereas stock `--stream-experts` without them ran cleanly at 49.6-62.0 tok/s decode and 1,800+ tok/s peak prefill.

### Launch Qwen4-35B-A3B

```bash
source /opt/intel/oneapi/setvars.sh --force

env -u STRATA_VERIFY_NO_HOST \
    -u STRATA_VERIFY_DEVICE_PLAN \
    -u STRATA_XMX_GEMM_TABLE \
    -u STRATA_XMX_GEMM_MODE \
    -u STRATA_DENSE_XMX \
    SYCL_CACHE_PERSISTENT=1 \
    PYTHONPATH=terminal \
    python3 -m serve.server --engine strata --config strata_q4.json --port 8095
```

With `uv` (add `--with quickjs` if using `codemode_lang: "javascript"` or `"both"`):

```bash
env -u STRATA_VERIFY_NO_HOST \
    -u STRATA_VERIFY_DEVICE_PLAN \
    -u STRATA_XMX_GEMM_TABLE \
    -u STRATA_XMX_GEMM_MODE \
    -u STRATA_DENSE_XMX \
    SYCL_CACHE_PERSISTENT=1 \
    PYTHONPATH=terminal \
    uv run --with quickjs python -m serve.server --engine strata --config strata_q4.json --port 8095
```

### Launch Qwen3.8-Flash-Next

```bash
source /opt/intel/oneapi/setvars.sh --force

env -u STRATA_VERIFY_NO_HOST \
    -u STRATA_VERIFY_DEVICE_PLAN \
    -u STRATA_XMX_GEMM_TABLE \
    -u STRATA_XMX_GEMM_MODE \
    -u STRATA_DENSE_XMX \
    SYCL_CACHE_PERSISTENT=1 \
    PYTHONPATH=terminal \
    python3 -m serve.server --engine strata --config strata_fn.json --port 8095
```

*(Replace `python3` with `uv run --with quickjs python` to launch under `uv`.)*

Open `http://127.0.0.1:8095` in your browser once the server prints that it is ready.

---

## 6. Quick Rules Summary (Arc B580 Linux)

| Setting | Recommendation | Why |
|---|---|---|
| `--stream-experts` | **Always ON** | Uses USM pinned mirror; avoids Linux `xe` GPU page fault on pageable host arena |
| `STRATA_VERIFY_NO_HOST` / `STRATA_VERIFY_DEVICE_PLAN` | **Unset** | Caused output corruption/spiraling on Qwen4 `GSQ-RCO-IQ3_S` |
| `--max-context 262144 --kv int8 --kv-resident 20480` | **Recommended for 256K** | Keeps full 256K KV in 125 GB RAM, saves ~2.9 GiB VRAM for experts, keeps ESIMD int8 prompt attention active |
| `STRATA_XMX_GEMM_TABLE` | **Leave unset** | On Linux, stock oneMKL already wins nearly every dense shape at `T >= 256` |
| `"vision": {"gpu": false}` | **CPU mode** | Keeps all 12 GB VRAM dedicated to the LLM + expert cache |
