# `tilelang-weft-bench` (`0.2.0`) Engineering & Evaluation Rules

## 1. Scope & Architecture

`tilelang-weft-bench` (`0.2.0`) provides:
1. **`tilelang_weft_bench.compilerinfra_adapter:measure`** — the local-on-target `compiler-infra 0.6.0` measurement adapter matching `product.json` (`"bench": {"package": "tilelang_weft_bench.compilerinfra_adapter"}`).
2. **`tilelang_weft_bench.splits`** — deterministic, strictly disjoint `"calibration"` (power-of-two / standard model shapes) and frozen `"holdout"` (prime, unaligned, tail-heavy, and cross-scale shapes) suites for `compilerinfra-dev model-accuracy` and `inspect readiness`.
3. **`tilelang_weft_bench.catalogs`** — unified `TileLang 2.0` operator bindings across **six `1T` targets** (`sg2044`, `k1`, `k3-x100`, `k3-a100`, `v100` / `rvv-v100`, `x86-1t`) and **five homogeneous multi-core RISC-V targets** (`sg2044-8t`, `k1-4t`, `k3-x100-8t`, `k3-a100-8t`, `v100-8t`).

---

## 2. Mandatory Measurement & Representation Invariants

1. **Local-On-Target Execution & Homogeneous Pinning**:
   - `compilerinfra_adapter.measure` rejects `transport == "ssh"`. Open and measure the installed candidate directly on the execution host under physical board lock (`fcntl.flock`).
   - Bind homogeneous CPU cores via `weft_core.cpu.bind_cpus(cpus)`:
     - `sg2044` / `sg2044-8t`: `[0]` / `[0..7]` (`128-bit` RVV 1.0)
     - `k1` / `k1-4t`: `[0]` / `[0..3]` (`256-bit` RVV 1.0 + `spacemit-ime1`; cores `[4..7]` lack IME1; route all outputs/caches under `/data`)
     - `k3-x100` / `k3-x100-8t`: `[0]` / `[0..7]` (`256-bit` RVV 1.0 + `_zba`; serialize strictly with `k3-a100` on shared K3 hardware)
     - `k3-a100` / `k3-a100-8t`: `[8]` / `[8..15]` (`1024-bit` RVV 1.0 + `spacemit-ime2`; write PID to `/proc/set_ai_thread` **before** `sched_setaffinity`)
     - `v100` (`rvv-v100`) / `v100-8t`: `[0]` / `[0..7]` (`256-bit` RVV 1.0 + `zvfbfmin`/`zvfbfwma` native `gemm_bf16_f32`; route all outputs/caches under `/mnt/data2`)
     - `x86-1t`: `[0]` (`x86_64` single-thread baseline)
2. **Tamper-Evident Receipts & Protocol Comparability (`v3` Schema)**:
   - Unpack `*.cimeas` packages via `compilerinfra.measured.unpack`, verifying SHA-256 payload integrity plus `(exit, root_sha256, configuration, fingerprint)` against the installed `compilerinfra.Compiler(library)`.
   - Execute **1 `"automatic"` run** (for median winner latency) and **1 `"forced"` run per remaining valid `row_id`**.
   - Adaptively scale `repeat` on sub-`50 us` microkernels (`>= 0.05 ms` per timed batch) so coarse RISC-V `rdtime` counters never emit `0.0 ms` samples.
   - Seal every sample vector via `compilerinfra.performance.timed_receipt` and verify `compilerinfra.performance.check_protocol(protocol, receipt)` returns `comparable == True` (`excluded == []` in `compilerinfra.performance.accuracy`).
3. **Zero Oracle or Tolerance Modification**:
   - **NEVER** modify `weft_bench`, GGML, OpenBLAS, oneDNN, or PyTorch reference implementations or widen `atol` / `rtol` tolerances.
4. **Clean Unified Bindings**:
   - Target catalogs must bind unified `TileLang 2.0` author kernels without hardcoded per-case `lmul_eighths` / `unroll` `backend_options`, compiler vectorization workarounds, or leaked temporary scratch `workspaces` (`Panel`, `PackedActivation`, `Scratch`).
5. **Zero Secrets / PII**:
   - Never commit real IP addresses, SSH usernames, tokens, or private host paths anywhere in code, tests, comments, or configuration examples. Use placeholders such as `<user>` and `<host>` exclusively.
