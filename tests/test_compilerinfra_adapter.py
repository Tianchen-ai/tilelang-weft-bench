"""Unit & live C++/WeftIR tests for tilelang_weft_bench.compilerinfra_adapter:measure."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
from typing import Any

from compilerinfra.performance import accuracy, measurement_rows
import pytest

import tilelang_weft_bench
from tilelang_weft_bench.compilerinfra_adapter import (
    MIN_TIMED_BATCH_MS,
    _fallback_check_protocol,
    _fallback_timed_receipt,
    bench_describe,
    bench_list,
    bind_homogeneous_cpus,
    check_protocol,
    measure,
    pack_cimeas,
    resolve_clean_compiler,
    sample_adaptive_batches,
    timed_receipt,
    unpack_and_verify_cimeas,
    validate_local_execution,
    validate_safe_output_path,
)

_DUMMY_FINGERPRINT = {"product": "tilelang_weft", "version": "2.0.0", "sha256": "a" * 64}
_DUMMY_ROOT_SHA = "b" * 64


class _MockCompiler:
    def __init__(
        self,
        _library: str | Path,
        configuration: dict[str, Any] | None = None,
        *,
        fingerprint: Any = _DUMMY_FINGERPRINT,
        exits: dict[str, Any] | None = None,
    ) -> None:
        self._config = dict(configuration or {})
        self._fingerprint = fingerprint
        self._exits = exits if exits is not None else {"weft": {"valid": True}}

    def __enter__(self) -> "_MockCompiler":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def describe(self) -> dict[str, Any]:
        return {
            "fingerprint": self._fingerprint,
            "configuration": self._config,
            "exits": self._exits,
        }


def _make_explain_report(
    *,
    compilation_id: str,
    compiler_candidate: str,
    artifact_sha256: str,
    package_sha256: str,
    family: str,
    selected_structure: str,
    candidates_spec: list[dict[str, Any]],
    product_default: bool,
    configuration: dict[str, Any],
) -> dict[str, Any]:
    chosen = next(c for c in candidates_spec if c["candidate"] == selected_structure)
    row_keys = list(chosen["rows"].keys())
    events = [
        {
            "family": family,
            "action": "candidate",
            "implementation": f"levels/storage/supply::{c['candidate']}",
            "operation": "tile.gemm",
            "location": "kernel.py:1:1",
            "value": c["candidate"],
            "details": {
                "candidate": c["candidate"],
                "selected": c["candidate"] == selected_structure,
                "eliminated": False,
                "predicted_ns": c["predicted_ns"],
                "rows": c["rows"],
            },
        }
        for c in candidates_spec
    ]
    return {
        "compilation_id": compilation_id,
        "candidate": compiler_candidate,
        "error": "",
        "exit": "weft",
        "calibration_profile": "x86-1t",
        "root_sha256": _DUMMY_ROOT_SHA,
        "artifact_sha256": artifact_sha256,
        "package_sha256": package_sha256,
        "product_default": product_default,
        "configuration": configuration,
        "fingerprint": _DUMMY_FINGERPRINT,
        "identity": {
            "compilation_id": compilation_id,
            "compiler_candidate": compiler_candidate,
            "artifact_sha256": artifact_sha256,
            "decisions": [
                {
                    "family": family,
                    "structure": selected_structure,
                    "rows": row_keys,
                }
            ],
        },
        "events": events,
    }


def _gemm_row_dispatch_c_source(M: int, N: int, K: int, *, corrupt: bool = False) -> str:
    bias_expr = " + 100.0f" if corrupt else ""
    return f"""
#include <stddef.h>
#include <stdint.h>

int ci_gemm_dispatch(void **args, int64_t row_idx, int threads) {{
  (void)threads;
  const float *X = (const float *)args[0];
  const float *W = (const float *)args[1];
  float *Y = (float *)args[2];
  const size_t M = {M}u, N = {N}u, K = {K}u;
  const size_t tile_n = (row_idx == 0) ? 4u : ((row_idx == 1) ? 8u : 16u);
  for (size_t m = 0; m < M; ++m) {{
    for (size_t nb = 0; nb < N; nb += tile_n) {{
      const size_t n_end = (nb + tile_n < N) ? (nb + tile_n) : N;
      for (size_t n = nb; n < n_end; ++n) {{
        double acc = 0.0;
        for (size_t k = 0; k < K; ++k) {{
          acc += (double)X[m * K + k] * (double)W[n * K + k];
        }}
        Y[m * N + n] = (float)acc{bias_expr};
      }}
    }}
  }}
  return 0;
}}
"""


def _rms_norm_c_source(M: int, N: int) -> str:
    return f"""
#include <math.h>
#include <stddef.h>

void ci_rms_norm(const float *X, const float *Weight, float *Y, float epsilon) {{
  const size_t M = {M}u, N = {N}u;
  for (size_t m = 0; m < M; ++m) {{
    double sq = 0.0;
    for (size_t n = 0; n < N; ++n) {{
      double v = (double)X[m * N + n];
      sq += v * v;
    }}
    double inv = 1.0 / sqrt(sq / (double)N + (double)epsilon);
    for (size_t n = 0; n < N; ++n) {{
      Y[m * N + n] = (float)((double)X[m * N + n] * inv * (double)Weight[n]);
    }}
  }}
}}
"""


def test_local_execution_storage_and_affinity_guards(tmp_path: Path) -> None:
    # 1. SSH transport & remote deployment must be cleanly rejected with run_locked_bench guidance
    with pytest.raises(ValueError, match="run_locked_bench.py"):
        validate_local_execution({}, {"transport": "ssh", "op": "gemm_f32"})
    with pytest.raises(ValueError, match="run_locked_bench.py"):
        validate_local_execution({}, {"deployment": {"host": "<user>@<host>"}, "op": "gemm_f32"})

    # 2. Safe storage path enforcement for k1 (/data) and v100 (/mnt/data2)
    with pytest.raises(ValueError, match="/data"):
        validate_safe_output_path("k1", "/tmp/unsafe_k1_out", host_arch="riscv64")
    with pytest.raises(ValueError, match="/mnt/data2"):
        validate_safe_output_path("rvv-v100", "/home/unsafe_v100_out", host_arch="riscv64")

    # 3. Homogeneous CPU core validation + k3-a100 /proc/set_ai_thread ordering
    with pytest.raises(ValueError, match="disallowed core"):
        bind_homogeneous_cpus("k1", [0, 4], bind_fn=lambda _: None)
    with pytest.raises(ValueError, match="disallowed core"):
        bind_homogeneous_cpus("k3-a100", [0], bind_fn=lambda _: None)
    with pytest.raises(ValueError, match="disallowed core"):
        bind_homogeneous_cpus("k3-x100", [8], bind_fn=lambda _: None)

    call_order: list[str] = []
    fake_ai_proc = tmp_path / "set_ai_thread"
    fake_ai_proc.write_text("", encoding="utf-8")

    def record_bind(cpus: list[int]) -> None:
        # Must already contain PID before bind_cpus is invoked!
        assert fake_ai_proc.read_text(encoding="utf-8") == str(os.getpid())
        call_order.append(f"bind:{cpus}")

    pinned = bind_homogeneous_cpus(
        "k3-a100-8t",
        [15, 8, 9, 10, 11, 12, 13, 14],
        bind_fn=record_bind,
        ai_thread_path=fake_ai_proc,
    )
    assert pinned == [8, 9, 10, 11, 12, 13, 14, 15]
    assert call_order == ["bind:[8, 9, 10, 11, 12, 13, 14, 15]"]


def test_resolve_clean_compiler_skips_ccache_wrappers(tmp_path: Path) -> None:
    ccache_bin = tmp_path / "ccache"
    ccache_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    ccache_bin.chmod(0o755)

    wrapper_dir = tmp_path / "ccache_wrappers"
    wrapper_dir.mkdir()
    clang_symlink = wrapper_dir / "clang"
    clang_symlink.symlink_to(ccache_bin)

    cmd, _ = resolve_clean_compiler(cxx=False, search_path=str(wrapper_dir))
    assert "ccache" not in cmd[0].lower()

    cxx_cmd, _ = resolve_clean_compiler(cxx=True, search_path=str(wrapper_dir))
    assert "ccache" not in cxx_cmd[0].lower()


def test_resolve_clean_compiler_preserves_clangxx_symlink_and_cxx_mode(tmp_path: Path) -> None:
    """Verify clang++ -> clang symlinks retain clang++ argv[0] (C++ mode) while skipping ccache."""
    ccache_bin = tmp_path / "ccache"
    ccache_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    ccache_bin.chmod(0o755)

    ccache_front = tmp_path / "00_front_bin"
    ccache_front.mkdir()
    (ccache_front / "clang++").symlink_to(ccache_bin)
    (ccache_front / "g++").symlink_to(ccache_bin)

    llvm_bin = tmp_path / "llvm_lib_bin"
    llvm_bin.mkdir()
    real_clang = llvm_bin / "clang"
    real_clang.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    real_clang.chmod(0o755)

    usr_bin = tmp_path / "usr_bin"
    usr_bin.mkdir()
    clangxx_link = usr_bin / "clang++"
    clangxx_link.symlink_to(real_clang)

    search_path = os.pathsep.join([str(ccache_front), str(usr_bin)])
    cxx_cmd, _ = resolve_clean_compiler(cxx=True, search_path=search_path)
    # Must skip ccache_front/clang++ and preserve usr_bin/clang++ (NOT strip to llvm_lib_bin/clang)!
    assert cxx_cmd == [str(clangxx_link)]
    assert Path(cxx_cmd[0]).name == "clang++"

    # When only plain `clang` (without `++` symlink) exists, must append --driver-mode=g++
    clang_only_cmd, _ = resolve_clean_compiler(cxx=True, search_path=str(llvm_bin))
    assert clang_only_cmd == [str(real_clang), "--driver-mode=g++"]

    # Also check bundled fallback includes --driver-mode=g++ and -lstdc++ when cxx=True
    bundled_cmd, bundled_ldflags = resolve_clean_compiler(cxx=True, prefer_bundled=True)
    assert "--driver-mode=g++" in bundled_cmd
    assert "-lstdc++" in bundled_ldflags


def test_cimeas_unpack_and_tamper_detection(tmp_path: Path) -> None:
    fake_lib = tmp_path / "libtilelang_weft.so"
    fake_lib.write_bytes(b"ELF_STUB")
    cfg = {"exits": {"weft": {"options": {"profile": "x86-1t"}}}}
    payload = json.dumps({"host.c": "void f(void){}", "abi": {"symbol": "f", "arguments": []}}).encode()
    header_in = {
        "compilation_id": "cid_001",
        "compiler_candidate": "c0",
        "decisions": [{"family": "supply::panel-residency", "structure": "streaming-direct", "rows": ["r0"]}],
        "root_sha256": _DUMMY_ROOT_SHA,
        "exit": "weft",
        "configuration": cfg,
        "fingerprint": _DUMMY_FINGERPRINT,
    }
    pkg_bytes = pack_cimeas(header_in, payload)
    cimeas_file = tmp_path / "valid.cimeas"
    cimeas_file.write_bytes(pkg_bytes)

    header_out, payload_out = unpack_and_verify_cimeas(
        cimeas_file,
        library=fake_lib,
        configuration=cfg,
        expected_exit="weft",
        expected_root_sha256=_DUMMY_ROOT_SHA,
        compiler_factory=lambda lib, c: _MockCompiler(lib, c),
    )
    assert payload_out == payload
    assert header_out["package_sha256"] == hashlib.sha256(pkg_bytes).hexdigest()

    # Corrupt 1 byte of payload -> SHA-256 verification must reject
    tampered = tmp_path / "tampered.cimeas"
    tampered.write_bytes(pkg_bytes[:-1] + (b"X" if pkg_bytes[-1:] != b"X" else b"Y"))
    with pytest.raises(ValueError, match="measured artifact payload differs from header"):
        unpack_and_verify_cimeas(tampered)

    # Fingerprint mismatch against installed library -> must reject
    with pytest.raises(ValueError, match="fingerprint differs"):
        unpack_and_verify_cimeas(
            cimeas_file,
            library=fake_lib,
            configuration=cfg,
            compiler_factory=lambda lib, c: _MockCompiler(lib, c, fingerprint={"sha256": "0" * 64}),
        )

    # Configuration mismatch -> must reject
    with pytest.raises(ValueError, match="configuration differs"):
        unpack_and_verify_cimeas(cimeas_file, configuration={"exits": {"weft": {"options": {"other": 1}}}})


def test_adaptive_repeat_scales_under_coarse_rdtime_quantization() -> None:
    # Simulate a coarse 25 us (25_000 ns) RISC-V rdtime counter with a 2 us microkernel:
    # single calls observe 0 ns elapsed unless repeat >= 25!
    virtual_ns = 0

    def microkernel() -> None:
        nonlocal virtual_ns
        virtual_ns += 2_000  # 2 us per kernel invocation

    def coarse_rdtime_ns() -> int:
        return (virtual_ns // 25_000) * 25_000

    res = sample_adaptive_batches(
        microkernel,
        warmup=2,
        samples=5,
        min_batch_ms=MIN_TIMED_BATCH_MS,
        clock_ns=coarse_rdtime_ns,
    )
    assert res["calibrated_repeat"] >= 25
    assert all(tot >= MIN_TIMED_BATCH_MS for tot in res["batch_totals_ms"])
    assert len(res["samples_ms"]) == 5
    assert all(s > 0.0 for s in res["samples_ms"])


def test_live_weftir_cimeas_compilation_and_oracle_execution(tmp_path: Path) -> None:
    """Build a real WeftIR module via weft_core 0.2.0, pack into CIMEAS1, and measure against weft_bench's C++ oracle."""
    from weft_core import compiler as weft_compiler, dtypes as dt
    from weft_core.diagnostics import SourceLocation
    from weft_core.ir import IRBuilder
    from weft_core.types import DomainType, LocalValueType, PointerType, ScalarType, emit_type

    N = 257  # Prime holdout affine length
    builder = IRBuilder()
    loc = SourceLocation("affine_weftir.py", 1, 1)
    sc_f32 = ScalarType(dt.f32)
    sc_i1 = ScalarType(dt.i1)
    ptr_f32 = PointerType(sc_f32)
    tile_u32 = LocalValueType(ScalarType(dt.u32), (N,), (1,))
    tile_i64 = LocalValueType(ScalarType(dt.i64), (N,), (1,))
    tile_i1 = LocalValueType(sc_i1, (N,), (1,))
    tile_f32 = LocalValueType(sc_f32, (N,), (1,))

    body = builder.region((ptr_f32, ptr_f32, sc_f32, sc_f32), ("X", "Y", "scale", "bias"))
    x_ptr, y_ptr, scale_val, bias_val = body.arguments
    builder.emit(
        body,
        "weft_kernel.root_domain",
        loc,
        result_types=(DomainType("root", 0, -1, 0, "root", "exact"),),
    )
    (idx_u32,) = builder.emit(
        body,
        "weft_kernel.iota",
        loc,
        result_types=(tile_u32,),
        attributes={"start": "0", "end": str(N)},
    )
    (offsets,) = builder.emit(
        body,
        "weft_kernel.widen",
        loc,
        operands=(idx_u32,),
        result_types=(tile_i64,),
    )
    (mask,) = builder.emit(
        body,
        "weft_kernel.compare",
        loc,
        operands=(idx_u32, idx_u32),
        result_types=(tile_i1,),
        attributes={"predicate": '"eq"'},
    )
    (zero_f32,) = builder.emit(
        body,
        "arith.constant",
        loc,
        result_types=(sc_f32,),
        attributes={"value": "0.0 : f32"},
    )
    (other_tile,) = builder.emit(
        body,
        "weft_kernel.select",
        loc,
        operands=(mask, zero_f32, zero_f32),
        result_types=(tile_f32,),
    )
    (scale_tile,) = builder.emit(
        body,
        "weft_kernel.select",
        loc,
        operands=(mask, scale_val, scale_val),
        result_types=(tile_f32,),
    )
    (bias_tile,) = builder.emit(
        body,
        "weft_kernel.select",
        loc,
        operands=(mask, bias_val, bias_val),
        result_types=(tile_f32,),
    )
    (loaded,) = builder.emit(
        body,
        "weft_kernel.pointer_load",
        loc,
        operands=(x_ptr, offsets, mask, other_tile),
        result_types=(tile_f32,),
    )
    (scaled,) = builder.emit(
        body,
        "weft_kernel.binary",
        loc,
        operands=(loaded, scale_tile),
        result_types=(tile_f32,),
        attributes={"kind": '"mul"'},
    )
    (out_tile,) = builder.emit(
        body,
        "weft_kernel.binary",
        loc,
        operands=(scaled, bias_tile),
        result_types=(tile_f32,),
        attributes={"kind": '"add"'},
    )
    builder.emit(
        body,
        "weft_kernel.pointer_store",
        loc,
        operands=(y_ptr, offsets, mask, out_tile),
    )
    builder.emit(body, "weft_kernel.return", loc)

    fn_op = builder.operation(
        "weft_kernel.kernel",
        loc,
        attributes={
            "sym_name": '"tilelang_affine_kernel"',
            "arg_names": '["X", "Y", "scale", "bias"]',
            "arg_access": '["read", "write", "none", "none"]',
            "arg_alias_sets": "array<i64: 1, 2, -1, -1>",
            "strided_args": "[]",
            "shape_symbols": "[]",
            "source": '"affine_weftir.py:1:1"',
        },
        regions=(body,),
    )
    ctx = weft_compiler.Context()
    weft_mod = weft_compiler.create_module(ctx, "tilelang_affine_kernel", [fn_op], type_encoder=emit_type)
    weftir_text = str(weft_mod)

    live_target = "sg2044" if platform.machine() == "riscv64" else "x86-1t"
    payload = json.dumps({"task.weftir": weftir_text}).encode("utf-8")
    cfg = {"exits": {"weft": {"options": {"profile": live_target}}}}
    pkg = pack_cimeas(
        {
            "compilation_id": "cid_weftir_affine",
            "compiler_candidate": "c_base",
            "decisions": [{"family": "weft::vector-schedule", "structure": "rvv-lmul1", "rows": ["r0"]}],
            "root_sha256": _DUMMY_ROOT_SHA,
            "exit": "weft",
            "configuration": cfg,
            "fingerprint": _DUMMY_FINGERPRINT,
        },
        payload,
    )
    pkg_path = tmp_path / "affine_weftir.cimeas"
    pkg_path.write_bytes(pkg)

    result = measure(
        {
            "candidate": "base",
            "configuration": cfg,
            "artifact_file": str(pkg_path),
            "output_dir": str(tmp_path / "out_weftir"),
            "workload": {
                "op": "affine",
                "shape": {"N": N},
                "split": "holdout",
                "target": live_target,
                "warmup": 2,
                "samples": 3,
                "verify_library": False,
            },
            "_bind_cpus_hook": lambda _: None,
        }
    )
    assert result["exit_code"] == 0
    assert result["target"] == live_target
    assert result["split"] == "holdout"
    assert len(result["measurements"]) == 1
    m0 = result["measurements"][0]
    assert m0["status"] == "passed"
    assert m0["winner"] is True
    assert check_protocol(result["protocol"], m0["measurement_receipt"])["comparable"] is True


def test_end_to_end_multirow_oracle_and_v3_model_accuracy_scoring(tmp_path: Path) -> None:
    """Verify automatic + forced row measurement, oracle failure rejection, and v3 accuracy (excluded == [])."""
    family = "supply::panel-residency"
    cfg_default = {"exits": {"weft": {"options": {"profile": "x86-1t"}}}}
    cfg_alt = {
        "nodes": {"supply": {"decisions": {family: {"candidate": "packed-l1-panel"}}}},
        "exits": {"weft": {"options": {"profile": "x86-1t"}}},
    }
    records_path = tmp_path / "v3_records.json"

    # First verify that a numerically broken kernel is REJECTED by weft_bench's C++ mathematical oracle!
    bad_payload = json.dumps(
        {
            "host.c": _gemm_row_dispatch_c_source(5, 19, 37, corrupt=True),
            "calling_convention": "row_dispatch",
            "dispatch_symbol": "ci_gemm_dispatch",
            "rows": ["r0"],
        }
    ).encode("utf-8")
    bad_pkg = tmp_path / "corrupt.cimeas"
    bad_pkg.write_bytes(
        pack_cimeas(
            {
                "compilation_id": "cid_bad",
                "compiler_candidate": "c_bad",
                "decisions": [{"family": family, "structure": "streaming-direct", "rows": ["r0"]}],
                "root_sha256": _DUMMY_ROOT_SHA,
                "exit": "weft",
                "configuration": cfg_default,
                "fingerprint": _DUMMY_FINGERPRINT,
            },
            bad_payload,
        )
    )
    with pytest.raises(ValueError, match="Mathematical oracle check failed"):
        measure(
            {
                "candidate": "base",
                "configuration": cfg_default,
                "artifact_file": str(bad_pkg),
                "output_dir": str(tmp_path / "out_bad"),
                "workload": {
                    "split_case": "holdout_gemm_f32_5x19x37",
                    "target": "x86-1t",
                    "verify_library": False,
                },
                "_bind_cpus_hook": lambda _: None,
            }
        )

    # Measure two complete batches: 1 on calibration (128x256x256) and 1 on frozen holdout (5x19x37),
    # plus rms_norm on holdout (127x257), each comparing 2 structures with multi-row tuning domains!
    batches_spec = [
        ("cal_gemm_f32_128x256x256", "gemm_f32", {"M": 128, "N": 256, "K": 256}, "calibration"),
        ("holdout_gemm_f32_5x19x37", "gemm_f32", {"M": 5, "N": 19, "K": 37}, "holdout"),
    ]

    for idx, (batch_id, op_name, shape, split_name) in enumerate(batches_spec):
        M, N, K = shape["M"], shape["N"], shape["K"]
        c_src = _gemm_row_dispatch_c_source(M, N, K, corrupt=False)

        payload_s1 = json.dumps(
            {
                "host.c": c_src,
                "calling_convention": "row_dispatch",
                "dispatch_symbol": "ci_gemm_dispatch",
                "rows": ["r0", "r1", "r2"],
                "default_row_id": "r1",
            }
        ).encode("utf-8")
        payload_s2 = json.dumps(
            {
                "host.c": c_src + "\n/* packed-l1-panel variant */\n",
                "calling_convention": "row_dispatch",
                "dispatch_symbol": "ci_gemm_dispatch",
                "rows": ["p0", "p1"],
                "default_row_id": "p0",
            }
        ).encode("utf-8")

        cid_s1 = f"cid_{idx}_s1"
        cid_s2 = f"cid_{idx}_s2"
        pkg_s1_bytes = pack_cimeas(
            {
                "compilation_id": cid_s1,
                "compiler_candidate": "c_default",
                "decisions": [{"family": family, "structure": "streaming-direct", "rows": ["r0", "r1", "r2"]}],
                "root_sha256": _DUMMY_ROOT_SHA,
                "exit": "weft",
                "configuration": cfg_default,
                "fingerprint": _DUMMY_FINGERPRINT,
            },
            payload_s1,
        )
        pkg_s2_bytes = pack_cimeas(
            {
                "compilation_id": cid_s2,
                "compiler_candidate": "c_derived",
                "decisions": [{"family": family, "structure": "packed-l1-panel", "rows": ["p0", "p1"]}],
                "root_sha256": _DUMMY_ROOT_SHA,
                "exit": "weft",
                "configuration": cfg_alt,
                "fingerprint": _DUMMY_FINGERPRINT,
            },
            payload_s2,
        )

        f_s1 = tmp_path / f"{cid_s1}.cimeas"
        f_s2 = tmp_path / f"{cid_s2}.cimeas"
        f_s1.write_bytes(pkg_s1_bytes)
        f_s2.write_bytes(pkg_s2_bytes)

        candidates_meta = [
            {
                "candidate": "streaming-direct",
                "predicted_ns": 12000.0,
                "rows": {
                    "r0": {"predicted_ns": 14000.0, "terms": {"compute": {"value": 14000.0, "unit": "ns"}}},
                    "r1": {"predicted_ns": 12000.0, "terms": {"compute": {"value": 12000.0, "unit": "ns"}}},
                    "r2": {"predicted_ns": 13000.0, "terms": {"compute": {"value": 13000.0, "unit": "ns"}}},
                },
            },
            {
                "candidate": "packed-l1-panel",
                "predicted_ns": 15000.0,
                "rows": {
                    "p0": {"predicted_ns": 15000.0, "terms": {"compute": {"value": 15000.0, "unit": "ns"}}},
                    "p1": {"predicted_ns": 16500.0, "terms": {"compute": {"value": 16500.0, "unit": "ns"}}},
                },
            },
        ]

        default_explain = _make_explain_report(
            compilation_id=cid_s1,
            compiler_candidate="c_default",
            artifact_sha256=hashlib.sha256(payload_s1).hexdigest(),
            package_sha256=hashlib.sha256(pkg_s1_bytes).hexdigest(),
            family=family,
            selected_structure="streaming-direct",
            candidates_spec=candidates_meta,
            product_default=True,
            configuration=cfg_default,
        )
        alt_explain = _make_explain_report(
            compilation_id=cid_s2,
            compiler_candidate="c_derived",
            artifact_sha256=hashlib.sha256(payload_s2).hexdigest(),
            package_sha256=hashlib.sha256(pkg_s2_bytes).hexdigest(),
            family=family,
            selected_structure="packed-l1-panel",
            candidates_spec=candidates_meta,
            product_default=False,
            configuration=cfg_alt,
        )

        res_s1 = measure(
            {
                "candidate": "uuid_base",
                "configuration": cfg_default,
                "artifact_file": str(f_s1),
                "output_dir": str(tmp_path / f"run_{cid_s1}"),
                "workload": {
                    "batch": batch_id,
                    "op": op_name,
                    "shape": shape,
                    "split": split_name,
                    "target": "x86-1t",
                    "family": family,
                    "warmup": 1,
                    "samples": 3,
                    "records_file": str(records_path),
                    "prediction": default_explain,
                    "default_prediction": default_explain,
                    "verify_library": False,
                },
                "_bind_cpus_hook": lambda _: None,
            }
        )
        # 3 rows in streaming-direct -> 1 automatic (r1) + 2 forced (r0, r2)
        assert res_s1["winner_row_id"] == "r1"
        assert [(m["row_selection"], m["row_id"]) for m in res_s1["measurements"]] == [
            ("automatic", "r1"),
            ("forced", "r0"),
            ("forced", "r2"),
        ]

        res_s2 = measure(
            {
                "candidate": "uuid_derived",
                "configuration": cfg_alt,
                "artifact_file": str(f_s2),
                "output_dir": str(tmp_path / f"run_{cid_s2}"),
                "workload": {
                    "batch": batch_id,
                    "op": op_name,
                    "shape": shape,
                    "split": split_name,
                    "target": "x86-1t",
                    "family": family,
                    "warmup": 1,
                    "samples": 3,
                    "records_file": str(records_path),
                    "prediction": alt_explain,
                    "default_prediction": default_explain,
                    "verify_library": False,
                },
                "_bind_cpus_hook": lambda _: None,
            }
        )
        assert res_s2["winner_row_id"] == "p0"
        assert [(m["row_selection"], m["row_id"]) for m in res_s2["measurements"]] == [
            ("automatic", "p0"),
            ("forced", "p1"),
        ]

    # Score with CompilerInfra 0.6.0's exact accuracy(..., k=1) verifier!
    records_doc = json.loads(records_path.read_text(encoding="utf-8"))
    assert records_doc["version"] == 3
    scored = accuracy(records_doc, k=1)
    assert scored["excluded"] == [], f"Unexpected excluded batches: {scored['excluded']}"
    assert len(scored["calibration"]["batches"]) == 1
    assert len(scored["holdout"]["batches"]) == 1
    assert scored["calibration"]["selected_over_best"] >= 1.0
    assert scored["holdout"]["selected_over_best"] >= 1.0

    # Also test scalar-bearing operator (rms_norm 127x257 holdout) through typed ABI
    rms_payload = json.dumps(
        {
            "host.c": _rms_norm_c_source(127, 257),
            "abi": {
                "symbol": "ci_rms_norm",
                "declaration": "void ci_rms_norm(const float *X, const float *Weight, float *Y, float epsilon);",
                "arguments": [
                    {"name": "X", "kind": "pointer", "c_type": "const float *", "dtype": "f32", "encoding": "dense.f32", "shape": [127, 257], "access": "read"},
                    {"name": "Weight", "kind": "pointer", "c_type": "const float *", "dtype": "f32", "encoding": "dense.f32", "shape": [257], "access": "read"},
                    {"name": "Y", "kind": "pointer", "c_type": "float *", "dtype": "f32", "encoding": "dense.f32", "shape": [127, 257], "access": "write"},
                    {"name": "epsilon", "kind": "scalar", "c_type": "float", "dtype": "f32"},
                ],
                "shape_parameters": [],
            },
        }
    ).encode("utf-8")
    rms_pkg = tmp_path / "rms_127x257.cimeas"
    rms_pkg.write_bytes(
        pack_cimeas(
            {
                "compilation_id": "cid_rms_holdout",
                "compiler_candidate": "c_default",
                "decisions": [{"family": "cpu::work-partition", "structure": "row-grain-1d", "rows": ["g1"]}],
                "root_sha256": _DUMMY_ROOT_SHA,
                "exit": "weft",
                "configuration": cfg_default,
                "fingerprint": _DUMMY_FINGERPRINT,
            },
            rms_payload,
        )
    )
    rms_res = measure(
        {
            "candidate": "base",
            "configuration": cfg_default,
            "artifact_file": str(rms_pkg),
            "output_dir": str(tmp_path / "out_rms"),
            "workload": {
                "split_case": "holdout_rms_norm_127x257",
                "target": "x86-1t",
                "warmup": 1,
                "samples": 3,
                "verify_library": False,
            },
            "_bind_cpus_hook": lambda _: None,
        }
    )
    assert rms_res["exit_code"] == 0
    assert rms_res["split"] == "holdout"
    assert rms_res["measurements"][0]["status"] == "passed"


def test_bf16_gemm_holdout_oracle_and_op_alias_resolution(tmp_path: Path) -> None:
    """Verify gemm_bf16_f32 prime 5x19x37 holdout shape passes weft_bench's C++ MatmulInputs oracle."""
    bf16_c_src = """
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static float decode_bf16(uint16_t bits16) {
  uint32_t bits32 = ((uint32_t)bits16) << 16;
  float out = 0.0f;
  memcpy(&out, &bits32, sizeof(out));
  return out;
}

void ci_gemm_bf16(const uint16_t *X, const uint16_t *W, float *Y) {
  const size_t M = 5u, N = 19u, K = 37u;
  for (size_t m = 0; m < M; ++m) {
    for (size_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (size_t k = 0; k < K; ++k) {
        acc += (double)decode_bf16(X[m * K + k]) * (double)decode_bf16(W[n * K + k]);
      }
      Y[m * N + n] = (float)acc;
    }
  }
}
"""
    cfg = {"exits": {"weft": {"options": {"profile": "rvv-v100"}}}}
    bf16_payload = json.dumps(
        {
            "host.c": bf16_c_src,
            "abi": {
                "symbol": "ci_gemm_bf16",
                "declaration": "void ci_gemm_bf16(const uint16_t *X, const uint16_t *W, float *Y);",
                "arguments": [
                    {"name": "X", "kind": "pointer", "c_type": "const uint16_t *", "dtype": "bf16", "encoding": "dense.bf16", "shape": [5, 37], "access": "read"},
                    {"name": "W", "kind": "pointer", "c_type": "const uint16_t *", "dtype": "bf16", "encoding": "dense.bf16", "shape": [19, 37], "access": "read"},
                    {"name": "Y", "kind": "pointer", "c_type": "float *", "dtype": "f32", "encoding": "dense.f32", "shape": [5, 19], "access": "write"},
                ],
                "shape_parameters": [],
            },
        }
    ).encode("utf-8")
    bf16_pkg = tmp_path / "bf16_holdout.cimeas"
    bf16_pkg.write_bytes(
        pack_cimeas(
            {
                "compilation_id": "cid_bf16_v100",
                "compiler_candidate": "c0",
                "decisions": [{"family": "cpu::contraction-engine", "structure": "rvv-zvfbfwma", "rows": ["r0"]}],
                "root_sha256": _DUMMY_ROOT_SHA,
                "exit": "weft",
                "configuration": cfg,
                "fingerprint": _DUMMY_FINGERPRINT,
            },
            bf16_payload,
        )
    )
    res = measure(
        {
            "candidate": "base",
            "configuration": cfg,
            "artifact_file": str(bf16_pkg),
            "output_dir": str(tmp_path / "out_bf16"),
            "workload": {
                "split_case": "holdout_gemm_bf16_f32_5x19x37",
                "target": "rvv-v100",
                "host_arch": "x86_64",
                "warmup": 1,
                "samples": 3,
                "verify_library": False,
            },
            "_bind_cpus_hook": lambda _: None,
        }
    )
    assert res["exit_code"] == 0
    assert res["target"] == "v100"
    assert res["case"] == "gemm_bf16_f32"
    assert res["split"] == "holdout"
    assert res["measurements"][0]["status"] == "passed"


def test_c99_restrict_abi_types_in_cimeas_oracle_fixture(tmp_path: Path) -> None:
    """Regression test: C99 `restrict` qualifiers in ABI `c_type` (emitted on riscv64 intrinsic_c) must compile cleanly in C++17 fixture.cpp."""
    live_target = "sg2044" if platform.machine() == "riscv64" else "x86-1t"
    cfg = {"exits": {"weft": {"options": {"profile": live_target}}}}
    c_src = """
#include <stddef.h>

void ci_affine_restrict(const float *restrict X, float *restrict Y, float scale, float bias) {
  for (size_t i = 0; i < 4111u; ++i) {
    Y[i] = X[i] * scale + bias;
  }
}
"""
    payload = json.dumps(
        {
            "host.c": c_src,
            "abi": {
                "symbol": "ci_affine_restrict",
                "declaration": "void ci_affine_restrict(const float *restrict X, float *restrict Y, float scale, float bias);",
                "arguments": [
                    {
                        "name": "X",
                        "kind": "pointer",
                        "c_type": "const float *restrict",
                        "dtype": "f32",
                        "encoding": "dense.f32",
                        "shape": [4111],
                        "access": "read",
                    },
                    {
                        "name": "Y",
                        "kind": "pointer",
                        "c_type": "float *restrict",
                        "dtype": "f32",
                        "encoding": "dense.f32",
                        "shape": [4111],
                        "access": "write",
                    },
                    {"name": "scale", "kind": "scalar", "c_type": "float", "dtype": "f32"},
                    {"name": "bias", "kind": "scalar", "c_type": "float", "dtype": "f32"},
                ],
                "shape_parameters": [],
            },
        }
    ).encode("utf-8")
    pkg_path = tmp_path / "affine_restrict.cimeas"
    pkg_path.write_bytes(
        pack_cimeas(
            {
                "compilation_id": "cid_restrict_regression",
                "compiler_candidate": "c0",
                "decisions": [{"family": "weft::vector-schedule", "structure": "rvv-lmul2", "rows": ["r0"]}],
                "root_sha256": _DUMMY_ROOT_SHA,
                "exit": "weft",
                "configuration": cfg,
                "fingerprint": _DUMMY_FINGERPRINT,
            },
            payload,
        )
    )

    out_dir = tmp_path / "out_restrict"
    res = measure(
        {
            "candidate": "base",
            "configuration": cfg,
            "artifact_file": str(pkg_path),
            "output_dir": str(out_dir),
            "workload": {
                "split_case": "holdout_affine_4111",
                "target": live_target,
                "warmup": 1,
                "samples": 3,
                "verify_library": False,
            },
            "_bind_cpus_hook": lambda _: None,
        }
    )
    assert res["exit_code"] == 0
    assert res["split"] == "holdout"
    assert res["measurements"][0]["status"] == "passed"
    generated_fixture = (out_dir / "oracle_fixture" / "fixture.cpp").read_text(encoding="utf-8")
    assert "*restrict" not in generated_fixture


def test_standalone_weft_options_filtering_and_stateful_workload_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify standalone weft_options field filtering and stateful workload.reset handling in measure()."""
    from dataclasses import replace as dc_replace
    from weft_core import compiler as weft_compiler, dtypes as dt
    from weft_core.diagnostics import SourceLocation
    from weft_core.ir import IRBuilder
    from weft_core.types import DomainType, LocalValueType, PointerType, ScalarType, emit_type
    import weft_bench.workloads as wb_workloads
    import tilelang_weft_bench.compilerinfra_adapter as adapter_mod

    N = 64
    builder = IRBuilder()
    loc = SourceLocation("affine_opts.py", 1, 1)
    sc_f32 = ScalarType(dt.f32)
    sc_i1 = ScalarType(dt.i1)
    ptr_f32 = PointerType(sc_f32)
    tile_u32 = LocalValueType(ScalarType(dt.u32), (N,), (1,))
    tile_i64 = LocalValueType(ScalarType(dt.i64), (N,), (1,))
    tile_i1 = LocalValueType(sc_i1, (N,), (1,))
    tile_f32 = LocalValueType(sc_f32, (N,), (1,))

    body = builder.region((ptr_f32, ptr_f32, sc_f32, sc_f32), ("X", "Y", "scale", "bias"))
    x_ptr, y_ptr, scale_val, bias_val = body.arguments
    builder.emit(
        body,
        "weft_kernel.root_domain",
        loc,
        result_types=(DomainType("root", 0, -1, 0, "root", "exact"),),
    )
    (idx_u32,) = builder.emit(
        body, "weft_kernel.iota", loc, result_types=(tile_u32,), attributes={"start": "0", "end": str(N)}
    )
    (offsets,) = builder.emit(body, "weft_kernel.widen", loc, operands=(idx_u32,), result_types=(tile_i64,))
    (mask,) = builder.emit(
        body, "weft_kernel.compare", loc, operands=(idx_u32, idx_u32), result_types=(tile_i1,), attributes={"predicate": '"eq"'}
    )
    (zero_f32,) = builder.emit(
        body, "arith.constant", loc, result_types=(sc_f32,), attributes={"value": "0.0 : f32"}
    )
    (other_tile,) = builder.emit(body, "weft_kernel.select", loc, operands=(mask, zero_f32, zero_f32), result_types=(tile_f32,))
    (scale_tile,) = builder.emit(body, "weft_kernel.select", loc, operands=(mask, scale_val, scale_val), result_types=(tile_f32,))
    (bias_tile,) = builder.emit(body, "weft_kernel.select", loc, operands=(mask, bias_val, bias_val), result_types=(tile_f32,))
    (loaded,) = builder.emit(
        body, "weft_kernel.pointer_load", loc, operands=(x_ptr, offsets, mask, other_tile), result_types=(tile_f32,)
    )
    (scaled,) = builder.emit(
        body, "weft_kernel.binary", loc, operands=(loaded, scale_tile), result_types=(tile_f32,), attributes={"kind": '"mul"'}
    )
    (out_tile,) = builder.emit(
        body, "weft_kernel.binary", loc, operands=(scaled, bias_tile), result_types=(tile_f32,), attributes={"kind": '"add"'}
    )
    builder.emit(body, "weft_kernel.pointer_store", loc, operands=(y_ptr, offsets, mask, out_tile))
    builder.emit(body, "weft_kernel.return", loc)

    fn_op = builder.operation(
        "weft_kernel.kernel",
        loc,
        attributes={
            "sym_name": '"tilelang_affine_opts"',
            "arg_names": '["X", "Y", "scale", "bias"]',
            "arg_access": '["read", "write", "none", "none"]',
            "arg_alias_sets": "array<i64: 1, 2, -1, -1>",
            "strided_args": "[]",
            "shape_symbols": "[]",
            "source": '"affine_opts.py:1:1"',
        },
        regions=(body,),
    )
    ctx = weft_compiler.Context()
    weftir_text = str(weft_compiler.create_module(ctx, "tilelang_affine_opts", [fn_op], type_encoder=emit_type))

    live_target = "sg2044" if platform.machine() == "riscv64" else "x86-1t"
    cfg = {"exits": {"weft": {"options": {"profile": live_target}}}}
    payload = json.dumps({
        "task.weftir": weftir_text,
        "weft_options": {
            "num_cpu_threads": 1,
            "schedule_meta": {"tile_m": 16, "unroll": 4},
            "contraction_backend": "native",
            "m4_extra_metadata": "ignored",
        },
    }).encode("utf-8")
    pkg_path = tmp_path / "affine_extra_opts.cimeas"
    pkg_path.write_bytes(
        pack_cimeas(
            {
                "compilation_id": "cid_extra_opts",
                "compiler_candidate": "c_opts",
                "decisions": [{"family": "weft::vector-schedule", "structure": "vec_m1", "rows": ["0"]}],
                "root_sha256": _DUMMY_ROOT_SHA,
                "exit": "weft",
                "configuration": cfg,
                "fingerprint": _DUMMY_FINGERPRINT,
            },
            payload,
        )
    )

    # Spy on sample_adaptive_batches while injecting a stateful workload.reset
    orig_configured = wb_workloads.configured_workload
    orig_sample = adapter_mod.sample_adaptive_batches
    observed_kwargs: list[dict[str, Any]] = []

    def _stateful_workload(case_arg: Any, settings_arg: Any) -> Any:
        wl = orig_configured(case_arg, settings_arg)
        return dc_replace(wl, reset="(void)0;")

    def _spy_sample(*args: Any, **kwargs: Any) -> dict[str, Any]:
        observed_kwargs.append(dict(kwargs))
        return orig_sample(*args, **kwargs)

    monkeypatch.setattr(wb_workloads, "configured_workload", _stateful_workload)
    monkeypatch.setattr(adapter_mod, "sample_adaptive_batches", _spy_sample)

    res = measure(
        {
            "candidate": "base",
            "configuration": cfg,
            "artifact_file": str(pkg_path),
            "output_dir": str(tmp_path / "out_opts_reset"),
            "workload": {
                "op": "affine",
                "shape": {"N": N},
                "split": "calibration",
                "target": live_target,
                "warmup": 1,
                "samples": 2,
                "verify_library": False,
            },
            "_bind_cpus_hook": lambda _: None,
        }
    )
    assert res["exit_code"] == 0
    assert res["measurements"][0]["status"] == "passed"
    assert len(observed_kwargs) == 1
    assert observed_kwargs[0]["invoke_batch_fn"] is None
    assert observed_kwargs[0]["reset_each_call"] is True
    assert callable(observed_kwargs[0]["reset_fn"])


def test_performance_shims_timed_receipt_check_protocol_and_measurement_rows() -> None:
    """Verify f4b0f9daeb36 timed_receipt & check_protocol shims and compatibility with measurement_rows."""
    proto = {
        "device": "cpu",
        "pinned_cpus": [0, 1],
        "threads": 2,
        "warmup": 3,
    }
    ident_auto = {
        "compilation_id": "cid_a",
        "compiler_candidate": "base",
        "structures": {"supply::panel-residency": "packed-l1-panel"},
        "row_id": "r1",
        "row_selection": "automatic",
    }
    ident_forced_dup = {
        **ident_auto,
        "row_selection": "forced",
    }
    ident_forced_other = {
        **ident_auto,
        "row_id": "r0",
        "row_selection": "forced",
    }

    rec_auto = _fallback_timed_receipt(proto, ident_auto, [0.20, 0.18, 0.22])
    assert rec_auto["protocol"] == proto
    assert rec_auto["runtime_identity"] == ident_auto
    assert rec_auto["samples_ms"] == [0.20, 0.18, 0.22]
    assert rec_auto["median_ms"] == pytest.approx(0.20)

    verdict_ok = _fallback_check_protocol(proto, rec_auto)
    assert verdict_ok["comparable"] is True
    assert verdict_ok["mismatches"] == []

    # Also verify exported module-level timed_receipt / check_protocol round-trip
    exported_rec = (
        timed_receipt(
            "inv_1",
            {"runtime_identity": ident_auto, "artifact_sha256": "c" * 64},
            [0.15, 0.16],
            execution={**proto, "cpus": [0, 1]},
        )
        if timed_receipt is not _fallback_timed_receipt
        else timed_receipt(proto, ident_auto, [0.15, 0.16])
    )
    assert check_protocol(proto, exported_rec)["comparable"] is True

    # Invalid samples_ms rejected by timed_receipt and flagged by check_protocol
    for bad_samples in ([], [0.0], [-0.1], [float("nan")], [float("inf")], [True]):
        with pytest.raises(ValueError, match="positive finite"):
            _fallback_timed_receipt(proto, ident_auto, bad_samples)
        tampered = {**rec_auto, "samples_ms": bad_samples}
        bad_verdict = _fallback_check_protocol(proto, tampered)
        assert bad_verdict["comparable"] is False
        assert any(m["field"] == "samples_ms" for m in bad_verdict["mismatches"])

    # Mismatches on device, pinned_cpus, threads, warmup must each make comparable == False
    for key, wrong_val in (
        ("device", "cuda:0"),
        ("pinned_cpus", [0, 2]),
        ("threads", 4),
        ("warmup", 1),
    ):
        mismatch_verdict = _fallback_check_protocol({**proto, key: wrong_val}, rec_auto)
        assert mismatch_verdict["comparable"] is False
        assert any(m["field"] == key for m in mismatch_verdict["mismatches"])

    # Verify compatibility with compilerinfra.performance.measurement_rows(batch, split, family, receipts)
    rec_dup = _fallback_timed_receipt(proto, ident_forced_dup, [0.19, 0.20])
    rec_r0 = _fallback_timed_receipt(proto, ident_forced_other, [0.25, 0.24])
    rows = measurement_rows(
        "batch_gemm",
        "holdout",
        "supply::panel-residency",
        [rec_auto, rec_dup, rec_r0],
    )
    assert [(r["candidate"], r["row_id"], r["samples_ms"]) for r in rows] == [
        ("packed-l1-panel", "r1", [0.20, 0.18, 0.22]),
        ("packed-l1-panel", "r0", [0.25, 0.24]),
    ]


def test_package_emitted_cimeas_unpack_and_git_local_version(tmp_path: Path) -> None:
    """Verify 729b48e package_emitted headers (without configuration/compiler_candidate) and 2.0.0+git... versions."""
    from compilerinfra.measured import package_emitted

    live_target = "sg2044" if platform.machine() == "riscv64" else "x86-1t"
    fake_lib = tmp_path / "libtilelang_weft.so"
    fake_lib.write_bytes(b"ELF_STUB")
    cfg = {"exits": {"weft": {"options": {"profile": live_target}}}}

    c_src = """
#include <stddef.h>

void ci_affine_pkg(const float *X, float *Y, float scale, float bias) {
  for (size_t i = 0; i < 257u; ++i) {
    Y[i] = X[i] * scale + bias;
  }
}
"""
    payload = json.dumps(
        {
            "host.c": c_src,
            "abi": {
                "symbol": "ci_affine_pkg",
                "declaration": "void ci_affine_pkg(const float *X, float *Y, float scale, float bias);",
                "arguments": [
                    {"name": "X", "kind": "pointer", "c_type": "const float *", "dtype": "f32", "encoding": "dense.f32", "shape": [257], "access": "read"},
                    {"name": "Y", "kind": "pointer", "c_type": "float *", "dtype": "f32", "encoding": "dense.f32", "shape": [257], "access": "write"},
                    {"name": "scale", "kind": "scalar", "c_type": "float", "dtype": "f32"},
                    {"name": "bias", "kind": "scalar", "c_type": "float", "dtype": "f32"},
                ],
                "shape_parameters": [],
            },
        }
    ).encode("utf-8")

    # 1. Minimal package_emitted report: omits configuration, compiler_candidate, decisions, artifact_sha256, root_sha256
    minimal_pkg = package_emitted(
        {
            "compilation_id": "cid_resumed_minimal",
            "exit": "weft",
            "numerical_permissions": {"fastmath": "contract", "denormal_mode": "ieee"},
        },
        payload,
    )
    minimal_file = tmp_path / "minimal_emitted.cimeas"
    minimal_file.write_bytes(minimal_pkg)

    hdr_min, body_min = unpack_and_verify_cimeas(
        minimal_file,
        library=fake_lib,
        configuration=cfg,
        expected_exit="weft",
        compiler_factory=lambda lib, c: _MockCompiler(lib, c),
    )
    assert body_min == payload
    assert hdr_min["compilation_id"] == "cid_resumed_minimal"
    assert hdr_min["compiler_candidate"] == ""
    assert hdr_min["decisions"] == []
    assert hdr_min["configuration"] == cfg
    assert hdr_min["artifact_sha256"] == hashlib.sha256(payload).hexdigest()

    # 2. Trace report with identity, provenance product.version == "2.0.0+git5004f2f4", and fingerprint local version
    git_fp = {"product": {"name": "tilelang_weft", "version": "2.0.0+git5004f2f4"}, "sha256": "a" * 64}
    release_fp = {"product": {"name": "tilelang_weft", "version": "2.0.0"}, "sha256": "a" * 64}
    trace_pkg = package_emitted(
        {
            "compilation_id": "cid_trace_gitver",
            "exit": "weft",
            "artifact_sha256": hashlib.sha256(payload).hexdigest(),
            "root_sha256": _DUMMY_ROOT_SHA,
            "numerical_permissions": {"fastmath": "none"},
            "fingerprint": git_fp,
            "identity": {
                "compilation_id": "cid_trace_gitver",
                "decisions": [{"family": "weft::vector-schedule", "structure": "vec_m1", "rows": ["0"]}],
            },
        },
        payload,
    )
    trace_with_prov = json.loads(trace_pkg.split(b"\n", 2)[2][: int(trace_pkg.split(b"\n", 2)[1])])
    trace_with_prov["provenance"] = {
        "product": {"name": "tilelang_weft", "version": "2.0.0+git5004f2f4"},
        "compilerinfra": {"version": "0.6.0+git5004f2f4"},
        "fingerprint": git_fp,
    }
    enc_hdr = json.dumps(trace_with_prov).encode("utf-8")
    trace_file = tmp_path / "trace_gitver.cimeas"
    trace_file.write_bytes(b"CIMEAS1\n" + str(len(enc_hdr)).encode("ascii") + b"\n" + enc_hdr + payload)

    res = measure(
        {
            "candidate": "scope_cand_01",
            "library": str(fake_lib),
            "configuration": cfg,
            "artifact_file": str(trace_file),
            "output_dir": str(tmp_path / "out_pkg_emitted"),
            "workload": {
                "op": "affine",
                "shape": {"N": 257},
                "split": "holdout",
                "target": live_target,
                "warmup": 1,
                "samples": 2,
            },
            "_compiler_factory": lambda lib, c: _MockCompiler(lib, c, fingerprint=release_fp),
            "_bind_cpus_hook": lambda _: None,
        }
    )
    assert res["exit_code"] == 0
    assert res["measurements"][0]["status"] == "passed"
    assert res["measurements"][0]["runtime_identity"]["compiler_candidate"] == "scope_cand_01"


def test_bench_list_and_bench_describe_and_scope_integration(tmp_path: Path) -> None:
    """Verify bench_list & bench_describe on tilelang_weft_bench(.compilerinfra_adapter) and via compilerinfra-dev Scope."""
    # Re-exports on top-level package
    assert tilelang_weft_bench.bench_list is bench_list
    assert tilelang_weft_bench.bench_describe is bench_describe

    # Simulate both product.json exits (with device_kind) and older describe()['exits'] (omitting device_kind)
    exits_without_dk = {
        "weft": {
            "name": "weft",
            "at": "supply@allocated",
            "description": "Native RISC-V and x86 CPU program",
            "valid": True,
        }
    }
    listed = bench_list(exits=exits_without_dk)
    assert listed["count"] == 150
    assert len(listed["workloads"]) == 150
    assert listed["exits"]["weft"]["device_kind"] == "cpu"

    proj_only = bench_list(family="projection", exit="weft", device_kind="cpu", exits=exits_without_dk)
    assert 0 < proj_only["count"] < listed["count"]
    assert all(w["family"] == "projection" for w in proj_only["workloads"])
    assert all(w["device_kinds"] == ["cpu"] for w in proj_only["workloads"])
    assert all(any(e["exit"] == "weft" for e in w["exits"]) for w in proj_only["workloads"])

    cuda_filtered = bench_list(device_kind="cuda", exits=exits_without_dk)
    assert cuda_filtered["count"] == 0
    assert cuda_filtered["workloads"] == []

    # Describe canonical workload & SplitCase ID
    gemm_desc = bench_describe("gemm_f32", exits=exits_without_dk)
    assert gemm_desc["name"] == "gemm_f32"
    assert gemm_desc["family"] == "dense"
    assert Path(gemm_desc["source_location"]["file"]).is_file()
    assert gemm_desc["source_location"]["line"] >= 1
    assert gemm_desc["device_kinds"] == ["cpu"]
    assert "ggml" in gemm_desc["reference_implementations"]
    assert gemm_desc["default_baseline"] == "ggml"
    assert "cal_gemm_f32_128x256x256" in gemm_desc["splits"]["calibration"]
    assert "holdout_gemm_f32_5x19x37" in gemm_desc["splits"]["holdout"]
    assert "tilelang_weft_bench.suite_runner" in gemm_desc["reproduce"]

    split_desc = bench_describe("holdout_gemm_f32_5x19x37", exits=exits_without_dk)
    assert split_desc["name"] == "holdout_gemm_f32_5x19x37"
    assert split_desc["operator"] == "gemm_f32"
    assert split_desc["split"] == "holdout"
    assert split_desc["shape"] == {"M": 5, "N": 19, "K": 37}
    assert Path(split_desc["source_location"]["file"]).name == "splits.py"

    with pytest.raises(KeyError, match="unknown workload"):
        bench_describe("nonexistent_workload_xyz", exits=exits_without_dk)

    # End-to-end integration with compilerinfra_dev.scope.Scope.bench_list & Scope.bench_describe
    from compilerinfra_dev.scope import Scope

    ws = tmp_path / "mock_product_ws"
    (ws / "frontend" / "python").mkdir(parents=True)
    (ws / "levels" / "algorithm" / "tile").mkdir(parents=True)
    (ws / "exits" / "weft").mkdir(parents=True)
    (ws / "runtime" / "weft").mkdir(parents=True)
    (ws / "cmake").mkdir(parents=True)
    for unit_dir in (
        ws / "frontend" / "python",
        ws / "levels" / "algorithm" / "tile",
        ws / "exits" / "weft",
        ws / "runtime" / "weft",
    ):
        (unit_dir / "CMakeLists.txt").write_text("# unit\n", encoding="utf-8")
    (ws / "frontend" / "python" / "importer.py").write_text(
        "def root_ir(value):\n    return b''\n",
        encoding="utf-8",
    )
    (ws / "cmake" / "default.json").write_text("{}\n", encoding="utf-8")
    (ws / "product.json").write_text(
        json.dumps(
            {
                "name": "mock_tl_bench_probe",
                "version": "2.0.0",
                "compilerinfra": "0.6.0",
                "levels": [{"name": "algorithm", "responsibility": "Tile ops"}],
                "nodes": [
                    {
                        "name": "tile",
                        "level": "algorithm",
                        "parent": "entry",
                        "contract": "Typed tile ops",
                        "boundaries": ["imported"],
                    }
                ],
                "exits": [
                    {
                        "name": "weft",
                        "at": "tile@imported",
                        "device_kind": "cpu",
                        "description": "CPU exit",
                        "boundaries": ["callable"],
                    }
                ],
                "runtimes": ["weft"],
                "frontend": {"language": "python", "entry": "importer:root_ir"},
                "configuration": "cmake/default.json",
                "build": {"configure_args": []},
                "bench": {"package": "tilelang_weft_bench.compilerinfra_adapter"},
                "install": {"python": "python3"},
            }
        ),
        encoding="utf-8",
    )
    scope = Scope(ws, tmp_path / "scope_out", None, "development")
    try:
        scope_listed = scope.bench_list()
        assert scope_listed["count"] == 150
        scope_desc = scope.bench_describe("q4_k_projection_decode")
        assert scope_desc["name"] == "q4_k_projection_decode"
        assert scope_desc["exits"][0]["exit"] == "weft"
    finally:
        scope.close()




