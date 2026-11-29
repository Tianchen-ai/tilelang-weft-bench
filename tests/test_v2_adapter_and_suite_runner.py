"""Unit and live integration tests for TileLangV2Adapter and suite_runner."""

from __future__ import annotations

from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from compilerinfra.performance import accuracy as score_model_accuracy
import pytest
from weft_bench import compat as wb_compat
from weft_bench.libraries import WeftKernel
from weft_bench.operators import get as get_operator
from weft_bench.types import Measurement, Target

from tilelang_weft_bench.catalogs import CANDIDATE, FACTORY, get_target_profile, target_catalog
from tilelang_weft_bench.compilerinfra_adapter import (
    CompiledCimeasCallable,
    parse_online_cpus,
    prepare_omp_shim,
    sample_adaptive_batches,
    unpinned_build_affinity,
)
from tilelang_weft_bench.suite_runner import (
    build_parser as build_suite_parser,
    host_x86_has_amx,
    is_representative_case,
    main as suite_runner_main,
    maybe_reexec_with_omp_shim,
    run_suite_command,
)
from tilelang_weft_bench.v2_adapter import (
    TileLangV2Adapter,
    _root_ir_from_binding,
    resolve_ggml_settings,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_TARGET = "sg2044" if platform.machine() == "riscv64" else "x86-1t"


def _has_tilelang_v2() -> bool:
    if find_spec("tilelang") is None:
        return False
    try:
        import tilelang

        return Path(tilelang.library_path()).is_file()
    except Exception:
        return False


def test_factory_updated_and_zero_tvm_torch_imports() -> None:
    assert CANDIDATE == "tilelang"
    assert FACTORY == "tilelang_weft_bench.v2_adapter:TileLangV2Adapter"

    example_cfg = json.loads(
        (REPO_ROOT / "configs" / "local.example.json").read_text(encoding="utf-8")
    )
    impl_factory = example_cfg["defaults"]["implementations"]["tilelang"]["factory"]
    assert impl_factory == FACTORY

    assert "tvm" not in sys.modules
    assert "torch" not in sys.modules


def test_representative_case_classification() -> None:
    for rep in (
        "gemm_f32",
        "gemm_bf16_f32",
        "q4_k_dot",
        "q4_k_projection_decode",
        "q4_k_projection_prefill",
        "iq2_xxs_dot",
        "q8_k_quantize",
        "rms_norm",
        "softmax",
        "rope_full",
        "causal_attention",
        "ime_centered",
        "ime2_affine_decode",
        "amx_q4_k_prefill_tile",
    ):
        assert is_representative_case(rep) is True
    assert is_representative_case("q5_1_dequantize") is False


def test_configure_candidate_and_remote_ssh_rejection(tmp_path: Path) -> None:
    case = get_operator("gemm_f32", {"M": 16, "N": 32, "K": 32})
    custom_py = tmp_path / "custom_gemm.py"
    custom_py.write_text("# placeholder\n", encoding="utf-8")

    configured = TileLangV2Adapter.configure_candidate(
        case,
        {"factory": FACTORY},
        WeftKernel(
            source=str(custom_py),
            symbol="blocked_matmul",
            options={"M": 16, "N": 32, "K": 32},
            arguments={"X": "X", "W": "W", "Y": "Y"},
        ),
    )
    bound = configured["bindings"]["gemm_f32"]
    assert bound["source"] == str(custom_py.resolve())
    assert bound["symbol"] == "blocked_matmul"
    assert bound["constexprs"] == {"M": 16, "N": 32, "K": 32}
    assert bound["arguments"] == {"X": "X", "W": "W", "Y": "Y"}

    cimeas_stub = tmp_path / "cand.cimeas"
    cimeas_stub.write_bytes(b"stub")
    configured_cimeas = TileLangV2Adapter.configure_candidate(
        case,
        {"factory": FACTORY},
        WeftKernel(artifact=str(cimeas_stub)),
    )
    assert configured_cimeas["bindings"]["gemm_f32"]["artifact_file"] == str(cimeas_stub.resolve())

    bad_so = tmp_path / "legacy.so"
    bad_so.write_bytes(b"stub")
    with pytest.raises(ValueError, match=r"\.cimeas"):
        TileLangV2Adapter.configure_candidate(
            case,
            {"factory": FACTORY},
            WeftKernel(artifact=str(bad_so)),
        )

    remote_target = Target(
        LIVE_TARGET,
        {"deployment": {"host": "remote-board.example.invalid"}},
        {"tilelang": {"factory": FACTORY}},
    )
    with pytest.raises(ValueError, match="Remote SSH transport is not supported"):
        TileLangV2Adapter().run(
            case,
            "tilelang",
            remote_target,
            Measurement(warmup=1, samples=1),
            output=tmp_path / "out",
        )


@pytest.mark.skipif(not _has_tilelang_v2(), reason="tilelang 2.0.0 runtime not installed")
def test_live_tilelang_v2_adapter_and_compat_bridge(tmp_path: Path) -> None:
    cat = target_catalog(LIVE_TARGET)
    adapter = TileLangV2Adapter()
    fcache = tmp_path / "fcache"

    target = Target(
        LIVE_TARGET,
        {
            "target": cat["target"],
            "threads": cat["threads"],
            "projection_activation_contracts": cat["projection_activation_contracts"],
            "quantization_contracts": cat["quantization_contracts"],
        },
        {
            "tilelang": {
                "factory": FACTORY,
                "fixture_cache_dir": str(fcache),
                "bindings": {k: v["candidate"] for k, v in cat["cases"].items()},
            }
        },
    )
    meas = Measurement(warmup=1, samples=2, batch_ms=2.0)

    test_ops: list[tuple[str, dict[str, int]]] = [
        ("gemm_f32", {"M": 32, "N": 64, "K": 64}),
        ("rms_norm", {"M": 16, "N": 128}),
    ]
    if resolve_ggml_settings(LIVE_TARGET):
        test_ops.extend([
            ("q4_k_dot", {"rows": 1, "K": 256}),
            ("q4_k_projection_decode", {"M": 1, "N": 64, "K": 256}),
        ])

    for op_name, shape in test_ops:
        case = get_operator(op_name, shape)
        res = adapter.run(case, "tilelang", target, meas, output=tmp_path / "direct")
        assert res.status == "ok", f"{op_name} failed: {res.error}"
        assert res.median_ms is not None and res.median_ms > 0.0
        assert len(res.samples_ms) == 2
        arts = res.details["artifacts"]
        assert Path(arts["explain"]).is_file()
        assert Path(arts["task_weftir"]).is_file()
        assert Path(arts["host_c"]).is_file()
        assert Path(arts["target_source"]).is_file()

    # Also verify weft_bench.compat.benchmark bridge (used by weft_bench.api.benchmark)
    compat_case = get_operator("affine", {"N": 256})
    compat_rows = wb_compat.benchmark(
        compat_case,
        ["tilelang"],
        target,
        Measurement(warmup=1, samples=2, batch_ms=1.0),
        output=tmp_path / "compat",
    )
    assert len(compat_rows) == 1
    assert compat_rows[0].status == "ok"
    assert compat_rows[0].median_ms is not None and compat_rows[0].median_ms > 0.0
    assert "tvm" not in sys.modules
    assert "torch" not in sys.modules


@pytest.mark.skipif(not _has_tilelang_v2(), reason="tilelang 2.0.0 runtime not installed")
def test_live_suite_runner_suite_and_resume(tmp_path: Path) -> None:
    suite_out = tmp_path / "suite_out"
    rc1 = suite_runner_main([
        "suite",
        "--target",
        LIVE_TARGET,
        "--output-dir",
        str(suite_out),
        "--cases",
        "affine,rms_norm",
        "--warmup",
        "1",
        "--samples",
        "2",
        "--save-representative-artifacts",
    ])
    assert rc1 == 0

    summary1 = json.loads((suite_out / "suite-summary.json").read_text(encoding="utf-8"))
    assert summary1["all_passed"] is True
    assert summary1["passed_cases"] == 2
    assert summary1["failed_cases"] == 0
    assert (suite_out / "artifacts" / "rms_norm" / "explain.json").is_file()
    assert (suite_out / "artifacts" / "rms_norm" / "task.weftir").is_file()
    assert (suite_out / "artifacts" / "rms_norm" / "host.c").is_file()

    # Verify --resume + --control-results comparison
    control_file = tmp_path / "control.json"
    control_file.write_text(
        json.dumps({"cases": [{"case": "affine", "median_ms": 0.5}, {"case": "rms_norm", "median_ms": 0.5}]}),
        encoding="utf-8",
    )
    suite_out2 = tmp_path / "suite_ctrl"
    rc2 = suite_runner_main([
        "suite",
        "--target",
        LIVE_TARGET,
        "--output-dir",
        str(suite_out2),
        "--cases",
        "affine",
        "--control-results",
        str(control_file),
        "--warmup",
        "1",
        "--samples",
        "2",
    ])
    assert rc2 == 0
    summary2 = json.loads((suite_out2 / "suite-summary.json").read_text(encoding="utf-8"))
    assert summary2["control_compared_cases"] == 1
    assert summary2["geomean_speedup_vs_control"] > 0.0

    # Resume on suite_out should hit checkpoints cleanly
    rc_resume = suite_runner_main([
        "suite",
        "--target",
        LIVE_TARGET,
        "--output-dir",
        str(suite_out),
        "--cases",
        "affine,rms_norm",
        "--warmup",
        "1",
        "--samples",
        "2",
        "--resume",
    ])
    assert rc_resume == 0


@pytest.mark.skipif(not _has_tilelang_v2(), reason="tilelang 2.0.0 runtime not installed")
def test_live_suite_runner_model_accuracy_v3_and_resume(tmp_path: Path) -> None:
    acc_out = tmp_path / "acc_out"
    rc = suite_runner_main([
        "model-accuracy",
        "--target",
        LIVE_TARGET,
        "--output-dir",
        str(acc_out),
        "--cases",
        "cal_gemm_f32_128x256x256,cal_rms_norm_128x4096,holdout_gemm_f32_5x19x37,holdout_rms_norm_127x257",
        "--warmup",
        "1",
        "--samples",
        "2",
    ])
    assert rc == 0

    records_file = acc_out / "v3_records.json"
    summary_file = acc_out / "model-accuracy-summary.json"
    assert records_file.is_file()
    assert summary_file.is_file()

    v3_doc = json.loads(records_file.read_text(encoding="utf-8"))
    assert v3_doc["version"] == 3
    scored = score_model_accuracy(v3_doc, k=1)
    assert scored["excluded"] == []
    assert len(scored["calibration"]["batches"]) == 2
    assert len(scored["holdout"]["batches"]) == 2
    assert scored["calibration"]["pairs"] >= 4
    assert scored["holdout"]["pairs"] >= 4

    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    assert summary["evaluated_batches"] == 4
    assert all(b["measured_candidates"] >= 2 for b in summary["batches"])

    # Verify --resume preserves identical v3 records without exclusions
    rc_resume = suite_runner_main([
        "model-accuracy",
        "--target",
        LIVE_TARGET,
        "--output-dir",
        str(acc_out),
        "--cases",
        "cal_gemm_f32_128x256x256,cal_rms_norm_128x4096,holdout_gemm_f32_5x19x37,holdout_rms_norm_127x257",
        "--warmup",
        "1",
        "--samples",
        "2",
        "--resume",
    ])
    assert rc_resume == 0
    scored_resumed = score_model_accuracy(
        json.loads(records_file.read_text(encoding="utf-8")), k=1
    )
    assert scored_resumed["excluded"] == []


def test_sample_adaptive_batches_uses_invoke_batch_fn() -> None:
    """Verify count > 1 batches dispatch directly to invoke_batch_fn without Python per-call loops."""
    now_ns = 0
    single_calls = 0
    batch_counts: list[int] = []

    def fake_clock() -> int:
        return now_ns

    def single_invoke() -> None:
        nonlocal now_ns, single_calls
        single_calls += 1
        now_ns += 500  # 0.5 us per kernel invocation

    def batch_invoke(count: int) -> None:
        nonlocal now_ns
        batch_counts.append(count)
        now_ns += 500 * count

    res = sample_adaptive_batches(
        single_invoke,
        invoke_batch_fn=batch_invoke,
        warmup=2,
        samples=3,
        min_batch_ms=0.05,
        batch_ms=0.1,
        clock_ns=fake_clock,
    )
    # Warmup (2) + initial repeat=1 calibration probe (1) = 3 single calls; all count > 1 batches use batch_invoke!
    assert single_calls == 3
    assert len(batch_counts) >= 4
    assert all(c > 1 for c in batch_counts)
    assert pytest.approx(res["median_ms"], rel=1e-6) == 0.0005

    # When reset_each_call=True, sample_adaptive_batches must fall back to per-call reset + single_invoke
    reset_calls = 0
    batch_counts_reset: list[int] = []

    def reset_fn() -> None:
        nonlocal reset_calls
        reset_calls += 1

    sample_adaptive_batches(
        single_invoke,
        invoke_batch_fn=lambda c: batch_counts_reset.append(c),
        warmup=1,
        samples=2,
        min_batch_ms=0.05,
        reset_fn=reset_fn,
        reset_each_call=True,
        clock_ns=fake_clock,
    )
    assert batch_counts_reset == []
    assert reset_calls > 2

    # Also verify CompiledCimeasCallable.invoke_batch
    seen_batches: list[tuple[list[int], str, int, int]] = []
    callable_obj = CompiledCimeasCallable(
        abi={"symbol": "fn", "arguments": []},
        aliases={},
        row_ids=["0"],
        invoke_row=lambda a, r, t: None,
        invoke_batch_row=lambda a, r, t, c: seen_batches.append((a, r, t, c)),
    )
    callable_obj.invoke_batch([1234], "0", 4, 250)
    assert seen_batches == [([1234], "0", 4, 250)]


def test_unpinned_build_affinity_expands_and_always_restores(tmp_path: Path) -> None:
    """Verify unpinned_build_affinity parses /sys/devices/system/cpu/online and restores homogeneous pinning."""
    online_file = tmp_path / "online"
    online_file.write_text("0-3,8-11\n", encoding="utf-8")
    assert parse_online_cpus(online_file) == [0, 1, 2, 3, 8, 9, 10, 11]

    active_affinity: set[int] = {0}
    transitions: list[list[int]] = []

    def mock_get(_pid: int) -> set[int]:
        return set(active_affinity)

    def mock_set(_pid: int, cpus: set[int]) -> None:
        nonlocal active_affinity
        active_affinity = set(cpus)
        transitions.append(sorted(cpus))

    with unpinned_build_affinity(
        restore_cpus=[0],
        online_path=online_file,
        setaffinity_fn=mock_set,
        getaffinity_fn=mock_get,
    ) as build_cpus:
        assert build_cpus == [0, 1, 2, 3, 8, 9, 10, 11]
        assert active_affinity == {0, 1, 2, 3, 8, 9, 10, 11}
    assert active_affinity == {0}

    # Verify restoration even if compiler subprocess raises an exception
    with pytest.raises(RuntimeError, match="simulated build failure"):
        with unpinned_build_affinity(
            restore_cpus=[8],
            online_path=online_file,
            setaffinity_fn=mock_set,
            getaffinity_fn=mock_get,
        ):
            assert active_affinity == {0, 1, 2, 3, 8, 9, 10, 11}
            raise RuntimeError("simulated build failure")
    assert active_affinity == {8}


def test_unpinned_build_affinity_k3_einval_falls_back_to_allowed_cluster(tmp_path: Path) -> None:
    """On SpacemiT K3, setting {0..15} without /proc/set_ai_thread raises EINVAL; verify fallback to {0..7}."""
    import errno

    k3_online = tmp_path / "k3_online"
    k3_online.write_text("0-15\n", encoding="utf-8")

    active_affinity: set[int] = {0}

    def mock_get(_pid: int) -> set[int]:
        return set(active_affinity)

    def mock_k3_set(_pid: int, cpus: set[int]) -> None:
        nonlocal active_affinity
        if any(c >= 8 for c in cpus):
            raise OSError(errno.EINVAL, "Invalid argument (AI core requires /proc/set_ai_thread)")
        active_affinity = set(cpus)

    with unpinned_build_affinity(
        restore_profile="k3-x100",
        restore_cpus=[0],
        online_path=k3_online,
        setaffinity_fn=mock_k3_set,
        getaffinity_fn=mock_get,
    ) as build_cpus:
        assert build_cpus == [0, 1, 2, 3, 4, 5, 6, 7]
        assert active_affinity == {0, 1, 2, 3, 4, 5, 6, 7}
    assert active_affinity == {0}

    # Also verify fallback to < 8 cluster when restore_profile is None
    with unpinned_build_affinity(
        restore_profile=None,
        restore_cpus=[0],
        online_path=k3_online,
        setaffinity_fn=mock_k3_set,
        getaffinity_fn=mock_get,
    ) as build_cpus_no_prof:
        assert build_cpus_no_prof == [0, 1, 2, 3, 4, 5, 6, 7]
        assert active_affinity == {0, 1, 2, 3, 4, 5, 6, 7}
    assert active_affinity == {0}


def test_omp_shim_creation_and_startup_reexec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify .omp_shim symlinks libomp.so.5 -> weft_core libomp.so and re-execs once at CLI startup."""
    fake_weft_lib = tmp_path / "weft_lib"
    fake_weft_lib.mkdir()
    fake_libomp = fake_weft_lib / "libomp.so"
    fake_libomp.write_bytes(b"fake-libomp")

    out_dir = tmp_path / "run_out"
    shim_dir, env_map, ldflags = prepare_omp_shim(
        out_dir,
        libomp_path=fake_libomp,
        base_env={"LD_LIBRARY_PATH": "/usr/local/lib"},
    )
    assert shim_dir == (out_dir / ".omp_shim").resolve()
    assert (shim_dir / "libomp.so.5").is_symlink()
    assert (shim_dir / "libomp.so").is_symlink()
    assert (shim_dir / "libomp.so.5").resolve() == fake_libomp.resolve()
    assert env_map["KMP_DUPLICATE_LIB_OK"] == "TRUE"
    ld_parts = env_map["LD_LIBRARY_PATH"].split(os.pathsep)
    assert ld_parts[0] == str(shim_dir)
    assert ld_parts[1] == str(fake_weft_lib.resolve())
    assert f"-L{shim_dir}" in ldflags

    exec_calls: list[tuple[str, list[str], str, str]] = []

    def mock_execv(exe: str, argv: list[str]) -> None:
        exec_calls.append(
            (
                exe,
                list(argv),
                os.environ.get("_TL_OMP_SHIM_ACTIVE", ""),
                os.environ.get("LD_LIBRARY_PATH", ""),
            )
        )

    monkeypatch.delenv("_TL_OMP_SHIM_ACTIVE", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/existing")
    maybe_reexec_with_omp_shim(
        out_dir,
        cli_invocation=True,
        libomp_path=fake_libomp,
        execv_fn=mock_execv,
        sys_argv=["suite_runner.py", "suite", "--target", LIVE_TARGET, "--output-dir", str(out_dir)],
    )
    assert len(exec_calls) == 1
    assert exec_calls[0][0] == sys.executable
    assert exec_calls[0][2] == "1"
    assert exec_calls[0][3].split(os.pathsep)[0] == str(shim_dir)

    # Second call with _TL_OMP_SHIM_ACTIVE == "1" must NOT re-exec infinitely
    maybe_reexec_with_omp_shim(
        out_dir,
        cli_invocation=True,
        libomp_path=fake_libomp,
        execv_fn=mock_execv,
        sys_argv=["suite_runner.py", "suite", "--target", LIVE_TARGET, "--output-dir", str(out_dir)],
    )
    assert len(exec_calls) == 1


def test_non_amx_x86_skip_and_num_cpu_threads_forwarding(tmp_path: Path) -> None:
    """Verify num_cpu_threads forwarding into root_ir and non-AMX x86 hardware skip after compile check."""
    captured_descriptors: list[dict[str, object]] = []

    class _MockRootCompiler:
        def root_ir(self, desc: dict[str, object]) -> bytes:
            captured_descriptors.append(dict(desc))
            return b"module {}"

    mt_profile = get_target_profile("sg2044-8t")
    _root_ir_from_binding(
        _MockRootCompiler(),
        {
            "source": "module:tilelang.weft.kernels.linear",
            "symbol": "blocked_matmul",
            "constexprs": {"M": 128, "N": 256, "K": 256},
            "num_cpu_threads": 8,
        },
        mt_profile,
    )
    assert len(captured_descriptors) == 1
    assert captured_descriptors[0]["num_cpu_threads"] == 8

    no_amx_cpuinfo = tmp_path / "cpuinfo_no_amx"
    no_amx_cpuinfo.write_text("processor\t: 0\nflags\t\t: fpu sse4_2 avx2 fma avx_vnni\n", encoding="utf-8")
    with_amx_cpuinfo = tmp_path / "cpuinfo_amx"
    with_amx_cpuinfo.write_text("processor\t: 0\nflags\t\t: fpu avx512f amx_tile amx_int8 amx_bf16\n", encoding="utf-8")

    assert host_x86_has_amx(cpuinfo_path=no_amx_cpuinfo, host_arch="x86_64") is False
    assert host_x86_has_amx(cpuinfo_path=with_amx_cpuinfo, host_arch="x86_64") is True
    assert host_x86_has_amx(cpuinfo_path=with_amx_cpuinfo, host_arch="riscv64") is False

    if _has_tilelang_v2() and platform.machine() == "x86_64":
        amx_out = tmp_path / "amx_skip_suite"
        parser = build_suite_parser()
        args = parser.parse_args([
            "suite",
            "--target",
            "x86-1t",
            "--output-dir",
            str(amx_out),
            "--cases",
            "amx_q4_k_prefill_strided,affine",
            "--warmup",
            "1",
            "--samples",
            "2",
            "--save-representative-artifacts",
        ])
        rc = run_suite_command(args, cpuinfo_path=no_amx_cpuinfo, host_arch="x86_64")
        assert rc == 0
        summary = json.loads((amx_out / "suite-summary.json").read_text(encoding="utf-8"))
        assert summary["all_passed"] is True
        assert summary["passed_cases"] == 1
        assert summary["skipped_cases"] == 1
        assert summary["failed_cases"] == 0
        amx_entry = next(c for c in summary["cases"] if c["case"] == "amx_q4_k_prefill_strided")
        assert amx_entry["status"] == "skipped"
        assert amx_entry["compile_verified"] is True
        assert "amx_int8" in amx_entry["skip_reason"]
        assert (amx_out / "artifacts" / "amx_q4_k_prefill_strided" / "explain.json").is_file()

        # Also test real CLI startup re-exec via subprocess
        cli_out = tmp_path / "cli_reexec_suite"
        clean_env = {k: v for k, v in os.environ.items() if k != "_TL_OMP_SHIM_ACTIVE"}
        existing_pp = clean_env.get("PYTHONPATH", "")
        clean_env["PYTHONPATH"] = (
            f"{REPO_ROOT / 'src'}{os.pathsep}{existing_pp}"
            if existing_pp
            else str(REPO_ROOT / "src")
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "tilelang_weft_bench.suite_runner",
                "suite",
                "--target",
                "x86-1t",
                "--output-dir",
                str(cli_out),
                "--cases",
                "affine",
                "--warmup",
                "1",
                "--samples",
                "2",
            ],
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI re-exec failed: {proc.stderr}\n{proc.stdout}"
        assert (cli_out / ".omp_shim" / "libomp.so.5").is_symlink()
