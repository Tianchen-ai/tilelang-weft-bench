"""Unit and live integration tests for TileLangV2Adapter and suite_runner."""

from __future__ import annotations

from importlib.util import find_spec
import json
from pathlib import Path
import platform
import sys

from compilerinfra.performance import accuracy as score_model_accuracy
import pytest
from weft_bench import compat as wb_compat
from weft_bench.libraries import WeftKernel
from weft_bench.operators import get as get_operator
from weft_bench.types import Measurement, Target

from tilelang_weft_bench.catalogs import CANDIDATE, FACTORY, target_catalog
from tilelang_weft_bench.suite_runner import is_representative_case, main as suite_runner_main
from tilelang_weft_bench.v2_adapter import TileLangV2Adapter, resolve_ggml_settings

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
