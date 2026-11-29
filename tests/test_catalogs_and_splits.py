"""Unit tests for 6-target + 5-MT catalogs and disjoint calibration/holdout splits."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tomllib
from unittest.mock import patch

import pytest
from weft_bench.catalogs import apply_catalog

import tilelang_weft_bench
from tilelang_weft_bench.catalogs import (
    CANDIDATE,
    multicore_targets,
    normalize_target_name,
    resolve_source,
    single_thread_targets,
    target_catalog,
    target_names,
)
from tilelang_weft_bench.splits import (
    CALIBRATION_CASES,
    HOLDOUT_CASES,
    get_split_case,
    resolve_split,
    split_cases,
    verify_splits_disjoint,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_WORKSPACE_NAMES = frozenset({
    "Panel",
    "PackedActivation",
    "Scratch",
    "Scale",
    "Sums",
    "ActivationSums",
    "ScalePanel",
    "CorrectionPanel",
    "GroupSums",
})

FORBIDDEN_BACKEND_KNOBS = frozenset({
    "lmul_eighths",
    "unroll",
    "pipeline_depth",
    "pointwise_issue_copies",
    "max_widening_combine_groups",
    "native_loop_alignment",
    "tune_cpu",
    "private_stack_bytes",
})


def test_package_version_is_0_2_0() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "0.2.0"
    assert tilelang_weft_bench.__version__ == "0.2.0"
    assert CANDIDATE == "tilelang"


def test_all_eleven_targets_and_aliases_present() -> None:
    expected_1t = ("sg2044", "k1", "k3-x100", "k3-a100", "v100", "x86-1t")
    expected_mt = ("sg2044-8t", "k1-4t", "k3-x100-8t", "k3-a100-8t", "v100-8t")
    assert single_thread_targets() == expected_1t
    assert multicore_targets() == expected_mt
    assert target_names() == sorted([*expected_1t, *expected_mt])

    assert normalize_target_name("rvv-v100") == "v100"
    assert normalize_target_name("rvv-v100-8t") == "v100-8t"
    assert normalize_target_name("k1-1t") == "k1"
    assert normalize_target_name("k3-x100-1t") == "k3-x100"
    assert normalize_target_name("k3-a100-1t") == "k3-a100"

    with pytest.raises(ValueError, match="unknown catalog target"):
        normalize_target_name("nonexistent-board")


def test_target_case_counts_capabilities_and_bf16_unlock() -> None:
    expected_counts = {
        "sg2044": (133, 1),
        "k1": (137, 1),
        "k3-x100": (133, 1),
        "k3-a100": (136, 1),
        "v100": (134, 1),
        "x86-1t": (147, 1),
        "sg2044-8t": (133, 8),
        "k1-4t": (137, 4),
        "k3-x100-8t": (133, 8),
        "k3-a100-8t": (136, 8),
        "v100-8t": (134, 8),
    }

    for target, (expected_len, expected_threads) in expected_counts.items():
        cat = target_catalog(target)
        cases = cat["cases"]
        assert len(cases) == expected_len, f"{target}: expected {expected_len}, got {len(cases)}"
        assert cat["threads"] == expected_threads

        for case_name, record in cases.items():
            cand = record["candidate"]
            assert cand["num_cpu_threads"] == expected_threads
            assert "workspaces" not in cand or not cand["workspaces"], f"leaked workspace in {target}/{case_name}"
            assert not (set(cand.get("workspaces", ())) & FORBIDDEN_WORKSPACE_NAMES)
            assert "backend_options" not in cand or not (
                set(cand["backend_options"]) & FORBIDDEN_BACKEND_KNOBS
            ), f"hardcoded backend knob in {target}/{case_name}"
            assert "toolchain" not in cand, f"hardcoded toolchain flags in {target}/{case_name}"

    # Verify k3-x100 has RVV256 + _zba, q8_k extrema-lo-rtne, and zero IME ops
    k3_x100 = target_catalog("k3-x100")
    assert k3_x100["target"]["architecture"] == "riscv64"
    assert k3_x100["target"]["vlen_bits"] == 256
    assert "_zba" in k3_x100["target"]["march"]
    assert "zvfbfmin" not in k3_x100["target"]["march"]
    assert k3_x100["projection_activation_contracts"]["q8_k"] == "extrema-lo-rtne"
    assert not any(c.startswith("ime") for c in k3_x100["cases"])

    # Verify v100 and alias rvv-v100 unlock native RISC-V gemm_bf16_f32
    v100 = target_catalog("v100")
    rvv_v100 = target_catalog("rvv-v100")
    assert v100 == rvv_v100
    assert "gemm_bf16_f32" in v100["cases"]
    assert "gemm_bf16_f32" in target_catalog("v100-8t")["cases"]
    assert "zvfbfmin" in v100["target"]["march"]
    assert "zvfbfwma" in v100["target"]["march"]
    assert v100["projection_activation_contracts"]["q8_k"] == "extrema-lo-rtne"
    assert not any(c.startswith("ime") for c in v100["cases"])


def test_weft_bench_apply_catalog_and_cli_compatibility(tmp_path: Path) -> None:
    fake_kernel = tmp_path / "linear.py"
    fake_kernel.write_text("# stub kernel module\n", encoding="utf-8")

    with patch("tilelang_weft_bench.catalogs.resolve_source", return_value=str(fake_kernel)):
        for target in target_names():
            settings, impls = apply_catalog(
                {"catalog": target, "catalog_provider": "tilelang_weft_bench.catalogs"},
                {},
            )
            assert CANDIDATE in impls
            assert set(impls[CANDIDATE]["bindings"]) == set(settings["case_catalog"])

    # Test resolve_source across both tilelang.weft.kernels.* and tilelang.kernels.* package layouts
    import importlib

    pkg_root = tmp_path / "pkg"
    (pkg_root / "tilelang" / "kernels").mkdir(parents=True)
    (pkg_root / "tilelang" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_root / "tilelang" / "kernels" / "__init__.py").write_text("", encoding="utf-8")
    mod_file = pkg_root / "tilelang" / "kernels" / "linear.py"
    mod_file.write_text("def blocked_matmul(): pass\n", encoding="utf-8")

    saved_tilelang = {
        mod_name: sys.modules.pop(mod_name)
        for mod_name in list(sys.modules)
        if mod_name == "tilelang" or mod_name.startswith("tilelang.")
    }
    sys.path.insert(0, str(pkg_root))
    importlib.invalidate_caches()
    try:
        assert Path(resolve_source("module:tilelang.weft.kernels.linear")) == mod_file.resolve()
        assert Path(resolve_source("module:tilelang.kernels.linear")) == mod_file.resolve()
    finally:
        sys.path.remove(str(pkg_root))
        for mod_name in list(sys.modules):
            if mod_name == "tilelang" or mod_name.startswith("tilelang."):
                sys.modules.pop(mod_name, None)
        sys.modules.update(saved_tilelang)
        importlib.invalidate_caches()

    with pytest.raises(ValueError):
        resolve_source("file:/tmp/not_a_module.py")
    with pytest.raises(ValueError):
        resolve_source("module:os.path")

    # Verify CLI target listing works via tilelang_weft_bench.cli
    proc = subprocess.run(
        [sys.executable, "-m", "tilelang_weft_bench", "list", "--kind", "targets"],
        capture_output=True,
        text=True,
        check=True,
    )
    listed_payload = json.loads(proc.stdout)
    assert listed_payload["catalogs"] == target_names()


def test_local_example_config_covers_all_targets_without_sensitive_literals() -> None:
    cfg = json.loads((REPO_ROOT / "configs" / "local.example.json").read_text(encoding="utf-8"))
    assert cfg["catalog_provider"] == "tilelang_weft_bench.catalogs"
    assert set(cfg["targets"]) == set(target_names())

    for name in ("k1", "k1-4t"):
        assert cfg["targets"][name]["deployment"]["workspace"].startswith("/data/")
    for name in ("v100", "v100-8t"):
        assert cfg["targets"][name]["deployment"]["workspace"].startswith("/mnt/data2/")
    for name in ("k3-a100", "k3-a100-8t"):
        prefix = " ".join(cfg["targets"][name]["deployment"]["launch_prefix"])
        assert "/proc/set_ai_thread" in prefix

    for name, entry in cfg["targets"].items():
        if name != "x86-1t":
            assert entry["deployment"]["host"] == "<user>@<host>"


def test_calibration_and_holdout_splits_strictly_disjoint() -> None:
    report = verify_splits_disjoint()
    assert report["disjoint"] is True
    assert report["calibration_count"] == len(CALIBRATION_CASES) >= 20
    assert report["holdout_count"] == len(HOLDOUT_CASES) >= 25
    assert report["id_overlap"] == []
    assert report["signature_overlap"] == []
    assert report["holdout_catalog_overlap"] == []

    # Check explicit prime / unaligned / tail-heavy holdout cases required by M4
    holdout_gemm_shapes = [c.shape for c in split_cases("holdout", op="gemm_f32")]
    assert {"M": 5, "N": 19, "K": 37} in holdout_gemm_shapes
    assert {"M": 127, "N": 257, "K": 65} in holdout_gemm_shapes
    assert {"M": 33, "N": 512, "K": 192} in holdout_gemm_shapes

    holdout_rms_shapes = [c.shape for c in split_cases("holdout", op="rms_norm")]
    assert {"M": 127, "N": 257} in holdout_rms_shapes
    assert {"M": 33, "N": 512} in holdout_rms_shapes

    # BF16 GEMM split filtering: v100 and x86-1t include gemm_bf16_f32, sg2044/k3-x100 do not
    assert split_cases("holdout", target="v100", op="gemm_bf16_f32")
    assert split_cases("holdout", target="rvv-v100", op="gemm_bf16_f32")
    assert not split_cases("holdout", target="k3-x100", op="gemm_bf16_f32")

    # Leakage guard: labeling a frozen holdout shape as calibration (or vice versa) must fail
    hc = get_split_case("holdout_gemm_f32_5x19x37")
    assert resolve_split({"op": hc.op, "shape": hc.shape}) == "holdout"
    with pytest.raises(ValueError, match="split leakage rejected"):
        resolve_split({"op": hc.op, "shape": hc.shape, "split": "calibration"})

    cc = get_split_case("cal_gemm_f32_128x256x256")
    assert resolve_split({"op": cc.op, "shape": cc.shape}) == "calibration"
    with pytest.raises(ValueError, match="split leakage rejected"):
        resolve_split({"op": cc.op, "shape": cc.shape, "split": "holdout"})
