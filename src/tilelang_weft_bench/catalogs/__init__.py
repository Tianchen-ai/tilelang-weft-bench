"""TileLang 2.0 bindings for the Weft operator workload contracts across 6 1T + 5 MT targets."""

from __future__ import annotations

import json
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from weft_bench.catalogs import references as references

from .profiles import (
    MULTICORE_TARGETS,
    SINGLE_THREAD_TARGETS,
    TARGET_ALIASES,
    TARGET_PROFILES,
    base_workload_catalog,
    get_target_profile,
    normalize_target_name,
)

CANDIDATE = "tilelang"
FACTORY = "weft_bench.adapters.triton_jit:TileLangJitAdapter"
ROOT = Path(__file__).parent


def target_names() -> list[str]:
    """Return all canonical target catalog names (6 single-thread + 5 multi-core)."""
    return sorted(path.stem for path in (ROOT / "targets").glob("*.json"))


def single_thread_targets() -> tuple[str, ...]:
    return SINGLE_THREAD_TARGETS


def multicore_targets() -> tuple[str, ...]:
    return MULTICORE_TARGETS


def target_catalog(name: str) -> dict[str, Any]:
    """Load the full workload + unified TileLang 2.0 candidate catalog for `name`."""
    from ..splits import catalog_split_suites

    canonical = normalize_target_name(name)
    profile = get_target_profile(canonical)
    selected = base_workload_catalog(canonical)
    bindings = json.loads((ROOT / "targets" / f"{canonical}.json").read_text(encoding="utf-8"))
    protocols = json.loads((ROOT / "measurement.json").read_text(encoding="utf-8"))
    overrides = protocols.get("targets", {}).get(canonical, {})

    if set(bindings) != set(selected["cases"]):
        raise ValueError(
            f"TileLang bindings for {canonical!r} differ from the formal workload catalog"
        )
    if set(overrides) - set(selected["cases"]):
        raise ValueError(
            f"timing policy names for {canonical!r} are outside the formal workload catalog"
        )

    for case, record in selected["cases"].items():
        binding = bindings[case]
        if binding.get("workspaces"):
            raise ValueError(
                f"{canonical}/{case}: leaked temporary workspaces are forbidden in TileLang 2.0 catalogs"
            )
        record["candidate"] = binding
        record["measurement"] = {**protocols["defaults"], **overrides.get(case, {})}
        record["artifact_evidence"] = {
            "used_extensions": [],
            "matrix_in_artifact": False,
            "runtime_instruction_path": "not_observed",
        }

    selected["suites"]["full"] = list(selected["cases"])
    if profile.threads > 1:
        selected["suites"]["parallel"] = [
            c
            for c in selected["cases"]
            if not c.startswith(("ime_centered", "ime_affine"))
        ]
    selected["split_suites"] = catalog_split_suites(selected["cases"])
    return selected


def resolve_source(source: str) -> str:
    """Resolve an installed TileLang 2.0 kernel module (`tilelang.weft.kernels.*` or `tilelang.kernels.*`)."""
    if not source.startswith("module:"):
        raise ValueError("TileLang suite source must identify an installed product module")
    module = source.removeprefix("module:")
    allowed_prefixes = ("tilelang.weft.kernels.", "tilelang.kernels.")
    if not module.startswith(allowed_prefixes):
        raise ValueError("suite source must belong to tilelang.weft.kernels or tilelang.kernels")

    candidates = [module]
    if module.startswith("tilelang.weft.kernels."):
        suffix = module.removeprefix("tilelang.weft.kernels.")
        candidates.append("tilelang.kernels." + suffix)
    else:
        suffix = module.removeprefix("tilelang.kernels.")
        candidates.append("tilelang.weft.kernels." + suffix)

    for candidate in candidates:
        try:
            spec = find_spec(candidate)
        except ModuleNotFoundError:
            spec = None
        if spec is not None and spec.origin is not None:
            return str(Path(spec.origin).resolve(strict=True))
    raise ModuleNotFoundError(module)


def models() -> dict[str, Any]:
    return {}


__all__ = [
    "CANDIDATE",
    "FACTORY",
    "MULTICORE_TARGETS",
    "SINGLE_THREAD_TARGETS",
    "TARGET_ALIASES",
    "TARGET_PROFILES",
    "get_target_profile",
    "models",
    "multicore_targets",
    "normalize_target_name",
    "references",
    "resolve_source",
    "single_thread_targets",
    "target_catalog",
    "target_names",
]
