"""Fast, resumable on-device benchmark suite & CompilerInfra v3 model-accuracy runner."""

from __future__ import annotations

import argparse
import copy
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Mapping

from compilerinfra.measured import unpack as unpack_cimeas
from compilerinfra.performance import accuracy as score_model_accuracy
from weft_bench.adapters.native import NATIVE, ggml_flags
from weft_bench.core import worker_source
from weft_bench.inputs import Inputs, native_inputs
from weft_bench.libraries import ggml_call
from weft_bench.operators import get as get_operator
from weft_bench.types import Measurement, Result, Target
from weft_bench.workloads import configured_workload, ports

from .catalogs import FACTORY, target_catalog
from .catalogs.profiles import TargetProfile, get_target_profile, normalize_target_name, unified_binding
from .compilerinfra_adapter import (
    MIN_TIMED_BATCH_MS,
    bind_homogeneous_cpus,
    measure as measure_cimeas,
    prepare_omp_shim,
    resolve_clean_compiler,
    unpinned_build_affinity,
    validate_safe_output_path,
)
from .splits import SPLITS, SplitCase, split_cases
from .v2_adapter import (
    TileLangV2Adapter,
    _root_ir_from_binding,
    export_cimeas_diagnostics,
    open_target_compiler,
    resolve_ggml_settings,
    resolve_tilelang_library,
)

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPRESENTATIVE_EXACT_CASES: frozenset[str] = frozenset({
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
})

FAMILY_PRIORITY: tuple[str, ...] = (
    "levels/execution/cpu::tile-blocking",
    "levels/execution/cpu::contraction-engine",
    "levels/storage/supply::panel-residency",
    "levels/storage/supply::vector-schedule",
    "levels/storage/supply::software-pipeline",
    "levels/execution/cpu::work-partition",
)


def is_representative_case(case_name: str) -> bool:
    """Return True if `case_name` belongs to the representative artifact diagnostic set."""
    return (
        case_name in REPRESENTATIVE_EXACT_CASES
        or case_name.startswith("ime")
        or case_name.startswith("amx")
    )


def host_x86_has_amx(
    *,
    cpuinfo_path: Path = Path("/proc/cpuinfo"),
    host_arch: str | None = None,
) -> bool:
    """Return True iff running on an x86_64 CPU advertising hardware `amx_int8` in `/proc/cpuinfo`."""
    arch = host_arch or platform.machine()
    if arch != "x86_64":
        return False
    try:
        text = Path(cpuinfo_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for line in text.splitlines():
        if line.lower().startswith("flags") and ":" in line:
            flags = set(line.split(":", 1)[1].strip().lower().split())
            if "amx_int8" in flags:
                return True
    return False


def maybe_reexec_with_omp_shim(
    output_dir: Path | str,
    *,
    cli_invocation: bool = True,
    libomp_path: Path | str | None = None,
    execv_fn: Callable[[str, list[str]], Any] = os.execv,
    sys_argv: list[str] | None = None,
) -> Path | None:
    """Ensure `glibc` `ld.so` sees unified `<output_dir>/.omp_shim/libomp.so.5` at process startup."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    shim_dir, omp_env, _ = prepare_omp_shim(output_dir, libomp_path=libomp_path)
    if shim_dir is None:
        return None
    os.environ.update(omp_env)
    if os.environ.get("_TL_OMP_SHIM_ACTIVE") != "1":
        os.environ["_TL_OMP_SHIM_ACTIVE"] = "1"
        if cli_invocation:
            raw_argv = list(sys.argv if sys_argv is None else sys_argv)
            if raw_argv and Path(raw_argv[0]).name == "suite_runner.py":
                reexec_argv = [
                    sys.executable,
                    "-m",
                    "tilelang_weft_bench.suite_runner",
                    *raw_argv[1:],
                ]
            else:
                reexec_argv = [sys.executable, *raw_argv]
            execv_fn(sys.executable, reexec_argv)
            return shim_dir
    try:
        ctypes.CDLL(str(shim_dir / "libomp.so.5"), mode=os.RTLD_GLOBAL)
    except OSError:
        pass
    return shim_dir


def _geomean(values: list[float]) -> float | None:
    positive = [v for v in values if math.isfinite(v) and v > 0.0]
    if not positive:
        return None
    return math.exp(sum(math.log(v) for v in positive) / len(positive))


def _load_control_medians(control_path: str | Path | None) -> dict[str, float]:
    """Load optional control/baseline median_ms map from a summary, results.json, or directory."""
    if not control_path:
        return {}
    p = Path(control_path).expanduser().resolve()
    if p.is_dir():
        for cand in ("suite-summary.json", "results.json", "operators.json"):
            if (p / cand).is_file():
                p = p / cand
                break
    if not p.is_file():
        raise FileNotFoundError(f"Control baseline file not found: {p}")

    doc = json.loads(p.read_text(encoding="utf-8"))
    medians: dict[str, float] = {}
    items: list[Any] = []
    if isinstance(doc, list):
        items = doc
    elif isinstance(doc, Mapping):
        if isinstance(doc.get("cases"), list):
            items = doc["cases"]
        elif isinstance(doc.get("cases"), Mapping):
            for k, v in doc["cases"].items():
                if isinstance(v, Mapping) and isinstance(v.get("median_ms"), (int, float)):
                    medians[str(k)] = float(v["median_ms"])
        elif isinstance(doc.get("results"), list):
            items = doc["results"]

    for entry in items:
        if not isinstance(entry, Mapping):
            continue
        c_name = entry.get("case")
        med = entry.get("tilelang_ms", entry.get("median_ms"))
        if isinstance(c_name, str) and isinstance(med, (int, float)) and med > 0:
            medians[c_name] = float(med)
    return medians


def run_ggml_reference_case(
    case: Any,
    *,
    profile: TargetProfile,
    pinned_cpus: list[int] | tuple[int, ...] | None = None,
    ggml_settings: Mapping[str, Any],
    warmup: int,
    samples: int,
    batch_ms: float,
    cache_root: Path,
    seed: int = 410,
) -> dict[str, Any]:
    """Compile (with content-addressed caching) and run unmodified `weft_bench` GGML reference."""
    if not ggml_settings.get("ggml"):
        return {"status": "not_configured"}

    # Respect weft_bench's multi-thread GGML contract: MT GGML runs only on gemm_f32 and projections.
    if profile.threads > 1 and not (
        case.name == "gemm_f32"
        or case.name.endswith(("_projection_decode", "_projection_prefill"))
    ):
        return {"status": "skipped_mt_single_thread_ref"}

    if case.family == "ime" and (
        "spacemit-ime1" not in profile.capabilities or profile.threads != 1
    ):
        return {"status": "unsupported", "reason": "IME1 GGML reference requires 1T spacemit-ime1"}
    if case.family == "ime2":
        return {"status": "unsupported", "reason": "IME2 vendor reference requires compile_commands TU"}

    try:
        call = ggml_call("ggml", case)
    except (NotImplementedError, ValueError, KeyError) as exc:
        return {"status": "unsupported", "reason": str(exc)}

    settings: dict[str, Any] = {
        "target": {
            "architecture": profile.architecture,
            "march": profile.march,
            "abi": profile.abi,
            "vlen_bits": profile.vlen_bits,
        },
        "threads": profile.threads,
        "projection_activation_contracts": {
            "q8_0": profile.q8_block32_contract,
            "q8_1": profile.q8_block32_contract,
            "q8_k": profile.q8_k_contract,
        },
        "quantization_contracts": {"q8_k": profile.q8_k_contract},
        **dict(ggml_settings),
    }

    try:
        workload = configured_workload(case, settings)
    except Exception as exc:
        return {"status": "unsupported", "reason": str(exc)}

    cxx_cmd, extra_ldflags = resolve_clean_compiler(cxx=True)
    dummy_target = Target(profile.name, settings, {})
    inc_flags, lib_flags = ggml_flags(dummy_target)

    cache_key = {
        "schema": "wb-ggml-ref-worker-v1",
        "case": case.name,
        "shape": dict(case.shape),
        "seed": seed,
        "threads": profile.threads,
        "defines": list(workload.defines),
        "cxx": cxx_cmd,
        "inc_flags": inc_flags,
        "lib_flags": lib_flags,
    }
    digest = hashlib.sha256(
        json.dumps(cache_key, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]
    worker_dir = cache_root / f"{case.name}_{digest}"
    worker_dir.mkdir(parents=True, exist_ok=True)
    worker_bin = worker_dir / "ggml_worker"

    _, omp_env, omp_shim_ldflags = prepare_omp_shim(cache_root.parent)
    target_cpus = list(pinned_cpus if pinned_cpus is not None else profile.cpus)

    if not worker_bin.is_file():
        inputs = Inputs(seed=seed)
        declared_ports = ports(case)
        files = inputs.materialize(worker_dir / "inputs", declared_ports)
        for item in files.values():
            item["remote"] = item["path"]

        cpp_src = worker_source(
            workload,
            [call],
            native_inputs(inputs, files),
            save_outputs=False,
            record_environment=False,
        )
        cpp_path = worker_dir / "worker.cpp"
        cpp_path.write_text(cpp_src, encoding="utf-8")
        tmp_bin = worker_dir / f"ggml_worker.{os.getpid()}"

        arch_flags: list[str] = []
        if profile.march:
            if profile.architecture == "riscv64":
                arch_flags.extend([f"-march={profile.march}", f"-mabi={profile.abi}"])

        build_cmd = [
            *cxx_cmd,
            "-O3",
            "-ffp-contract=fast",
            *arch_flags,
            "-std=c++17",
            "-Drestrict=__restrict__",
            *workload.defines,
            *inc_flags,
            f"-I{NATIVE}",
            f"-I{worker_dir}",
            str(cpp_path),
            *omp_shim_ldflags,
            *lib_flags,
            *extra_ldflags,
            "-lm",
            "-pthread",
            "-o",
            str(tmp_bin),
        ]
        with unpinned_build_affinity(profile, target_cpus):
            proc = subprocess.run(build_cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return {
                "status": "compile_failed",
                "error": proc.stderr[-2000:],
            }
        tmp_bin.replace(worker_bin)

    bind_homogeneous_cpus(profile, target_cpus)
    run_env = {
        **os.environ,
        **omp_env,
        "OMP_NUM_THREADS": str(profile.threads),
        "OMP_DYNAMIC": "FALSE",
        "WB_WARMUP": str(warmup),
        "WB_SAMPLES": str(samples),
        "WB_BATCH_MS": str(batch_ms),
        "WB_MIN_BATCH_MS": str(MIN_TIMED_BATCH_MS),
        "WB_CACHE": "reuse",
    }

    def _pin_child() -> None:
        if platform.machine() != profile.architecture:
            return
        ai_path = Path("/proc/set_ai_thread")
        if profile.requires_ai_thread and ai_path.exists():
            try:
                ai_path.write_text(str(os.getpid()), encoding="utf-8")
            except OSError:
                pass
        os.sched_setaffinity(0, set(target_cpus))

    completed = subprocess.run(
        [str(worker_bin)],
        cwd=str(worker_dir),
        env=run_env,
        preexec_fn=_pin_child if hasattr(os, "sched_setaffinity") else None,
        capture_output=True,
        text=True,
        check=False,
    )
    wb_lines = [
        json.loads(line.removeprefix("WB_RESULT "))
        for line in completed.stdout.splitlines()
        if line.startswith("WB_RESULT ")
    ]
    if completed.returncode != 0 or not wb_lines:
        err_text = (completed.stderr or completed.stdout)[-2000:]
        if "unhandled" in err_text.lower() or "unavailable" in err_text.lower():
            return {"status": "unsupported", "reason": err_text.strip()}
        return {"status": "run_failed", "error": err_text.strip()}

    rec = wb_lines[0]
    rec_status = rec.get("status", "ok")
    if rec_status != "ok":
        return {
            "status": str(rec_status),
            "error": str(rec.get("error", "")),
        }
    samples_ms = [float(x) for x in rec.get("samples_ms", [])]
    if not samples_ms:
        return {"status": "invalid_samples"}
    return {
        "status": "ok",
        "median_ms": float(statistics.median(samples_ms)),
        "samples_ms": samples_ms,
    }


def run_suite_command(
    args: argparse.Namespace,
    *,
    cpuinfo_path: Path = Path("/proc/cpuinfo"),
    host_arch: str | None = None,
) -> int:
    """Execute full (or filtered) target operator suite with resume & GGML speedup comparison."""
    canonical_target = normalize_target_name(args.target)
    profile = get_target_profile(canonical_target)
    output_dir = validate_safe_output_path(profile, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prepare_omp_shim(output_dir)

    pinned_cpus = bind_homogeneous_cpus(profile)
    os.environ["OMP_NUM_THREADS"] = str(profile.threads)
    os.environ["OMP_DYNAMIC"] = "FALSE"

    lib_path = resolve_tilelang_library(args.library)
    catalog = target_catalog(canonical_target)
    all_cases_map = catalog["cases"]

    if args.cases:
        requested = [c.strip() for c in args.cases.split(",") if c.strip()]
        unknown = [c for c in requested if c not in all_cases_map]
        if unknown:
            raise ValueError(f"Unknown case(s) for target {canonical_target!r}: {unknown}")
        case_names = requested
    else:
        case_names = list(all_cases_map.keys())

    explicit_ggml_requested = bool(args.ggml_source and args.ggml_libs)
    ggml_settings = resolve_ggml_settings(
        canonical_target,
        ggml_source=args.ggml_source,
        ggml_libs=args.ggml_libs,
        ggml_compile_commands=args.ggml_compile_commands,
    )
    control_medians = _load_control_medians(args.control_results)

    cases_ckpt_dir = output_dir / "cases"
    cases_ckpt_dir.mkdir(parents=True, exist_ok=True)
    artifacts_root = output_dir / "artifacts"
    fixture_cache_dir = output_dir / ".fixture_cache"
    ggml_cache_dir = output_dir / ".ggml_worker_cache"

    adapter = TileLangV2Adapter()
    case_summaries: list[dict[str, Any]] = []
    raw_results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    t_suite_start = time.monotonic()
    total = len(case_names)
    x86_amx_supported = (
        host_x86_has_amx(cpuinfo_path=cpuinfo_path, host_arch=host_arch)
        if profile.architecture == "x86_64"
        else False
    )

    for idx, case_name in enumerate(case_names, start=1):
        ckpt_file = cases_ckpt_dir / f"{case_name}.json"
        rec_meta = all_cases_map[case_name]
        save_rep = bool(args.save_representative_artifacts and is_representative_case(case_name))
        rep_art_dir = artifacts_root / case_name if save_rep else None

        if args.resume and ckpt_file.is_file():
            try:
                cached_doc = json.loads(ckpt_file.read_text(encoding="utf-8"))
            except Exception:
                cached_doc = None
            if (
                isinstance(cached_doc, dict)
                and cached_doc.get("status") in ("passed", "skipped")
                and (
                    cached_doc.get("status") == "skipped"
                    or not explicit_ggml_requested
                    or cached_doc.get("ggml_status") is not None
                )
                and (not save_rep or (rep_art_dir is not None and (rep_art_dir / "explain.json").is_file()))
            ):
                case_summaries.append(cached_doc["summary"])
                raw_results.append(cached_doc["result"])
                if cached_doc.get("status") == "skipped":
                    print(
                        f"[RESUME {idx}/{total}] {case_name}: status=skipped ({cached_doc['summary'].get('skip_reason')})",
                        flush=True,
                    )
                else:
                    tl_ms = cached_doc["summary"].get("tilelang_ms")
                    sp = cached_doc["summary"].get("speedup_vs_ggml")
                    sp_str = f", speedup_vs_ggml={sp:.3f}x" if isinstance(sp, (int, float)) else ""
                    print(
                        f"[RESUME {idx}/{total}] {case_name}: status=passed tilelang_ms={tl_ms:.4f}{sp_str}",
                        flush=True,
                    )
                continue

        case_obj = get_operator(case_name, rec_meta["shape"])

        if (
            case_name.startswith("amx_")
            and profile.architecture == "x86_64"
            and not x86_amx_supported
        ):
            skip_reason = "host x86_64 CPU lacks hardware AMX (amx_int8/amx_tile)"
            compiler = None
            try:
                compiler, _, target_opts = open_target_compiler(lib_path, threads=profile.threads)
                eff_cfg = compiler.describe()["configuration"]
                root_bytes = _root_ir_from_binding(compiler, rec_meta["candidate"], profile)
                cimeas_bytes, explain_report = compiler.compile_measured(root_bytes, exit="weft")
                header, payload = unpack_cimeas(cimeas_bytes)
                diag_info = export_cimeas_diagnostics(
                    header,
                    payload,
                    explain_report,
                    profile=profile,
                    threads=profile.threads,
                    library=None,
                    configuration=eff_cfg,
                    artifact_dir=rep_art_dir,
                )
                skip_res = Result(
                    case_name,
                    "tilelang",
                    canonical_target,
                    dict(case_obj.shape),
                    case_obj.scope,
                    "skipped",
                    details={
                        "skip_reason": skip_reason,
                        "compile_verified": True,
                        "compilation_id": header.get("compilation_id"),
                        "compiler_candidate": header.get("compiler_candidate"),
                        "decisions": header.get("decisions", []),
                        "target_options": target_opts,
                        "artifacts": diag_info["files"],
                        "artifact_evidence": diag_info["artifact_evidence"],
                    },
                )
                summary_row = {
                    "case": case_name,
                    "shape": dict(case_obj.shape),
                    "dtype": case_obj.dtype,
                    "status": "skipped",
                    "result_status": "skipped",
                    "skip_reason": skip_reason,
                    "compile_verified": True,
                    "correctness": None,
                    "tilelang_ms": None,
                    "tilelang_samples_ms": [],
                    "ggml_status": "skipped_no_amx",
                    "ggml_ms": None,
                    "speedup_vs_ggml": None,
                    "control_ms": control_medians.get(case_name),
                    "speedup_vs_control": None,
                    "decisions": header.get("decisions", []),
                    "artifact_evidence": diag_info["artifact_evidence"],
                    "artifacts_dir": str(rep_art_dir.resolve()) if rep_art_dir is not None else None,
                    "error": None,
                }
                case_summaries.append(summary_row)
                raw_results.append(skip_res.to_dict())
                ckpt_file.write_text(
                    json.dumps(
                        {
                            "status": "skipped",
                            "ggml_status": "skipped_no_amx",
                            "summary": summary_row,
                            "result": skip_res.to_dict(),
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                print(
                    f"[SKIP {idx}/{total}] {case_name}: compile=ok ({skip_reason})",
                    flush=True,
                )
                continue
            except Exception as exc:
                fail_res = Result(
                    case_name,
                    "tilelang",
                    canonical_target,
                    dict(case_obj.shape),
                    case_obj.scope,
                    "compile_failed",
                    error=str(exc),
                    details={"failure_stage": "compile"},
                )
                summary_row = {
                    "case": case_name,
                    "shape": dict(case_obj.shape),
                    "dtype": case_obj.dtype,
                    "status": "failed",
                    "result_status": "compile_failed",
                    "skip_reason": None,
                    "correctness": None,
                    "tilelang_ms": None,
                    "tilelang_samples_ms": [],
                    "ggml_status": None,
                    "ggml_ms": None,
                    "speedup_vs_ggml": None,
                    "control_ms": control_medians.get(case_name),
                    "speedup_vs_control": None,
                    "decisions": [],
                    "artifact_evidence": {},
                    "artifacts_dir": None,
                    "error": str(exc),
                }
                case_summaries.append(summary_row)
                raw_results.append(fail_res.to_dict())
                failures.append(
                    {
                        "case": case_name,
                        "result_status": "compile_failed",
                        "stage": "compile",
                        "error": str(exc),
                    }
                )
                sys.stderr.write(
                    f"[FAIL {idx}/{total}] {case_name}: status=compile_failed error={exc}\n"
                )
                sys.stderr.flush()
                if args.fail_fast:
                    break
                continue
            finally:
                if compiler is not None:
                    compiler.close()

        meas_cfg = rec_meta.get("measurement") or {}
        batch_ms = float(meas_cfg.get("batch_ms", 10.0))
        meas = Measurement(
            warmup=int(args.warmup),
            samples=int(args.samples),
            batch_ms=batch_ms,
            cache=str(meas_cfg.get("cache", "reuse")),
        )

        impl_opts: dict[str, Any] = {
            "factory": FACTORY,
            "library": str(lib_path),
            "fixture_cache_dir": str(fixture_cache_dir),
            "save_artifacts": save_rep,
            "artifact_dir": str(rep_art_dir) if rep_art_dir is not None else None,
            "bindings": {case_name: rec_meta["candidate"]},
        }
        target_obj = Target(
            canonical_target,
            {
                "target": catalog["target"],
                "threads": catalog["threads"],
                "projection_activation_contracts": catalog["projection_activation_contracts"],
                "quantization_contracts": catalog["quantization_contracts"],
                "deployment": {"cpus": list(pinned_cpus)},
                **ggml_settings,
            },
            {"tilelang": impl_opts},
        )

        res = adapter.run(
            case_obj,
            "tilelang",
            target_obj,
            meas,
            output=output_dir / "runs",
        )
        passed = res.status == "ok" and res.median_ms is not None and res.median_ms > 0.0
        suite_status = "passed" if passed else "failed"

        ggml_info: dict[str, Any] = {"status": None}
        speedup_vs_ggml: float | None = None
        if passed and explicit_ggml_requested and rec_meta.get("reference") == "ggml":
            ggml_info = run_ggml_reference_case(
                case_obj,
                profile=profile,
                pinned_cpus=pinned_cpus,
                ggml_settings=ggml_settings,
                warmup=int(args.warmup),
                samples=int(args.samples),
                batch_ms=batch_ms,
                cache_root=ggml_cache_dir,
            )
            if ggml_info.get("status") == "ok" and res.median_ms:
                speedup_vs_ggml = float(ggml_info["median_ms"]) / float(res.median_ms)

        control_ms = control_medians.get(case_name)
        speedup_vs_control = (
            float(control_ms) / float(res.median_ms)
            if (passed and control_ms is not None and res.median_ms)
            else None
        )

        summary_row: dict[str, Any] = {
            "case": case_name,
            "shape": dict(case_obj.shape),
            "dtype": case_obj.dtype,
            "status": suite_status,
            "result_status": res.status,
            "correctness": res.correctness,
            "tilelang_ms": res.median_ms,
            "tilelang_samples_ms": list(res.samples_ms),
            "ggml_status": ggml_info.get("status"),
            "ggml_ms": ggml_info.get("median_ms"),
            "speedup_vs_ggml": speedup_vs_ggml,
            "control_ms": control_ms,
            "speedup_vs_control": speedup_vs_control,
            "decisions": res.details.get("decisions", []),
            "artifact_evidence": res.details.get("artifact_evidence", {}),
            "artifacts_dir": str(rep_art_dir.resolve()) if rep_art_dir is not None and passed else None,
            "error": res.error or None,
        }
        case_summaries.append(summary_row)
        raw_results.append(res.to_dict())

        ckpt_payload = {
            "status": suite_status,
            "ggml_status": ggml_info.get("status"),
            "summary": summary_row,
            "result": res.to_dict(),
        }
        ckpt_file.write_text(json.dumps(ckpt_payload, indent=2) + "\n", encoding="utf-8")

        if suite_status != "passed":
            failures.append(
                {
                    "case": case_name,
                    "result_status": res.status,
                    "stage": res.details.get("failure_stage"),
                    "error": res.error,
                }
            )
            sys.stderr.write(
                f"[FAIL {idx}/{total}] {case_name}: status={res.status} error={res.error}\n"
            )
            sys.stderr.flush()
            if args.fail_fast:
                break
        else:
            ggml_msg = (
                f" ggml_ms={ggml_info['median_ms']:.4f} speedup={speedup_vs_ggml:.3f}x"
                if speedup_vs_ggml is not None
                else ""
            )
            ctrl_msg = (
                f" vs_control={speedup_vs_control:.3f}x"
                if speedup_vs_control is not None
                else ""
            )
            print(
                f"[PASS {idx}/{total}] {case_name}: tilelang_ms={res.median_ms:.4f}{ggml_msg}{ctrl_msg}",
                flush=True,
            )

    elapsed_s = time.monotonic() - t_suite_start
    ggml_speedups = [
        float(r["speedup_vs_ggml"])
        for r in case_summaries
        if isinstance(r.get("speedup_vs_ggml"), (int, float))
    ]
    ctrl_speedups = [
        float(r["speedup_vs_control"])
        for r in case_summaries
        if isinstance(r.get("speedup_vs_control"), (int, float))
    ]
    passed_count = sum(1 for r in case_summaries if r["status"] == "passed")
    skipped_count = sum(1 for r in case_summaries if r["status"] == "skipped")
    failed_count = sum(1 for r in case_summaries if r["status"] == "failed")
    executable_count = len(case_summaries) - skipped_count

    results_path = output_dir / "results.json"
    results_path.write_text(json.dumps(raw_results, indent=2) + "\n", encoding="utf-8")

    suite_summary = {
        "schema": "tilelang-weft-bench-suite-v2",
        "target": canonical_target,
        "threads": profile.threads,
        "cpus": list(pinned_cpus),
        "library": str(lib_path),
        "total_cases": len(case_summaries),
        "passed_cases": passed_count,
        "skipped_cases": skipped_count,
        "failed_cases": failed_count,
        "all_passed": (
            failed_count == 0
            and (passed_count + skipped_count) == len(case_names)
        ),
        "pass_rate": (passed_count / executable_count) if executable_count else 1.0,
        "ggml_compared_cases": len(ggml_speedups),
        "geomean_speedup_vs_ggml": _geomean(ggml_speedups),
        "control_compared_cases": len(ctrl_speedups),
        "geomean_speedup_vs_control": _geomean(ctrl_speedups),
        "elapsed_seconds": round(elapsed_s, 3),
        "failures": failures,
        "cases": case_summaries,
    }
    summary_path = output_dir / "suite-summary.json"
    summary_path.write_text(json.dumps(suite_summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"Suite complete ({canonical_target}): {passed_count}/{len(case_summaries)} passed, "
        f"{skipped_count} skipped, {failed_count} failed in {elapsed_s:.1f}s "
        f"(geomean_vs_ggml={suite_summary['geomean_speedup_vs_ggml']})",
        flush=True,
    )
    return 0 if suite_summary["all_passed"] else 1


def _discover_decision_owners(
    configuration: Mapping[str, Any],
) -> dict[str, tuple[str, str, dict[str, Any]]]:
    """Map `family_id -> (group_key, unit_name, base_decision_dict)` from `comp.describe()['configuration']`."""
    owners: dict[str, tuple[str, str, dict[str, Any]]] = {}
    for group_key in ("nodes", "exits"):
        group_map = configuration.get(group_key) or {}
        if not isinstance(group_map, Mapping):
            continue
        for unit_name, unit_cfg in group_map.items():
            if not isinstance(unit_cfg, Mapping):
                continue
            decisions = unit_cfg.get("decisions") or {}
            if not isinstance(decisions, Mapping):
                continue
            for fam_id, dec_cfg in decisions.items():
                if isinstance(dec_cfg, Mapping):
                    owners[str(fam_id)] = (
                        group_key,
                        str(unit_name),
                        copy.deepcopy(dict(dec_cfg)),
                    )
    return owners


def _select_primary_family(
    default_explain: Mapping[str, Any],
    owners: Mapping[str, tuple[str, str, dict[str, Any]]],
    requested_family: str | None = None,
) -> tuple[str, str, list[str]]:
    """Choose the primary DecisionFamily with >= 2 legal candidates/rows and return `(family, selected, legal_list)`."""
    by_family: dict[str, list[dict[str, Any]]] = {}
    for event in default_explain.get("events", ()):
        if event.get("action") == "candidate" and not event["details"].get("eliminated"):
            fam = str(event["family"])
            by_family.setdefault(fam, []).append(event["details"])

    if requested_family:
        if requested_family not in by_family:
            raise ValueError(
                f"Requested family {requested_family!r} not active in compilation events {list(by_family)}"
            )
        candidates_order = [requested_family]
    else:
        ordered = [f for f in FAMILY_PRIORITY if f in by_family]
        extras = [f for f in by_family if f not in ordered]
        candidates_order = [*ordered, *extras]

    best_fallback: tuple[str, str, list[str]] | None = None
    for fam in candidates_order:
        if fam not in owners:
            continue
        legal_details = by_family[fam]
        selected_items = [d["candidate"] for d in legal_details if d.get("selected")]
        if len(selected_items) != 1:
            continue
        legal_structures = [str(d["candidate"]) for d in legal_details]
        total_row_candidates = sum(
            max(1, len(d.get("rows") or {"0": 1})) for d in legal_details
        )
        entry = (fam, str(selected_items[0]), legal_structures)
        if total_row_candidates >= 2:
            return entry
        if best_fallback is None:
            best_fallback = entry

    if best_fallback is not None:
        return best_fallback
    raise ValueError("No active DecisionFamily with a selected candidate found in default explain")


def run_model_accuracy_command(args: argparse.Namespace) -> int:
    """Evaluate calibration & holdout splits across legal DecisionFamily candidates and score v3 accuracy."""
    canonical_target = normalize_target_name(args.target)
    profile = get_target_profile(canonical_target)
    output_dir = validate_safe_output_path(profile, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pinned_cpus = bind_homogeneous_cpus(profile)
    os.environ["OMP_NUM_THREADS"] = str(profile.threads)
    os.environ["OMP_DYNAMIC"] = "FALSE"

    requested_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    for sp in requested_splits:
        if sp not in SPLITS:
            raise ValueError(f"Invalid split {sp!r}; expected subset of {SPLITS}")

    catalog = target_catalog(canonical_target)
    valid_ops = set(catalog["cases"].keys())

    case_filter = (
        {c.strip() for c in args.cases.split(",") if c.strip()}
        if args.cases
        else None
    )

    selected_split_cases: list[SplitCase] = []
    skipped_inapplicable: list[dict[str, str]] = []
    matched_tokens: set[str] = set()
    for sp in requested_splits:
        sp_list: list[SplitCase] = []
        for sc in split_cases(sp, target=canonical_target):
            if sc.op not in valid_ops:
                skipped_inapplicable.append(
                    {"id": sc.id, "op": sc.op, "split": sc.split, "reason": "not_in_target_catalog"}
                )
                continue
            if case_filter is not None:
                hit = False
                if sc.id in case_filter:
                    matched_tokens.add(sc.id)
                    hit = True
                if sc.op in case_filter:
                    matched_tokens.add(sc.op)
                    hit = True
                if not hit:
                    continue
            sp_list.append(sc)
        if args.max_cases_per_split is not None and args.max_cases_per_split > 0:
            sp_list = sp_list[: int(args.max_cases_per_split)]
        selected_split_cases.extend(sp_list)

    if case_filter is not None and (case_filter - matched_tokens):
        raise ValueError(
            f"Unknown or target-inapplicable split case(s) for {canonical_target!r}: "
            f"{sorted(case_filter - matched_tokens)}"
        )
    if not selected_split_cases:
        raise ValueError(f"No split cases selected for target {canonical_target!r}")

    ggml_settings = resolve_ggml_settings(
        canonical_target,
        ggml_source=args.ggml_source,
        ggml_libs=args.ggml_libs,
    )

    batches_ckpt_dir = output_dir / "batches"
    batches_ckpt_dir.mkdir(parents=True, exist_ok=True)
    fixture_cache_dir = output_dir / ".fixture_cache"
    work_batches_dir = output_dir / "work"

    default_comp, lib_path, target_opts = open_target_compiler(
        args.library, threads=profile.threads
    )
    t_start = time.monotonic()

    all_compilations: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    batch_summaries: list[dict[str, Any]] = []

    try:
        default_config = default_comp.describe()["configuration"]
        decision_owners = _discover_decision_owners(default_config)
        total = len(selected_split_cases)

        for idx, sc in enumerate(selected_split_cases, start=1):
            ckpt_path = batches_ckpt_dir / f"{sc.id}.json"
            if args.resume and ckpt_path.is_file():
                try:
                    saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
                    check_doc = {
                        "version": 3,
                        "compilations": saved["compilations"],
                        "rows": saved["rows"],
                    }
                    single_acc = score_model_accuracy(check_doc, k=1)
                    if single_acc["excluded"] == []:
                        all_compilations.extend(saved["compilations"])
                        all_rows.extend(saved["rows"])
                        batch_summaries.append(saved["summary"])
                        print(
                            f"[RESUME {idx}/{total}] {sc.id} ({sc.split}): family={saved['summary']['family']} "
                            f"candidates={saved['summary']['measured_candidates']}",
                            flush=True,
                        )
                        continue
                except Exception:
                    pass

            binding = unified_binding(sc.op, dict(sc.shape), profile)
            root_bytes = _root_ir_from_binding(default_comp, binding, profile)
            default_cimeas, default_explain = default_comp.compile_measured(
                root_bytes, exit="weft"
            )
            if default_explain.get("product_default") is not True:
                raise RuntimeError(
                    f"Default compiler for {sc.id} did not report product_default == True"
                )

            family, default_structure, legal_structures = _select_primary_family(
                default_explain, decision_owners, args.family
            )
            group_key, unit_name, base_dec = decision_owners[family]

            batch_dir = work_batches_dir / sc.id
            batch_dir.mkdir(parents=True, exist_ok=True)

            batch_compilations: list[dict[str, Any]] = []
            batch_rows: list[dict[str, Any]] = []
            cand_timings_ns: dict[str, float] = {}

            for structure_id in legal_structures:
                safe_tag = "".join(
                    ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in structure_id
                )
                cand_dir = batch_dir / safe_tag
                cand_dir.mkdir(parents=True, exist_ok=True)
                cimeas_path = cand_dir / "candidate.cimeas"

                if structure_id == default_structure:
                    cimeas_bytes = default_cimeas
                    cand_explain = default_explain
                    cand_cfg = default_config
                else:
                    override_patch = {
                        group_key: {
                            unit_name: {
                                "decisions": {
                                    family: {
                                        **base_dec,
                                        "candidate": structure_id,
                                    }
                                }
                            }
                        }
                    }
                    cand_comp = default_comp.derive(override_patch)
                    try:
                        cimeas_bytes, cand_explain = cand_comp.compile_measured(
                            root_bytes, exit="weft"
                        )
                        cand_cfg = cand_comp.describe()["configuration"]
                    finally:
                        cand_comp.close()

                cimeas_path.write_bytes(cimeas_bytes)
                meas_req = {
                    "library": str(lib_path),
                    "configuration": cand_cfg,
                    "artifact_file": str(cimeas_path),
                    "output_dir": str(cand_dir),
                    "fixture_cache_dir": str(fixture_cache_dir),
                    "workload": {
                        "batch": sc.id,
                        "op": sc.op,
                        "shape": dict(sc.shape),
                        "split": sc.split,
                        "seed": sc.seed,
                        "target": canonical_target,
                        "threads": profile.threads,
                        "cpus": list(pinned_cpus),
                        "family": family,
                        "warmup": int(args.warmup),
                        "samples": int(args.samples),
                        "binding_options": binding,
                        "target_settings": ggml_settings,
                    },
                }
                meas_out = measure_cimeas(meas_req)
                batch_compilations.append(
                    {
                        "batch": sc.id,
                        "family": family,
                        "prediction": cand_explain,
                        "default_prediction": default_explain,
                    }
                )
                batch_rows.extend(meas_out["rows"])
                auto_runs = [m for m in meas_out["measurements"] if m.get("winner")]
                if auto_runs:
                    cand_timings_ns[structure_id] = float(auto_runs[0]["measured_ns"])

            # Validate single-batch join & protocol parity before checkpointing
            batch_check = score_model_accuracy(
                {"version": 3, "compilations": batch_compilations, "rows": batch_rows},
                k=1,
            )
            if batch_check["excluded"]:
                raise RuntimeError(
                    f"Batch {sc.id} failed v3 accuracy validation: {batch_check['excluded']}"
                )

            best_ns = min(cand_timings_ns.values()) if cand_timings_ns else None
            sel_ns = cand_timings_ns.get(default_structure)
            sel_over_best = (sel_ns / best_ns) if (sel_ns and best_ns) else None

            b_summary = {
                "batch": sc.id,
                "op": sc.op,
                "split": sc.split,
                "shape": dict(sc.shape),
                "family": family,
                "default_selected": default_structure,
                "legal_structures": legal_structures,
                "measured_candidates": len(batch_rows),
                "candidate_measured_ns": cand_timings_ns,
                "selected_over_best": sel_over_best,
            }
            ckpt_path.write_text(
                json.dumps(
                    {
                        "batch": sc.id,
                        "split": sc.split,
                        "summary": b_summary,
                        "compilations": batch_compilations,
                        "rows": batch_rows,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            all_compilations.extend(batch_compilations)
            all_rows.extend(batch_rows)
            batch_summaries.append(b_summary)
            sob_str = f"{sel_over_best:.3f}" if sel_over_best is not None else "n/a"
            print(
                f"[BATCH {idx}/{total}] {sc.id} ({sc.split}): family={family} "
                f"candidates={len(batch_rows)} selected={default_structure} selected/best={sob_str}",
                flush=True,
            )
    finally:
        default_comp.close()

    v3_doc = {
        "version": 3,
        "compilations": all_compilations,
        "rows": all_rows,
    }
    records_path = output_dir / "v3_records.json"
    records_path.write_text(json.dumps(v3_doc, indent=2) + "\n", encoding="utf-8")

    scored = score_model_accuracy(v3_doc, k=1)
    if scored["excluded"]:
        raise AssertionError(
            f"model-accuracy produced excluded batches (expected []): {scored['excluded']}"
        )

    elapsed_s = time.monotonic() - t_start
    summary_doc = {
        "schema": "tilelang-weft-bench-model-accuracy-v3",
        "target": canonical_target,
        "threads": profile.threads,
        "cpus": list(pinned_cpus),
        "library": str(lib_path),
        "target_options": target_opts,
        "records_file": str(records_path.resolve()),
        "evaluated_batches": len(batch_summaries),
        "skipped_inapplicable": skipped_inapplicable,
        "elapsed_seconds": round(elapsed_s, 3),
        "accuracy": scored,
        "batches": batch_summaries,
    }
    summary_path = output_dir / "model-accuracy-summary.json"
    summary_path.write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8")

    cal_summary = {
        k: v for k, v in (scored.get("calibration") or {}).items() if k != "batches"
    }
    hold_summary = {
        k: v for k, v in (scored.get("holdout") or {}).items() if k != "batches"
    }
    print(
        f"Model-accuracy complete ({canonical_target}) in {elapsed_s:.1f}s: "
        f"excluded={len(scored['excluded'])}, "
        f"calibration={cal_summary or None}, "
        f"holdout={hold_summary or None}",
        flush=True,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tilelang_weft_bench.suite_runner",
        description="On-device TileLang-Weft 2.0 suite & CompilerInfra v3 model-accuracy runner.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_suite = sub.add_parser("suite", help="Run full or filtered operator benchmark suite on target")
    p_suite.add_argument("--target", required=True, help="Canonical target profile (e.g. sg2044, k1, k3-x100, k3-a100, v100, x86-1t)")
    p_suite.add_argument("--output-dir", required=True, help="Safe output directory (/data on k1, /mnt/data2 on v100)")
    p_suite.add_argument("--library", default=None, help="Optional path to libtilelang_weft.so")
    p_suite.add_argument("--ggml-source", default=None, help="Optional path to llama.cpp / ggml source tree")
    p_suite.add_argument("--ggml-libs", default=None, help="Optional path to built libggml*.so directory")
    p_suite.add_argument("--ggml-compile-commands", default=None, help="Optional compile_commands.json path")
    p_suite.add_argument("--control-results", "--baseline", dest="control_results", default=None, help="Optional baseline/control JSON or directory")
    p_suite.add_argument("--cases", default=None, help="Optional comma-separated subset of case names")
    p_suite.add_argument("--warmup", type=int, default=2, help="Warmup iterations per timed run (default: 2)")
    p_suite.add_argument("--samples", type=int, default=5, help="Timed sample batches per run (default: 5)")
    p_suite.add_argument(
        "--save-representative-artifacts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save explain.json, task.weftir, host.c, and intrinsic.c/kernel.ll for representative operators (default: True)",
    )
    p_suite.add_argument("--resume", action="store_true", help="Resume from completed per-case checkpoints")
    p_suite.add_argument("--fail-fast", action="store_true", help="Stop immediately on the first failed case")

    p_acc = sub.add_parser("model-accuracy", help="Evaluate calibration & frozen holdout v3 model-accuracy")
    p_acc.add_argument("--target", required=True, help="Canonical target profile")
    p_acc.add_argument("--output-dir", required=True, help="Safe output directory")
    p_acc.add_argument("--library", default=None, help="Optional path to libtilelang_weft.so")
    p_acc.add_argument("--ggml-source", default=None, help="Optional path to llama.cpp / ggml source tree")
    p_acc.add_argument("--ggml-libs", default=None, help="Optional path to built libggml*.so directory")
    p_acc.add_argument("--splits", default="calibration,holdout", help="Comma-separated splits (default: calibration,holdout)")
    p_acc.add_argument("--cases", default=None, help="Optional comma-separated SplitCase IDs or operator names")
    p_acc.add_argument("--max-cases-per-split", type=int, default=None, help="Optional cap on cases per split")
    p_acc.add_argument("--family", default=None, help="Optional explicit DecisionFamily ID")
    p_acc.add_argument("--warmup", type=int, default=2, help="Warmup iterations per candidate (default: 2)")
    p_acc.add_argument("--samples", type=int, default=5, help="Timed sample batches per candidate (default: 5)")
    p_acc.add_argument("--resume", action="store_true", help="Resume from completed batch checkpoints")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    canonical_target = normalize_target_name(args.target)
    profile = get_target_profile(canonical_target)
    output_dir = validate_safe_output_path(profile, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    maybe_reexec_with_omp_shim(output_dir, cli_invocation=(argv is None))
    if args.subcommand == "suite":
        return run_suite_command(args)
    if args.subcommand == "model-accuracy":
        return run_model_accuracy_command(args)
    raise ValueError(f"Unhandled subcommand {args.subcommand!r}")


if __name__ == "__main__":
    raise SystemExit(main())
