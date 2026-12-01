"""TVM-free, PyTorch-free TileLang-Weft 2.0 native benchmark adapter."""

from __future__ import annotations

from dataclasses import asdict, replace
import importlib.util
import inspect
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any, Mapping

from compilerinfra.measured import unpack as unpack_cimeas
from weft_bench.diagnostics import failure_stage, save_request
from weft_bench.inputs import Inputs
from weft_bench.types import Case, Measurement, PreparedRun, Result, Target
from weft_bench.workloads import configured_workload, ports

from .catalogs import target_catalog
from .catalogs.profiles import (
    TargetProfile,
    get_target_profile,
    normalize_target_name,
    unified_binding,
)
from .compilerinfra_adapter import (
    MIN_TIMED_BATCH_MS,
    _compile_cimeas_callable,
    _run_with_weft_bench_oracle,
    bind_homogeneous_cpus,
    prepare_omp_shim,
    sample_adaptive_batches,
    unpack_and_verify_cimeas,
    unpinned_compiler_subprocesses,
    validate_safe_output_path,
)

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def resolve_tilelang_library(library: str | Path | None = None) -> Path:
    """Resolve `libtilelang_weft.so` from explicit path, environment, or installed `tilelang`."""
    candidates: list[Path] = []
    if library:
        candidates.append(Path(library).expanduser())
    env_lib = os.environ.get("TILELANG_WEFT_LIBRARY", "").strip()
    if env_lib:
        candidates.append(Path(env_lib).expanduser())
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    import tilelang

    resolved = Path(tilelang.library_path()).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"libtilelang_weft.so not found at {resolved}")
    return resolved


def resolve_ggml_settings(
    target_name: str,
    explicit_settings: Mapping[str, Any] | None = None,
    *,
    ggml_source: str | Path | None = None,
    ggml_libs: str | Path | None = None,
    ggml_compile_commands: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve optional GGML header/library paths from CLI args, target settings, or env."""
    if ggml_source and ggml_libs:
        cfg: dict[str, Any] = {
            "source": str(Path(ggml_source).expanduser().resolve()),
            "libraries": str(Path(ggml_libs).expanduser().resolve()),
        }
        if ggml_compile_commands:
            cfg["compile_commands"] = str(Path(ggml_compile_commands).expanduser().resolve())
        else:
            auto_cc = Path(cfg["libraries"]).parent / "compile_commands.json"
            if auto_cc.is_file():
                cfg["compile_commands"] = str(auto_cc)
        return {"ggml": cfg}

    if explicit_settings and isinstance(explicit_settings.get("ggml"), Mapping):
        ggml_cfg = dict(explicit_settings["ggml"])
        if ggml_cfg.get("source") and ggml_cfg.get("libraries"):
            return {"ggml": ggml_cfg}

    env_src = os.environ.get("TILELANG_BENCH_GGML_SOURCE", "").strip()
    env_lib = os.environ.get("TILELANG_BENCH_GGML_LIBS", "").strip()
    if env_src and env_lib:
        cfg = {
            "source": str(Path(env_src).expanduser().resolve()),
            "libraries": str(Path(env_lib).expanduser().resolve()),
        }
        auto_cc = Path(cfg["libraries"]).parent / "compile_commands.json"
        if auto_cc.is_file():
            cfg["compile_commands"] = str(auto_cc)
        return {"ggml": cfg}

    # Check local untracked .local/ggml_paths.json if running inside workspace
    for ancestor in (Path.cwd(), *Path(__file__).resolve().parents):
        local_ggml = ancestor / ".local" / "ggml_paths.json"
        if local_ggml.is_file():
            try:
                doc = json.loads(local_ggml.read_text(encoding="utf-8"))
            except Exception:
                break
            entry = doc.get(target_name) or doc.get(target_name.split("-")[0]) or doc.get("local-cpu")
            if isinstance(entry, Mapping) and entry.get("source") and entry.get("libraries"):
                if Path(entry["source"]).is_dir() and Path(entry["libraries"]).is_dir():
                    cfg = {
                        "source": str(Path(entry["source"]).resolve()),
                        "libraries": str(Path(entry["libraries"]).resolve()),
                    }
                    if entry.get("compile_commands") and Path(entry["compile_commands"]).is_file():
                        cfg["compile_commands"] = str(Path(entry["compile_commands"]).resolve())
                    return {"ggml": cfg}
            break
    return {}


def open_target_compiler(
    library: str | Path | None = None,
    *,
    threads: int = 1,
    configuration: Mapping[str, Any] | None = None,
) -> tuple[Any, Path, dict[str, Any]]:
    """Open `libtilelang_weft.so` and derive active pinned CPU scope options onto `exits.weft.options`."""
    from compilerinfra import Compiler

    lib_path = resolve_tilelang_library(library)
    base_comp = Compiler(str(lib_path), dict(configuration) if configuration else None)
    rt_target = base_comp.runtime("weft", "binding.target").Target()
    t_key = rt_target.profile(max(1, int(threads)))
    discovered_opts = dict(rt_target.options(t_key))

    existing_opts = (
        (configuration or {})
        .get("exits", {})
        .get("weft", {})
        .get("options", {})
    )
    merged_opts = {**discovered_opts, **dict(existing_opts)}
    derived = base_comp.derive({"exits": {"weft": {"options": merged_opts}}})
    base_comp.close()
    return derived, lib_path, merged_opts


def normalize_kernel_source(source: str) -> tuple[str | None, Path | None]:
    """Normalize either `module:tilelang.*` or a resolved `.py` path back to module or file spec."""
    src = str(source).strip()
    if src.startswith("module:"):
        return src, None

    path = Path(src).expanduser().resolve(strict=True)
    parts = path.parts
    for idx in range(len(parts) - 2):
        if parts[idx] == "tilelang" and parts[idx + 1] == "kernels":
            rel = ".".join((*parts[idx + 2 : -1], path.stem))
            return f"module:tilelang.weft.kernels.{rel}", path
        if (
            idx + 3 <= len(parts)
            and parts[idx] == "tilelang"
            and parts[idx + 1] == "weft"
            and parts[idx + 2] == "kernels"
        ):
            rel = ".".join((*parts[idx + 3 : -1], path.stem))
            return f"module:tilelang.weft.kernels.{rel}", path
    return None, path


def build_root_ir(
    compiler: Any,
    *,
    source: str,
    symbol: str,
    constexprs: Mapping[str, Any] | None = None,
    num_cpu_threads: int | None = None,
) -> bytes:
    """Import a catalog module binding or standalone Python kernel file into `tl_tile` Root MLIR bytes."""
    mod_spec, file_path = normalize_kernel_source(source)
    const_map = dict(constexprs or {})
    if mod_spec is not None:
        descriptor: dict[str, Any] = {
            "source": mod_spec,
            "symbol": str(symbol),
            "constexprs": const_map,
        }
        if num_cpu_threads is not None:
            descriptor["num_cpu_threads"] = int(num_cpu_threads)
        return compiler.root_ir(descriptor)

    assert file_path is not None
    spec = importlib.util.spec_from_file_location(f"_tl_v2_user_{file_path.stem}", file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load TileLang source file {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, symbol):
        raise AttributeError(f"Symbol {symbol!r} not found in {file_path}")
    target_fn = getattr(module, symbol)
    raw_factory = getattr(target_fn, "__wrapped__", target_fn)
    if hasattr(raw_factory, "prim_func") and hasattr(raw_factory.prim_func, "to_payload") and not const_map:
        return compiler.root_ir(raw_factory.prim_func.to_payload())
    if hasattr(raw_factory, "to_payload") and not const_map:
        return compiler.root_ir(raw_factory.to_payload())

    sig = inspect.signature(raw_factory)
    call_kwargs = dict(const_map)
    if num_cpu_threads is not None:
        if "num_cpu_threads" in sig.parameters and "num_cpu_threads" not in call_kwargs:
            call_kwargs["num_cpu_threads"] = int(num_cpu_threads)
        elif "cpu_num_threads" in sig.parameters and "cpu_num_threads" not in call_kwargs:
            call_kwargs["cpu_num_threads"] = int(num_cpu_threads)

    if call_kwargs or any(
        p.default is inspect.Parameter.empty
        for p in sig.parameters.values()
    ):
        produced = raw_factory(**call_kwargs)
    else:
        produced = raw_factory
    if hasattr(produced, "prim_func") and hasattr(produced.prim_func, "to_payload"):
        return compiler.root_ir(produced.prim_func.to_payload())
    if hasattr(produced, "to_payload"):
        return compiler.root_ir(produced.to_payload())
    return compiler.root_ir(produced)


def _root_ir_from_binding(
    compiler: Any,
    binding: Mapping[str, Any],
    profile: TargetProfile,
) -> bytes:
    """Build Root MLIR from a catalog/candidate binding, forwarding `num_cpu_threads`."""
    return build_root_ir(
        compiler,
        source=str(binding["source"]),
        symbol=str(binding["symbol"]),
        constexprs=binding.get("constexprs"),
        num_cpu_threads=int(binding.get("num_cpu_threads", profile.threads)),
    )


def _infer_artifact_evidence(
    target_source: str,
    task_weftir: str,
    profile: TargetProfile,
) -> dict[str, Any]:
    """Derive honest ISA/extension evidence directly from emitted target code and WeftIR."""
    used_ext: list[str] = []
    matrix_in_artifact = False
    src_lower = target_source.lower()
    ir_lower = task_weftir.lower()

    if profile.architecture == "riscv64":
        if "__riscv_v" in target_source or "vsetvl" in src_lower:
            used_ext.append("rvv1.0")
        if any(tok in src_lower for tok in ("vmadot", "spacemit_ime", "ime1", "ime2")):
            ext_name = "spacemit-ime2" if "spacemit-ime2" in profile.capabilities else "spacemit-ime1"
            used_ext.append(ext_name)
            matrix_in_artifact = True
        if any(tok in src_lower for tok in ("vfwmaccbf16", "zvfbfwma", "vfncvtbf16")):
            used_ext.append("zvfbfwma")
    elif profile.architecture == "x86_64":
        if "vpdpbusd" in src_lower or "avx.vnni" in src_lower or "avx512.vnni" in src_lower:
            used_ext.append("avx-vnni")
        if "tileloadd" in src_lower or "tdpbusd" in src_lower or "amx" in src_lower:
            used_ext.append("amx")
            matrix_in_artifact = True
        if "<8 x float>" in src_lower or "<16 x float>" in src_lower or "llvm.fma" in src_lower:
            used_ext.append("avx2-fma")

    if not matrix_in_artifact and ("ime" in ir_lower or "amx" in ir_lower) and "matrix" in ir_lower:
        matrix_in_artifact = any(x.startswith(("spacemit-ime", "amx")) for x in used_ext)

    runtime_path = (
        "matrix_extension"
        if matrix_in_artifact
        else ("vector_simd" if used_ext else "scalar_or_host")
    )
    return {
        "used_extensions": sorted(set(used_ext)),
        "matrix_in_artifact": matrix_in_artifact,
        "runtime_instruction_path": runtime_path,
    }


def export_cimeas_diagnostics(
    header: Mapping[str, Any],
    payload: bytes,
    explain_report: Mapping[str, Any] | None,
    *,
    profile: TargetProfile,
    threads: int,
    library: Path | None = None,
    configuration: Mapping[str, Any] | None = None,
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract and optionally write `explain.json`, `task.weftir`, `host.c`, and `intrinsic.c`/`kernel.ll`."""
    pkg = json.loads(payload.decode("utf-8"))
    task_weftir = str(pkg.get("task.weftir") or pkg.get("task") or pkg.get("weftir") or "")
    host_c = str(pkg.get("host.c") or pkg.get("host") or pkg.get("host_c") or "")
    target_source = ""
    physical_ir = ""

    if library is not None and library.is_file():
        try:
            from compilerinfra import Compiler

            with Compiler(str(library), dict(configuration) if configuration else None) as comp:
                rt_target = comp.runtime("weft", "binding.target").Target()
                t_key = rt_target.profile(max(1, int(threads)))
                art = rt_target.materialize(pkg, t_key)
                with unpinned_compiler_subprocesses(profile, profile.cpus):
                    art._ensure_built()
                target_source = art.target_source
                physical_ir = art.physical_ir
        except Exception:
            pass

    target_ext = ".ll" if profile.architecture == "x86_64" else ".c"
    target_filename = "kernel.ll" if profile.architecture == "x86_64" else "intrinsic.c"
    saved_paths: dict[str, str] = {}

    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        if explain_report is not None:
            explain_path = artifact_dir / "explain.json"
            explain_path.write_text(json.dumps(explain_report, indent=2) + "\n", encoding="utf-8")
            saved_paths["explain"] = str(explain_path.resolve())
        if task_weftir:
            weftir_path = artifact_dir / "task.weftir"
            weftir_path.write_text(task_weftir, encoding="utf-8")
            saved_paths["task_weftir"] = str(weftir_path.resolve())
        if host_c:
            host_path = artifact_dir / "host.c"
            host_path.write_text(host_c, encoding="utf-8")
            saved_paths["host_c"] = str(host_path.resolve())
        if target_source:
            ts_path = artifact_dir / target_filename
            ts_path.write_text(target_source, encoding="utf-8")
            saved_paths["target_source"] = str(ts_path.resolve())
        if physical_ir:
            phys_name = "kernel.x86ir" if profile.architecture == "x86_64" else "kernel.riscvir"
            phys_path = artifact_dir / phys_name
            phys_path.write_text(physical_ir, encoding="utf-8")
            saved_paths["physical_ir"] = str(phys_path.resolve())
        meta_path = artifact_dir / "cimeas-header.json"
        meta_path.write_text(json.dumps(dict(header), indent=2) + "\n", encoding="utf-8")
        saved_paths["cimeas_header"] = str(meta_path.resolve())

    evidence = _infer_artifact_evidence(target_source, task_weftir, profile)
    return {
        "files": saved_paths,
        "target_source_kind": "llir" if target_ext == ".ll" else "intrinsic_c",
        "artifact_evidence": evidence,
    }


def _resolve_target_profile(target: Any) -> TargetProfile:
    try:
        return get_target_profile(str(target.name))
    except ValueError:
        catalog_name = (target.settings or {}).get("catalog")
        if catalog_name:
            return get_target_profile(str(catalog_name))
        arch = ((target.settings or {}).get("target") or {}).get("architecture", platform.machine())
        return get_target_profile("sg2044" if str(arch).startswith("riscv") else "x86-1t")


def _resolve_case_binding(
    case: Any,
    profile: TargetProfile,
    raw_options: Mapping[str, Any],
    threads: int,
) -> dict[str, Any]:
    """Resolve `{source, symbol, constexprs, arguments, num_cpu_threads, grid}` for `case`."""
    scoped_profile = replace(profile, threads=threads)
    bindings_table = raw_options.get("bindings") or {}
    case_override = dict(bindings_table.get(case.name) or {})
    merged: dict[str, Any] = {
        k: v
        for k, v in raw_options.items()
        if k not in ("bindings", "factory")
    }
    merged.update(case_override)

    # Check static catalog shape to detect custom shape overrides (e.g., SplitCase or --shape)
    cat_cases = target_catalog(profile.name)["cases"] if profile.name in (
        "sg2044",
        "sg2044-8t",
        "k1",
        "k1-4t",
        "k3-x100",
        "k3-x100-8t",
        "k3-a100",
        "k3-a100-8t",
        "v100",
        "v100-8t",
        "x86-1t",
    ) else {}
    default_cat_rec = cat_cases.get(case.name)
    shape_changed = bool(
        default_cat_rec is not None and dict(default_cat_rec["shape"]) != dict(case.shape)
    )
    has_source = bool(merged.get("source") and merged.get("symbol"))

    is_standard_module = False
    if has_source:
        mod_spec, _ = normalize_kernel_source(str(merged["source"]))
        is_standard_module = mod_spec is not None

    if not has_source or (is_standard_module and (shape_changed or threads != profile.threads)):
        synthesized = unified_binding(case.name, dict(case.shape), scoped_profile)
        if has_source and not is_standard_module:
            synthesized["source"] = merged["source"]
            synthesized["symbol"] = merged["symbol"]
        if merged.get("constexprs") and not shape_changed:
            synthesized["constexprs"] = {**synthesized["constexprs"], **dict(merged["constexprs"])}
        if merged.get("arguments"):
            synthesized["arguments"] = {**synthesized.get("arguments", {}), **dict(merged["arguments"])}
        merged = {**merged, **synthesized}

    merged.setdefault("num_cpu_threads", threads)
    merged.setdefault("grid", [1])
    return merged


class TileLangV2Adapter:
    """Native TVM-free & PyTorch-free `tilelang 2.0.0` (`compiler-infra 0.6.0`) adapter."""

    execution_mode = "v2_measured"
    producer = "tilelang"

    def __init__(self, options: Mapping[str, Any] | None = None) -> None:
        self.options = dict(options or {})

    @staticmethod
    def configure_candidate(
        case: Any,
        options: Mapping[str, Any],
        candidate: Any,
    ) -> dict[str, Any]:
        """Bind a `WeftKernel` or dictionary candidate override onto `options` for `case`."""
        result = dict(options)
        bindings = dict(result.get("bindings") or {})
        current = dict(bindings.get(case.name) or {})

        if isinstance(candidate, Mapping):
            cand_cfg = dict(candidate)
        else:
            if getattr(candidate, "artifact", ""):
                art_path = Path(candidate.artifact).expanduser().resolve()
                if art_path.suffix != ".cimeas":
                    raise ValueError(
                        "TileLangV2Adapter requires Python kernel source or a verified .cimeas artifact"
                    )
                cand_cfg = {"artifact_file": str(art_path)}
            else:
                cand_cfg = {}
                if getattr(candidate, "source", ""):
                    src = str(candidate.source)
                    cand_cfg["source"] = (
                        src if src.startswith("module:") else str(Path(src).expanduser().resolve())
                    )
                if getattr(candidate, "symbol", ""):
                    cand_cfg["symbol"] = str(candidate.symbol)
                if getattr(candidate, "options", None):
                    cand_cfg["constexprs"] = {
                        **dict(current.get("constexprs") or {}),
                        **dict(candidate.options),
                    }
                if getattr(candidate, "arguments", None):
                    cand_cfg["arguments"] = {
                        **dict(current.get("arguments") or {}),
                        **dict(candidate.arguments),
                    }

        bindings[case.name] = {**current, **cand_cfg}
        result["bindings"] = bindings
        return result

    def run(
        self,
        case: Any,
        name: str,
        target: Any,
        measurement: Any,
        *,
        output: Path | str,
        inputs: Any = None,
        save_outputs: bool = False,
    ) -> Result:
        """Compile via `importer:root_ir` + `Compiler.compile_measured` and verify against `weft_bench` oracle."""
        selected = inputs or Inputs()
        case = selected.resolve(case)

        profile = _resolve_target_profile(target)
        raw_impl_opts = {
            **self.options,
            **dict((getattr(target, "implementations", None) or {}).get(name) or {}),
        }
        target_settings = dict(getattr(target, "settings", None) or {})
        deployment = dict(target_settings.get("deployment") or {})
        remote_host = deployment.get("host")
        if (
            remote_host
            and str(remote_host).lower() not in {"", "local", "localhost", "<user>@<host>"}
            and target_settings.get("transport") != "local"
        ):
            raise ValueError(
                "Remote SSH transport is not supported in TileLangV2Adapter; execute directly "
                "on the target host under .agents/skills/riscv-weft-bench/scripts/run_locked_bench.py."
            )

        threads = int(
            raw_impl_opts.get(
                "num_cpu_threads",
                (raw_impl_opts.get("bindings") or {}).get(case.name, {}).get(
                    "num_cpu_threads",
                    target_settings.get("threads", profile.threads),
                ),
            )
        )
        if threads < 1:
            raise ValueError(f"threads must be >= 1, got {threads}")
        scoped_profile = replace(profile, threads=threads)

        root_out = validate_safe_output_path(
            scoped_profile,
            output,
            enforce=bool(raw_impl_opts.get("enforce_storage_policy", False)),
        )
        directory = root_out / case.name / name
        directory.mkdir(parents=True, exist_ok=True)

        cpus = deployment.get("cpus") or raw_impl_opts.get("cpus")
        pinned_cpus = bind_homogeneous_cpus(scoped_profile, cpus)

        os.environ["OMP_NUM_THREADS"] = str(threads)
        os.environ["OMP_DYNAMIC"] = "FALSE"

        meas_obj = (
            measurement
            if isinstance(measurement, Measurement)
            else Measurement(**dict(measurement or {}))
        )
        row = Result(case.name, name, str(target.name), dict(case.shape), case.scope, "pending")
        row.details = {
            "measurement": {
                **asdict(meas_obj),
                "protocol": "tilelang-v2-cimeas-v1",
                "min_batch_ms": MIN_TIMED_BATCH_MS,
            },
            "dtype": case.dtype,
            "phase": case.phase,
            "producer": self.producer,
            "entry": "grid" if threads > 1 else "single-instance",
            "diagnostics": str(directory.resolve()),
            "execution": {
                "cpus": list(pinned_cpus),
                "threads": threads,
                "isa": target_settings.get(
                    "target",
                    {
                        "architecture": scoped_profile.architecture,
                        "march": scoped_profile.march,
                        "abi": scoped_profile.abi,
                        "vlen_bits": scoped_profile.vlen_bits,
                    },
                ),
            },
        }
        try:
            row.details["replay"] = save_request(case, name, target, meas_obj, directory)
        except Exception:
            pass

        stage = "prepare"
        compiled_callable = None
        compiler = None
        try:
            binding = _resolve_case_binding(case, scoped_profile, raw_impl_opts, threads)
            row.details["execution"]["grid"] = binding.get("grid", [1])
            row.details["binding"] = {
                "source": binding.get("source"),
                "symbol": binding.get("symbol"),
                "constexprs": binding.get("constexprs", {}),
            }

            ggml_extra = resolve_ggml_settings(
                scoped_profile.name,
                target_settings,
                ggml_source=raw_impl_opts.get("ggml_source"),
                ggml_libs=raw_impl_opts.get("ggml_libs"),
            )
            effective_settings = {**target_settings, **ggml_extra}
            workload = configured_workload(case, effective_settings)

            stage = "compile"
            compiler, lib_path, target_opts = open_target_compiler(
                raw_impl_opts.get("library"),
                threads=threads,
                configuration=raw_impl_opts.get("compiler_configuration"),
            )
            effective_config = compiler.describe()["configuration"]

            if binding.get("artifact_file"):
                header, payload = unpack_and_verify_cimeas(
                    binding["artifact_file"],
                    library=lib_path,
                    configuration=effective_config,
                    expected_exit="weft",
                )
                explain_report = None
            else:
                root_bytes = _root_ir_from_binding(compiler, binding, scoped_profile)
                cimeas_bytes, explain_report = compiler.compile_measured(root_bytes, exit="weft")
                header, payload = unpack_cimeas(cimeas_bytes)
                if raw_impl_opts.get("save_cimeas", False):
                    cimeas_path = directory / "compiled.cimeas"
                    cimeas_path.write_bytes(cimeas_bytes)
                    row.details["cimeas_file"] = str(cimeas_path.resolve())

            save_diag = bool(raw_impl_opts.get("save_artifacts", True))
            diag_dir = (
                Path(raw_impl_opts["artifact_dir"])
                if raw_impl_opts.get("artifact_dir")
                else (directory / "artifact" if save_diag else None)
            )
            diag_info = export_cimeas_diagnostics(
                header,
                payload,
                explain_report,
                profile=scoped_profile,
                threads=threads,
                library=lib_path,
                configuration=effective_config,
                artifact_dir=diag_dir,
            )
            row.details["artifacts"] = diag_info["files"]
            row.details["artifact_evidence"] = diag_info["artifact_evidence"]
            row.details["compilation_id"] = header.get("compilation_id")
            row.details["compiler_candidate"] = header.get("compiler_candidate")
            row.details["decisions"] = header.get("decisions", [])
            row.details["target_options"] = target_opts

            compiled_callable, primary_family, structures = _compile_cimeas_callable(
                header,
                payload,
                case=case,
                profile=scoped_profile,
                threads=threads,
                work_dir=directory,
                library=lib_path,
                configuration=effective_config,
            )
            for arg_name, role_name in (binding.get("arguments") or {}).items():
                compiled_callable.aliases.setdefault(str(arg_name), str(role_name))

            row.details["primary_family"] = primary_family
            row.details["structures"] = structures

            stage = "run"
            fixture_cache_raw = raw_impl_opts.get("fixture_cache_dir")
            fixture_cache_dir = Path(fixture_cache_raw) if fixture_cache_raw else None
            eviction_bytes = int(meas_obj.eviction_bytes) if meas_obj.cache == "cold" else 0
            needs_reset_each = bool(workload.reset)

            def _session_body(
                invoke_row: Any,
                reset_oracle: Any,
                check_oracle: Any,
            ) -> dict[str, Any]:
                rid = (
                    str(compiled_callable.default_winner_row_id)
                    if compiled_callable.default_winner_row_id in compiled_callable.row_ids
                    else compiled_callable.row_ids[0]
                )
                reset_oracle()
                invoke_row(rid)
                check_oracle()

                if meas_obj.check_only:
                    return {
                        "samples_ms": [],
                        "median_ms": None,
                        "calibrated_repeat": 1,
                        "sample_repeats": [],
                        "winner_row_id": rid,
                    }

                min_floor = max(
                    MIN_TIMED_BATCH_MS,
                    float(getattr(meas_obj, "min_batch_ms", 0.0) or MIN_TIMED_BATCH_MS),
                )
                batch_cb = getattr(invoke_row, "batch", None)
                timing = sample_adaptive_batches(
                    lambda r=rid: invoke_row(r),
                    invoke_batch_fn=(
                        (lambda cnt, r=rid: batch_cb(r, cnt))
                        if callable(batch_cb) and not needs_reset_each
                        else None
                    ),
                    warmup=int(meas_obj.warmup),
                    samples=int(meas_obj.samples),
                    min_batch_ms=min_floor,
                    batch_ms=float(meas_obj.batch_ms) if meas_obj.batch_ms else None,
                    reset_fn=reset_oracle if needs_reset_each else None,
                    reset_each_call=needs_reset_each,
                )
                # Re-verify mathematical oracle after timed sampling
                reset_oracle()
                invoke_row(rid)
                check_oracle()
                return {**timing, "winner_row_id": rid}

            timing_out = _run_with_weft_bench_oracle(
                case,
                seed=int(selected.seed),
                profile=scoped_profile,
                target_settings=effective_settings,
                compiled=compiled_callable,
                work_dir=directory,
                session_body=_session_body,
                inputs_obj=selected,
                binding_options=binding,
                fixture_cache_dir=fixture_cache_dir,
                save_outputs=save_outputs,
                eviction_bytes=eviction_bytes,
            )

            row.correctness = workload.correctness
            row.details["winner_row_id"] = timing_out["winner_row_id"]
            row.details["calibrated_repeat"] = timing_out["calibrated_repeat"]
            row.details["sample_repeats"] = timing_out["sample_repeats"]
            if save_outputs and (directory / "Y.bin").is_file():
                row.details["outputs"] = {"Y": str((directory / "Y.bin").resolve())}

            if meas_obj.check_only:
                row.status = "checked"
                row.samples_ms = []
                row.median_ms = None
            else:
                row.status = "ok"
                row.samples_ms = list(timing_out["samples_ms"])
                row.median_ms = float(timing_out["median_ms"])
        except Exception as exc:
            if isinstance(exc, NotImplementedError):
                row.status = "unsupported"
            elif "oracle check failed" in str(exc).lower() or "numeric mismatch" in str(exc).lower():
                row.status = "check_failed"
            else:
                row.status = f"{stage}_failed"
            row.error = str(exc)
            row.details["failure_stage"] = stage
            row.details["compiler_stage"] = failure_stage(row.error)
            if raw_impl_opts.get("raise_on_error", False):
                raise
        finally:
            if compiled_callable is not None:
                compiled_callable.close()
            if compiler is not None:
                compiler.close()

        return row

    def prepare(self, case: Any, target: Any, executor: Any) -> Any:
        """`weft_bench.compat` bridge so `weft_bench.api.benchmark` / `tilelang-weft-bench op` works natively."""
        if getattr(executor, "host", None):
            raise ValueError(
                "Remote SSH transport is not supported in TileLangV2Adapter; run locally on "
                "the target host under .agents/skills/riscv-weft-bench/scripts/run_locked_bench.py."
            )
        python_exe = str(self.options.get("python") or sys.executable)
        impl_name = str(
            (target.settings or {}).get("source_implementation") or "tilelang"
        )
        out_root = Path(executor.local).parent.parent.resolve()
        _, omp_env, _ = prepare_omp_shim(out_root)
        req_payload = {
            "case": asdict(case),
            "name": impl_name,
            "target": {
                "name": target.name,
                "settings": target.settings,
                "implementations": target.implementations,
            },
            "output": str(out_root),
        }
        req_path = executor.write("v2-compat-request.json", json.dumps(req_payload, indent=2))
        artifact_dir = Path(executor.local) / "artifact"
        return PreparedRun(
            argv=[python_exe, "-m", "tilelang_weft_bench.v2_adapter", "--compat-worker", req_path],
            cwd=str(executor.workspace),
            env={"PYTHONDONTWRITEBYTECODE": "1", **omp_env},
            artifacts={"weft": str(artifact_dir.resolve())},
            contract={"producer": self.producer, "entry": "v2-measured"},
        )


def _run_compat_worker(request_file: str) -> int:
    req = json.loads(Path(request_file).read_text(encoding="utf-8"))
    case = Case.from_dict(req["case"])
    target_doc = req["target"]
    target = Target(
        target_doc["name"],
        target_doc.get("settings", {}),
        target_doc.get("implementations", {}),
    )
    warmup = int(os.environ.get("WB_WARMUP", "3"))
    samples = int(os.environ.get("WB_SAMPLES", "5"))
    batch_ms = float(os.environ.get("WB_BATCH_MS", "10"))
    check_only = os.environ.get("WB_CHECK_ONLY", "0") != "0"
    cache = os.environ.get("WB_CACHE", "reuse")
    meas = Measurement(
        warmup=warmup,
        samples=samples,
        batch_ms=batch_ms,
        cache=cache,
        check_only=check_only,
    )
    adapter = TileLangV2Adapter(target.implementations.get(req["name"]))
    res = adapter.run(case, req["name"], target, meas, output=req["output"])
    if res.status not in ("ok", "checked"):
        sys.stderr.write(f"{res.status}: {res.error}\n")
        return 1
    wb_record = {
        "implementation": req["name"],
        "status": res.status,
        "correctness": res.correctness,
        "samples_ms": res.samples_ms if res.samples_ms else [1e-3],
        "median_ms": res.median_ms,
    }
    print("WB_RESULT " + json.dumps(wb_record))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 2 and args[0] == "--compat-worker":
        return _run_compat_worker(args[1])
    raise SystemExit("Usage: python -m tilelang_weft_bench.v2_adapter --compat-worker <request.json>")


if __name__ == "__main__":
    raise SystemExit(main())
