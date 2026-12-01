"""CompilerInfra 0.6.0 local-on-target measurement adapter for TileLang-Weft 2.0."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, replace
import ctypes
import hashlib
import json
import math
from numbers import Real
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence
from uuid import uuid4

from compilerinfra.measured import unpack as unpack_cimeas
from compilerinfra.performance import accuracy, measurement_rows

from .catalogs.profiles import (
    SINGLE_THREAD_TARGETS,
    TargetProfile,
    get_target_profile,
    normalize_target_name,
    unified_binding,
)
from .splits import ALL_SPLIT_CASES, get_split_case, resolve_split

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

MIN_TIMED_BATCH_MS = 0.05  # 50 us minimum batch to prevent coarse RISC-V rdtime 0.0 ms quantization
MAX_ADAPTIVE_REPEAT = 1_000_000
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_GENERIC_BATCH_HELPER_CACHE: dict[str, ctypes.CDLL] = {}
_TYPED_BATCH_HELPER_CACHE: dict[str, ctypes.CDLL] = {}

_C_SCALAR_TYPE_BY_DTYPE: dict[str, str] = {
    "f32": "float",
    "f64": "double",
    "i1": "bool",
    "u1": "bool",
    "i8": "int8_t",
    "u8": "uint8_t",
    "i16": "int16_t",
    "u16": "uint16_t",
    "i32": "int32_t",
    "u32": "uint32_t",
    "i64": "int64_t",
    "u64": "uint64_t",
    "index": "size_t",
}

_CTYPE_BY_DTYPE: dict[str, Any] = {
    "f32": ctypes.c_float,
    "f64": ctypes.c_double,
    "i1": ctypes.c_bool,
    "u1": ctypes.c_bool,
    "i8": ctypes.c_int8,
    "u8": ctypes.c_uint8,
    "i16": ctypes.c_int16,
    "u16": ctypes.c_uint16,
    "i32": ctypes.c_int32,
    "u32": ctypes.c_uint32,
    "i64": ctypes.c_int64,
    "u64": ctypes.c_uint64,
    "index": ctypes.c_size_t,
}


def _is_positive_finite_number(value: Any) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _validate_samples_ms(samples_ms: Iterable[Any]) -> list[float]:
    if isinstance(samples_ms, (str, bytes, bytearray, Mapping)):
        raise ValueError("samples_ms must be a sequence of positive finite numbers")
    try:
        raw_list = list(samples_ms)
    except TypeError as exc:
        raise ValueError("samples_ms must be an iterable of positive finite numbers") from exc
    if not raw_list or not all(_is_positive_finite_number(x) for x in raw_list):
        raise ValueError(
            f"samples_ms must be a non-empty sequence of positive finite numbers, got {raw_list!r}"
        )
    return [float(x) for x in raw_list]


def _fallback_timed_receipt(
    protocol: Mapping[str, Any] | str,
    runtime_identity: Mapping[str, Any],
    samples_ms: Iterable[Any],
    *,
    execution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a measurement receipt compatible with compilerinfra.performance.measurement_rows."""
    normalized_samples = _validate_samples_ms(samples_ms)
    if isinstance(protocol, str):
        # Legacy 4-argument call: timed_receipt(invocation_id, selection, samples_ms, execution=...)
        if not isinstance(runtime_identity, Mapping):
            raise TypeError("selection must be a mapping")
        ident_raw = runtime_identity.get("runtime_identity", runtime_identity)
        if not isinstance(ident_raw, Mapping):
            raise TypeError("selection['runtime_identity'] must be a mapping")
        proto_dict = dict(execution) if isinstance(execution, Mapping) else {}
        proto_dict.setdefault("sample_count", len(normalized_samples))
        if "cpus" in proto_dict and "pinned_cpus" not in proto_dict:
            proto_dict["pinned_cpus"] = list(proto_dict["cpus"])
        out = {
            "invocation_id": protocol,
            "protocol": proto_dict,
            "execution": dict(proto_dict),
            "runtime_identity": dict(ident_raw),
            "samples_ms": normalized_samples,
            "median_ms": float(statistics.median(normalized_samples)),
        }
        if "artifact_sha256" in runtime_identity:
            out["artifact_sha256"] = runtime_identity["artifact_sha256"]
        return out

    if not isinstance(protocol, Mapping):
        raise TypeError("timed_receipt protocol must be a mapping")
    if not isinstance(runtime_identity, Mapping):
        raise TypeError("timed_receipt runtime_identity must be a mapping")
    proto_out = dict(protocol)
    if "cpus" in proto_out and "pinned_cpus" not in proto_out:
        proto_out["pinned_cpus"] = list(proto_out["cpus"])
    return {
        "protocol": proto_out,
        "runtime_identity": dict(runtime_identity),
        "samples_ms": normalized_samples,
        "median_ms": float(statistics.median(normalized_samples)),
    }


def _fallback_check_protocol(
    protocol: Mapping[str, Any],
    receipt: Mapping[str, Any],
) -> dict[str, Any]:
    """Check device, pinned_cpus, threads, warmup, explicit protocol keys, and positive finite samples_ms."""
    if not isinstance(protocol, Mapping) or not isinstance(receipt, Mapping):
        return {
            "comparable": False,
            "status": "incomparable",
            "mismatches": [
                {
                    "field": "protocol",
                    "expected": "non-empty protocol and receipt mappings",
                    "actual": None if protocol is None else type(protocol).__name__,
                }
            ],
        }
    active = {str(k): v for k, v in protocol.items() if v is not None}
    if not active:
        return {
            "comparable": False,
            "status": "incomparable",
            "mismatches": [
                {
                    "field": "protocol",
                    "expected": "at least one explicit protocol constraint",
                    "actual": dict(protocol),
                }
            ],
        }

    mismatches: list[dict[str, Any]] = []
    raw_samples = receipt.get("samples_ms")
    if (
        not isinstance(raw_samples, (list, tuple))
        or not raw_samples
        or not all(_is_positive_finite_number(x) for x in raw_samples)
    ):
        mismatches.append(
            {
                "field": "samples_ms",
                "expected": "non-empty sequence of positive finite numbers",
                "actual": raw_samples,
            }
        )

    rec_proto = receipt.get("protocol") if isinstance(receipt.get("protocol"), Mapping) else {}
    rec_exec = receipt.get("execution") if isinstance(receipt.get("execution"), Mapping) else {}
    rec_ident = (
        receipt.get("runtime_identity")
        if isinstance(receipt.get("runtime_identity"), Mapping)
        else {}
    )
    if not rec_proto and not rec_exec and not rec_ident:
        mismatches.append(
            {
                "field": "receipt",
                "expected": "protocol, execution, or runtime_identity metadata",
                "actual": None,
            }
        )

    def _lookup_actual(field_name: str) -> tuple[bool, Any]:
        for src in (rec_proto, rec_exec, rec_ident, receipt):
            if field_name in src:
                return True, src[field_name]
        if field_name == "pinned_cpus":
            for src in (rec_proto, rec_exec):
                if "cpus" in src:
                    return True, src["cpus"]
        elif field_name == "cpus":
            for src in (rec_proto, rec_exec):
                if "pinned_cpus" in src:
                    return True, src["pinned_cpus"]
        elif field_name == "sample_count" and isinstance(raw_samples, (list, tuple)):
            return True, len(raw_samples)
        return False, None

    checked_fields = list(
        dict.fromkeys([
            *(k for k in ("device", "pinned_cpus", "threads", "warmup") if k in active),
            *active.keys(),
        ])
    )
    for key in checked_fields:
        expected = active[key]
        found, actual = _lookup_actual(key)
        if key in ("pinned_cpus", "cpus") and isinstance(expected, (list, tuple)):
            expected_norm: Any = list(expected)
            actual_norm: Any = list(actual) if isinstance(actual, (list, tuple)) else actual
        else:
            expected_norm = expected
            actual_norm = actual
        if not found or actual_norm != expected_norm:
            mismatches.append(
                {
                    "field": key,
                    "expected": expected,
                    "actual": actual,
                }
            )

    return {
        "comparable": not mismatches,
        "status": "comparable" if not mismatches else "incomparable",
        "mismatches": mismatches,
    }


try:
    from compilerinfra.performance import check_protocol, timed_receipt  # type: ignore[attr-defined]

    _HAS_NATIVE_TIMED_RECEIPT = True
except ImportError:
    timed_receipt = _fallback_timed_receipt
    check_protocol = _fallback_check_protocol
    _HAS_NATIVE_TIMED_RECEIPT = False


def pack_cimeas(header: Mapping[str, Any], payload: bytes) -> bytes:
    """Pack a CIMEAS1 self-identifying artifact matching CompilerInfra ProductABI.cpp."""
    body_header = dict(header)
    body_header["artifact_sha256"] = hashlib.sha256(payload).hexdigest()
    encoded_header = json.dumps(body_header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return b"CIMEAS1\n" + str(len(encoded_header)).encode("ascii") + b"\n" + encoded_header + payload


def resolve_clean_compiler(
    *,
    cxx: bool = False,
    search_path: str | None = None,
    prefer_bundled: bool = False,
) -> tuple[list[str], list[str]]:
    """Resolve a C/C++ compiler driver skipping ccache symlinks, with weft_core clang/libomp fallback."""
    omp_ldflags: list[str] = []
    bundled_clang: Path | None = None
    try:
        import weft_core

        weft_root = Path(weft_core.__file__).resolve().parent
        clang_candidate = weft_root / "bin" / "clang"
        if clang_candidate.is_file() and os.access(clang_candidate, os.X_OK):
            bundled_clang = clang_candidate
        omp_dir = weft_root / "lib"
        if (omp_dir / "libomp.so").is_file():
            omp_ldflags = [f"-L{omp_dir}", f"-Wl,-rpath,{omp_dir}"]
    except ImportError:
        pass

    def bundled_driver() -> tuple[list[str], list[str]] | None:
        if bundled_clang is None:
            return None
        if cxx:
            return [str(bundled_clang), "--driver-mode=g++"], [*omp_ldflags, "-lstdc++"]
        return [str(bundled_clang)], list(omp_ldflags)

    if prefer_bundled:
        bundled = bundled_driver()
        if bundled is not None:
            return bundled

    raw_path = search_path if search_path is not None else os.environ.get("PATH", "")
    names = ("clang++", "g++", "c++", "clang") if cxx else ("clang", "gcc", "cc")
    for directory in raw_path.split(os.pathsep):
        if not directory:
            continue
        dir_path = Path(directory)
        if any("ccache" in part.lower() for part in dir_path.parts):
            continue
        for name in names:
            candidate = dir_path / name
            if not (candidate.exists() and os.access(candidate, os.X_OK)):
                continue
            try:
                resolved = candidate.resolve(strict=True)
            except OSError:
                continue
            if "ccache" in resolved.name.lower() or any(
                "ccache" in part.lower() for part in resolved.parts
            ):
                continue
            cmd = [str(candidate)]
            if cxx and "clang" in resolved.name.lower() and "++" not in candidate.name:
                cmd.append("--driver-mode=g++")
            return cmd, list(omp_ldflags)

    bundled = bundled_driver()
    if bundled is not None:
        return bundled
    raise FileNotFoundError(
        f"No non-ccache {'C++' if cxx else 'C'} compiler found in PATH or weft_core/bin/clang"
    )


def validate_local_execution(
    request: Mapping[str, Any],
    workload: Mapping[str, Any],
) -> dict[str, Any]:
    """Reject remote SSH transport; require local-on-target execution under run_locked_bench.py."""
    env_spec = workload.get("environment")
    env_dict: dict[str, Any] = {}
    if isinstance(env_spec, Mapping):
        env_dict = dict(env_spec)
    elif isinstance(env_spec, (str, Path)) and Path(env_spec).is_file():
        loaded = json.loads(Path(env_spec).read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            env_dict = loaded

    transport = (
        workload.get("transport")
        or request.get("transport")
        or env_dict.get("transport")
    )
    deployment = workload.get("deployment") or env_dict.get("deployment") or {}
    remote_host = deployment.get("host") if isinstance(deployment, Mapping) else None
    if transport == "ssh" or (
        remote_host
        and str(remote_host).lower() not in {"", "local", "localhost"}
        and transport != "local"
    ):
        raise ValueError(
            "Remote SSH transport is not supported in tilelang_weft_bench.compilerinfra_adapter:measure; "
            "open and measure the installed candidate directly on the target host under "
            ".agents/skills/riscv-weft-bench/scripts/run_locked_bench.py."
        )
    return env_dict


def validate_safe_output_path(
    profile: TargetProfile | str,
    output_dir: Path | str,
    *,
    host_arch: str | None = None,
    enforce: bool = False,
    extra_paths: tuple[Path | str, ...] = (),
) -> Path:
    """Enforce /data on k1 and /mnt/data2 on v100 so root/home filesystems never fill."""
    spec = get_target_profile(profile) if isinstance(profile, str) else profile
    resolved_out = Path(output_dir).expanduser().resolve()
    active_arch = host_arch or platform.machine()

    if spec.required_storage_prefix and (enforce or active_arch == "riscv64"):
        required_root = Path(spec.required_storage_prefix).resolve()
        for raw_path in (resolved_out, *(Path(p).expanduser().resolve() for p in extra_paths)):
            if raw_path != required_root and required_root not in raw_path.parents:
                raise ValueError(
                    f"Target profile {spec.name!r} requires output and worker paths under "
                    f"{spec.required_storage_prefix!r}; got {str(raw_path)!r}"
                )
    return resolved_out


def bind_homogeneous_cpus(
    profile: TargetProfile | str,
    cpus: list[int] | tuple[int, ...] | None = None,
    *,
    bind_fn: Callable[[list[int]], Any] | None = None,
    ai_thread_path: Path = Path("/proc/set_ai_thread"),
    host_arch: str | None = None,
) -> list[int]:
    """Validate homogeneous core IDs, register /proc/set_ai_thread on k3-a100, and pin affinity."""
    spec = get_target_profile(profile) if isinstance(profile, str) else profile
    selected = list(spec.cpus if cpus is None else cpus)
    if not selected or any(type(c) is not int or c < 0 for c in selected):
        raise ValueError(f"CPU affinity requires non-negative integer core IDs, got {cpus!r}")
    if len(set(selected)) != len(selected):
        raise ValueError(f"CPU affinity list contains duplicate core IDs: {selected}")

    allowed = set(spec.allowed_cpus)
    disallowed = sorted(set(selected) - allowed)
    if disallowed:
        raise ValueError(
            f"Target profile {spec.name!r} requires homogeneous cores within "
            f"{list(spec.allowed_cpus)}; disallowed core(s): {disallowed}"
        )

    ordered = sorted(selected)
    active_arch = host_arch or platform.machine()

    # Mandatory K3-A100 rule: write PID to /proc/set_ai_thread BEFORE sched_setaffinity.
    if spec.requires_ai_thread and ai_thread_path.exists():
        ai_thread_path.write_text(str(os.getpid()), encoding="utf-8")

    if bind_fn is not None:
        bind_fn(ordered)
    elif active_arch == spec.architecture:
        from weft_core.cpu import bind_cpus

        bind_cpus(ordered)
    return ordered


def parse_online_cpus(online_path: Path = Path("/sys/devices/system/cpu/online")) -> list[int]:
    """Parse `/sys/devices/system/cpu/online` range syntax (e.g. '0-7', '0-3,8-15') into sorted core IDs."""
    try:
        raw = Path(online_path).read_text(encoding="utf-8").strip()
    except OSError:
        raw = ""
    cpus: set[int] = set()
    if raw:
        for part in raw.split(","):
            token = part.strip()
            if not token:
                continue
            if "-" in token:
                lo_s, hi_s = token.split("-", 1)
                lo, hi = int(lo_s), int(hi_s)
                if hi >= lo >= 0:
                    cpus.update(range(lo, hi + 1))
            else:
                val = int(token)
                if val >= 0:
                    cpus.add(val)
    if cpus:
        return sorted(cpus)
    try:
        return sorted(os.sched_getaffinity(0))
    except OSError:
        return [0]


@contextmanager
def unpinned_build_affinity(
    restore_profile: TargetProfile | str | None = None,
    restore_cpus: list[int] | tuple[int, ...] | None = None,
    *,
    online_path: Path = Path("/sys/devices/system/cpu/online"),
    setaffinity_fn: Callable[[int, set[int]], None] | None = None,
    getaffinity_fn: Callable[[int], set[int]] | None = None,
) -> Iterator[list[int]]:
    """Temporarily expand CPU affinity to all online host cores during C/C++ builds, always restoring homogeneous pinning."""
    get_aff = getaffinity_fn or os.sched_getaffinity
    set_aff = setaffinity_fn or os.sched_setaffinity
    previous_cpus = sorted(get_aff(0))
    online_cpus = parse_online_cpus(online_path) or previous_cpus
    spec = (
        get_target_profile(restore_profile)
        if isinstance(restore_profile, str)
        else restore_profile
    )
    active_build_cpus = list(online_cpus)
    try:
        try:
            set_aff(0, set(online_cpus))
        except OSError:
            applied = False
            if spec is not None and spec.allowed_cpus:
                allowed_online = sorted(set(spec.allowed_cpus) & set(online_cpus)) or sorted(
                    spec.allowed_cpus
                )
                try:
                    set_aff(0, set(allowed_online))
                    active_build_cpus = allowed_online
                    applied = True
                except OSError:
                    pass
            if not applied:
                low_cluster = sorted(c for c in online_cpus if c < 8)
                if low_cluster:
                    try:
                        set_aff(0, set(low_cluster))
                        active_build_cpus = low_cluster
                        applied = True
                    except OSError:
                        pass
            if not applied:
                active_build_cpus = previous_cpus
        yield active_build_cpus
    finally:
        if restore_profile is not None and setaffinity_fn is None:
            bind_homogeneous_cpus(restore_profile, restore_cpus)
        else:
            fallback_restore = (
                restore_cpus
                if restore_cpus is not None
                else (spec.cpus if spec is not None else previous_cpus)
            )
            set_aff(0, set(fallback_restore))


@contextmanager
def unpinned_compiler_subprocesses(
    restore_profile: TargetProfile | str,
    restore_cpus: list[int] | tuple[int, ...] | None = None,
) -> Iterator[None]:
    """Keep active affinity pinned during scope discovery while unpinning C/C++ compiler subprocesses."""
    orig_run = subprocess.run
    compiler_prefixes = ("clang", "gcc", "g++", "cc", "c++")

    def _wrapped_run(*popenargs: Any, **kwargs: Any) -> Any:
        cmd = popenargs[0] if popenargs else kwargs.get("args")
        is_compiler = False
        if isinstance(cmd, (list, tuple)) and cmd:
            exe_name = Path(str(cmd[0])).name.lower()
            is_compiler = exe_name.startswith(compiler_prefixes)
        if is_compiler:
            with unpinned_build_affinity(restore_profile, restore_cpus):
                return orig_run(*popenargs, **kwargs)
        return orig_run(*popenargs, **kwargs)

    subprocess.run = _wrapped_run  # type: ignore[assignment]
    try:
        yield
    finally:
        subprocess.run = orig_run  # type: ignore[assignment]


def find_weft_libomp() -> Path | None:
    """Locate bundled `weft_core/lib/libomp.so` if installed."""
    try:
        import weft_core

        candidate = Path(weft_core.__file__).resolve().parent / "lib" / "libomp.so"
        if candidate.is_file():
            return candidate
    except ImportError:
        pass
    return None


def prepare_omp_shim(
    work_root: Path | str,
    *,
    libomp_path: Path | str | None = None,
    base_env: Mapping[str, str] | None = None,
) -> tuple[Path | None, dict[str, str], list[str]]:
    """Create `<work_root>/.omp_shim/{libomp.so.5,libomp.so} -> weft_core/lib/libomp.so` to prevent duplicate OpenMP init."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    src_env = os.environ if base_env is None else base_env
    resolved_omp = (
        Path(libomp_path).expanduser().resolve()
        if libomp_path is not None
        else find_weft_libomp()
    )
    env_out: dict[str, str] = {"KMP_DUPLICATE_LIB_OK": "TRUE"}
    if resolved_omp is None or not resolved_omp.is_file():
        if src_env.get("LD_LIBRARY_PATH"):
            env_out["LD_LIBRARY_PATH"] = str(src_env["LD_LIBRARY_PATH"])
        return None, env_out, []

    shim_dir = Path(work_root).expanduser().resolve() / ".omp_shim"
    shim_dir.mkdir(parents=True, exist_ok=True)
    for link_name in ("libomp.so.5", "libomp.so"):
        link_path = shim_dir / link_name
        try:
            if link_path.is_symlink() and link_path.resolve() == resolved_omp:
                continue
            tmp_link = shim_dir / f".{link_name}.{os.getpid()}.tmp"
            if tmp_link.exists() or tmp_link.is_symlink():
                tmp_link.unlink()
            tmp_link.symlink_to(resolved_omp)
            tmp_link.replace(link_path)
        except OSError:
            pass

    existing_parts = [
        p for p in str(src_env.get("LD_LIBRARY_PATH", "")).split(os.pathsep) if p
    ]
    merged_parts: list[str] = []
    for entry in (str(shim_dir), str(resolved_omp.parent), *existing_parts):
        if entry and entry not in merged_parts:
            merged_parts.append(entry)
    env_out["LD_LIBRARY_PATH"] = os.pathsep.join(merged_parts)
    ldflags = [f"-L{shim_dir}", f"-Wl,-rpath,{shim_dir}"]
    return shim_dir, env_out, ldflags


def _strip_local_version(ver: Any) -> Any:
    if isinstance(ver, str) and "+" in ver:
        return ver.split("+", 1)[0]
    return ver


def _normalize_fingerprint_for_compare(fp: Any) -> Any:
    if not isinstance(fp, Mapping):
        return fp
    normalized: dict[str, Any] = {}
    for k, v in fp.items():
        if k == "version":
            normalized[k] = _strip_local_version(v)
        elif k == "product" and isinstance(v, Mapping):
            prod_copy = dict(v)
            if "version" in prod_copy:
                prod_copy["version"] = _strip_local_version(prod_copy["version"])
            normalized[k] = prod_copy
        elif isinstance(v, Mapping):
            normalized[k] = dict(v)
        else:
            normalized[k] = v
    return normalized


def unpack_and_verify_cimeas(
    artifact_file: Path | str,
    *,
    library: Path | str | None = None,
    configuration: Mapping[str, Any] | None = None,
    expected_exit: str | None = None,
    expected_root_sha256: str | None = None,
    compiler_factory: Callable[..., Any] | None = None,
) -> tuple[dict[str, Any], bytes]:
    """Unpack a CIMEAS1 or package_emitted artifact and verify digest, exit, and optional metadata."""
    contents = Path(artifact_file).read_bytes()
    header, payload = unpack_cimeas(contents)

    required_keys = {
        "compilation_id",
        "package_sha256",
        "exit",
    }
    missing = sorted(required_keys - header.keys())
    if missing:
        raise ValueError(f"measured artifact header missing required keys: {missing}")

    if not isinstance(header["compilation_id"], str) or not header["compilation_id"]:
        raise ValueError("measured artifact header has empty compilation_id")

    pkg_sha = header.get("package_sha256")
    if not isinstance(pkg_sha, str) or not _HEX64_RE.fullmatch(pkg_sha):
        raise ValueError(f"invalid package_sha256 in measured artifact header: {pkg_sha!r}")

    art_sha = header.get("artifact_sha256")
    if art_sha not in (None, ""):
        if not isinstance(art_sha, str) or not _HEX64_RE.fullmatch(art_sha):
            raise ValueError(f"invalid artifact_sha256 in measured artifact header: {art_sha!r}")
    else:
        header["artifact_sha256"] = hashlib.sha256(payload).hexdigest()

    root_sha = header.get("root_sha256")
    if root_sha not in (None, ""):
        if not isinstance(root_sha, str) or not _HEX64_RE.fullmatch(root_sha):
            raise ValueError(f"invalid root_sha256 in measured artifact header: {root_sha!r}")
    else:
        header.setdefault("root_sha256", "")

    if not isinstance(header["exit"], str) or not header["exit"]:
        raise ValueError("measured artifact header has empty exit")
    if expected_exit is not None and header["exit"] != expected_exit:
        raise ValueError(
            f"measured artifact exit {header['exit']!r} differs from expected {expected_exit!r}"
        )
    if expected_root_sha256 is not None and header.get("root_sha256") != expected_root_sha256:
        raise ValueError(
            f"measured artifact root_sha256 {header.get('root_sha256')!r} differs from "
            f"expected {expected_root_sha256!r}"
        )

    if "compiler_candidate" in header and header["compiler_candidate"] is not None:
        if not isinstance(header["compiler_candidate"], str):
            raise ValueError("measured artifact header compiler_candidate must be a string")
    else:
        header["compiler_candidate"] = ""

    if "decisions" in header and header["decisions"] is not None:
        if not isinstance(header["decisions"], list):
            raise ValueError("measured artifact header decisions must be a JSON list")
    else:
        header["decisions"] = []

    if "numerical_permissions" in header and header["numerical_permissions"] is not None:
        if not isinstance(header["numerical_permissions"], dict):
            raise ValueError(
                "measured artifact header numerical_permissions must be a JSON object"
            )

    if "provenance" in header and header["provenance"] is not None:
        if not isinstance(header["provenance"], dict):
            raise ValueError("measured artifact header provenance must be a JSON object")

    has_header_config = "configuration" in header and header["configuration"] is not None
    if has_header_config and not isinstance(header["configuration"], dict):
        raise ValueError("measured artifact header configuration must be a JSON object")

    has_header_fp = "fingerprint" in header and header["fingerprint"] is not None
    if has_header_fp and not isinstance(header["fingerprint"], dict):
        raise ValueError("measured artifact header fingerprint must be a JSON object")

    if library is not None:
        if compiler_factory is None:
            from compilerinfra import Compiler as compiler_factory
        with compiler_factory(library, configuration) as compiler:
            desc = compiler.describe()
        if header["exit"] not in desc.get("exits", {}):
            raise ValueError(
                f"measured artifact exit {header['exit']!r} is not present in installed compiler library"
            )
        desc_fp = desc.get("fingerprint")
        if (
            has_header_fp
            and header["fingerprint"]
            and isinstance(desc_fp, Mapping)
            and desc_fp
            and _normalize_fingerprint_for_compare(header["fingerprint"])
            != _normalize_fingerprint_for_compare(desc_fp)
        ):
            raise ValueError(
                "measured artifact fingerprint differs from installed compiler library"
            )
        if has_header_config and header["configuration"] != desc.get("configuration"):
            raise ValueError(
                "measured artifact effective configuration differs from compiler candidate"
            )
        if not has_header_config and isinstance(desc.get("configuration"), Mapping):
            header["configuration"] = dict(desc["configuration"])
    elif configuration is not None:
        if has_header_config and dict(configuration) != header["configuration"]:
            raise ValueError(
                "measured artifact configuration differs from requested candidate configuration"
            )
        if not has_header_config:
            header["configuration"] = dict(configuration)

    return header, payload


def sample_adaptive_batches(
    invoke_fn: Callable[[], None],
    *,
    invoke_batch_fn: Callable[[int], None] | None = None,
    warmup: int = 3,
    samples: int = 5,
    min_batch_ms: float = MIN_TIMED_BATCH_MS,
    batch_ms: float | None = None,
    reset_fn: Callable[[], None] | None = None,
    reset_each_call: bool = False,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
) -> dict[str, Any]:
    """Run warmup + adaptive repeat calibration + timed sampling with >= 0.05 ms batch floor."""
    if warmup < 0 or samples < 1:
        raise ValueError(f"invalid timing counts: warmup={warmup}, samples={samples}")
    effective_floor_ms = max(MIN_TIMED_BATCH_MS, float(min_batch_ms))
    target_batch_ms = max(
        effective_floor_ms,
        float(batch_ms) if batch_ms is not None else effective_floor_ms,
    )

    def run_batch(count: int) -> float:
        if reset_each_call and reset_fn is not None:
            total_ns = 0
            for _ in range(count):
                reset_fn()
                t0 = clock_ns()
                invoke_fn()
                t1 = clock_ns()
                total_ns += max(0, t1 - t0)
            return total_ns / 1e6
        if reset_fn is not None:
            reset_fn()
        if invoke_batch_fn is not None and count > 1:
            t0 = clock_ns()
            invoke_batch_fn(count)
            t1 = clock_ns()
        elif count == 1:
            t0 = clock_ns()
            invoke_fn()
            t1 = clock_ns()
        else:
            t0 = clock_ns()
            for _ in range(count):
                invoke_fn()
            t1 = clock_ns()
        return max(0, t1 - t0) / 1e6

    for _ in range(warmup):
        if reset_fn is not None:
            reset_fn()
        invoke_fn()

    repeat = 1
    calibration_batches = 0
    while True:
        elapsed_ms = run_batch(repeat)
        calibration_batches += 1
        if elapsed_ms >= target_batch_ms or repeat >= MAX_ADAPTIVE_REPEAT:
            break
        # Handle coarse rdtime ticks where elapsed_ms == 0.0 by scaling geometrically up to 16x.
        safe_elapsed = max(elapsed_ms, 1e-4)
        factor = min(16.0, max(2.0, math.ceil(target_batch_ms / safe_elapsed)))
        repeat = min(MAX_ADAPTIVE_REPEAT, max(repeat + 1, int(math.ceil(repeat * factor))))

    samples_ms: list[float] = []
    batch_totals_ms: list[float] = []
    sample_repeats: list[int] = []

    for _ in range(samples):
        actual_repeat = repeat
        elapsed_ms = run_batch(actual_repeat)
        while elapsed_ms < effective_floor_ms and actual_repeat < MAX_ADAPTIVE_REPEAT:
            extra_factor = max(1.0, math.ceil(effective_floor_ms / max(elapsed_ms, 1e-4)) - 1.0)
            chunk = min(
                MAX_ADAPTIVE_REPEAT - actual_repeat,
                max(1, int(math.ceil(actual_repeat * extra_factor))),
            )
            elapsed_ms += run_batch(chunk)
            actual_repeat += chunk
        if elapsed_ms <= 0.0 or not math.isfinite(elapsed_ms):
            raise RuntimeError(
                f"Timer failed to observe positive elapsed duration after {actual_repeat} repeats"
            )
        samples_ms.append(elapsed_ms / actual_repeat)
        batch_totals_ms.append(elapsed_ms)
        sample_repeats.append(actual_repeat)

    return {
        "samples_ms": samples_ms,
        "median_ms": statistics.median(samples_ms),
        "calibrated_repeat": repeat,
        "sample_repeats": sample_repeats,
        "batch_totals_ms": batch_totals_ms,
        "calibration_batches": calibration_batches,
        "min_batch_ms": effective_floor_ms,
    }


def _resolve_case_and_shape(
    workload: Mapping[str, Any],
    profile: TargetProfile,
) -> tuple[Any, str, dict[str, int], int]:
    """Resolve the weft_bench Case, split name, shape dict, and random seed."""
    from weft_bench.operators import catalog as operator_catalog
    from weft_bench.operators import get as get_operator

    split_case_id = workload.get("split_case")
    if isinstance(split_case_id, str) and split_case_id:
        sc = get_split_case(split_case_id)
        op_name = sc.op
        shape = dict(workload.get("shape") or sc.shape)
        seed = int(workload.get("seed", sc.seed))
        split = resolve_split({**workload, "split": workload.get("split", sc.split)}, op=op_name, shape=shape)
    else:
        raw_op = workload.get("op") or workload.get("case")
        if not isinstance(raw_op, str) or not raw_op:
            cases_list = workload.get("cases")
            if isinstance(cases_list, (list, tuple)) and len(cases_list) == 1:
                raw_op = str(cases_list[0])
            else:
                raise ValueError("workload must specify 'op' (or 'case' / 'split_case')")
        known = operator_catalog()
        if raw_op in known:
            op_name = raw_op
        else:
            raw_shape = workload.get("shape") or {}
            phase = "decode" if isinstance(raw_shape, Mapping) and raw_shape.get("M") == 1 else "prefill"
            candidate_op = f"{raw_op}_{phase}"
            if candidate_op in known:
                op_name = candidate_op
            else:
                raise ValueError(f"unknown weft_bench operator {raw_op!r}")

        base_case = get_operator(op_name)
        default_shape = dict(base_case.shape)
        if op_name == "gemm_f32" and profile.architecture == "riscv64":
            default_shape = {"M": 128, "N": 256, "K": 256}
        shape = {**default_shape, **(workload.get("shape") or {})}
        seed = int(workload.get("seed", 410))
        split = resolve_split(workload, op=op_name, shape=shape)

    case = get_operator(op_name, shape)
    return case, split, dict(case.shape), seed


def _default_abi_for_case(case: Any, symbol: str = "ci_weft_entry") -> dict[str, Any]:
    """Construct a standard canonical argument ABI matching weft_bench's workload ports & scalars."""
    from weft_bench.workloads import parameter_defaults, ports

    declared_ports = ports(case)
    scalars = parameter_defaults(case)
    arguments: list[dict[str, Any]] = []
    c_params: list[str] = []

    c_ptr_types = {
        "f32": "float",
        "f64": "double",
        "f16": "_Float16",
        "bf16": "uint16_t",
        "i1": "bool",
        "i8": "int8_t",
        "u8": "uint8_t",
        "i16": "int16_t",
        "u16": "uint16_t",
        "i32": "int32_t",
        "u32": "uint32_t",
        "i64": "int64_t",
        "u64": "uint64_t",
    }

    whole_workload = case.family in ("vec_dot", "dequantize", "quantize")
    for port in declared_ports:
        elem_c = c_ptr_types.get(port.dtype, "uint8_t")
        access = {"input": "read", "output": "write", "inout": "readwrite"}[port.access]
        const_qual = "const " if access == "read" else ""
        c_type = f"{const_qual}{elem_c} *"
        encoding = (
            "dense." + port.dtype
            if port.dtype in c_ptr_types
            else port.dtype.upper()
        )
        arg_entry: dict[str, Any] = {
            "name": port.name,
            "kind": "view" if (port.strides or whole_workload) else "pointer",
            "c_type": c_type,
            "dtype": port.dtype if port.dtype in c_ptr_types else "u8",
            "encoding": encoding,
            "shape": list(port.shape),
            "strided": bool(port.strides),
            "access": access,
        }
        arguments.append(arg_entry)
        c_params.append(f"{c_type}{port.name}")

    for scalar_name in scalars:
        s_dtype = "i32" if scalar_name == "start" else "f32"
        s_ctype = "int32_t" if s_dtype == "i32" else "float"
        arguments.append(
            {
                "name": scalar_name,
                "kind": "scalar",
                "c_type": s_ctype,
                "dtype": s_dtype,
            }
        )
        c_params.append(f"{s_ctype} {scalar_name}")

    return {
        "symbol": symbol,
        "declaration": f"void {symbol}({', '.join(c_params)});",
        "arguments": arguments,
        "shape_parameters": [],
    }


def _extract_decisions_and_rows(
    header: Mapping[str, Any],
    payload_doc: Mapping[str, Any] | None,
    requested_family: str | None,
) -> tuple[str | None, dict[str, str], list[str], str | None]:
    """Extract structures map, primary decision family, and ordered legal row_ids."""
    decisions = header.get("decisions") or []
    structures: dict[str, str] = {}
    chosen_family: str | None = requested_family
    row_ids: list[str] = []

    for item in decisions:
        if isinstance(item, Mapping) and item.get("family") and item.get("structure"):
            fam = str(item["family"])
            structures[fam] = str(item["structure"])

    if chosen_family is not None:
        matched = [
            d for d in decisions if isinstance(d, Mapping) and d.get("family") == chosen_family
        ]
        if not matched:
            raise ValueError(
                f"requested decision family {chosen_family!r} not present in artifact decisions "
                f"{list(structures)}"
            )
        raw_rows = matched[0].get("rows") or []
        row_ids = [str(r) for r in raw_rows]
    elif decisions:
        multi = [
            d for d in decisions if isinstance(d, Mapping) and len(d.get("rows") or []) > 1
        ]
        selected_dec = multi[0] if multi else decisions[-1]
        chosen_family = str(selected_dec.get("family")) if selected_dec.get("family") else None
        row_ids = [str(r) for r in (selected_dec.get("rows") or [])]

    default_winner: str | None = None
    if payload_doc is not None:
        payload_rows = payload_doc.get("rows")
        if not row_ids and isinstance(payload_rows, list) and payload_rows:
            row_ids = [
                str(r["row_id"] if isinstance(r, Mapping) and "row_id" in r else r)
                for r in payload_rows
            ]
        elif not row_ids and isinstance(payload_rows, Mapping) and payload_rows:
            row_ids = [str(k) for k in payload_rows.keys()]
        if payload_doc.get("default_row_id") is not None:
            default_winner = str(payload_doc["default_row_id"])

    if not row_ids:
        row_ids = ["0"]

    seen: set[str] = set()
    deduped: list[str] = []
    for rid in row_ids:
        if rid not in seen:
            seen.add(rid)
            deduped.append(rid)

    return chosen_family, structures, deduped, default_winner


class CompiledCimeasCallable:
    """Loaded RTLD_LOCAL native callable compiled from a verified CIMEAS1 payload."""

    def __init__(
        self,
        *,
        abi: dict[str, Any],
        aliases: dict[str, str],
        row_ids: list[str],
        invoke_row: Callable[[list[int], str, int], None],
        invoke_batch_row: Callable[[list[int], str, int, int], None] | None = None,
        default_winner_row_id: str | None = None,
        close_fn: Callable[[], None] | None = None,
    ) -> None:
        self.abi = abi
        self.aliases = aliases
        self.row_ids = row_ids
        self._invoke_row = invoke_row
        self._invoke_batch_row = invoke_batch_row
        self.default_winner_row_id = default_winner_row_id
        self._close_fn = close_fn

    def invoke(self, addresses: list[int], row_id: str, threads: int) -> None:
        self._invoke_row(addresses, row_id, threads)

    def invoke_batch(
        self,
        addresses: list[int],
        row_id: str,
        threads: int,
        repeat_count: int,
    ) -> None:
        count = int(repeat_count)
        if count <= 0:
            return
        if self._invoke_batch_row is not None:
            self._invoke_batch_row(addresses, row_id, threads, count)
        else:
            for _ in range(count):
                self._invoke_row(addresses, row_id, threads)

    def close(self) -> None:
        if self._close_fn is not None:
            self._close_fn()


def _get_generic_c_batch_helper(
    build_dir: Path | None = None,
    profile: TargetProfile | None = None,
) -> ctypes.CDLL | None:
    """Compile and cache a tiny C11 batch-loop helper for row_dispatch and packed_args ABIs."""
    cache_key = "default"
    cached = _GENERIC_BATCH_HELPER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        cc_cmd, _ = resolve_clean_compiler(cxx=False)
    except FileNotFoundError:
        return None

    stage_dir = (
        Path(build_dir)
        if build_dir is not None
        else Path(tempfile.mkdtemp(prefix="ci_batch_helper_"))
    )
    stage_dir.mkdir(parents=True, exist_ok=True)
    so_path = stage_dir / f"libci_generic_batch_{os.getpid()}.so"
    c_path = stage_dir / f"ci_generic_batch_{os.getpid()}.c"
    c_path.write_text(
        "#include <stdint.h>\n"
        "typedef int (*ci_row_dispatch_fn)(void **, int64_t, int);\n"
        "typedef int (*ci_packed_fn)(void **);\n"
        "int ci_batch_row_dispatch(void *fn_ptr, void **args, int64_t row_idx, int threads, int64_t repeat) {\n"
        "  ci_row_dispatch_fn fn = (ci_row_dispatch_fn)fn_ptr;\n"
        "  for (int64_t i = 0; i < repeat; ++i) {\n"
        "    int rc = fn(args, row_idx, threads);\n"
        "    if (rc != 0) return rc;\n"
        "    __asm__ volatile(\"\" ::: \"memory\");\n"
        "  }\n"
        "  return 0;\n"
        "}\n"
        "int ci_batch_packed(void *fn_ptr, void **args, int64_t repeat) {\n"
        "  ci_packed_fn fn = (ci_packed_fn)fn_ptr;\n"
        "  for (int64_t i = 0; i < repeat; ++i) {\n"
        "    int rc = fn(args);\n"
        "    if (rc != 0) return rc;\n"
        "    __asm__ volatile(\"\" ::: \"memory\");\n"
        "  }\n"
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    cmd = [*cc_cmd, "-O3", "-std=gnu11", "-fPIC", "-shared", str(c_path), "-o", str(so_path)]
    with unpinned_build_affinity(profile):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    lib = ctypes.CDLL(str(so_path), mode=os.RTLD_LOCAL)
    lib.ci_batch_row_dispatch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int64,
    ]
    lib.ci_batch_row_dispatch.restype = ctypes.c_int
    lib.ci_batch_packed.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int64,
    ]
    lib.ci_batch_packed.restype = ctypes.c_int
    _GENERIC_BATCH_HELPER_CACHE[cache_key] = lib
    return lib


def _compile_typed_c_batch_helper(
    c_param_types: list[tuple[str, str]],
    *,
    build_dir: Path | None = None,
    profile: TargetProfile | None = None,
) -> Any:
    """Compile and cache a C11 zero-overhead batch loop for a typed C kernel entry signature."""
    sig_key = ",".join(f"{kind}:{ctype}" for kind, ctype in c_param_types)
    cached = _TYPED_BATCH_HELPER_CACHE.get(sig_key)
    if cached is not None:
        return cached.ci_batch_typed

    try:
        cc_cmd, _ = resolve_clean_compiler(cxx=False)
    except FileNotFoundError:
        return None

    digest = hashlib.sha256(sig_key.encode("utf-8")).hexdigest()[:16]
    stage_dir = (
        Path(build_dir)
        if build_dir is not None
        else Path(tempfile.mkdtemp(prefix="ci_typed_batch_"))
    )
    stage_dir.mkdir(parents=True, exist_ok=True)
    so_path = stage_dir / f"libci_typed_batch_{digest}_{os.getpid()}.so"
    c_path = stage_dir / f"ci_typed_batch_{digest}_{os.getpid()}.c"

    param_decl = ", ".join(ctype for _, ctype in c_param_types) if c_param_types else "void"
    unpack_lines: list[str] = []
    call_args: list[str] = []
    for idx, (kind, ctype) in enumerate(c_param_types):
        vname = f"a_{idx}"
        if kind == "ptr":
            unpack_lines.append(f"  void *{vname} = addrs[{idx}];")
        else:
            unpack_lines.append(f"  {ctype} {vname} = *(const {ctype} *)addrs[{idx}];")
        call_args.append(vname)

    c_src = (
        "#include <stdbool.h>\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        f"typedef void (*ci_typed_fn)({param_decl});\n"
        "void ci_batch_typed(void *fn_ptr, void **addrs, int64_t repeat) {\n"
        "  (void)addrs;\n"
        "  ci_typed_fn fn = (ci_typed_fn)fn_ptr;\n"
        + ("\n".join(unpack_lines) + "\n" if unpack_lines else "")
        + "  for (int64_t i = 0; i < repeat; ++i) {\n"
        + f"    fn({', '.join(call_args)});\n"
        + "    __asm__ volatile(\"\" ::: \"memory\");\n"
        + "  }\n"
        + "}\n"
    )
    c_path.write_text(c_src, encoding="utf-8")
    cmd = [*cc_cmd, "-O3", "-std=gnu11", "-fPIC", "-shared", str(c_path), "-o", str(so_path)]
    with unpinned_build_affinity(profile):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    lib = ctypes.CDLL(str(so_path), mode=os.RTLD_LOCAL)
    lib.ci_batch_typed.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int64,
    ]
    lib.ci_batch_typed.restype = None
    _TYPED_BATCH_HELPER_CACHE[sig_key] = lib
    return lib.ci_batch_typed


def _compile_cimeas_callable(
    header: Mapping[str, Any],
    payload: bytes,
    *,
    case: Any,
    profile: TargetProfile,
    threads: int,
    work_dir: Path,
    requested_family: str | None = None,
    library: str | Path | None = None,
    configuration: Mapping[str, Any] | None = None,
) -> tuple[CompiledCimeasCallable, str | None, dict[str, str]]:
    """Compile a verified CIMEAS1 payload via runtime/weft, weft_core 0.2.0, or C11 host.c."""
    build_dir = work_dir / "cimeas_build"
    build_dir.mkdir(parents=True, exist_ok=True)

    # Check if installed product library exposes a runtime('weft') measured loader hook.
    if library is not None and Path(library).is_file():
        try:
            from compilerinfra import Compiler

            with Compiler(library, configuration) as comp:
                rt_mod = comp.runtime("weft")
            loader = getattr(rt_mod, "load_measured_callable", None)
            if callable(loader):
                family, structures, row_ids, default_winner = _extract_decisions_and_rows(
                    header, None, requested_family
                )
                with unpinned_compiler_subprocesses(profile, profile.cpus):
                    loaded = loader(
                        header=header,
                        payload=payload,
                        case=case,
                        profile=profile.name,
                        threads=threads,
                        work_dir=build_dir,
                    )
                return loaded, family, structures
        except Exception:
            pass

    try:
        payload_doc = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("CIMEAS1 payload must be UTF-8 JSON for exits/weft") from exc
    if not isinstance(payload_doc, dict):
        raise ValueError("CIMEAS1 JSON payload must be an object")

    family, structures, row_ids, default_winner = _extract_decisions_and_rows(
        header, payload_doc, requested_family
    )
    aliases = dict(payload_doc.get("arguments") or {})

    # Submode A: task.weftir (+ optional host.c) compiled through weft_core 0.2.0
    weftir_text = payload_doc.get("task.weftir") or payload_doc.get("weftir")
    host_c_text = payload_doc.get("host.c") or payload_doc.get("host_c") or payload_doc.get("c_source")

    if isinstance(weftir_text, str) and weftir_text.strip():
        from weft_core import compiler as weft_compiler
        from weft_core.artifact import NativeArtifact
        from weft_core.cpu import target as weft_cpu_target
        from weft_core.launcher import single_instance_abi
        from weft_core.options import WeftOptions, X86Options
        from weft_core.target import CPUTarget
        from weft_core.toolchain import Toolchain

        if platform.machine() == profile.architecture:
            try:
                cpu_target = weft_cpu_target("native")
            except Exception:
                cpu_target = CPUTarget(
                    "weft",
                    profile.architecture,
                    profile.march,
                    profile.abi,
                    profile.vlen_bits,
                )
        else:
            cpu_target = weft_cpu_target(
                "x86-avx2"
                if profile.architecture == "x86_64"
                else (
                    profile.name.split("-")[0]
                    if profile.name.split("-")[0] in {"sg2044", "k1"}
                    else ("k3-a100" if profile.name.startswith("k3-a100") else "k3-x100")
                )
            )
        option_cls = X86Options if cpu_target.arch == "x86_64" else WeftOptions
        raw_opts = dict(payload_doc.get("weft_options") or {})
        raw_opts.setdefault("num_cpu_threads", threads)
        if cpu_target.arch == "riscv64" and raw_opts.get("matrix_extension", "auto") == "auto":
            raw_opts["matrix_extension"] = cpu_target.matrix_extension
        valid_opt_keys = set(getattr(option_cls, "__dataclass_fields__", {}).keys())
        filtered_opts = (
            {k: v for k, v in raw_opts.items() if k in valid_opt_keys}
            if valid_opt_keys
            else raw_opts
        )
        opts = option_cls(**filtered_opts)
        mod = weft_compiler.parse_module(weftir_text)
        lowered, report = weft_compiler.lower(mod, {**asdict(cpu_target), **asdict(opts)})
        emitted = weft_compiler.emit(lowered)
        report["pipeline"].extend(emitted["compilation"]["pipeline"])
        emitted_abi = emitted["kernel"] if cpu_target.arch == "x86_64" else emitted["kernels"][0]
        emitted_src = emitted["llvm_ir"] if cpu_target.arch == "x86_64" else emitted["intrinsic_c"]

        if not isinstance(host_c_text, str) or not host_c_text.strip():
            metadata_dict = {
                **asdict(opts),
                "target": cpu_target,
                "producer": "tilelang",
                "kernel_abi": emitted_abi,
                "single_instance_abi": single_instance_abi(emitted_abi),
                "compilation": report,
                "source_bindings": opts.meta,
                "source_storage": payload_doc.get("source_storage", {}),
                "source_tensors": payload_doc.get("source_tensors", {}),
                "launch_args": [
                    a["name"]
                    for a in emitted_abi["arguments"]
                    if not a["name"].startswith("__triton_")
                ],
                "num_cpu_threads": threads,
            }
            tc = Toolchain.resolve(payload_doc.get("toolchain") or {}, cpu_target)
            with unpinned_build_affinity(profile):
                so_bytes = tc.compile(emitted_src, metadata_dict, cpu_target, str(build_dir))
            native_art = NativeArtifact.create(
                so_bytes,
                SimpleNamespace(**metadata_dict),
                {
                    "weftir": weftir_text,
                    "x86ir" if cpu_target.arch == "x86_64" else "riscvir": str(lowered),
                    "llir" if cpu_target.arch == "x86_64" else "c": emitted_src,
                },
            )
            art_dir = build_dir / "native_artifact"
            art_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(native_art.library, art_dir / "kernel.so")
            native_art.write_metadata(art_dir)
            lib = ctypes.CDLL(str(art_dir / "kernel.so"), mode=os.RTLD_LOCAL)
            single_abi = metadata_dict["single_instance_abi"]
            entry_fn, entry_batch_fn = _bind_typed_ctypes_entry_with_batch(
                lib, single_abi, build_dir=build_dir, profile=profile
            )

            def invoke_weft_native(addrs: list[int], _rid: str, _nthreads: int) -> None:
                entry_fn(addrs)

            def invoke_weft_native_batch(
                addrs: list[int], _rid: str, _nthreads: int, count: int
            ) -> None:
                entry_batch_fn(addrs, count)

            return (
                CompiledCimeasCallable(
                    abi=single_abi,
                    aliases=aliases,
                    row_ids=row_ids,
                    invoke_row=invoke_weft_native,
                    invoke_batch_row=invoke_weft_native_batch,
                    default_winner_row_id=default_winner,
                ),
                family,
                structures,
            )

        # Link emitted task kernel + host.c together
        task_file = build_dir / ("task.ll" if cpu_target.arch == "x86_64" else "task.c")
        host_file = build_dir / "host.c"
        so_file = build_dir / "libprogram.so"
        task_file.write_text(emitted_src, encoding="utf-8")
        host_file.write_text(host_c_text, encoding="utf-8")
        cc_cmd, extra_ldflags = resolve_clean_compiler(cxx=False)
        _, _, shim_ldflags = prepare_omp_shim(work_dir)
        omp_flags = ["-fopenmp"] if "omp" in host_c_text else []
        cmd = [
            *cc_cmd,
            "-O3",
            "-ffp-contract=fast",
            "-fPIC",
            "-shared",
            *omp_flags,
            str(task_file),
            str(host_file),
            "-lm",
            *shim_ldflags,
            *extra_ldflags,
            "-o",
            str(so_file),
        ]
        with unpinned_build_affinity(profile):
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile task.weftir + host.c ({proc.returncode}): {proc.stderr}"
            )
        abi = dict(payload_doc.get("abi") or _default_abi_for_case(case))
        lib = ctypes.CDLL(str(so_file), mode=os.RTLD_LOCAL)
        invoker, batch_invoker = _build_library_invoker_with_batch(
            lib, abi, payload_doc, row_ids, build_dir=build_dir, profile=profile
        )
        return (
            CompiledCimeasCallable(
                abi=abi,
                aliases=aliases,
                row_ids=row_ids,
                invoke_row=invoker,
                invoke_batch_row=batch_invoker,
                default_winner_row_id=default_winner,
            ),
            family,
            structures,
        )

    # Submode B: host.c / c_source + abi
    if isinstance(host_c_text, str) and host_c_text.strip():
        host_file = build_dir / "host.c"
        so_file = build_dir / "libhost.so"
        host_file.write_text(host_c_text, encoding="utf-8")
        cc_cmd, extra_ldflags = resolve_clean_compiler(cxx=False)
        _, _, shim_ldflags = prepare_omp_shim(work_dir)
        omp_flags = ["-fopenmp"] if ("#include <omp.h>" in host_c_text or "#pragma omp" in host_c_text) else []
        cmd = [
            *cc_cmd,
            "-O3",
            "-ffp-contract=fast",
            "-std=gnu11",
            "-fPIC",
            "-shared",
            *omp_flags,
            str(host_file),
            "-lm",
            *shim_ldflags,
            *extra_ldflags,
            "-o",
            str(so_file),
        ]
        with unpinned_build_affinity(profile):
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to compile host.c ({proc.returncode}): {proc.stderr}")
        abi = dict(payload_doc.get("abi") or _default_abi_for_case(case))
        lib = ctypes.CDLL(str(so_file), mode=os.RTLD_LOCAL)
        invoker, batch_invoker = _build_library_invoker_with_batch(
            lib, abi, payload_doc, row_ids, build_dir=build_dir, profile=profile
        )
        return (
            CompiledCimeasCallable(
                abi=abi,
                aliases=aliases,
                row_ids=row_ids,
                invoke_row=invoker,
                invoke_batch_row=batch_invoker,
                default_winner_row_id=default_winner,
            ),
            family,
            structures,
        )

    raise ValueError(
        "Unsupported CIMEAS1 JSON payload: expected 'task.weftir' and/or 'host.c' with 'abi'"
    )


def _bind_typed_ctypes_entry_with_batch(
    lib: ctypes.CDLL,
    abi: Mapping[str, Any],
    symbol_override: str | None = None,
    *,
    build_dir: Path | None = None,
    profile: TargetProfile | None = None,
) -> tuple[Callable[[list[int]], None], Callable[[list[int], int], None]]:
    """Bind a typed C entry declaration (`void entry(...)`) with a pre-allocated C batch loop."""
    sym = symbol_override or str(abi["symbol"])
    fn = getattr(lib, sym)
    args_meta = list(abi["arguments"])
    argtypes: list[Any] = []
    kinds: list[tuple[str, Any]] = []
    c_param_types: list[tuple[str, str]] = []
    for arg in args_meta:
        kind = arg["kind"]
        if kind in ("pointer", "view"):
            argtypes.append(ctypes.c_void_p)
            kinds.append(("ptr", ctypes.c_void_p))
            c_param_types.append(("ptr", "void *"))
        elif kind == "scalar":
            dt = str(arg.get("dtype", "f32"))
            sc_type = _CTYPE_BY_DTYPE.get(dt, ctypes.c_float)
            argtypes.append(sc_type)
            kinds.append(("scalar", sc_type))
            c_param_types.append(("scalar", _C_SCALAR_TYPE_BY_DTYPE.get(dt, "float")))
        else:
            raise ValueError(f"Unsupported ABI argument kind {kind!r}")
    extra_count = len(abi.get("shape_parameters", ())) + sum(
        len(a.get("shape", ())) for a in args_meta if a.get("strided")
    )
    for _ in range(extra_count):
        argtypes.append(ctypes.c_size_t)
        kinds.append(("scalar", ctypes.c_size_t))
        c_param_types.append(("scalar", "size_t"))
    fn.argtypes = argtypes
    fn.restype = None

    fn_ptr_val = ctypes.cast(fn, ctypes.c_void_p).value
    c_batch_fn = _compile_typed_c_batch_helper(
        c_param_types, build_dir=build_dir, profile=profile
    )
    addr_arr_cache: dict[tuple[int, ...], Any] = {}

    def _get_addr_arr(addresses: list[int]) -> Any:
        key = tuple(addresses)
        arr = addr_arr_cache.get(key)
        if arr is None:
            n = max(1, len(addresses))
            arr = (ctypes.c_void_p * n)(*addresses) if addresses else (ctypes.c_void_p * 1)(0)
            addr_arr_cache[key] = arr
        return arr

    def call_typed(addresses: list[int]) -> None:
        c_args: list[Any] = []
        for idx, (kind, ctype) in enumerate(kinds):
            addr = addresses[idx]
            if kind == "ptr":
                c_args.append(ctypes.c_void_p(addr))
            else:
                c_args.append(ctype.from_address(addr).value)
        fn(*c_args)

    def call_typed_batch(addresses: list[int], repeat_count: int) -> None:
        if c_batch_fn is not None and fn_ptr_val:
            arr = _get_addr_arr(addresses)
            c_batch_fn(ctypes.c_void_p(fn_ptr_val), arr, ctypes.c_int64(repeat_count))
            return
        for _ in range(repeat_count):
            call_typed(addresses)

    return call_typed, call_typed_batch


def _bind_typed_ctypes_entry(
    lib: ctypes.CDLL,
    abi: Mapping[str, Any],
    symbol_override: str | None = None,
) -> Callable[[list[int]], None]:
    """Bind a typed C entry declaration (`void entry(...)`) to captured wb_fixture addresses."""
    single_fn, _ = _bind_typed_ctypes_entry_with_batch(lib, abi, symbol_override)
    return single_fn


def _build_library_invoker_with_batch(
    lib: ctypes.CDLL,
    abi: Mapping[str, Any],
    payload_doc: Mapping[str, Any],
    row_ids: list[str],
    *,
    build_dir: Path | None = None,
    profile: TargetProfile | None = None,
) -> tuple[Callable[[list[int], str, int], None], Callable[[list[int], str, int, int], None]]:
    """Support row_dispatch, packed_args, or typed C ABIs with pre-allocated C batch loops."""
    convention = payload_doc.get("calling_convention") or abi.get("calling_convention")
    row_symbols = payload_doc.get("row_symbols") or abi.get("row_symbols")
    row_index_map = {rid: idx for idx, rid in enumerate(row_ids)}

    if isinstance(row_symbols, Mapping) and row_symbols:
        per_row_pairs = {
            str(rid): _bind_typed_ctypes_entry_with_batch(
                lib, abi, str(sym), build_dir=build_dir, profile=profile
            )
            for rid, sym in row_symbols.items()
        }

        def call_by_symbol(addresses: list[int], rid: str, _threads: int) -> None:
            per_row_pairs[rid][0](addresses)

        def call_by_symbol_batch(
            addresses: list[int], rid: str, _threads: int, count: int
        ) -> None:
            per_row_pairs[rid][1](addresses, count)

        return call_by_symbol, call_by_symbol_batch

    addr_arr_cache: dict[tuple[int, ...], Any] = {}

    def _get_addr_arr(addresses: list[int]) -> Any:
        key = tuple(addresses)
        arr = addr_arr_cache.get(key)
        if arr is None:
            n = max(1, len(addresses))
            arr = (ctypes.c_void_p * n)(*addresses) if addresses else (ctypes.c_void_p * 1)(0)
            addr_arr_cache[key] = arr
        return arr

    c_helper = _get_generic_c_batch_helper(build_dir=build_dir, profile=profile)
    dispatch_sym = payload_doc.get("dispatch_symbol") or abi.get("dispatch_symbol")
    if convention == "row_dispatch" or dispatch_sym:
        sym = str(dispatch_sym or abi["symbol"])
        fn = getattr(lib, sym)
        fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int64, ctypes.c_int]
        fn.restype = ctypes.c_int
        fn_ptr_val = ctypes.cast(fn, ctypes.c_void_p).value

        def call_row_dispatch(addresses: list[int], rid: str, threads: int) -> None:
            arr = _get_addr_arr(addresses)
            r_idx = row_index_map.get(rid, 0)
            rc = fn(arr, ctypes.c_int64(r_idx), ctypes.c_int(threads))
            if rc != 0:
                raise RuntimeError(f"row_dispatch {sym!r} failed for row {rid!r} with code {rc}")

        def call_row_dispatch_batch(
            addresses: list[int], rid: str, threads: int, count: int
        ) -> None:
            arr = _get_addr_arr(addresses)
            r_idx = row_index_map.get(rid, 0)
            if c_helper is not None and fn_ptr_val:
                rc = c_helper.ci_batch_row_dispatch(
                    ctypes.c_void_p(fn_ptr_val),
                    arr,
                    ctypes.c_int64(r_idx),
                    ctypes.c_int(threads),
                    ctypes.c_int64(count),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"row_dispatch {sym!r} failed for row {rid!r} with code {rc}"
                    )
                return
            c_ridx = ctypes.c_int64(r_idx)
            c_thr = ctypes.c_int(threads)
            for _ in range(count):
                rc = fn(arr, c_ridx, c_thr)
                if rc != 0:
                    raise RuntimeError(
                        f"row_dispatch {sym!r} failed for row {rid!r} with code {rc}"
                    )

        return call_row_dispatch, call_row_dispatch_batch

    if convention == "packed_args":
        sym = str(abi["symbol"])
        fn = getattr(lib, sym)
        fn.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        fn.restype = ctypes.c_int
        fn_ptr_val = ctypes.cast(fn, ctypes.c_void_p).value

        def call_packed(addresses: list[int], _rid: str, _threads: int) -> None:
            arr = _get_addr_arr(addresses)
            rc = fn(arr)
            if rc != 0:
                raise RuntimeError(f"packed_args {sym!r} returned non-zero status {rc}")

        def call_packed_batch(
            addresses: list[int], _rid: str, _threads: int, count: int
        ) -> None:
            arr = _get_addr_arr(addresses)
            if c_helper is not None and fn_ptr_val:
                rc = c_helper.ci_batch_packed(
                    ctypes.c_void_p(fn_ptr_val),
                    arr,
                    ctypes.c_int64(count),
                )
                if rc != 0:
                    raise RuntimeError(f"packed_args {sym!r} returned non-zero status {rc}")
                return
            for _ in range(count):
                rc = fn(arr)
                if rc != 0:
                    raise RuntimeError(f"packed_args {sym!r} returned non-zero status {rc}")

        return call_packed, call_packed_batch

    typed_fn, typed_batch_fn = _bind_typed_ctypes_entry_with_batch(
        lib, abi, build_dir=build_dir, profile=profile
    )

    def call_default_typed(addresses: list[int], _rid: str, _threads: int) -> None:
        typed_fn(addresses)

    def call_default_typed_batch(
        addresses: list[int], _rid: str, _threads: int, count: int
    ) -> None:
        typed_batch_fn(addresses, count)

    return call_default_typed, call_default_typed_batch


def _build_library_invoker(
    lib: ctypes.CDLL,
    abi: Mapping[str, Any],
    payload_doc: Mapping[str, Any],
    row_ids: list[str],
) -> Callable[[list[int], str, int], None]:
    """Support row_dispatch (`int fn(void **args, int64_t row_idx, int threads)`), packed_args, or typed C ABIs."""
    single_fn, _ = _build_library_invoker_with_batch(lib, abi, payload_doc, row_ids)
    return single_fn


def _run_with_weft_bench_oracle(
    case: Any,
    *,
    seed: int,
    profile: TargetProfile,
    target_settings: Mapping[str, Any],
    compiled: CompiledCimeasCallable,
    work_dir: Path,
    session_body: Callable[[Callable[[str], None], Callable[[], None], Callable[[], None]], Any],
    inputs_obj: Any = None,
    binding_options: Mapping[str, Any] | None = None,
    fixture_cache_dir: Path | None = None,
    save_outputs: bool = False,
    eviction_bytes: int = 0,
) -> Any:
    """Compile weft_bench's unmodified C++ fixture.so and execute `session_body` inside wb_fixture_session."""
    from weft_bench.adapters.native import NATIVE, ggml_flags
    from weft_bench.adapters.persistent import persistent_inputs
    from weft_bench.core import fixture_source
    from weft_bench.inputs import Inputs, native_inputs
    from weft_bench.libraries import weft_call
    from weft_bench.types import Target
    from weft_bench.workloads import configured_workload, ports

    inputs = inputs_obj if inputs_obj is not None else Inputs(seed=seed)
    declared_ports = ports(case)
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
        **dict(target_settings),
    }
    workload = configured_workload(case, settings)

    sanitized_arguments = [
        {
            **dict(a),
            "c_type": re.sub(
                r"\b(?:restrict|__restrict|__restrict__)\b", "", str(a["c_type"])
            ).strip(),
        }
        for a in compiled.abi["arguments"]
    ]
    abi_for_fixture = {
        **compiled.abi,
        "symbol": "jit_entry",
        "arguments": sanitized_arguments,
    }
    opts_map = dict(binding_options or {})
    p_inputs = list(opts_map.get("persistent_inputs") or [])
    p_providers = dict(opts_map.get("persistent_providers") or {})
    packing = ""
    packed: dict[str, str] = {}
    extra_call_includes: tuple[str, ...] = ()
    if p_inputs:
        workload, packing, packed, packed_details = persistent_inputs(
            case, workload, abi_for_fixture, p_inputs, compiled.aliases, p_providers
        )
        if any(p.get("provider") == "ggml-model-default/AMX" for p in packed_details):
            extra_call_includes = ("projection_reference.h",)
            workload = replace(
                workload, defines=(*workload.defines, "-DWB_GGML_MODEL_WEIGHTS=1")
            )

    cxx_cmd, extra_ldflags = resolve_clean_compiler(cxx=True)
    needs_ggml = (
        case.family in ("vec_dot", "quantize", "dequantize", "projection", "ime", "amx_tile")
        or bool(extra_call_includes)
    )
    inc_flags: list[str] = []
    lib_flags: list[str] = []
    if needs_ggml:
        dummy_target = Target(profile.name, settings, {})
        inc_flags, lib_flags = ggml_flags(dummy_target)

    if fixture_cache_dir is not None and not save_outputs:
        cache_key_doc = {
            "schema": "wb-oracle-fixture-v2",
            "case": case.name,
            "shape": dict(case.shape),
            "seed": int(inputs.seed),
            "parameters": dict(getattr(inputs, "parameters", {}) or {}),
            "buffers": dict(getattr(inputs, "buffers", {}) or {}),
            "abi_arguments": sanitized_arguments,
            "shape_parameters": list(abi_for_fixture.get("shape_parameters") or ()),
            "aliases": dict(compiled.aliases),
            "persistent_inputs": p_inputs,
            "persistent_providers": p_providers,
            "defines": list(workload.defines),
            "cxx": cxx_cmd,
            "inc_flags": inc_flags,
            "lib_flags": lib_flags,
            "eviction_bytes": int(eviction_bytes),
        }
        digest = hashlib.sha256(
            json.dumps(cache_key_doc, sort_keys=True).encode("utf-8")
        ).hexdigest()[:24]
        fixture_dir = Path(fixture_cache_dir) / f"{case.name}_{digest}"
    else:
        fixture_dir = work_dir / "oracle_fixture"
    fixture_dir.mkdir(parents=True, exist_ok=True)

    call = weft_call("cimeas", case, workload, abi_for_fixture, compiled.aliases, packed or None)
    cleaned_includes = tuple(h for h in call.includes if h != "cimeas-kernel.h")
    call = replace(
        call,
        prepare=call.prepare + packing,
        includes=(*cleaned_includes, *extra_call_includes),
    )
    needs_reset_each = bool(workload.reset or call.reset)

    so_path = fixture_dir / "fixture.so"
    ready_path = fixture_dir / "ready.json"
    if not (fixture_cache_dir is not None and not save_outputs and so_path.is_file() and ready_path.is_file()):
        files = inputs.materialize(fixture_dir / "inputs", declared_ports)
        for item in files.values():
            item["remote"] = item["path"]

        cpp_code = fixture_source(
            workload,
            call,
            abi_for_fixture,
            native_inputs(inputs, files),
            save_outputs=save_outputs,
            eviction_bytes=int(eviction_bytes),
        )
        cpp_path = fixture_dir / "fixture.cpp"
        cpp_path.write_text(cpp_code, encoding="utf-8")
        tmp_so_path = fixture_dir / f"fixture.{os.getpid()}.so"
        shim_root = fixture_cache_dir.parent if fixture_cache_dir is not None else work_dir
        _, _, omp_shim_ldflags = prepare_omp_shim(shim_root)

        build_cmd = [
            *cxx_cmd,
            "-O3",
            "-ffp-contract=fast",
            "-std=c++17",
            "-Drestrict=__restrict__",
            "-shared",
            "-fPIC",
            *workload.defines,
            *inc_flags,
            f"-I{NATIVE}",
            f"-I{fixture_dir}",
            str(cpp_path),
            *omp_shim_ldflags,
            *lib_flags,
            *extra_ldflags,
            "-lm",
            "-pthread",
            "-o",
            str(tmp_so_path),
        ]
        with unpinned_build_affinity(profile):
            proc = subprocess.run(build_cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile weft_bench oracle fixture ({proc.returncode}): {proc.stderr}"
            )
        tmp_so_path.replace(so_path)
        ready_path.write_text(
            json.dumps({"case": case.name, "shape": dict(case.shape)}) + "\n",
            encoding="utf-8",
        )

    fixture = ctypes.CDLL(str(so_path))
    ptr = ctypes.c_void_p
    launch_cb_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ptr))
    session_cb_t = ctypes.CFUNCTYPE(ctypes.c_int, ptr)
    fixture.wb_fixture_session.argtypes = [session_cb_t, ctypes.c_char_p, ctypes.c_size_t]
    fixture.wb_fixture_session.restype = ctypes.c_int
    fixture.wb_fixture_invoke.argtypes = [ptr, launch_cb_t, ctypes.c_char_p, ctypes.c_size_t]
    fixture.wb_fixture_invoke.restype = ctypes.c_int
    fixture.wb_fixture_action.argtypes = [ptr, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    fixture.wb_fixture_action.restype = ctypes.c_int

    arg_Specs: list[tuple[str, Any]] = []
    for arg in abi_for_fixture["arguments"]:
        if arg["kind"] in ("pointer", "view"):
            arg_Specs.append(("ptr", ctypes.c_void_p))
        else:
            arg_Specs.append(("scalar", _CTYPE_BY_DTYPE.get(arg.get("dtype", "f32"), ctypes.c_float)))
    extra_scalars = len(abi_for_fixture.get("shape_parameters", ())) + sum(
        len(a.get("shape", ())) for a in abi_for_fixture["arguments"] if a.get("strided")
    )
    for _ in range(extra_scalars):
        arg_Specs.append(("scalar", ctypes.c_size_t))

    err_buf = ctypes.create_string_buffer(4096)
    outcome_box: dict[str, Any] = {}
    failure_box: list[BaseException] = []

    @session_cb_t
    def _session(handle: int) -> int:
        try:
            captured_calls: list[list[int]] = []
            retained_scalars: list[Any] = []

            @launch_cb_t
            def _capture(raw_addrs: Any) -> int:
                call_addrs: list[int] = []
                for i, (kind, ctype) in enumerate(arg_Specs):
                    addr = int(raw_addrs[i] or 0)
                    if kind == "scalar" and addr != 0:
                        # Scalar addresses in wb_fixture_invoke point to jit_entry stack
                        # parameters; snapshot them into session-owned ctypes storage.
                        cell = ctype(ctype.from_address(addr).value)
                        retained_scalars.append(cell)
                        call_addrs.append(ctypes.addressof(cell))
                    else:
                        call_addrs.append(addr)
                captured_calls.append(call_addrs)
                return 0

            if fixture.wb_fixture_invoke(handle, _capture, err_buf, len(err_buf)) != 0:
                raise RuntimeError(err_buf.value.decode("utf-8", errors="replace"))
            if not captured_calls:
                raise RuntimeError("weft_bench fixture produced zero invocations")

            def reset_oracle() -> None:
                if fixture.wb_fixture_action(handle, 0, err_buf, len(err_buf)) != 0:
                    raise RuntimeError(
                        f"Oracle reset failed: {err_buf.value.decode('utf-8', errors='replace')}"
                    )

            def check_oracle() -> None:
                if fixture.wb_fixture_action(handle, 1, err_buf, len(err_buf)) != 0:
                    raise ValueError(
                        f"Mathematical oracle check failed ({workload.correctness}): "
                        f"{err_buf.value.decode('utf-8', errors='replace')}"
                    )

            batch_method = getattr(compiled, "invoke_batch", None)

            def invoke_row(rid: str) -> None:
                for addr_vec in captured_calls:
                    compiled.invoke(addr_vec, rid, profile.threads)

            def invoke_batch_row(rid: str, repeat_count: int) -> None:
                count = int(repeat_count)
                if count <= 0:
                    return
                if callable(batch_method):
                    for addr_vec in captured_calls:
                        batch_method(addr_vec, rid, profile.threads, count)
                else:
                    for _ in range(count):
                        for addr_vec in captured_calls:
                            compiled.invoke(addr_vec, rid, profile.threads)

            invoke_row.batch = None if needs_reset_each else invoke_batch_row  # type: ignore[attr-defined]
            invoke_row.needs_reset_each = needs_reset_each  # type: ignore[attr-defined]

            outcome_box["value"] = session_body(invoke_row, reset_oracle, check_oracle)
            if save_outputs:
                prev_cwd = Path.cwd()
                os.chdir(work_dir)
                try:
                    if fixture.wb_fixture_action(handle, 2, err_buf, len(err_buf)) != 0:
                        raise RuntimeError(
                            f"Oracle output save failed: {err_buf.value.decode('utf-8', errors='replace')}"
                        )
                finally:
                    os.chdir(prev_cwd)
            return 0
        except BaseException as exc:
            failure_box.append(exc)
            return 1

    rc = fixture.wb_fixture_session(_session, err_buf, len(err_buf))
    if rc != 0:
        if failure_box:
            raise failure_box[0]
        raise RuntimeError(err_buf.value.decode("utf-8", errors="replace"))
    return outcome_box["value"]


def append_v3_records(
    records_path: Path | str,
    *,
    batch: str,
    split: str,
    family: str,
    receipts: list[dict[str, Any]],
    protocol: Mapping[str, Any],
    prediction: Mapping[str, Any] | None = None,
    default_prediction: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit or append version-3 compilations & measurement_rows for compilerinfra-dev model-accuracy."""
    target_path = Path(records_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.is_file():
        doc = json.loads(target_path.read_text(encoding="utf-8"))
        if doc.get("version") != 3:
            raise ValueError(f"existing records file {str(target_path)!r} is not version 3")
    else:
        doc = {"version": 3, "compilations": [], "rows": []}

    new_rows = measurement_rows(batch, split, family, receipts)

    if prediction is not None and default_prediction is not None:
        comp_entry = {
            "batch": batch,
            "family": family,
            "prediction": dict(prediction),
            "default_prediction": dict(default_prediction),
        }
        cid = prediction.get("compilation_id")
        doc["compilations"] = [
            c
            for c in doc["compilations"]
            if not (c.get("batch") == batch and c.get("prediction", {}).get("compilation_id") == cid)
        ]
        doc["compilations"].append(comp_entry)

    replaced_keys = {(r["batch"], r["candidate"], str(r["row_id"])) for r in new_rows}
    doc["rows"] = [
        r
        for r in doc["rows"]
        if (r.get("batch"), r.get("candidate"), str(r.get("row_id"))) not in replaced_keys
    ]
    doc["rows"].extend(new_rows)
    target_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def measure(request: Mapping[str, Any]) -> dict[str, Any]:
    """CompilerInfra 0.6.0 Scope.measure entry point for tilelang_weft."""
    if not isinstance(request, Mapping):
        raise TypeError("measure(request) expects a request mapping")
    workload = request.get("workload")
    if not isinstance(workload, Mapping):
        raise ValueError("request['workload'] must be a mapping")

    env_dict = validate_local_execution(request, workload)

    target_name = normalize_target_name(
        str(workload.get("target") or workload.get("profile") or env_dict.get("target") or "x86-1t")
    )
    profile = get_target_profile(target_name)
    threads = int(workload.get("threads", profile.threads))
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    profile = replace(profile, threads=threads)

    output_dir = validate_safe_output_path(
        profile,
        request["output_dir"],
        host_arch=workload.get("host_arch"),
        enforce=bool(workload.get("enforce_storage_policy", False)),
        extra_paths=(
            (workload["workspace"],)
            if isinstance(workload.get("workspace"), (str, Path))
            else ()
        ),
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    pinned_cpus = bind_homogeneous_cpus(
        profile,
        workload.get("cpus"),
        bind_fn=request.get("_bind_cpus_hook"),
        ai_thread_path=Path(workload.get("ai_thread_path", "/proc/set_ai_thread")),
        host_arch=workload.get("host_arch"),
    )

    case, split, resolved_shape, seed = _resolve_case_and_shape(workload, profile)
    shape_tag = "_".join(f"{k}{v}" for k, v in sorted(resolved_shape.items()))
    batch = str(workload.get("batch") or f"{profile.name}:{case.name}:{shape_tag}:s{seed}")

    warmup = int(workload.get("warmup", 3))
    samples = int(workload.get("samples", 5))
    min_batch_ms = max(MIN_TIMED_BATCH_MS, float(workload.get("min_batch_ms", MIN_TIMED_BATCH_MS)))
    batch_ms = workload.get("batch_ms")
    cache_mode = str(workload.get("cache", "reuse"))

    artifact_file = request.get("artifact_file") or workload.get("artifact_file")
    auto_prediction: dict[str, Any] | None = None

    # When called without artifact_file, compile_measured via installed Compiler if root_ir is supplied.
    if artifact_file is None and request.get("library") and (
        workload.get("root_ir") is not None or workload.get("root_ir_file") is not None
    ):
        from compilerinfra import Compiler

        root_bytes = (
            Path(workload["root_ir_file"]).read_bytes()
            if workload.get("root_ir_file")
            else (
                workload["root_ir"]
                if isinstance(workload["root_ir"], bytes)
                else str(workload["root_ir"]).encode("utf-8")
            )
        )
        with Compiler(request["library"], request.get("configuration")) as comp:
            pkg_bytes, auto_prediction = comp.compile_measured(
                root_bytes, exit=str(workload.get("exit", "weft"))
            )
        generated_cimeas = output_dir / "compiled.cimeas"
        generated_cimeas.write_bytes(pkg_bytes)
        artifact_file = str(generated_cimeas)

    if artifact_file is None:
        raise ValueError(
            "measure(request) requires 'artifact_file' (*.cimeas from compilation_id) "
            "or 'root_ir'/'root_ir_file' with an installed 'library'"
        )

    verify_library = request.get("library") if workload.get("verify_library", True) else None
    if verify_library is not None and not Path(verify_library).is_file():
        raise FileNotFoundError(f"Compiler library not found: {verify_library}")

    header, payload = unpack_and_verify_cimeas(
        artifact_file,
        library=verify_library,
        configuration=request.get("configuration"),
        expected_exit=workload.get("exit"),
        expected_root_sha256=workload.get("root_sha256"),
        compiler_factory=request.get("_compiler_factory"),
    )

    compiled, family, structures = _compile_cimeas_callable(
        header,
        payload,
        case=case,
        profile=profile,
        threads=threads,
        work_dir=output_dir,
        requested_family=workload.get("family"),
        library=verify_library,
        configuration=request.get("configuration"),
    )

    protocol_execution: dict[str, Any] = {
        "device": "cpu",
        "target": profile.name,
        "cpus": list(pinned_cpus),
        "pinned_cpus": list(pinned_cpus),
        "threads": threads,
        "warmup": warmup,
        "sample_count": samples,
        "cache": cache_mode,
        "min_batch_ms": min_batch_ms,
        "numerics": {
            "q8_k": profile.q8_k_contract,
            "q8_0": profile.q8_block32_contract,
            "q8_1": profile.q8_block32_contract,
            **dict(workload.get("numerics") or {}),
        },
    }
    protocol: dict[str, Any] = {
        **protocol_execution,
        "exit": header["exit"],
    }

    forced_only_row = workload.get("row_id")
    clock_ns = request.get("_clock_ns", time.perf_counter_ns)

    try:
        def execute_session(
            invoke_row: Callable[[str], None],
            reset_oracle: Callable[[], None],
            check_oracle: Callable[[], None],
        ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
            row_ids = list(compiled.row_ids)
            if forced_only_row is not None and str(forced_only_row) not in row_ids:
                raise ValueError(
                    f"requested row_id {forced_only_row!r} is outside legal row domain {row_ids}"
                )

            # Verify correctness on every legal row and discover the automatic winner row.
            if compiled.default_winner_row_id in row_ids:
                winner_row_id = str(compiled.default_winner_row_id)
                reset_oracle()
                invoke_row(winner_row_id)
                check_oracle()
            elif len(row_ids) == 1:
                winner_row_id = row_ids[0]
                reset_oracle()
                invoke_row(winner_row_id)
                check_oracle()
            else:
                needs_reset_each = bool(getattr(invoke_row, "needs_reset_each", False))
                batch_cb = None if needs_reset_each else getattr(invoke_row, "batch", None)
                probe_medians: dict[str, float] = {}
                for rid in row_ids:
                    reset_oracle()
                    invoke_row(rid)
                    check_oracle()
                    probe = sample_adaptive_batches(
                        lambda r=rid: invoke_row(r),
                        invoke_batch_fn=(
                            (lambda cnt, r=rid: batch_cb(r, cnt))
                            if callable(batch_cb) and not needs_reset_each
                            else None
                        ),
                        warmup=1,
                        samples=2,
                        min_batch_ms=min_batch_ms,
                        reset_fn=reset_oracle if needs_reset_each else None,
                        reset_each_call=needs_reset_each,
                        clock_ns=clock_ns,
                    )
                    probe_medians[rid] = probe["median_ms"]
                winner_row_id = min(row_ids, key=lambda r: probe_medians[r])

            planned_runs: list[tuple[str, str]] = [("automatic", winner_row_id)]
            if forced_only_row is not None:
                if str(forced_only_row) != winner_row_id:
                    planned_runs.append(("forced", str(forced_only_row)))
            else:
                for rid in row_ids:
                    if rid != winner_row_id:
                        planned_runs.append(("forced", rid))

            receipts: list[dict[str, Any]] = []
            measurements_out: list[dict[str, Any]] = []

            needs_reset_each = bool(getattr(invoke_row, "needs_reset_each", False))
            batch_cb = None if needs_reset_each else getattr(invoke_row, "batch", None)
            for mode, rid in planned_runs:
                timing = sample_adaptive_batches(
                    lambda r=rid: invoke_row(r),
                    invoke_batch_fn=(
                        (lambda cnt, r=rid: batch_cb(r, cnt))
                        if callable(batch_cb) and not needs_reset_each
                        else None
                    ),
                    warmup=warmup,
                    samples=samples,
                    min_batch_ms=min_batch_ms,
                    batch_ms=batch_ms,
                    reset_fn=reset_oracle if needs_reset_each else None,
                    reset_each_call=needs_reset_each,
                    clock_ns=clock_ns,
                )
                # Re-verify mathematical oracle on fresh poisoned output after timing.
                reset_oracle()
                invoke_row(rid)
                check_oracle()

                runtime_identity = {
                    "compilation_id": header["compilation_id"],
                    "compiler_candidate": header.get("compiler_candidate")
                    or str(request.get("candidate") or ""),
                    "package_sha256": header["package_sha256"],
                    "structures": dict(structures),
                    "row_id": rid,
                    "row_selection": mode,
                    "exit": header["exit"],
                    "target": profile.name,
                }
                if _HAS_NATIVE_TIMED_RECEIPT:
                    selection = {
                        "runtime_identity": runtime_identity,
                        "artifact_sha256": header["artifact_sha256"],
                    }
                    receipt = timed_receipt(
                        uuid4().hex,
                        selection,
                        timing["samples_ms"],
                        execution=protocol_execution,
                    )
                else:
                    receipt = timed_receipt(
                        protocol,
                        runtime_identity,
                        timing["samples_ms"],
                    )
                verdict = check_protocol(protocol, receipt)
                if not verdict["comparable"]:
                    raise ValueError(
                        f"check_protocol failed for ({rid}, {mode}): {verdict['mismatches']}"
                    )
                receipts.append(receipt)
                measurements_out.append(
                    {
                        "case": case.name,
                        "shape": dict(resolved_shape),
                        "split": split,
                        "status": "passed",
                        "row_id": rid,
                        "row_selection": mode,
                        "winner": mode == "automatic",
                        "artifact_sha256": header["artifact_sha256"],
                        "package_sha256": header["package_sha256"],
                        "runtime_identity": runtime_identity,
                        "measured_ns": timing["median_ms"] * 1e6,
                        "calibrated_repeat": timing["calibrated_repeat"],
                        "sample_repeats": timing["sample_repeats"],
                        "measurement_receipt": receipt,
                        "protocol_check": verdict,
                    }
                )
            return winner_row_id, receipts, measurements_out

        fixture_cache_raw = workload.get("fixture_cache_dir") or request.get("fixture_cache_dir")
        winner_row_id, receipts, measurements_list = _run_with_weft_bench_oracle(
            case,
            seed=seed,
            profile=profile,
            target_settings=workload.get("target_settings") or env_dict,
            compiled=compiled,
            work_dir=output_dir,
            session_body=execute_session,
            binding_options=workload.get("binding_options"),
            fixture_cache_dir=Path(fixture_cache_raw) if fixture_cache_raw else None,
        )
    finally:
        compiled.close()

    rows_out: list[dict[str, Any]] = []
    if family is not None and forced_only_row is None:
        rows_out = measurement_rows(batch, split, family, receipts)

    records_file = workload.get("records_file") or request.get("records_file")
    if records_file and family is not None and forced_only_row is None:
        pred = workload.get("prediction") or auto_prediction
        default_pred = workload.get("default_prediction")
        append_v3_records(
            records_file,
            batch=batch,
            split=split,
            family=family,
            receipts=receipts,
            protocol=protocol,
            prediction=pred,
            default_prediction=default_pred,
        )

    summary = {
        "directory": str(output_dir),
        "exit_code": 0,
        "target": profile.name,
        "case": case.name,
        "shape": dict(resolved_shape),
        "split": split,
        "batch": batch,
        "family": family,
        "winner_row_id": winner_row_id,
        "protocol": protocol,
        "measurements": measurements_list,
        "rows": rows_out,
        "records_file": str(Path(records_file).resolve()) if records_file else None,
    }
    (output_dir / "measurement-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


_BENCH_EXIT_PREFIX = "tilelang-v2:"
_BENCH_COMPILER_PREFIXES = ("tilelang-v2:", "tilelang:")
_SUITE_REGISTRY_CACHE: tuple[Any, dict[str, dict[str, Any]], dict[str, tuple[str, int]]] | None = None


def _scan_json_key_lines(json_path: Path) -> dict[str, int]:
    key_re = re.compile(r'^\s{2}"([^"]+)"\s*:\s*\{')
    lines: dict[str, int] = {}
    for lineno, text in enumerate(json_path.read_text(encoding="utf-8").splitlines(), start=1):
        m = key_re.match(text)
        if m and m.group(1) not in lines:
            lines[m.group(1)] = lineno
    return lines


def _scan_split_case_lines(splits_path: Path) -> dict[str, int]:
    id_re = re.compile(r'^\s*"((?:cal|holdout)_[A-Za-z0-9_]+)"\s*,')
    lines: dict[str, int] = {}
    for lineno, text in enumerate(splits_path.read_text(encoding="utf-8").splitlines(), start=1):
        m = id_re.match(text)
        if m and m.group(1) not in lines:
            lines[m.group(1)] = lineno
    return lines


def _get_suite_registry_bundle() -> tuple[Any, dict[str, dict[str, Any]], dict[str, tuple[str, int]]]:
    """Lazily build the declarative SuiteRegistry without importing compiler or device SDKs."""
    global _SUITE_REGISTRY_CACHE
    if _SUITE_REGISTRY_CACHE is not None:
        return _SUITE_REGISTRY_CACHE

    from compilerinfra_bench import (
        ProviderClaim,
        ProviderRegistry,
        ReferenceProvider,
        SuiteRegistry,
    )
    from weft_bench.operators import get as get_operator
    from weft_bench.workloads import configured_workload

    from .catalogs import ROOT as CATALOGS_ROOT, target_catalog, target_names

    providers = ProviderRegistry(
        providers=(
            ReferenceProvider(
                name="ggml",
                description="GGML CPU quantized and dense operator reference kernels.",
                category="library",
                claims=(
                    ProviderClaim(
                        tag="ref:ggml",
                        implementation="ggml",
                        device_kinds=("cpu",),
                        prepare=lambda case, target, executor: None,
                        description="GGML native C/C++ reference implementation on CPU.",
                    ),
                ),
            ),
            ReferenceProvider(
                name="onednn",
                description="oneDNN CPU BF16/FP32 matrix multiplication reference.",
                category="library",
                claims=(
                    ProviderClaim(
                        tag="ref:onednn",
                        implementation="onednn",
                        device_kinds=("cpu",),
                        prepare=lambda case, target, executor: None,
                        description="oneDNN native reference implementation on CPU.",
                    ),
                ),
            ),
        )
    )
    registry = SuiteRegistry(providers=providers)

    source_locations: dict[str, tuple[str, int]] = {}
    search_order = ("x86-1t", *(t for t in SINGLE_THREAD_TARGETS if t != "x86-1t"))
    for target in search_order:
        target_json = (CATALOGS_ROOT / "targets" / f"{target}.json").resolve()
        if not target_json.is_file():
            continue
        for case_name, lineno in _scan_json_key_lines(target_json).items():
            source_locations.setdefault(case_name, (str(target_json), lineno))

    profiles_file = str((CATALOGS_ROOT / "profiles.py").resolve())
    splits_path = (Path(__file__).resolve().parent / "splits.py").resolve()
    split_line_map = _scan_split_case_lines(splits_path)
    split_locations: dict[str, tuple[str, int]] = {
        sc.id: (str(splits_path), split_line_map.get(sc.id, 1))
        for sc in ALL_SPLIT_CASES
    }

    splits_by_op: dict[str, dict[str, list[str]]] = {}
    for sc in ALL_SPLIT_CASES:
        bucket = splits_by_op.setdefault(sc.op, {"calibration": [], "holdout": []})
        bucket[sc.split].append(sc.id)

    targets_by_case: dict[str, list[str]] = {}
    refs_by_case: dict[str, list[str]] = {}
    ordered_cases: list[str] = []
    for target in target_names():
        cat = target_catalog(target)
        for case_name, rec in cat["cases"].items():
            if case_name not in targets_by_case:
                ordered_cases.append(case_name)
                targets_by_case[case_name] = []
                refs_by_case[case_name] = []
            targets_by_case[case_name].append(target)
            ref_name = rec.get("reference")
            if isinstance(ref_name, str) and ref_name and ref_name not in refs_by_case[case_name]:
                refs_by_case[case_name].append(ref_name)

    extra_by_case: dict[str, dict[str, Any]] = {}
    for case_name in sorted(ordered_cases):
        case_obj = get_operator(case_name)
        wl = configured_workload(case_obj, {})
        refs = refs_by_case[case_name]
        tags = (f"family:{case_obj.family}", *(f"ref:{r}" for r in refs))
        src_file, src_line = source_locations.get(case_name, (profiles_file, 1))
        supported_targets = sorted(targets_by_case[case_name])
        primary_target = "x86-1t" if "x86-1t" in supported_targets else supported_targets[0]
        sample_binding = unified_binding(
            case_name,
            dict(case_obj.shape),
            get_target_profile(primary_target),
        )
        registry.register(
            name=case_name,
            family=case_obj.family,
            factory="weft_bench.operators:get",
            argument=case_name,
            implementations=(f"{_BENCH_EXIT_PREFIX}weft", *refs),
            tags=tags,
            oracle=str(wl.correctness),
            default_baseline=refs[0] if refs else None,
            source_file=src_file,
            source_line=src_line,
        )
        extra_by_case[case_name] = {
            "shape": dict(case_obj.shape),
            "dtype": case_obj.dtype,
            "targets": supported_targets,
            "kernel_binding": {
                "source": sample_binding["source"],
                "symbol": sample_binding["symbol"],
            },
            "splits": splits_by_op.get(case_name, {"calibration": [], "holdout": []}),
            "reproduce": (
                f"python -m tilelang_weft_bench.suite_runner suite "
                f"--target {primary_target} --cases {case_name} --output-dir <output_dir>"
            ),
        }

    _SUITE_REGISTRY_CACHE = (registry, extra_by_case, split_locations)
    return _SUITE_REGISTRY_CACHE


def _normalize_bench_exits(exits: Any) -> dict[str, Any]:
    """Parse product exits mapping into ExitSpec entries, defaulting exits/weft device_kind to cpu."""
    from compilerinfra_bench import ExitSpec, discover_product_exits, parse_exits_mapping

    default_weft_spec = ExitSpec(
        name="weft",
        device_kind="cpu",
        at="supply@allocated",
        description="Native RISC-V (RVV/IME/BF16) and x86 (AVX-512/AMX) CPU program via Weft Core 0.2",
        valid=True,
    )
    if exits is None:
        try:
            discovered = discover_product_exits("tilelang_weft")
            if discovered:
                return discovered
        except Exception:
            pass
        return {"weft": default_weft_spec}

    if isinstance(exits, Mapping):
        if exits and all(isinstance(v, ExitSpec) for v in exits.values()):
            return {str(k): v for k, v in exits.items()}
        patched_map: dict[str, dict[str, Any]] = {}
        for k, v in exits.items():
            if not isinstance(v, Mapping):
                continue
            item = dict(v)
            if str(k) == "weft" and not str(item.get("device_kind") or "").strip():
                item["device_kind"] = "cpu"
            patched_map[str(k)] = item
        return parse_exits_mapping(patched_map, origin="bench_query")

    if isinstance(exits, Sequence) and not isinstance(exits, (str, bytes, bytearray)):
        patched_list: list[dict[str, Any]] = []
        for entry in exits:
            if not isinstance(entry, Mapping):
                continue
            item = dict(entry)
            if item.get("name") == "weft" and not str(item.get("device_kind") or "").strip():
                item["device_kind"] = "cpu"
            patched_list.append(item)
        return parse_exits_mapping(patched_list, origin="bench_query")

    raise TypeError(f"exits must be a mapping, sequence, or None; got {type(exits).__name__}")


def bench_list(
    family: str | None = None,
    exit: str | None = None,
    device_kind: str | None = None,
    *,
    exits: Any = None,
) -> dict[str, Any]:
    """List TileLang-Weft 2.0 Bench workloads joined with declared product exits and device kinds."""
    registry, extra_by_case, _ = _get_suite_registry_bundle()
    parsed_exits = _normalize_bench_exits(exits)
    raw_rows = registry.list_entries(
        exits=parsed_exits,
        family=family,
        exit_filter=exit,
        device_kind=device_kind,
        exit_prefix=_BENCH_EXIT_PREFIX,
        compiler_prefixes=_BENCH_COMPILER_PREFIXES,
    )
    workloads = [{**row, **extra_by_case[row["name"]]} for row in raw_rows]
    return {
        "count": len(workloads),
        "exits": {
            ex_name: {
                "device_kind": spec.device_kind,
                "at": spec.at,
                "description": spec.description,
                "valid": spec.valid,
            }
            for ex_name, spec in parsed_exits.items()
        },
        "filters": {
            "family": family,
            "exit": exit,
            "device_kind": device_kind,
        },
        "workloads": workloads,
    }


def bench_describe(
    workload: str,
    *,
    exits: Any = None,
) -> dict[str, Any]:
    """Describe a TileLang-Weft 2.0 workload's source file:line, exits, devices, references, and reproducer."""
    if not isinstance(workload, str) or not workload.strip():
        raise ValueError("workload must be a non-empty string")
    name = workload.strip()
    registry, extra_by_case, split_locations = _get_suite_registry_bundle()
    parsed_exits = _normalize_bench_exits(exits)

    if name in registry:
        base_row = registry.describe_entry(
            name,
            exits=parsed_exits,
            exit_prefix=_BENCH_EXIT_PREFIX,
            compiler_prefixes=_BENCH_COMPILER_PREFIXES,
        )
        return {**base_row, **extra_by_case[name]}

    if name in split_locations:
        sc = get_split_case(name)
        base_row = registry.describe_entry(
            sc.op,
            exits=parsed_exits,
            exit_prefix=_BENCH_EXIT_PREFIX,
            compiler_prefixes=_BENCH_COMPILER_PREFIXES,
        )
        src_file, src_line = split_locations[name]
        primary_target = "x86-1t" if "x86-1t" in sc.targets else sc.targets[0]
        sample_binding = unified_binding(sc.op, dict(sc.shape), get_target_profile(primary_target))
        return {
            **base_row,
            **extra_by_case[sc.op],
            "name": sc.id,
            "operator": sc.op,
            "split": sc.split,
            "seed": sc.seed,
            "rationale": sc.rationale,
            "shape": dict(sc.shape),
            "targets": list(sc.targets),
            "source_location": {"file": src_file, "line": src_line},
            "kernel_binding": {
                "source": sample_binding["source"],
                "symbol": sample_binding["symbol"],
            },
            "reproduce": (
                f"python -m tilelang_weft_bench.suite_runner model-accuracy "
                f"--target {primary_target} --splits {sc.split} --cases {sc.id} --output-dir <output_dir>"
            ),
        }

    raise KeyError(f"unknown workload: {name}")
