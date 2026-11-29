"""Hardware target profiles and unified TileLang 2.0 catalog binding synthesis."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from weft_bench.catalogs import target_catalog as weft_reference_catalog
from weft_bench.operators import FORMATS, PARTNERS
from weft_bench.operators import get as get_operator

_RVV_BASE_MARCH = "rv64gcv_zfh_zvfh_zicbop_zihintpause"


@dataclass(frozen=True)
class TargetProfile:
    name: str
    base_reference_target: str
    architecture: str
    march: str
    abi: str
    vlen_bits: int
    threads: int
    cpus: tuple[int, ...]
    allowed_cpus: tuple[int, ...]
    board_lock: str
    calibration_profile: str
    q8_k_contract: str
    q8_block32_contract: str
    extra_cases: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    required_storage_prefix: str | None = None
    requires_ai_thread: bool = False


TARGET_PROFILES: dict[str, TargetProfile] = {
    "sg2044": TargetProfile(
        name="sg2044",
        base_reference_target="sg2044",
        architecture="riscv64",
        march=_RVV_BASE_MARCH,
        abi="lp64d",
        vlen_bits=128,
        threads=1,
        cpus=(0,),
        allowed_cpus=tuple(range(0, 8)),
        board_lock="sg2044",
        calibration_profile="sg2044",
        q8_k_contract="extrema-lo-rtne",
        q8_block32_contract="absmax-rtne-reciprocal-scale",
    ),
    "sg2044-8t": TargetProfile(
        name="sg2044-8t",
        base_reference_target="sg2044",
        architecture="riscv64",
        march=_RVV_BASE_MARCH,
        abi="lp64d",
        vlen_bits=128,
        threads=8,
        cpus=tuple(range(0, 8)),
        allowed_cpus=tuple(range(0, 8)),
        board_lock="sg2044",
        calibration_profile="sg2044",
        q8_k_contract="extrema-lo-rtne",
        q8_block32_contract="absmax-rtne-reciprocal-scale",
    ),
    "k1": TargetProfile(
        name="k1",
        base_reference_target="k1",
        architecture="riscv64",
        march=_RVV_BASE_MARCH + "_zba",
        abi="lp64d",
        vlen_bits=256,
        threads=1,
        cpus=(0,),
        allowed_cpus=(0, 1, 2, 3),
        board_lock="k1",
        calibration_profile="k1",
        q8_k_contract="extrema-lo-rtne",
        q8_block32_contract="absmax-rtne-reciprocal-scale",
        capabilities=("spacemit-ime1",),
        required_storage_prefix="/data",
    ),
    "k1-4t": TargetProfile(
        name="k1-4t",
        base_reference_target="k1",
        architecture="riscv64",
        march=_RVV_BASE_MARCH + "_zba",
        abi="lp64d",
        vlen_bits=256,
        threads=4,
        cpus=(0, 1, 2, 3),
        allowed_cpus=(0, 1, 2, 3),
        board_lock="k1",
        calibration_profile="k1",
        q8_k_contract="extrema-lo-rtne",
        q8_block32_contract="absmax-rtne-reciprocal-scale",
        capabilities=("spacemit-ime1",),
        required_storage_prefix="/data",
    ),
    "k3-x100": TargetProfile(
        name="k3-x100",
        base_reference_target="sg2044",
        architecture="riscv64",
        march=_RVV_BASE_MARCH + "_zba",
        abi="lp64d",
        vlen_bits=256,
        threads=1,
        cpus=(0,),
        allowed_cpus=tuple(range(0, 8)),
        board_lock="k3",
        calibration_profile="k3-x100",
        q8_k_contract="extrema-lo-rtne",
        q8_block32_contract="absmax-rtne-reciprocal-scale",
    ),
    "k3-x100-8t": TargetProfile(
        name="k3-x100-8t",
        base_reference_target="sg2044",
        architecture="riscv64",
        march=_RVV_BASE_MARCH + "_zba",
        abi="lp64d",
        vlen_bits=256,
        threads=8,
        cpus=tuple(range(0, 8)),
        allowed_cpus=tuple(range(0, 8)),
        board_lock="k3",
        calibration_profile="k3-x100",
        q8_k_contract="extrema-lo-rtne",
        q8_block32_contract="absmax-rtne-reciprocal-scale",
    ),
    "k3-a100": TargetProfile(
        name="k3-a100",
        base_reference_target="k3-a100",
        architecture="riscv64",
        march=_RVV_BASE_MARCH + "_zba",
        abi="lp64d",
        vlen_bits=1024,
        threads=1,
        cpus=(8,),
        allowed_cpus=tuple(range(8, 16)),
        board_lock="k3",
        calibration_profile="k3-a100",
        q8_k_contract="extrema-lo-rtne",
        q8_block32_contract="absmax-rtne-reciprocal-scale",
        capabilities=("spacemit-ime2",),
        requires_ai_thread=True,
    ),
    "k3-a100-8t": TargetProfile(
        name="k3-a100-8t",
        base_reference_target="k3-a100",
        architecture="riscv64",
        march=_RVV_BASE_MARCH + "_zba",
        abi="lp64d",
        vlen_bits=1024,
        threads=8,
        cpus=tuple(range(8, 16)),
        allowed_cpus=tuple(range(8, 16)),
        board_lock="k3",
        calibration_profile="k3-a100",
        q8_k_contract="extrema-lo-rtne",
        q8_block32_contract="absmax-rtne-reciprocal-scale",
        capabilities=("spacemit-ime2",),
        requires_ai_thread=True,
    ),
    "v100": TargetProfile(
        name="v100",
        base_reference_target="sg2044",
        architecture="riscv64",
        march=_RVV_BASE_MARCH + "_zba_zfbfmin_zvfbfmin_zvfbfwma",
        abi="lp64d",
        vlen_bits=256,
        threads=1,
        cpus=(0,),
        allowed_cpus=tuple(range(0, 8)),
        board_lock="v100",
        calibration_profile="rvv-v100",
        q8_k_contract="extrema-lo-rtne",
        q8_block32_contract="absmax-rtne-reciprocal-scale",
        extra_cases=("gemm_bf16_f32",),
        capabilities=("zvfbfmin", "zvfbfwma"),
        required_storage_prefix="/mnt/data2",
    ),
    "v100-8t": TargetProfile(
        name="v100-8t",
        base_reference_target="sg2044",
        architecture="riscv64",
        march=_RVV_BASE_MARCH + "_zba_zfbfmin_zvfbfmin_zvfbfwma",
        abi="lp64d",
        vlen_bits=256,
        threads=8,
        cpus=tuple(range(0, 8)),
        allowed_cpus=tuple(range(0, 8)),
        board_lock="v100",
        calibration_profile="rvv-v100",
        q8_k_contract="extrema-lo-rtne",
        q8_block32_contract="absmax-rtne-reciprocal-scale",
        extra_cases=("gemm_bf16_f32",),
        capabilities=("zvfbfmin", "zvfbfwma"),
        required_storage_prefix="/mnt/data2",
    ),
    "x86-1t": TargetProfile(
        name="x86-1t",
        base_reference_target="x86-1t",
        architecture="x86_64",
        march="sapphirerapids",
        abi="sysv",
        vlen_bits=0,
        threads=1,
        cpus=(0,),
        allowed_cpus=tuple(range(0, 256)),
        board_lock="local",
        calibration_profile="x86-1t",
        q8_k_contract="first-absolute-max-rtne",
        q8_block32_contract="absmax-rtne-direct-inverse",
    ),
}

SINGLE_THREAD_TARGETS: tuple[str, ...] = (
    "sg2044",
    "k1",
    "k3-x100",
    "k3-a100",
    "v100",
    "x86-1t",
)

MULTICORE_TARGETS: tuple[str, ...] = (
    "sg2044-8t",
    "k1-4t",
    "k3-x100-8t",
    "k3-a100-8t",
    "v100-8t",
)

TARGET_ALIASES: dict[str, str] = {
    "rvv-v100": "v100",
    "rvv-v100-1t": "v100",
    "v100-1t": "v100",
    "rvv-v100-8t": "v100-8t",
    "sg2044-1t": "sg2044",
    "k1-1t": "k1",
    "k3-x100-1t": "k3-x100",
    "k3-a100-1t": "k3-a100",
}

_FORMAT_PARTNER: dict[str, str] = {
    fmt.upper(): partner.upper() for fmt, partner in zip(FORMATS, PARTNERS)
}

_QUANT_TABLE_ARGUMENTS: dict[str, str] = {
    "Weights": "W",
    "Activation": "X",
    "Output": "Y",
    "Grid": "grid",
    "Signs": "signs",
    "Codebook": "codebook",
    "Scale": "scale",
    "HalfBits": "f16_bits",
    "Powers": "powers",
}

_INTEGER_DEQUANT_FORMATS = frozenset({
    "Q1_0",
    "Q4_0",
    "Q4_1",
    "Q5_0",
    "Q5_1",
    "Q8_0",
    "Q2_K",
    "Q3_K",
    "Q4_K",
    "Q5_K",
    "Q6_K",
    "TQ2_0",
})

_CODEBOOK_DEQUANT_SYMBOLS: dict[str, tuple[str, bool]] = {
    "IQ1_S": ("iq1_s", False),
    "IQ1_M": ("iq1_m", False),
    "IQ2_S": ("iq2_s", False),
    "IQ2_XS": ("iq2_indexed", True),
    "IQ2_XXS": ("iq2_indexed", True),
    "IQ3_S": ("iq3_s", False),
    "IQ3_XXS": ("iq3_xxs", False),
    "IQ4_XS": ("iq4_xs", False),
    "TQ1_0": ("tq1_0", False),
    "MXFP4": ("fp4", True),
    "NVFP4": ("fp4", True),
}


def normalize_target_name(name: str) -> str:
    """Normalize a target or profile alias (e.g. 'rvv-v100' -> 'v100')."""
    resolved = TARGET_ALIASES.get(name, name)
    if resolved not in TARGET_PROFILES:
        choices = ", ".join(sorted(TARGET_PROFILES))
        raise ValueError(f"unknown catalog target {name!r}; choose from {choices}")
    return resolved


def get_target_profile(name: str) -> TargetProfile:
    return TARGET_PROFILES[normalize_target_name(name)]


def base_workload_catalog(name: str) -> dict[str, Any]:
    """Construct the base workload/reference catalog for any 1T or MT target."""
    profile = get_target_profile(name)
    selected = deepcopy(weft_reference_catalog(profile.base_reference_target))
    selected.pop("implementations", None)

    for extra in profile.extra_cases:
        if extra not in selected["cases"]:
            case = get_operator(extra)
            selected["cases"][extra] = {
                "shape": dict(case.shape),
                "scope": case.scope,
                "dtype": case.dtype,
                "candidate": {},
                "reference": None,
                "artifact_evidence": {
                    "used_extensions": [],
                    "matrix_in_artifact": False,
                    "runtime_instruction_path": "not_observed",
                },
                "reference_catalog": None,
            }

    if profile.threads > 1:
        for case_name, record in selected["cases"].items():
            # weft_bench runs GGML multi-threaded only on full GEMM and projection graphs.
            is_mt_ggml = case_name == "gemm_f32" or case_name.endswith(
                ("_projection_decode", "_projection_prefill")
            )
            if not is_mt_ggml:
                record["reference"] = None
                record["reference_catalog"] = None

    selected["target"] = {
        "architecture": profile.architecture,
        "march": profile.march,
        "abi": profile.abi,
        "vlen_bits": profile.vlen_bits,
    }
    selected["threads"] = profile.threads
    selected["projection_activation_contracts"] = {
        **selected.get("projection_activation_contracts", {}),
        "q8_0": profile.q8_block32_contract,
        "q8_1": profile.q8_block32_contract,
        "q8_k": profile.q8_k_contract,
    }
    selected["quantization_contracts"] = {"q8_k": profile.q8_k_contract}
    return selected


def unified_binding(
    case_name: str,
    shape: dict[str, int],
    profile: TargetProfile,
) -> dict[str, Any]:
    """Synthesize a clean TileLang 2.0 binding free of leaked workspaces or backend knobs."""
    threads = profile.threads
    extreme_policy = "extrema" if profile.q8_k_contract == "extrema-lo-rtne" else "first"
    inverse_policy = (
        "reciprocal"
        if profile.q8_block32_contract == "absmax-rtne-reciprocal-scale"
        else "direct"
    )
    mt_entry = {"entry": "grid"} if threads > 1 else {}

    # 1. Dense & typed matmul
    if case_name == "gemm_f32":
        return {
            "source": "module:tilelang.weft.kernels.linear",
            "symbol": "blocked_matmul",
            "constexprs": {
                "M": shape["M"],
                "N": shape["N"],
                "K": shape["K"],
                "engine": "auto",
            },
            "grid": [1],
            "num_cpu_threads": threads,
            **mt_entry,
            "arguments": {"X": "X", "W": "W", "Y": "Y"},
        }
    if case_name == "gemm_bf16_f32":
        return {
            "source": "module:tilelang.weft.kernels.linear",
            "symbol": "full_reduction",
            "constexprs": {
                "M": shape["M"],
                "N": shape["N"],
                "K": shape["K"],
                "dtype": "bfloat16",
                "acc_dtype": "float32",
                "engine": "auto",
            },
            "grid": [1],
            "num_cpu_threads": threads,
            **mt_entry,
            "arguments": {"X": "X", "W": "W", "Y": "Y"},
        }
    if case_name == "gemm_s8_s32":
        return {
            "source": "module:tilelang.weft.kernels.linear",
            "symbol": "full_reduction",
            "constexprs": {
                "M": shape["M"],
                "N": shape["N"],
                "K": shape["K"],
                "dtype": "int8",
                "acc_dtype": "int32",
                "engine": "auto",
            },
            "grid": [1],
            "num_cpu_threads": threads,
            **mt_entry,
            "arguments": {"X": "X", "W": "W", "Y": "Y"},
        }

    # 2. Elementwise, normalization, softmax, RoPE, causal attention
    if case_name == "affine":
        n = shape["N"]
        block = 128
        blocks_per_program = max(1, ((n + block - 1) // block + threads - 1) // threads)
        grid_x = max(1, (n + block * blocks_per_program - 1) // (block * blocks_per_program))
        return {
            "source": "module:tilelang.weft.kernels.activation",
            "symbol": "affine",
            "constexprs": {
                "N": n,
                "block": block,
                "blocks_per_program": blocks_per_program,
                "cpu_num_threads": threads,
            },
            "grid": [grid_x],
            "num_cpu_threads": threads,
            **mt_entry,
            "arguments": {"X": "X", "Y": "Y"},
        }
    if case_name in ("rms_norm", "layer_norm"):
        m, n = shape["M"], shape["N"]
        rows_per_prog = max(1, (m + threads - 1) // threads)
        grid_x = max(1, (m + rows_per_prog - 1) // rows_per_prog)
        args = {"X": "X", "Weight": "Weight", "Y": "Y"}
        if case_name == "layer_norm":
            args["Bias"] = "Bias"
        return {
            "source": "module:tilelang.weft.kernels.normalization",
            "symbol": case_name,
            "constexprs": {
                "M": m,
                "N": n,
                "cpu_num_threads": threads,
                "rows_per_program": rows_per_prog,
            },
            "grid": [grid_x],
            "num_cpu_threads": threads,
            **mt_entry,
            "arguments": args,
        }
    if case_name == "softmax":
        m, n = shape["M"], shape["N"]
        rows_per_prog = max(1, (m + threads - 1) // threads)
        grid_x = max(1, (m + rows_per_prog - 1) // rows_per_prog)
        return {
            "source": "module:tilelang.weft.kernels.attention",
            "symbol": "softmax",
            "constexprs": {
                "M": m,
                "N": n,
                "cpu_num_threads": threads,
                "rows_per_program": rows_per_prog,
            },
            "grid": [grid_x],
            "num_cpu_threads": threads,
            **mt_entry,
            "arguments": {"X": "X", "Y": "Y"},
        }
    if case_name in ("rope_split", "rope_full"):
        t, h, p = shape["T"], shape["H"], shape["P"]
        rows_per_prog = max(1, (t + threads - 1) // threads)
        grid_x = max(1, (t + rows_per_prog - 1) // rows_per_prog)
        return {
            "source": "module:tilelang.weft.kernels.attention",
            "symbol": "rope",
            "constexprs": {
                "M": t,
                "H": h,
                "P": p,
                "cpu_num_threads": threads,
                "rows_per_program": rows_per_prog,
                "heads_per_program": h,
            },
            "grid": [grid_x, 1],
            "num_cpu_threads": threads,
            **mt_entry,
            "arguments": {"X": "X", "Cos": "Cos", "Sin": "Sin", "Y": "Y"},
        }
    if case_name == "causal_attention":
        b, t, s, h, g, d = (shape[k] for k in ("B", "T", "S", "H", "G", "D"))
        tokens_per_prog = t if threads == 1 else 1
        heads_per_prog = h if threads == 1 else 1
        return {
            "source": "module:tilelang.weft.kernels.attention",
            "symbol": "causal_attention",
            "constexprs": {
                "B": b,
                "Tokens": t,
                "Heads": h,
                "Groups": g,
                "D": d,
                "Capacity": s,
                "tokens_per_program": tokens_per_prog,
                "heads_per_program": heads_per_prog,
            },
            "grid": [
                b,
                max(1, (t + tokens_per_prog - 1) // tokens_per_prog),
                max(1, (h + heads_per_prog - 1) // heads_per_prog),
            ],
            "num_cpu_threads": threads,
            **mt_entry,
            "arguments": {"Query": "Q", "Key": "K", "Value": "V", "Output": "Y"},
        }

    # 3. Activation quantization
    if case_name.endswith("_quantize"):
        fmt = case_name.removesuffix("_quantize").upper()
        constexprs: dict[str, Any] = {
            "M": shape["rows"],
            "K": shape["K"],
            "format": fmt,
            "inverse_policy": inverse_policy,
        }
        if fmt == "Q8_K":
            constexprs["extreme_policy"] = extreme_policy
        return {
            "source": "module:tilelang.weft.kernels.preparation",
            "symbol": "quantize",
            "constexprs": constexprs,
            "grid": [1],
            "num_cpu_threads": threads,
            **mt_entry,
            "arguments": {"X": "X", "Output": "Y"},
        }

    # 4. Dequantization (24 formats)
    if case_name.endswith("_dequantize"):
        fmt = case_name.removesuffix("_dequantize").upper()
        if fmt in _INTEGER_DEQUANT_FORMATS:
            return {
                "source": "module:tilelang.weft.kernels.quantized",
                "symbol": "dequantize",
                "constexprs": {"M": shape["rows"], "K": shape["K"], "format": fmt},
                "grid": [1],
                "num_cpu_threads": threads,
                **mt_entry,
                "arguments": {"Weights": "W", "Output": "Y"},
            }
        if fmt == "IQ4_NL":
            return {
                "source": "module:tilelang.weft.kernels.quantized",
                "symbol": "dequantize_iq4_nl",
                "constexprs": {"M": shape["rows"], "K": shape["K"]},
                "grid": [1],
                "num_cpu_threads": threads,
                **mt_entry,
                "arguments": {"Weights": "W", "Codebook": "codebook", "Output": "Y"},
            }
        if fmt in _CODEBOOK_DEQUANT_SYMBOLS:
            sym, pass_fmt = _CODEBOOK_DEQUANT_SYMBOLS[fmt]
            constexprs = {"M": shape["rows"], "K": shape["K"]}
            if pass_fmt:
                constexprs["format"] = fmt
            return {
                "source": "module:tilelang.weft.kernels.codebook",
                "symbol": sym,
                "constexprs": constexprs,
                "grid": [1],
                "num_cpu_threads": threads,
                **mt_entry,
                "arguments": dict(_QUANT_TABLE_ARGUMENTS),
            }

    # 5. Quantized vec_dot & dot_rows (24 formats)
    if case_name.endswith(("_dot", "_dot_rows")):
        fmt = (
            case_name.removesuffix("_dot_rows")
            if case_name.endswith("_dot_rows")
            else case_name.removesuffix("_dot")
        ).upper()
        partner = _FORMAT_PARTNER[fmt]
        return {
            "source": "module:tilelang.weft.kernels.packed",
            "symbol": "vec_dot",
            "constexprs": {
                "M": shape["rows"],
                "K": shape["K"],
                "format": fmt,
                "activation": partner,
            },
            "grid": [1],
            "num_cpu_threads": threads,
            **mt_entry,
            "arguments": dict(_QUANT_TABLE_ARGUMENTS),
        }

    # 6. Projections (f16, f16_f32, and all 24 GGML formats)
    if case_name in ("f16_f32_projection_decode", "f16_f32_projection_prefill"):
        return {
            "source": "module:tilelang.weft.kernels.projection",
            "symbol": "f16_f32_projection",
            "constexprs": {"M": shape["M"], "N": shape["N"], "K": shape["K"]},
            "grid": [1],
            "num_cpu_threads": threads,
            **mt_entry,
            "arguments": {"Weights": "W", "Activation": "X", "Output": "Y"},
        }
    if case_name in ("f16_projection_decode", "f16_projection_prefill"):
        return {
            "source": "module:tilelang.weft.kernels.projection",
            "symbol": "f16_projection",
            "constexprs": {"M": shape["M"], "N": shape["N"], "K": shape["K"]},
            "grid": [1],
            "num_cpu_threads": threads,
            **mt_entry,
            "arguments": {
                "Weights": "W",
                "Activation": "X",
                "Half": "Xh",
                "Output": "Y",
            },
        }
    if case_name.endswith(("_projection_decode", "_projection_prefill")):
        fmt = (
            case_name.removesuffix("_projection_decode")
            if case_name.endswith("_projection_decode")
            else case_name.removesuffix("_projection_prefill")
        ).upper()
        partner = _FORMAT_PARTNER[fmt]
        return {
            "source": "module:tilelang.weft.kernels.packed",
            "symbol": "projection",
            "constexprs": {
                "M": shape["M"],
                "N": shape["N"],
                "K": shape["K"],
                "format": fmt,
                "activation": partner,
                "extreme_policy": extreme_policy,
                "inverse_policy": inverse_policy,
            },
            "grid": [1],
            "num_cpu_threads": threads,
            **mt_entry,
            "arguments": {
                **_QUANT_TABLE_ARGUMENTS,
                "Quantized": "Xq",
            },
        }

    # 7. SpacemiT IME1 / IME2 & x86 AMX packed tiles
    if case_name in (
        "ime_centered",
        "ime_affine",
        "ime_centered_decode",
        "ime_affine_decode",
    ):
        is_decode = case_name.endswith("_decode")
        is_affine = "affine" in case_name
        tile_rows = 1 if is_decode else 4
        engine = "matrix" if "spacemit-ime1" in profile.capabilities else "auto"
        return {
            "source": "module:tilelang.weft.kernels.matrix",
            "symbol": "ime",
            "constexprs": {
                "M": shape["M"],
                "N": shape["N"],
                "K": shape["K"],
                "generation": 1,
                "affine": is_affine,
                "tile_rows": tile_rows,
                "columns": 16,
                "engine": engine,
            },
            "grid": [1],
            "num_cpu_threads": threads,
            "arguments": {"W": "W", "Xq": "Xq", "Y": "Y"},
        }
    if case_name.startswith("ime2_"):
        is_decode = case_name.endswith("_decode")
        is_affine = "affine" in case_name
        tile_rows = shape["M"] if shape["M"] in (1, 4, 8) else (1 if is_decode else 4)
        return {
            "source": "module:tilelang.weft.kernels.matrix",
            "symbol": "ime",
            "constexprs": {
                "M": shape["M"],
                "N": shape["N"],
                "K": shape["K"],
                "generation": 2,
                "affine": is_affine,
                "tile_rows": tile_rows,
                "columns": 32,
                "engine": "matrix",
            },
            "grid": [1],
            "num_cpu_threads": threads,
            **mt_entry,
            "arguments": {"W": "W", "Xq": "Xq", "Y": "Y"},
        }
    if case_name.startswith("amx_"):
        decode = case_name.endswith("_decode_tile")
        fmt = "Q4_0" if "q4_0" in case_name else "Q4_K" if "q4_k" in case_name else "Q6_K"
        provider = f"ggml-amx-{fmt.lower()}"
        constexprs = {
            "M": shape["M"],
            "N": shape["N"],
            "K": shape["K"],
            "format": fmt,
            "decode": decode,
        }
        if "LDC" in shape:
            constexprs["LDC"] = shape["LDC"]
        return {
            "source": "module:tilelang.weft.kernels.matrix",
            "symbol": "packed_x86",
            "constexprs": constexprs,
            "grid": [1],
            "num_cpu_threads": threads,
            **mt_entry,
            "arguments": {"W": "W", "Xq": "Xq", "Y": "Y"},
            "persistent_inputs": ["W"],
            "persistent_providers": {"W": provider},
        }

    raise ValueError(f"unsupported workload case {case_name!r} for target {profile.name!r}")


def generate_target_bindings(name: str) -> dict[str, dict[str, Any]]:
    """Generate the full target binding table for a canonical target."""
    profile = get_target_profile(name)
    base = base_workload_catalog(profile.name)
    return {
        case_name: unified_binding(case_name, record["shape"], profile)
        for case_name, record in base["cases"].items()
    }
