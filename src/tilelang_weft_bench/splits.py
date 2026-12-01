"""Disjoint calibration vs frozen holdout workload splits for model-accuracy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

SPLITS = ("calibration", "holdout")

_RVV_ALL = (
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
)
_ALL_TARGETS = (*_RVV_ALL, "x86-1t")
_BF16_TARGETS = ("v100", "v100-8t", "x86-1t")
_IME1_TARGETS = ("k1", "k1-4t", "x86-1t")
_IME2_TARGETS = ("k3-a100", "k3-a100-8t")


@dataclass(frozen=True)
class SplitCase:
    """One deterministic operator workload assigned to either calibration or holdout."""

    id: str
    op: str
    split: str
    shape: dict[str, int]
    seed: int = 410
    targets: tuple[str, ...] = _ALL_TARGETS
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {self.split!r}")
        if not self.id or not self.op or not self.shape:
            raise ValueError("SplitCase requires non-empty id, op, and shape")
        if any(type(v) is not int or v <= 0 for v in self.shape.values()):
            raise ValueError(f"SplitCase {self.id} requires positive integer extents: {self.shape}")

    @property
    def signature_key(self) -> tuple[str, tuple[tuple[str, int], ...]]:
        return (self.op, tuple(sorted(self.shape.items())))

    def supports_target(self, target: str) -> bool:
        from .catalogs import normalize_target_name

        canonical = normalize_target_name(target)
        return canonical in self.targets

    def to_workload(self, *, target: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "batch": self.id,
            "op": self.op,
            "split": self.split,
            "shape": dict(self.shape),
            "seed": self.seed,
        }
        if target is not None:
            payload["target"] = target
        return payload


# Standard power-of-two / model dimensions permitted during cost-model development.
CALIBRATION_CASES: tuple[SplitCase, ...] = (
    # Dense & BF16 GEMM
    SplitCase(
        "cal_gemm_f32_128x256x256",
        "gemm_f32",
        "calibration",
        {"M": 128, "N": 256, "K": 256},
        rationale="standard_power_of_two_gemm",
    ),
    SplitCase(
        "cal_gemm_f32_64x512x512",
        "gemm_f32",
        "calibration",
        {"M": 64, "N": 512, "K": 512},
        rationale="mid_power_of_two_gemm",
    ),
    SplitCase(
        "cal_gemm_f32_128x4096x4096",
        "gemm_f32",
        "calibration",
        {"M": 128, "N": 4096, "K": 4096},
        rationale="llama_7b_hidden_gemm",
    ),
    SplitCase(
        "cal_gemm_bf16_f32_128x4096x4096",
        "gemm_bf16_f32",
        "calibration",
        {"M": 128, "N": 4096, "K": 4096},
        targets=_BF16_TARGETS,
        rationale="standard_bf16_gemm",
    ),
    SplitCase(
        "cal_gemm_bf16_f32_64x512x512",
        "gemm_bf16_f32",
        "calibration",
        {"M": 64, "N": 512, "K": 512},
        targets=_BF16_TARGETS,
        rationale="mid_power_of_two_bf16_gemm",
    ),
    # Elementwise, Normalization, Softmax, RoPE, Attention
    SplitCase(
        "cal_affine_4096",
        "affine",
        "calibration",
        {"N": 4096},
        rationale="standard_4k_affine",
    ),
    SplitCase(
        "cal_rms_norm_128x4096",
        "rms_norm",
        "calibration",
        {"M": 128, "N": 4096},
        rationale="llama_prefill_rms_norm",
    ),
    SplitCase(
        "cal_layer_norm_128x4096",
        "layer_norm",
        "calibration",
        {"M": 128, "N": 4096},
        rationale="standard_prefill_layer_norm",
    ),
    SplitCase(
        "cal_softmax_4096x128",
        "softmax",
        "calibration",
        {"M": 4096, "N": 128},
        rationale="standard_row_softmax",
    ),
    SplitCase(
        "cal_rope_split_128x32x64",
        "rope_split",
        "calibration",
        {"T": 128, "H": 32, "P": 64},
        rationale="llama_rope_split",
    ),
    SplitCase(
        "cal_causal_attention_1x4x16x4x2x32",
        "causal_attention",
        "calibration",
        {"B": 1, "T": 4, "S": 16, "H": 4, "G": 2, "D": 32},
        rationale="standard_gqa_causal_attention",
    ),
    # Quantize / Dequantize / Vec-Dot / Projections
    SplitCase(
        "cal_q8_0_quantize_1x4096",
        "q8_0_quantize",
        "calibration",
        {"rows": 1, "K": 4096},
        rationale="standard_q8_0_activation_quantize",
    ),
    SplitCase(
        "cal_q8_k_quantize_1x4096",
        "q8_k_quantize",
        "calibration",
        {"rows": 1, "K": 4096},
        rationale="standard_q8_k_activation_quantize",
    ),
    SplitCase(
        "cal_q4_0_dequantize_1024x4096",
        "q4_0_dequantize",
        "calibration",
        {"rows": 1024, "K": 4096},
        rationale="standard_q4_0_dequantize",
    ),
    SplitCase(
        "cal_iq2_xxs_dequantize_1024x4096",
        "iq2_xxs_dequantize",
        "calibration",
        {"rows": 1024, "K": 4096},
        rationale="standard_iq2_xxs_codebook_dequantize",
    ),
    SplitCase(
        "cal_q4_0_dot_1x4096",
        "q4_0_dot",
        "calibration",
        {"rows": 1, "K": 4096},
        rationale="standard_q4_0_vec_dot",
    ),
    SplitCase(
        "cal_q4_0_dot_rows_4096x4096",
        "q4_0_dot_rows",
        "calibration",
        {"rows": 4096, "K": 4096},
        rationale="standard_q4_0_shared_activation_dots",
    ),
    SplitCase(
        "cal_q4_k_dot_1x4096",
        "q4_k_dot",
        "calibration",
        {"rows": 1, "K": 4096},
        rationale="standard_q4_k_vec_dot",
    ),
    SplitCase(
        "cal_q4_k_dot_rows_4096x4096",
        "q4_k_dot_rows",
        "calibration",
        {"rows": 4096, "K": 4096},
        rationale="standard_q4_k_shared_activation_dots",
    ),
    SplitCase(
        "cal_q6_k_dot_rows_4096x4096",
        "q6_k_dot_rows",
        "calibration",
        {"rows": 4096, "K": 4096},
        rationale="standard_q6_k_shared_activation_dots",
    ),
    SplitCase(
        "cal_q4_0_projection_decode_1x4096x4096",
        "q4_0_projection_decode",
        "calibration",
        {"M": 1, "N": 4096, "K": 4096},
        rationale="standard_q4_0_decode_projection",
    ),
    SplitCase(
        "cal_q4_0_projection_prefill_128x4096x4096",
        "q4_0_projection_prefill",
        "calibration",
        {"M": 128, "N": 4096, "K": 4096},
        rationale="standard_q4_0_prefill_projection",
    ),
    SplitCase(
        "cal_q4_k_projection_decode_1x4096x4096",
        "q4_k_projection_decode",
        "calibration",
        {"M": 1, "N": 4096, "K": 4096},
        rationale="standard_q4_k_decode_projection",
    ),
    SplitCase(
        "cal_q4_k_projection_prefill_128x4096x4096",
        "q4_k_projection_prefill",
        "calibration",
        {"M": 128, "N": 4096, "K": 4096},
        rationale="standard_q4_k_prefill_projection",
    ),
    SplitCase(
        "cal_q6_k_projection_prefill_128x4096x4096",
        "q6_k_projection_prefill",
        "calibration",
        {"M": 128, "N": 4096, "K": 4096},
        rationale="standard_q6_k_prefill_projection",
    ),
    SplitCase(
        "cal_q2_k_projection_prefill_128x4096x4096",
        "q2_k_projection_prefill",
        "calibration",
        {"M": 128, "N": 4096, "K": 4096},
        rationale="standard_q2_k_prefill_projection",
    ),
    SplitCase(
        "cal_f16_projection_prefill_128x4096x4096",
        "f16_projection_prefill",
        "calibration",
        {"M": 128, "N": 4096, "K": 4096},
        rationale="standard_f16_prefill_projection",
    ),
    SplitCase(
        "cal_ime_centered_4x16x4096",
        "ime_centered",
        "calibration",
        {"M": 4, "N": 16, "K": 4096},
        targets=_IME1_TARGETS,
        rationale="standard_ime1_tile",
    ),
    SplitCase(
        "cal_ime2_i8_prefill_4x32x512",
        "ime2_i8_prefill",
        "calibration",
        {"M": 4, "N": 32, "K": 512},
        targets=_IME2_TARGETS,
        rationale="standard_ime2_tile",
    ),
)


# Frozen holdout suite: prime, unaligned, tail-heavy, and cross-scale shapes.
# Strictly disjoint from CALIBRATION_CASES and from all default target catalog shapes.
HOLDOUT_CASES: tuple[SplitCase, ...] = (
    # Dense & BF16 GEMM (prime, unaligned 127x257, single-row-over-tile 33x512, cross-scale)
    SplitCase(
        "holdout_gemm_f32_5x19x37",
        "gemm_f32",
        "holdout",
        {"M": 5, "N": 19, "K": 37},
        rationale="prime_3d_tail_contraction",
    ),
    SplitCase(
        "holdout_gemm_f32_127x257x65",
        "gemm_f32",
        "holdout",
        {"M": 127, "N": 257, "K": 65},
        rationale="unaligned_127x257_boundary_tail",
    ),
    SplitCase(
        "holdout_gemm_f32_33x512x192",
        "gemm_f32",
        "holdout",
        {"M": 33, "N": 512, "K": 192},
        rationale="single_row_over_tile_33x512",
    ),
    SplitCase(
        "holdout_gemm_f32_7x113x509",
        "gemm_f32",
        "holdout",
        {"M": 7, "N": 113, "K": 509},
        rationale="cross_scale_prime_k_gemm",
    ),
    SplitCase(
        "holdout_gemm_bf16_f32_5x19x37",
        "gemm_bf16_f32",
        "holdout",
        {"M": 5, "N": 19, "K": 37},
        targets=_BF16_TARGETS,
        rationale="prime_3d_bf16_tail",
    ),
    SplitCase(
        "holdout_gemm_bf16_f32_33x257x129",
        "gemm_bf16_f32",
        "holdout",
        {"M": 33, "N": 257, "K": 129},
        targets=_BF16_TARGETS,
        rationale="unaligned_bf16_panel_tail",
    ),
    # Elementwise, Normalization, Softmax, RoPE, Attention
    SplitCase(
        "holdout_affine_4111",
        "affine",
        "holdout",
        {"N": 4111},
        rationale="prime_vector_tail_affine",
    ),
    SplitCase(
        "holdout_rms_norm_127x257",
        "rms_norm",
        "holdout",
        {"M": 127, "N": 257},
        rationale="unaligned_127x257_rms_norm",
    ),
    SplitCase(
        "holdout_rms_norm_33x512",
        "rms_norm",
        "holdout",
        {"M": 33, "N": 512},
        rationale="wave_tail_33x512_rms_norm",
    ),
    SplitCase(
        "holdout_layer_norm_19x1539",
        "layer_norm",
        "holdout",
        {"M": 19, "N": 1539},
        rationale="prime_rows_unaligned_width_layer_norm",
    ),
    SplitCase(
        "holdout_softmax_127x257",
        "softmax",
        "holdout",
        {"M": 127, "N": 257},
        rationale="unaligned_127x257_softmax",
    ),
    SplitCase(
        "holdout_softmax_33x512",
        "softmax",
        "holdout",
        {"M": 33, "N": 512},
        rationale="wave_tail_33x512_softmax",
    ),
    SplitCase(
        "holdout_rope_split_37x11x48",
        "rope_split",
        "holdout",
        {"T": 37, "H": 11, "P": 48},
        rationale="prime_tokens_heads_nonpow2_pair_rope",
    ),
    SplitCase(
        "holdout_causal_attention_1x5x37x6x2x48",
        "causal_attention",
        "holdout",
        {"B": 1, "T": 5, "S": 37, "H": 6, "G": 2, "D": 48},
        rationale="prime_seq_nonpow2_head_dim_gqa",
    ),
    # Quantize / Dequantize / Vec-Dot / Projections (prime rows/M/N & non-power-of-two block multiples)
    SplitCase(
        "holdout_q8_0_quantize_7x352",
        "q8_0_quantize",
        "holdout",
        {"rows": 7, "K": 352},
        rationale="prime_rows_11_blocks_q8_0",
    ),
    SplitCase(
        "holdout_q8_k_quantize_5x768",
        "q8_k_quantize",
        "holdout",
        {"rows": 5, "K": 768},
        rationale="prime_rows_3_superblocks_q8_k",
    ),
    SplitCase(
        "holdout_q4_0_dequantize_37x416",
        "q4_0_dequantize",
        "holdout",
        {"rows": 37, "K": 416},
        rationale="prime_rows_13_blocks_q4_0_dequant",
    ),
    SplitCase(
        "holdout_iq2_xxs_dequantize_19x768",
        "iq2_xxs_dequantize",
        "holdout",
        {"rows": 19, "K": 768},
        rationale="prime_rows_3_superblocks_iq2_xxs_dequant",
    ),
    SplitCase(
        "holdout_q4_0_dot_1x1184",
        "q4_0_dot",
        "holdout",
        {"rows": 1, "K": 1184},
        rationale="prime_block_count_37x32_q4_0_dot",
    ),
    SplitCase(
        "holdout_q4_0_dot_rows_257x1184",
        "q4_0_dot_rows",
        "holdout",
        {"rows": 257, "K": 1184},
        rationale="prime_rows_257_prime_blocks_q4_0_dot",
    ),
    SplitCase(
        "holdout_q4_k_dot_1x1792",
        "q4_k_dot",
        "holdout",
        {"rows": 1, "K": 1792},
        rationale="prime_superblock_count_7x256_q4_k_dot",
    ),
    SplitCase(
        "holdout_q4_k_dot_rows_127x1792",
        "q4_k_dot_rows",
        "holdout",
        {"rows": 127, "K": 1792},
        rationale="prime_rows_127_7_superblocks_q4_k_dot",
    ),
    SplitCase(
        "holdout_q6_k_dot_rows_113x1280",
        "q6_k_dot_rows",
        "holdout",
        {"rows": 113, "K": 1280},
        rationale="prime_rows_113_5_superblocks_q6_k_dot",
    ),
    SplitCase(
        "holdout_q4_0_projection_decode_1x257x1184",
        "q4_0_projection_decode",
        "holdout",
        {"M": 1, "N": 257, "K": 1184},
        rationale="prime_columns_257_decode_q4_0",
    ),
    SplitCase(
        "holdout_q4_0_projection_prefill_33x257x1184",
        "q4_0_projection_prefill",
        "holdout",
        {"M": 33, "N": 257, "K": 1184},
        rationale="tail_33x257_prefill_q4_0",
    ),
    SplitCase(
        "holdout_q4_k_projection_decode_1x257x1792",
        "q4_k_projection_decode",
        "holdout",
        {"M": 1, "N": 257, "K": 1792},
        rationale="prime_columns_257_decode_q4_k",
    ),
    SplitCase(
        "holdout_q4_k_projection_prefill_19x257x1280",
        "q4_k_projection_prefill",
        "holdout",
        {"M": 19, "N": 257, "K": 1280},
        rationale="prime_19x257_5_superblocks_prefill_q4_k",
    ),
    SplitCase(
        "holdout_q6_k_projection_prefill_17x193x768",
        "q6_k_projection_prefill",
        "holdout",
        {"M": 17, "N": 193, "K": 768},
        rationale="prime_17x193_3_superblocks_prefill_q6_k",
    ),
    SplitCase(
        "holdout_q2_k_projection_prefill_37x129x1280",
        "q2_k_projection_prefill",
        "holdout",
        {"M": 37, "N": 129, "K": 1280},
        rationale="unaligned_37x129_prefill_q2_k",
    ),
    SplitCase(
        "holdout_f16_projection_prefill_33x257x384",
        "f16_projection_prefill",
        "holdout",
        {"M": 33, "N": 257, "K": 384},
        rationale="tail_33x257_nonpow2_k_f16_projection",
    ),
    SplitCase(
        "holdout_ime_centered_12x48x768",
        "ime_centered",
        "holdout",
        {"M": 12, "N": 48, "K": 768},
        targets=_IME1_TARGETS,
        rationale="nonpow2_3_tile_ime1",
    ),
    SplitCase(
        "holdout_ime2_i8_prefill_12x96x768",
        "ime2_i8_prefill",
        "holdout",
        {"M": 12, "N": 96, "K": 768},
        targets=_IME2_TARGETS,
        rationale="nonpow2_3_tile_ime2",
    ),
)

ALL_SPLIT_CASES: tuple[SplitCase, ...] = (*CALIBRATION_CASES, *HOLDOUT_CASES)
_BY_ID: dict[str, SplitCase] = {item.id: item for item in ALL_SPLIT_CASES}
_SIGNATURE_TO_SPLIT: dict[tuple[str, tuple[tuple[str, int], ...]], str] = {
    item.signature_key: item.split for item in ALL_SPLIT_CASES
}


def split_cases(
    split: str,
    *,
    target: str | None = None,
    op: str | None = None,
) -> tuple[SplitCase, ...]:
    """Return the deterministic workload tuple for `calibration` or `holdout`."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    source = CALIBRATION_CASES if split == "calibration" else HOLDOUT_CASES
    selected = [
        item
        for item in source
        if (target is None or item.supports_target(target))
        and (op is None or item.op == op)
    ]
    return tuple(selected)


def get_split_case(case_id: str) -> SplitCase:
    """Look up a registered calibration/holdout SplitCase by deterministic ID."""
    if case_id not in _BY_ID:
        raise KeyError(f"unknown split workload ID {case_id!r}")
    return _BY_ID[case_id]


def resolve_split(
    workload: Mapping[str, Any],
    *,
    op: str | None = None,
    shape: Mapping[str, int] | None = None,
    default: str = "calibration",
) -> str:
    """Resolve and validate the split tag (`calibration` vs `holdout`) without leakage."""
    explicit_id = workload.get("split_case") or workload.get("batch")
    inferred_from_id: str | None = None
    if isinstance(explicit_id, str) and explicit_id in _BY_ID:
        inferred_from_id = _BY_ID[explicit_id].split

    resolved_op = op or workload.get("op") or workload.get("case")
    resolved_shape = shape if shape is not None else workload.get("shape")
    inferred_from_sig: str | None = None
    if isinstance(resolved_op, str) and isinstance(resolved_shape, Mapping) and resolved_shape:
        sig = (resolved_op, tuple(sorted((str(k), int(v)) for k, v in resolved_shape.items())))
        inferred_from_sig = _SIGNATURE_TO_SPLIT.get(sig)

    declared = workload.get("split")
    if declared is not None and declared not in SPLITS:
        raise ValueError(f"invalid split {declared!r}; expected 'calibration' or 'holdout'")

    effective = declared or inferred_from_id or inferred_from_sig or default
    if inferred_from_id is not None and effective != inferred_from_id:
        raise ValueError(
            f"split leakage rejected: workload {explicit_id!r} belongs to {inferred_from_id!r}, not {effective!r}"
        )
    if inferred_from_sig is not None and effective != inferred_from_sig:
        raise ValueError(
            f"split leakage rejected: ({resolved_op}, {dict(resolved_shape)}) belongs to "
            f"{inferred_from_sig!r}, not {effective!r}"
        )
    return effective


def catalog_split_suites(available_cases: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
    """Return per-target `calibration` and `holdout` suites with unique case names for weft_bench."""
    known = set(available_cases)
    suites: dict[str, list[dict[str, Any]]] = {}
    for split_name in SPLITS:
        seen_ops: set[str] = set()
        entries: list[dict[str, Any]] = []
        for item in split_cases(split_name):
            if item.op in known and item.op not in seen_ops:
                seen_ops.add(item.op)
                entries.append({"case": item.op, "shape": dict(item.shape)})
        suites[split_name] = entries
    return suites


def verify_splits_disjoint() -> dict[str, Any]:
    """Verify strict disjointness and weft_bench port legality across calibration and holdout."""
    from weft_bench.operators import get as get_operator
    from weft_bench.workloads import ports as workload_ports

    from .catalogs import target_catalog, target_names

    cal_ids = {c.id for c in CALIBRATION_CASES}
    hold_ids = {c.id for c in HOLDOUT_CASES}
    if len(cal_ids) != len(CALIBRATION_CASES) or len(hold_ids) != len(HOLDOUT_CASES):
        raise ValueError("duplicate SplitCase IDs detected")
    id_overlap = sorted(cal_ids & hold_ids)
    if id_overlap:
        raise ValueError(f"calibration and holdout share case IDs: {id_overlap}")

    cal_sigs = {c.signature_key for c in CALIBRATION_CASES}
    hold_sigs = {c.signature_key for c in HOLDOUT_CASES}
    sig_overlap = sorted(cal_sigs & hold_sigs)
    if sig_overlap:
        raise ValueError(f"calibration and holdout share (op, shape) signatures: {sig_overlap}")

    default_catalog_sigs: set[tuple[str, tuple[tuple[str, int], ...]]] = set()
    for tname in target_names():
        cat = target_catalog(tname)
        for cname, rec in cat["cases"].items():
            default_catalog_sigs.add((cname, tuple(sorted(rec["shape"].items()))))

    holdout_catalog_leak = sorted(hold_sigs & default_catalog_sigs)
    if holdout_catalog_leak:
        raise ValueError(
            f"frozen holdout shapes overlap default catalog shapes: {holdout_catalog_leak}"
        )

    for item in ALL_SPLIT_CASES:
        resolved = get_operator(item.op, item.shape)
        workload_ports(resolved)

    return {
        "disjoint": True,
        "calibration_count": len(CALIBRATION_CASES),
        "holdout_count": len(HOLDOUT_CASES),
        "id_overlap": [],
        "signature_overlap": [],
        "holdout_catalog_overlap": [],
    }
