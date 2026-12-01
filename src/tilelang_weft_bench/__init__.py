"""TileLang-Weft 2.0 benchmark catalogs, splits, and CompilerInfra 0.6.0 adapter."""

from __future__ import annotations

from typing import Any

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "bench_describe",
    "bench_list",
    "measure",
]


def __getattr__(name: str) -> Any:
    if name in ("bench_describe", "bench_list", "measure"):
        from . import compilerinfra_adapter

        return getattr(compilerinfra_adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

