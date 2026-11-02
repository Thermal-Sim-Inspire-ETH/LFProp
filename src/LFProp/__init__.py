"""Unified propeller analysis and optimization package."""

from importlib import import_module
from typing import Any

__all__ = ["Analyze", "Optimize", "Propeller"]


def __getattr__(name: str) -> Any:
    """Load compute dependencies only when their public API is requested."""
    if name in ("Analyze", "Optimize"):
        value = import_module(f".{name}", __name__)
    elif name == "Propeller":
        value = import_module(".propeller", __name__).Propeller
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
