"""Unified propeller analysis and optimization package."""

from ._lazy import lazy_exports

__all__ = ["Analyze", "Optimize", "Propeller"]

__getattr__, __dir__ = lazy_exports(
    globals(),
    {
        "Analyze": (".Analyze", None),
        "Optimize": (".Optimize", None),
        "Propeller": (".propeller", "Propeller"),
    },
)
