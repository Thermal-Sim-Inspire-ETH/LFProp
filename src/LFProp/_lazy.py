"""Deferred package exports, so compute dependencies load only when used."""

from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Any


def lazy_exports(
    namespace: dict[str, Any],
    exports: Mapping[str, tuple[str, str | None]],
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Return module ``__getattr__`` and ``__dir__`` functions for a package.

    ``exports`` maps each public name to a relative module and an attribute in
    it; an attribute of None exports the module itself.
    """
    package = namespace["__name__"]

    def __getattr__(name: str) -> Any:
        try:
            module_name, attribute_name = exports[name]
        except KeyError as exc:
            raise AttributeError(
                f"module {package!r} has no attribute {name!r}"
            ) from exc
        value = import_module(module_name, package)
        if attribute_name is not None:
            value = getattr(value, attribute_name)
        namespace[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted({*namespace, *exports})

    return __getattr__, __dir__
