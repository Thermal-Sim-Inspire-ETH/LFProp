"""Included APC propeller geometries."""

import json
from importlib.resources import files

import numpy as np


def available_apc() -> list[str]:
    """Names of bundled APC blades; loading never requires network access."""
    return list(json.loads(files("lfprop_lite").joinpath("data/apc/catalog.json").read_text()))


def load_apc(names="10x7E"):
    """Load one APC geometry, or a named collection from a sequence of names.

    Names are case insensitive. Each call returns independent writable arrays.
    Original aerodynamic stations are retained, with an interpolated hub station.
    """
    catalog = json.loads(files("lfprop_lite").joinpath("data/apc/catalog.json").read_text())
    if not isinstance(names, str):
        return {name: load_apc(name) for name in names}
    lookup = {name.casefold(): name for name in catalog}
    try:
        name = lookup[names.strip().casefold()]
    except KeyError as exc:
        raise ValueError(f"Unknown APC blade {names!r}. Available: {', '.join(catalog)}") from exc
    resource = files("lfprop_lite").joinpath(f"data/apc/{name}.npz")
    with resource.open("rb") as handle, np.load(handle, allow_pickle=False) as archive:
        blade = {key: archive[key].copy() for key in archive.files}
    for key in ("hub_radius", "tip_radius"):
        blade[key] = float(blade[key])
    blade["n_blades"] = int(blade["n_blades"])
    blade["metadata"] = {"name": f"APC {name}", "catalog": catalog[name]}
    return blade
