"""Optional quartic mid-chord displacement for optimization candidates.

``parametrization_kwargs['sweep_rake']`` enables this layer with a dictionary:
``{'family': 'quartic_midchord', 'sweep_bounds': [-0.15, 0.15],
'rake_bounds': [-0.10, 0.10]}``. Bounds may also be (5, 2) arrays.
Controls are dimensionless fractions of the actual blade tip radius, ordered
as five sweep controls followed by five rake controls. Zero controls align the
geometric mid-chord line with the radial axis. Omitting the option preserves
all native offsets and the original design-vector layout.
"""

from math import comb

import numpy as np


def parameter_bounds(options):
    config = options.get("sweep_rake")
    if config is None:
        return np.empty((0, 2))
    if not isinstance(config, dict):
        raise ValueError("sweep_rake must be a configuration dictionary or None.")
    unknown = set(config) - {"family", "sweep_bounds", "rake_bounds"}
    if unknown:
        raise ValueError(f"Unknown sweep_rake options: {sorted(unknown)}")
    if config.get("family", "quartic_midchord") != "quartic_midchord":
        raise ValueError("Unsupported sweep_rake family; use quartic_midchord.")
    bounds = []
    for axis, default in [("sweep", (-0.15, 0.15)), ("rake", (-0.10, 0.10))]:
        values = np.asarray(config.get(axis + "_bounds", default), dtype=float)
        if values.shape == (2,):
            values = np.tile(values, (5, 1))
        if (
            values.shape != (5, 2)
            or not np.all(np.isfinite(values))
            or np.any(values[:, 0] >= values[:, 1])
        ):
            raise ValueError(
                f"{axis}_bounds must contain finite increasing pairs, shape (2,) or (5, 2)."
            )
        bounds.append(values)
    return np.vstack(bounds)


def base_options(options):
    return {key: value for key, value in options.items() if key != "sweep_rake"}


def offsets(radii, chords, twists, controls, hub_radius, tip_radius):
    controls = np.asarray(controls, dtype=float)
    if controls.shape != (10,) or not np.all(np.isfinite(controls)):
        raise ValueError("Sweep/rake requires ten finite controls.")
    if (
        not np.isfinite(hub_radius)
        or not np.isfinite(tip_radius)
        or not 0 <= hub_radius < tip_radius
    ):
        raise ValueError("Sweep/rake requires 0 <= hub_radius < tip_radius.")
    s = np.clip((np.asarray(radii) - hub_radius) / (tip_radius - hub_radius), 0.0, 1.0)
    basis = np.column_stack([comb(4, j) * s**j * (1 - s) ** (4 - j) for j in range(5)])
    theta = np.radians(twists)
    half_chord = 0.5 * np.asarray(chords)
    return (
        half_chord * np.cos(theta) + tip_radius * (basis @ controls[:5]),
        half_chord * np.sin(theta) + tip_radius * (basis @ controls[5:]),
    )


def apply(blade, controls):
    """Apply after all native shape/alignment operations, including FFD."""
    result = dict(blade)
    hub = float(blade["hub_radius"])
    tip = float(blade["tip_radius"])
    result["sweep"], result["rake"] = offsets(
        blade["r"], blade["chord"], blade["twist"], controls, hub, tip
    )
    result["section_alignment"] = "quartic_midchord"
    result["metadata"] = dict(blade.get("metadata", {}))
    result["metadata"]["sweep_rake"] = {
        "family": "quartic_midchord",
        "sweep_controls_over_radius": controls[:5].tolist(),
        "rake_controls_over_radius": controls[5:].tolist(),
        "hub_radius_m": hub,
        "tip_radius_m": tip,
        "hub_extension": "constant_midchord_displacement",
    }
    return result
