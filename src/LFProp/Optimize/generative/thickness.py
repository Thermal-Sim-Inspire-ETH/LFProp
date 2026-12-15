"""Smooth spanwise thickness targets and camber-preserving profile scaling."""

import numpy as np

FAMILY = "bounded_bernstein_exponential"
LEGACY_FAMILY = "smooth_stretched_exponential"
PARAMETERS = ("root", "tip", "rate", "power", "shoulder")
DEFAULT_BOUNDS = ((0.04, 0.55), (0.03, 0.18), (0.1, 40.0), (0.2, 5.0), (0.03, 0.55))


def parameter_names(options):
    return (
        PARAMETERS
        if options.get("thickness_parametrization", FAMILY) == FAMILY
        else PARAMETERS[:4] + ("q",)
    )


def enabled(options):
    family = options.get("thickness_parametrization")
    if family in (None, "none"):
        return False
    if family not in (FAMILY, LEGACY_FAMILY):
        raise ValueError(f"Unknown thickness_parametrization: {family!r}.")
    return True


def parameter_bounds(options):
    legacy = options.get("thickness_parametrization", FAMILY) == LEGACY_FAMILY
    if not legacy and "thickness_q_bounds" in options:
        raise ValueError(
            "The bounded thickness law uses thickness_shoulder_bounds, not thickness_q_bounds."
        )
    defaults = DEFAULT_BOUNDS[:4] + (((-1.0, 60.0),) if legacy else DEFAULT_BOUNDS[4:])
    bounds = np.asarray(
        [
            options.get(f"thickness_{name}_bounds", default)
            for name, default in zip(parameter_names(options), defaults)
        ],
        dtype=float,
    )
    if (
        bounds.shape != (5, 2)
        or not np.isfinite(bounds).all()
        or np.any(bounds[:, 0] >= bounds[:, 1])
    ):
        raise ValueError("Thickness bounds must be finite, increasing pairs.")
    if np.any(bounds[:4, 0] <= 0) or (
        bounds[4, 0] < -1 if legacy else bounds[4, 0] <= 0
    ):
        raise ValueError("Thickness controls must be positive; legacy q must be >= -1.")
    return bounds


def thickness_ratio(span, parameters, *, family=FAMILY):
    s = np.asarray(span, dtype=float)
    values = np.asarray(parameters, dtype=float)
    if values.shape != (5,) or not np.isfinite(values).all():
        raise ValueError("Expected five finite thickness parameters.")
    if family not in (FAMILY, LEGACY_FAMILY):
        raise ValueError(f"Unknown thickness family: {family!r}.")
    root, tip, rate, power, shoulder = values
    legacy = family == LEGACY_FAMILY
    if min(root, tip, rate, power) <= 0 or (shoulder < -1 if legacy else shoulder <= 0):
        raise ValueError(
            "Positive thickness controls required; legacy q must be >= -1."
        )
    if not np.isfinite(s).all() or np.any((s < 0) | (s > 1)):
        raise ValueError("Thickness span coordinates must lie in [0, 1].")
    phi = ((s + 0.01) ** power - 0.01**power) / (1.01**power - 0.01**power)
    weight = np.exp(-rate * phi) * (-np.expm1(-rate * (1 - phi))) / (-np.expm1(-rate))
    if legacy:
        return tip * (1 - weight) + root * (1 + shoulder * s) * weight
    # Nonnegative Bernstein weights sum to one: no clipping or rejection needed.
    return (
        root * weight**2
        + 2 * shoulder * weight * (1 - weight)
        + tip * (1 - weight) ** 2
    )


def distribution_metadata(parameters, options):
    return {
        "family": options.get("thickness_parametrization", FAMILY),
        "epsilon": 0.01,
        "parameters": np.asarray(parameters, dtype=float).tolist(),
        "parameter_order": list(parameter_names(options)),
        "span_coordinate": "(r-r_hub)/(r_tip-r_hub)",
        "scaling": "half_thickness_about_unchanged_resampled_camber",
    }


def scale_airfoils(profiles, targets):
    """Resample on paired cosine stations and scale half-thickness only.

    A single leading-edge vertex avoids zero-length edges. Even input point
    counts gain one vertex so both surfaces share identical chordwise stations.
    """
    profiles = np.asarray(profiles, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if (
        profiles.ndim != 3
        or profiles.shape[2] != 2
        or targets.shape != (len(profiles),)
    ):
        raise ValueError(
            "Profiles and thickness targets must have matching section counts."
        )
    if (
        not np.isfinite(profiles).all()
        or not np.isfinite(targets).all()
        or np.any(targets <= 0)
    ):
        raise ValueError(
            "Airfoil coordinates must be finite and thickness targets positive."
        )
    count = (profiles.shape[1] + 2) // 2
    grid = 0.5 * (1 - np.cos(np.linspace(0, np.pi, count)))
    result = []
    for profile, target in zip(profiles, targets):
        le = int(np.argmin(profile[:, 0]))
        surfaces = []
        for side in (profile[: le + 1], profile[le:]):
            order = np.argsort(side[:, 0], kind="stable")
            x, indices = np.unique(side[order, 0], return_index=True)
            if len(x) < 2 or x[0] > 1e-7 or x[-1] < 1 - 1e-7:
                raise ValueError("Airfoil surfaces must span normalized chord [0, 1].")
            surfaces.append(np.interp(grid, x, side[order, 1][indices]))
        upper, lower = np.maximum(*surfaces), np.minimum(*surfaces)
        camber = (upper + lower) / 2
        half = (upper - lower) / 2
        peak = 2 * half.max()
        if peak <= 1e-12:
            raise ValueError("Cannot scale a zero-thickness airfoil.")
        half *= target / peak
        result.append(
            np.concatenate(
                [
                    np.column_stack([grid, camber + half])[::-1],
                    np.column_stack([grid, camber - half])[1:],
                ]
            )
        )
    return np.asarray(result)
