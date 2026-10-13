from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

ArrayLike = NDArray[np.floating] | Sequence[float]
DEFAULT_NURBS_CONTROL_POINTS = 5
APC_10X7E_HUB_RADIUS = 0.01016
APC_10X7E_ROOT_CHORD = 0.01677416


def generate_bounds(
    parametrization: str,
    latent_dim: int,
    noise_dim: int = 0,
    *,
    n_airfoils: int = 2,
    latent_bounds: ArrayLike = (0.0, 1.0),
    **parametrization_kwargs,
) -> NDArray[np.floating]:
    """Generate parameter bounds for optimization by parametrization mode.

    The GAN dimensions are always first, grouped by spanwise anchor as
    ``[c_0, z_0, ..., c_n, z_n]``, followed by geometry-specific bounds.

    Args:
        parametrization: Parametrization mode (``parametric``, ``pca``,
            ``nurbs``, ``area_spline``, ``apc_bezier``, or ``apc_continuous``).
        latent_dim: Latent dimension used by the GAN for airfoil generation.
        noise_dim: Noise dimension used by the GAN for airfoil generation.
        n_airfoils: Number of independently parametrized GAN anchors.
        latent_bounds: Bounds used by the GAN for each latent dimension.
        **parametrization_kwargs: Parametrization-specific keyword arguments.

    Parametrization-specific kwargs:
        For 'parametric':
            twist_root_bounds (tuple): Bounds for root twist (default: (20, 60)).
            twist_tip_bounds (tuple): Bounds for tip twist (default: (1, 20)).
            chord_root_bounds (tuple): Bounds for root chord (default: (0.01, 0.03)).
            chord_tip_bounds (tuple): Bounds for tip chord (default: (0.002, 0.01)).

        For 'pca':
            pca_path (str | Path): Path to the saved PCA npz file.
            n_pca_components (int): Number of PCA parameters for chord and twist.

        For 'nurbs':
            n_nurbs_control_points (int): Number of NURBS control points for chord and twist
                (default: 5).
            twist_nurbs_bounds (tuple): Bounds for twist control points (default: (10, 60)).
            chord_nurbs_bounds (tuple): Bounds for chord control points (default: (1e-3, 3e-2)).

        For 'area_spline':
            n_spline_control_points (int): Number of B-spline control points
                for both chord and twist (default: 6). Chord uses one peak
                selector plus one positive ratio per neighboring pair. Twist
                uses normalized root/tip controls plus positive spanwise drops.
                Both use one optimizer variable per control point.

        For 'apc_bezier':
            Nine chord variables define a nonnegative, single-peaked degree-9
            Bezier curve in metres. Its root chord is fixed to the first 10x7E
            station outside the physical hub, its tip chord is fixed to zero,
            and its peak chord is independent of blade radius. Four twist
            variables define a decreasing inverse-power law: tip twist,
            positive root-to-tip twist difference, exponent, and offset.

        For 'apc_continuous':
            Nine equally bounded offsets to APC-fitted Bernstein coefficients
            define the logarithm of a positive derivative factor. A tenth
            variable sets the root chord; the tip chord remains zero. Four
            twist variables use the APC law: tip twist, positive root-to-tip
            twist difference, exponent, and offset.

        For GAN noise (all modes):
            z_bounds (tuple): Bounds for noise dimensions (default: (-1.5, 1.5)).

    Returns:
        Array of shape (n_params, 2) with lower/upper bounds for each parameter.
        All modes start with ``n_airfoils * (latent_dim + noise_dim)`` rows.
    """
    normalized_parametrization = parametrization.strip().lower()
    latent_bounds_array = np.asarray(latent_bounds, dtype=float)
    if latent_bounds_array.shape != (2,):
        raise ValueError("latent_bounds must contain exactly two values.")
    if not np.all(np.isfinite(latent_bounds_array)):
        raise ValueError("latent_bounds must contain only finite values.")
    if latent_bounds_array[0] > latent_bounds_array[1]:
        raise ValueError("latent_bounds lower value must not exceed its upper value.")

    if (
        isinstance(n_airfoils, (bool, np.bool_))
        or not isinstance(n_airfoils, (int, np.integer))
        or n_airfoils < 1
    ):
        raise ValueError("n_airfoils must be an integer greater than or equal to 1.")
    n_airfoil_params = n_airfoils * (latent_dim + noise_dim)
    z_bounds = parametrization_kwargs.get("z_bounds", (-1.5, 1.5))

    def _set_airfoil_bounds(bounds_array: NDArray[np.floating]) -> None:
        offset = 0
        for _ in range(n_airfoils):
            bounds_array[offset : offset + latent_dim] = latent_bounds_array
            offset += latent_dim
            if noise_dim > 0:
                bounds_array[offset : offset + noise_dim] = z_bounds
                offset += noise_dim

    if normalized_parametrization == "parametric":
        # Airfoil parameters + 7 geometric parameters
        twist_root_bounds = parametrization_kwargs.get("twist_root_bounds", (20, 60))
        twist_tip_bounds = parametrization_kwargs.get("twist_tip_bounds", (1, 20))
        chord_root_bounds = parametrization_kwargs.get(
            "chord_root_bounds", (0.01, 0.03)
        )
        chord_tip_bounds = parametrization_kwargs.get("chord_tip_bounds", (0.002, 0.01))

        n_params = n_airfoil_params + 7
        bounds = np.zeros((n_params, 2))

        _set_airfoil_bounds(bounds)

        # Geometric parameters
        bounds[n_airfoil_params + 0] = chord_root_bounds
        bounds[n_airfoil_params + 1] = (1, 50)
        bounds[n_airfoil_params + 2] = chord_tip_bounds
        bounds[n_airfoil_params + 3] = (-0.005, 0.02)
        bounds[n_airfoil_params + 4] = twist_root_bounds
        bounds[n_airfoil_params + 5] = (0.1, 10)
        bounds[n_airfoil_params + 6] = twist_tip_bounds

        return bounds

    if normalized_parametrization == "pca":
        # Airfoil parameters + PCA parameters (chord + twist)
        pca_path = parametrization_kwargs.get("pca_path")
        n_pca_components = parametrization_kwargs.get("n_pca_components", 3)

        if pca_path is None:
            raise ValueError("pca_path must be provided for PCA parametrization")

        pca_data = np.load(pca_path)
        chord_bounds_pca = pca_data["chord_bounds"]  # shape (2, n_components)
        twist_bounds_pca = pca_data["twist_bounds"]  # shape (2, n_components)

        n_params = n_airfoil_params + 2 * n_pca_components
        bounds = np.zeros((n_params, 2))

        _set_airfoil_bounds(bounds)

        # PCA components for chord
        bounds[n_airfoil_params : n_airfoil_params + n_pca_components, 0] = (
            chord_bounds_pca[0, :n_pca_components]
        )
        bounds[n_airfoil_params : n_airfoil_params + n_pca_components, 1] = (
            chord_bounds_pca[1, :n_pca_components]
        )

        # PCA components for twist
        bounds[
            n_airfoil_params + n_pca_components : n_airfoil_params
            + 2 * n_pca_components,
            0,
        ] = twist_bounds_pca[0, :n_pca_components]
        bounds[
            n_airfoil_params + n_pca_components : n_airfoil_params
            + 2 * n_pca_components,
            1,
        ] = twist_bounds_pca[1, :n_pca_components]

        return bounds

    if normalized_parametrization == "nurbs":
        # Airfoil parameters + NURBS control points (chord + twist)
        n_nurbs_control_points = parametrization_kwargs.get(
            "n_nurbs_control_points",
            DEFAULT_NURBS_CONTROL_POINTS,
        )
        if (
            isinstance(n_nurbs_control_points, (bool, np.bool_))
            or not isinstance(n_nurbs_control_points, (int, np.integer))
            or n_nurbs_control_points <= 0
        ):
            raise ValueError("n_nurbs_control_points must be a positive integer.")
        twist_nurbs_bounds = parametrization_kwargs.get("twist_nurbs_bounds", (10, 60))
        chord_nurbs_bounds = parametrization_kwargs.get(
            "chord_nurbs_bounds", (1e-3, 3e-2)
        )

        n_params = n_airfoil_params + 2 * n_nurbs_control_points
        bounds = np.zeros((n_params, 2))

        _set_airfoil_bounds(bounds)

        # Chord control points
        bounds[n_airfoil_params : n_airfoil_params + n_nurbs_control_points] = (
            chord_nurbs_bounds
        )

        # Twist control points
        bounds[
            n_airfoil_params + n_nurbs_control_points : n_airfoil_params
            + 2 * n_nurbs_control_points
        ] = twist_nurbs_bounds

        return bounds

    if normalized_parametrization == "area_spline":
        n_spline_control_points = parametrization_kwargs.get(
            "n_spline_control_points",
            6,
        )
        if (
            isinstance(n_spline_control_points, (bool, np.bool_))
            or not isinstance(n_spline_control_points, (int, np.integer))
            or n_spline_control_points < 3
        ):
            raise ValueError(
                "n_spline_control_points must be an integer of at least 3."
            )

        # Chord controls are positive and single-peaked; twist controls decrease
        # monotonically. Their normalized variables do not impose physical
        # pointwise bounds, and chord scale is fixed later by planform area.
        n_params = n_airfoil_params + 2 * n_spline_control_points
        bounds = np.zeros((n_params, 2))
        _set_airfoil_bounds(bounds)
        bounds[n_airfoil_params:] = (0.0, 1.0)
        return bounds

    if normalized_parametrization in {"apc_bezier", "apc_continuous"}:
        n_bezier_control_points = parametrization_kwargs.get(
            "n_bezier_control_points",
            10,
        )
        if (
            isinstance(n_bezier_control_points, (bool, np.bool_))
            or not isinstance(n_bezier_control_points, (int, np.integer))
            or n_bezier_control_points != 10
        ):
            raise ValueError(
                "n_bezier_control_points must be 10 for the APC-inferred "
                "degree-9 parametrization."
            )

        if normalized_parametrization == "apc_continuous":
            chord_bounds = np.asarray(
                parametrization_kwargs.get("chord_log_q_offset_bounds", (-2.0, 2.0)),
                dtype=float,
            )
            if (
                chord_bounds.shape != (2,)
                or not np.all(np.isfinite(chord_bounds))
                or chord_bounds[0] >= chord_bounds[1]
            ):
                raise ValueError(
                    "chord_log_q_offset_bounds must contain two finite, "
                    "strictly increasing values."
                )
            root_chord_bounds = np.asarray(
                parametrization_kwargs.get("chord_root_bounds", (0.005, 0.03)),
                dtype=float,
            )
            if (
                root_chord_bounds.shape != (2,)
                or not np.all(np.isfinite(root_chord_bounds))
                or root_chord_bounds[0] <= 0.0
                or root_chord_bounds[0] >= root_chord_bounds[1]
            ):
                raise ValueError(
                    "chord_root_bounds must contain two positive, finite, "
                    "strictly increasing values."
                )
        inferred_bounds = (
            parametrization_kwargs.get(
                "chord_peak_fraction_bounds",
                (0.0, 1.0),
            ),
            parametrization_kwargs.get(
                "chord_peak_bounds",
                (APC_10X7E_ROOT_CHORD, 0.12),
            ),
        )
        twist_parametrization = parametrization_kwargs.get(
            "twist_parametrization", "inverse_power"
        )
        if twist_parametrization == "peak_tail":
            twist_bounds = (
                parametrization_kwargs.get("twist_peak_bounds", (10.0, 60.0)),
                parametrization_kwargs.get("twist_tip_bounds", (0.0, 20.0)),
                parametrization_kwargs.get("twist_peak_span_bounds", (0.05, 0.20)),
                parametrization_kwargs.get("twist_exponent_bounds", (0.5, 4.0)),
            )
            named_bounds = (
                ("twist_peak_bounds", twist_bounds[0]),
                ("twist_tip_bounds", twist_bounds[1]),
                ("twist_peak_span_bounds", twist_bounds[2]),
                ("twist_exponent_bounds", twist_bounds[3]),
            )
        else:
            twist_bounds = (
                parametrization_kwargs.get("twist_tip_bounds", (5.6191, 19.1600)),
                parametrization_kwargs.get(
                    "twist_root_tip_difference_bounds", (5.3165, 47.4815)
                ),
                parametrization_kwargs.get("twist_exponent_bounds", (0.05, 7.66838106)),
                parametrization_kwargs.get("twist_offset_bounds", (0.13449954, 2.0)),
            )
            named_bounds = (
                ("twist_tip_bounds", twist_bounds[0]),
                ("twist_root_tip_difference_bounds", twist_bounds[1]),
                ("twist_exponent_bounds", twist_bounds[2]),
                ("twist_offset_bounds", twist_bounds[3]),
            )
        if normalized_parametrization == "apc_bezier":
            named_bounds = (
                ("chord_peak_fraction_bounds", inferred_bounds[0]),
                ("chord_peak_bounds", inferred_bounds[1]),
            ) + named_bounds
        validated = {}
        for name, values in named_bounds:
            pair = np.asarray(values, dtype=float)
            if (
                pair.shape != (2,)
                or not np.all(np.isfinite(pair))
                or pair[0] >= pair[1]
            ):
                raise ValueError(
                    f"{name} must contain two finite, strictly increasing values."
                )
            validated[name] = pair
        if normalized_parametrization == "apc_bezier":
            if validated["chord_peak_fraction_bounds"][0] < 0.0 or (
                validated["chord_peak_fraction_bounds"][1] > 1.0
            ):
                raise ValueError("chord_peak_fraction_bounds must remain within [0, 1].")
            if validated["chord_peak_bounds"][0] < APC_10X7E_ROOT_CHORD:
                raise ValueError(
                    "chord_peak_bounds must not fall below the fixed 10x7E root "
                    f"chord ({APC_10X7E_ROOT_CHORD:.8f} m)."
                )
        if twist_parametrization == "peak_tail":
            if validated["twist_peak_span_bounds"][0] <= 0.0 or validated[
                "twist_peak_span_bounds"
            ][1] >= 1.0:
                raise ValueError("twist_peak_span_bounds must remain within (0, 1).")
        elif validated["twist_root_tip_difference_bounds"][0] <= 0.0:
            raise ValueError(
                "twist_root_tip_difference_bounds must be positive to retain "
                "decreasing twist profiles."
            )
        if validated["twist_exponent_bounds"][0] <= 0.0:
            raise ValueError("twist_exponent_bounds must be positive.")
        if twist_parametrization != "peak_tail" and validated["twist_offset_bounds"][0] < 0.0:
            raise ValueError("twist_offset_bounds must be nonnegative.")

        # The root and tip controls are fixed. The peak location and magnitude
        # plus seven shape coordinates define the remaining chord controls.
        n_chord_variables = (
            n_bezier_control_points
            if normalized_parametrization == "apc_continuous"
            else n_bezier_control_points - 1
        )
        n_twist_variables = 4
        n_params = n_airfoil_params + n_chord_variables + n_twist_variables
        bounds = np.zeros((n_params, 2))
        _set_airfoil_bounds(bounds)
        offset = n_airfoil_params
        if normalized_parametrization == "apc_bezier":
            bounds[offset] = validated["chord_peak_fraction_bounds"]
            bounds[offset + 1] = validated["chord_peak_bounds"]
            bounds[offset + 2 : offset + n_chord_variables] = (0.0, 1.0)
        else:
            bounds[offset : offset + 9] = chord_bounds
            bounds[offset + 9] = root_chord_bounds
        offset += n_chord_variables
        bounds[offset] = validated[named_bounds[0][0]]
        bounds[offset + 1] = validated[named_bounds[1][0]]
        bounds[offset + 2] = validated[named_bounds[2][0]]
        bounds[offset + 3] = validated[named_bounds[3][0]]
        return bounds

    raise ValueError(
        f"Unknown parametrization mode: {parametrization}. "
        'Must be "parametric", "pca", "nurbs", "area_spline", or '
        '"apc_bezier", or "apc_continuous".'
    )
