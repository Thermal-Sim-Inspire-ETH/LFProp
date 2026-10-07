"""Generate analysis-ready propeller geometries from optimization vectors."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.interpolate import BSpline

from .airfoil_generator import AirfoilGenerator

ArrayLike = NDArray[np.floating] | Sequence[float]
BladeDict = dict[str, Any]
BladeDictOrList = BladeDict | list[BladeDict]
HUB_GEOMETRY_TYPES = {
    "-PERF": [1 / 2, 0.15, 0.5],
    "E-PERF": [0.8 / 2, 0.15, 0.4],
    "MR-PERF": [0.65 / 2, 0.15, 0.35],
    "WE-PERF": [0.8 / 2, 0.15, 0.41],
    "SF-PERF": [0.5 / 2, 0.15, 0.3],
    "EP-PERF": [0.8 / 2, 0.15, 0.38],
    "C-PERF": [1 / 2, 5 / 16, 0.56],
}
DEFAULT_HUB_GEOMETRY_KEY = "E-PERF"


def _compute_centroid(x_coords: np.ndarray, y_coords: np.ndarray) -> np.ndarray:
    """Return the area centroid of a closed or open polygon."""
    x = np.asarray(x_coords, dtype=float)
    y = np.asarray(y_coords, dtype=float)
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    signed_area = 0.5 * np.sum(cross)
    if abs(signed_area) <= np.finfo(float).eps:
        return np.array([np.mean(x), np.mean(y)], dtype=float)
    return np.array(
        [
            np.sum((x + np.roll(x, -1)) * cross) / (6.0 * signed_area),
            np.sum((y + np.roll(y, -1)) * cross) / (6.0 * signed_area),
        ],
        dtype=float,
    )


def twist_function(
    r: NDArray[np.floating],
    r_hub: float,
    r_tip: float,
    twist_params: ArrayLike,
) -> NDArray[np.floating]:
    """Compute the twist distribution across the span.

    Args:
        r: Radial stations along the blade span.
        r_hub: Hub radius.
        r_tip: Tip radius.
        twist_params: Parameters with shape (n_samples, 3) as (a, b, c).

    Returns:
        Array of twist angles with shape (n_samples, n_sections).
    """
    params = np.asarray(twist_params)
    if params.ndim == 1:
        params = params[np.newaxis, :]
    if params.shape[1] != 3:
        raise ValueError("twist_params must have shape (n_samples, 3).")

    a = params[:, 0]
    b = params[:, 1]
    c = params[:, 2]

    x_ratio = (r - r_hub) / (r_tip - r_hub)
    x_ratio = x_ratio[np.newaxis, :]
    a = np.asarray(a)[:, np.newaxis]
    b = np.asarray(b)[:, np.newaxis]
    c = np.asarray(c)[:, np.newaxis]
    return a * (1 - x_ratio**b) + c * x_ratio**b


def chord_function(
    r: NDArray[np.floating],
    r_hub: float,
    r_tip: float,
    chord_params: ArrayLike,
) -> NDArray[np.floating]:
    """Compute the chord distribution across the span.

    Args:
        r: Radial stations along the blade span.
        r_hub: Hub radius.
        r_tip: Tip radius.
        chord_params: Parameters with shape (n_samples, 4) as (a, b, c, d).

    Returns:
        Array of chord values with shape (n_samples, n_sections).
    """
    params = np.asarray(chord_params)
    if params.ndim == 1:
        params = params[np.newaxis, :]
    if params.shape[1] != 4:
        raise ValueError("chord_params must have shape (n_samples, 4).")

    a = params[:, 0]
    b = params[:, 1]
    c = params[:, 2]
    d = params[:, 3]

    x_ratio = (r - r_hub) / (r_tip - r_hub)
    x_ratio = x_ratio[np.newaxis, :]
    a = np.asarray(a)[:, np.newaxis]
    b = np.asarray(b)[:, np.newaxis]
    c = np.asarray(c)[:, np.newaxis]
    d = np.asarray(d)[:, np.newaxis]
    return a * (1 - x_ratio**b) + c * x_ratio**b - d * x_ratio * np.log(x_ratio)


def nurbs_function(
    r: NDArray[np.floating],
    r_hub: float,
    r_tip: float,
    control_points: ArrayLike,
    degree: int = 3,
) -> NDArray[np.floating]:
    """Compute distribution using NURBS (B-spline) with uniformly distributed control points.

    Args:
        r: Radial stations along the blade span.
        r_hub: Hub radius.
        r_tip: Tip radius.
        control_points: Control point values with shape (n_samples, n_control_points).
        degree: Degree of the B-spline curve (default 3 for cubic).

    Returns:
        Array of values with shape (n_samples, n_sections).
    """
    ctrl_pts = np.asarray(control_points)
    if ctrl_pts.ndim == 1:
        ctrl_pts = ctrl_pts[np.newaxis, :]

    n_control_points = ctrl_pts.shape[1]

    # Normalize span coordinate
    x_ratio = (r - r_hub) / (r_tip - r_hub)

    # Create uniform knot vector for B-spline
    # For n control points and degree k, we need n+k+1 knots
    k = min(degree, n_control_points - 1)

    # Clamped knot vector: k+1 zeros, internal knots (excluding endpoints), k+1 ones
    # Number of internal knots: n - k - 1
    if n_control_points > k + 1:
        # Generate internal knots, excluding the endpoints
        internal_knots = np.linspace(0, 1, n_control_points - k + 1)[1:-1]
    else:
        internal_knots = np.array([])

    knots = np.concatenate([np.zeros(k + 1), internal_knots, np.ones(k + 1)])

    # Evaluate B-spline for each sample
    result = np.zeros((ctrl_pts.shape[0], len(r)))
    for i in range(ctrl_pts.shape[0]):
        bspline = BSpline(knots, ctrl_pts[i], k)
        result[i] = bspline(x_ratio)

    return result


def _centroid_aligned_sweep_and_rake(
    airfoils: NDArray[np.floating],
    chords: NDArray[np.floating],
    twists: NDArray[np.floating],
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Place each scaled and twisted section centroid on the spanwise axis."""
    sweep = np.empty(len(airfoils), dtype=float)
    rake = np.empty(len(airfoils), dtype=float)

    for index, (section, chord, twist) in enumerate(zip(airfoils, chords, twists)):
        theta = np.radians(float(twist))
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        x_local = np.asarray(section[:, 0], dtype=float) * float(chord)
        z_local = np.asarray(section[:, 1], dtype=float) * float(chord)
        x_body = cos_t * x_local + sin_t * z_local
        z_body = -sin_t * x_local + cos_t * z_local

        centroid_x, centroid_z = _compute_centroid(x_body, z_body)
        sweep[index] = centroid_x
        rake[index] = -centroid_z

    return sweep, rake


def _sample_spanwise_airfoils(
    gan: AirfoilGenerator,
    codes: NDArray[np.floating],
    percent_span: NDArray[np.floating],
    latent_dim: int,
    interpolation: str,
) -> NDArray[np.floating]:
    """Construct section airfoils from uniformly spaced GAN-code anchors."""
    batch_size, n_anchors, code_dim = codes.shape
    anchor_coordinate = np.clip(percent_span, 0.0, 1.0) * (n_anchors - 1)
    lower = np.floor(anchor_coordinate).astype(int)
    upper = np.minimum(lower + 1, n_anchors - 1)
    local_fraction = anchor_coordinate - lower

    if interpolation == "coordinates":
        anchor_airfoils = _decode_gan_codes(
            gan,
            codes.reshape(-1, code_dim),
            latent_dim,
        ).reshape(batch_size, n_anchors, -1, 2)
        fraction = local_fraction.reshape(1, len(percent_span), 1, 1)
        return (
            anchor_airfoils[:, lower] * (1.0 - fraction)
            + anchor_airfoils[:, upper] * fraction
        )

    start_codes = codes[:, lower, :]
    end_codes = codes[:, upper, :]
    interpolated_codes = _slerp(
        start_codes,
        end_codes,
        local_fraction[np.newaxis, :, np.newaxis],
    )
    return _decode_gan_codes(
        gan,
        interpolated_codes.reshape(-1, code_dim),
        latent_dim,
    ).reshape(batch_size, len(percent_span), -1, 2)


def _decode_gan_codes(
    gan: AirfoilGenerator,
    codes: NDArray[np.floating],
    latent_dim: int,
) -> NDArray[np.floating]:
    latent = codes[:, :latent_dim]
    noise = codes[:, latent_dim:] if codes.shape[1] > latent_dim else None
    airfoils = gan.get_airfoil(latent, noise)
    if torch.is_tensor(airfoils):
        airfoils = airfoils.detach().cpu().numpy()
    airfoils = np.asarray(airfoils, dtype=float)
    if airfoils.ndim == 2:
        airfoils = airfoils[np.newaxis, ...]
    return airfoils


def _slerp(
    start: NDArray[np.floating],
    end: NDArray[np.floating],
    fraction: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Spherically interpolate vectors, with stable linear fallbacks."""
    epsilon = 1e-12
    start_norm = np.linalg.norm(start, axis=-1, keepdims=True)
    end_norm = np.linalg.norm(end, axis=-1, keepdims=True)
    start_unit = start / np.maximum(start_norm, epsilon)
    end_unit = end / np.maximum(end_norm, epsilon)
    cosine = np.clip(
        np.sum(start_unit * end_unit, axis=-1, keepdims=True),
        -1.0,
        1.0,
    )
    angle = np.arccos(cosine)
    sine = np.sin(angle)
    spherical = (
        np.sin((1.0 - fraction) * angle) / np.maximum(sine, epsilon) * start_unit
        + np.sin(fraction * angle) / np.maximum(sine, epsilon) * end_unit
    )
    linear_direction = (1.0 - fraction) * start_unit + fraction * end_unit
    direction = np.where(np.abs(sine) > epsilon, spherical, linear_direction)
    direction /= np.maximum(
        np.linalg.norm(direction, axis=-1, keepdims=True),
        epsilon,
    )
    magnitude = (1.0 - fraction) * start_norm + fraction * end_norm
    result = direction * magnitude
    use_linear = (start_norm <= epsilon) | (end_norm <= epsilon)
    return np.where(
        use_linear,
        (1.0 - fraction) * start + fraction * end,
        result,
    )


def _apply_nurbs_chord_tip_closure(
    chord: NDArray[np.floating],
    radii: NDArray[np.floating],
    tip_radius: float,
    *,
    start_radius_fraction: float,
    p: float,
    q: float,
) -> NDArray[np.floating]:
    """Multiply chord by the configured physical-tip closure weight."""
    start_radius_fraction = float(start_radius_fraction)
    p = float(p)
    q = float(q)
    if not 0.0 <= start_radius_fraction < 1.0:
        raise ValueError("nurbs_tip_closure_start_fraction must be in [0, 1).")
    if not np.isfinite(p) or p <= 0.0 or not np.isfinite(q) or q <= 0.0:
        raise ValueError(
            "nurbs_tip_closure_p and nurbs_tip_closure_q must be positive."
        )

    start_radius = start_radius_fraction * float(tip_radius)
    normalized_radius = np.clip(
        (radii - start_radius) / (float(tip_radius) - start_radius),
        0.0,
        1.0,
    )
    weight = np.where(
        radii <= start_radius,
        1.0,
        (1.0 - normalized_radius**q) ** p,
    )
    return chord * weight[np.newaxis, :]


def generate_blade_dict(
    x: NDArray[np.floating],
    parametrization: str,
    gan: AirfoilGenerator,
    r_hub: float,
    r_tip: float,
    n_sections: int = 30,
    n_blades: int = 2,
    parametrization_kwargs: dict[str, Any] | None = None,
    hub_geometry_key: str = DEFAULT_HUB_GEOMETRY_KEY,
    n_airfoils: int = 2,
    airfoil_interpolation: str = "coordinates",
) -> BladeDictOrList:
    """Generate new-format blade dictionaries from one or more parameter samples.

    Args:
        x: Parameter array of samples with the sample dimension first.
        parametrization: Generator mode. Use 'parametric', 'pca', or 'nurbs'.
        gan: GAN model used to decode airfoil parameters.
        r_hub: Hub radius.
        r_tip: Tip radius.
        n_sections: Number of radial sections used to build the blade.
        n_blades: Number of blades in the propeller.
        parametrization_kwargs: Parametrization-specific keyword arguments.
        hub_geometry_key: Hub family used by the geometry generators.
        n_airfoils: Number of independently parametrized GAN-code anchors.
        airfoil_interpolation: Use ``coordinates`` for linear interpolation of
            decoded anchors or ``latent`` for SLERP followed by section decoding.

    Parametrization-specific kwargs:
        For 'pca':
            pca_path (str | Path): Path to the saved PCA npz file.
            n_pca_components (int): Number of PCA parameters for chord and twist.

        For 'nurbs':
            n_nurbs_control_points (int): Number of NURBS control points for chord and twist.
            nurbs_degree (int): Degree of the NURBS/B-spline curve (default 3 for cubic).
            root_section_margin (float): Distance from the physical hub to the
                first generated section (default 0.001 m).
            nurbs_tip_closure_start_fraction (float): Fraction of physical tip
                radius where chord closure begins. Providing any closure option
                enables closure (default 0.8 once enabled).
            nurbs_tip_closure_p (float): Outer closure exponent (default 1).
            nurbs_tip_closure_q (float): Inner closure exponent (default 1).

    Returns:
        A single blade dictionary or a list of dictionaries when multiple
        samples are provided. Each dictionary follows the ``Data/APC Dicts``
        schema with ``r``, ``chord``, ``twist``, ``sweep``, ``rake``,
        ``n_blades``, ``airfoils``, ``hub_radius``, ``tip_radius``, and
        ``hub_geometry_key``.

    Vector layout:
        All modes begin with ``[c_0, z_0, ..., c_n, z_n]`` for the uniformly
        spaced GAN anchors. Geometry parameters follow those anchor codes.
    """
    if parametrization_kwargs is None:
        parametrization_kwargs = {}
    if hub_geometry_key not in HUB_GEOMETRY_TYPES:
        valid_keys = ", ".join(sorted(HUB_GEOMETRY_TYPES))
        raise ValueError(
            f"Unknown hub_geometry_key {hub_geometry_key!r}. "
            f"Expected one of: {valid_keys}."
        )

    normalized_mode = parametrization.strip().lower()
    latent_dim = gan.latent_dim
    noise_dim = getattr(gan, "noise_dim", 0)
    if (
        isinstance(n_airfoils, (bool, np.bool_))
        or not isinstance(n_airfoils, (int, np.integer))
        or n_airfoils < 1
    ):
        raise ValueError("n_airfoils must be an integer greater than or equal to 1.")
    if n_airfoils > n_sections:
        raise ValueError("n_airfoils must not exceed n_sections.")
    interpolation = str(airfoil_interpolation).strip().lower()
    if interpolation not in {"coordinates", "latent"}:
        raise ValueError('airfoil_interpolation must be "coordinates" or "latent".')
    code_dim = latent_dim + noise_dim
    airfoil_param_dim = n_airfoils * code_dim

    if x.ndim == 1:
        x = np.expand_dims(x, axis=0)
    if x.ndim != 2:
        raise ValueError("x must be a one- or two-dimensional array.")
    if x.shape[1] < airfoil_param_dim:
        raise ValueError(
            f"Expected at least {airfoil_param_dim} GAN parameters per sample."
        )
    airfoil_codes = x[:, :airfoil_param_dim].reshape(
        x.shape[0],
        n_airfoils,
        code_dim,
    )

    root_section_margin = float(
        parametrization_kwargs.get("root_section_margin", 0.001)
    )
    tip_section_margin = 0.001
    if (
        not np.isfinite(root_section_margin)
        or root_section_margin < 0.0
        or root_section_margin + tip_section_margin >= r_tip - r_hub
    ):
        raise ValueError(
            "root_section_margin must be finite, nonnegative, and leave a "
            "positive aerodynamic span."
        )
    r_list = np.linspace(
        r_hub + root_section_margin,
        r_tip - tip_section_margin,
        n_sections,
    )
    percent_span = (r_list - r_hub) / (r_tip - r_hub)

    if normalized_mode == "parametric":
        expected_dim = airfoil_param_dim + 7
        if x.shape[1] < expected_dim:
            raise ValueError(f"Expected at least {expected_dim} parameters per sample.")

        offset = airfoil_param_dim
        chord_params = x[:, offset : offset + 4]
        offset += 4
        twist_params = x[:, offset : offset + 3]

        twist_list = twist_function(r_list, r_hub, r_tip, twist_params)
        chord_list = chord_function(r_list, r_hub, r_tip, chord_params)

    elif normalized_mode == "pca":
        pca_path = parametrization_kwargs.get("pca_path")
        n_pca_components = parametrization_kwargs.get("n_pca_components")

        if pca_path is None or n_pca_components is None:
            raise ValueError("pca_path and n_pca_components are required for pca mode.")

        expected_dim = airfoil_param_dim + 2 * n_pca_components
        if x.shape[1] < expected_dim:
            raise ValueError(f"Expected at least {expected_dim} parameters per sample.")

        pca_data = np.load(Path(pca_path))
        span_grid = pca_data["span_grid"]
        chord_components = pca_data["chord_components"][:n_pca_components]
        chord_mean = pca_data["chord_mean"]
        twist_components = pca_data["twist_components"][:n_pca_components]
        twist_mean = pca_data["twist_mean"]

        if (
            chord_components.shape[0] < n_pca_components
            or twist_components.shape[0] < n_pca_components
        ):
            raise ValueError(
                "PCA file must contain at least n_pca_components for chord and twist."
            )

        offset = airfoil_param_dim
        chord_params = x[:, offset : offset + n_pca_components]
        offset += n_pca_components
        twist_params = x[:, offset : offset + n_pca_components]

        chord_pca_curves = chord_mean[np.newaxis, :] + chord_params @ chord_components
        twist_pca_curves = twist_mean[np.newaxis, :] + twist_params @ twist_components

        chord_list = np.vstack(
            [np.interp(r_list, span_grid, curve) for curve in chord_pca_curves]
        )
        twist_list = np.vstack(
            [np.interp(r_list, span_grid, curve) for curve in twist_pca_curves]
        )

    elif normalized_mode == "nurbs":
        n_nurbs_control_points = parametrization_kwargs.get("n_nurbs_control_points")
        nurbs_degree = parametrization_kwargs.get("nurbs_degree", 3)

        if n_nurbs_control_points is None:
            raise ValueError("n_nurbs_control_points is required for nurbs mode.")

        expected_dim = airfoil_param_dim + 2 * n_nurbs_control_points
        if x.shape[1] < expected_dim:
            raise ValueError(f"Expected at least {expected_dim} parameters per sample.")

        offset = airfoil_param_dim
        chord_ctrl_pts = x[:, offset : offset + n_nurbs_control_points]
        offset += n_nurbs_control_points
        twist_ctrl_pts = x[:, offset : offset + n_nurbs_control_points]

        chord_list = nurbs_function(
            r_list, r_hub, r_tip, chord_ctrl_pts, degree=nurbs_degree
        )
        twist_list = nurbs_function(
            r_list, r_hub, r_tip, twist_ctrl_pts, degree=nurbs_degree
        )
        closure_keys = {
            "nurbs_tip_closure_start_fraction",
            "nurbs_tip_closure_p",
            "nurbs_tip_closure_q",
        }
        if closure_keys.intersection(parametrization_kwargs):
            chord_list = _apply_nurbs_chord_tip_closure(
                chord_list,
                r_list,
                r_tip,
                start_radius_fraction=parametrization_kwargs.get(
                    "nurbs_tip_closure_start_fraction", 0.8
                ),
                p=parametrization_kwargs.get("nurbs_tip_closure_p", 1.0),
                q=parametrization_kwargs.get("nurbs_tip_closure_q", 1.0),
            )

    else:
        raise ValueError(
            "parametrization must be either 'parametric', 'pca', or 'nurbs'."
        )

    spanwise_airfoils = _sample_spanwise_airfoils(
        gan,
        airfoil_codes,
        percent_span,
        latent_dim,
        interpolation,
    )

    samples_list: list[BladeDict] = []
    for idx in range(x.shape[0]):
        airfoils = np.asarray(spanwise_airfoils[idx], dtype=float)
        chords = np.asarray(chord_list[idx], dtype=float)
        twists = np.asarray(twist_list[idx], dtype=float)
        sweep, rake = _centroid_aligned_sweep_and_rake(
            airfoils=airfoils,
            chords=chords,
            twists=twists,
        )
        sample_dict = {
            "r": r_list.copy(),
            "chord": chords.copy(),
            "twist": twists.copy(),
            "sweep": sweep,
            "rake": rake,
            "n_blades": int(n_blades),
            "airfoils": airfoils,
            "hub_radius": float(r_hub),
            "tip_radius": float(r_tip),
            "hub_geometry_key": hub_geometry_key,
        }
        samples_list.append(sample_dict)

    if len(samples_list) == 1:
        return samples_list[0]
    return samples_list
