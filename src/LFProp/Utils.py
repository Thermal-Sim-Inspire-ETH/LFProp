from typing import Sequence, Union

from matplotlib.figure import Figure
import numpy as np
from numpy.typing import NDArray
from shapely.geometry import Polygon, box

ArrayLike = Union[NDArray[np.floating], Sequence[float]]
DEFAULT_NURBS_CONTROL_POINTS = 5


def fibonacci_downward_hemisphere(
    radius: float,
    n_points: int,
) -> NDArray[np.float64]:
    """Return equal-weight points on the downward ``y < 0`` hemisphere.

    The points are deterministic and centered at the origin.  Used with equal
    weights, they approximate a surface integral with weight
    ``2 * pi * radius**2 / n_points`` per observer.
    """

    radius = float(radius)
    n_points = int(n_points)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("sphere radius must be finite and positive.")
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")

    indices = np.arange(n_points, dtype=float)
    downward_coordinate = -(indices + 0.5) / n_points
    radial = np.sqrt(
        np.maximum(0.0, 1.0 - downward_coordinate**2)
    )
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    azimuth = golden_angle * indices
    return radius * np.column_stack(
        (
            radial * np.cos(azimuth),
            downward_coordinate,
            radial * np.sin(azimuth),
        )
    )


def get_downward_hemisphere_acoustic_intensity(
    mean_square_pressure: ArrayLike,
    radius: float,
    density: float,
    speed_of_sound: float,
) -> float:
    r"""Evaluate the downward-hemisphere contribution to acoustic intensity.

    ``mean_square_pressure`` must contain equal-area samples on the sphere,
    such as the output from :func:`fibonacci_downward_hemisphere`.  The surface
    integral covers only ``y < 0``, while the normalization retains the
    requested full-sphere denominator ``4*pi*r^2*rho*c``.
    """

    pressure_squared = np.asarray(mean_square_pressure, dtype=float)
    radius = float(radius)
    density = float(density)
    speed_of_sound = float(speed_of_sound)
    if pressure_squared.ndim != 1 or pressure_squared.size == 0:
        raise ValueError("mean_square_pressure must be a non-empty vector.")
    if not np.all(np.isfinite(pressure_squared)) or np.any(
        pressure_squared < 0.0
    ):
        raise ValueError("mean_square_pressure must be finite and non-negative.")
    for name, value in (
        ("radius", radius),
        ("density", density),
        ("speed_of_sound", speed_of_sound),
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")

    surface_element = 2.0 * np.pi * radius**2 / pressure_squared.size
    surface_integral = float(np.sum(pressure_squared) * surface_element)
    return surface_integral / (
        4.0 * np.pi * radius**2 * density * speed_of_sound
    )


def get_oaspl_contour_area(
    oaspl_grid: ArrayLike,
    target_level: float,
    size: float,
    weight_below: float,
) -> float:
    """Compute weighted area where OASPL >= target_level.

    The area is clipped to the data bounds and split at x = 0 with
    a separate weight for the x < 0 region.

    Args:
        oaspl_grid: Two-dimensional, mirrored OASPL map.
        target_level: OASPL level threshold.
        size: Size of the observer domain [-size, size] x [-size, size].
        weight_below: Weight factor for area below x = 0.

    Returns:
        Weighted contour area in the observer plane.
    """

    z_grid = np.asarray(oaspl_grid, dtype=float)
    if z_grid.ndim != 2:
        raise ValueError("oaspl_grid must be a two-dimensional array.")
    ny, nx = z_grid.shape
    
    # Create coordinate arrays matching z_grid shape.
    x_range_plot = np.linspace(-size, size, nx)
    y_range_plot = np.linspace(-size, size, ny)
    x_vals, y_vals = np.meshgrid(x_range_plot, y_range_plot)

    # Define bounding boxes for clipping.
    x_min, x_max = x_vals.min(), x_vals.max()
    y_min, y_max = y_vals.min(), y_vals.max()
    
    # Box for x < 0 and x >= 0 (box(minx, miny, maxx, maxy)).
    bottom_half_box = box(x_min, y_min, 0.0, y_max)
    top_half_box = box(0.0, y_min, x_max, y_max)

    # Extract filled contours; levels pick the region inside the target iso-line.
    max_val = max(z_grid.max(), target_level + 1)
    fig = Figure()
    ax = fig.subplots()
    contour_set = ax.contourf(x_vals, y_vals, z_grid, levels=[target_level, max_val])

    area_above = 0.0
    area_below = 0.0

    # Process geometry; contourf returns paths for the target level.
    for path in contour_set.get_paths():
        # Convert paths to Shapely polygons
        # Each path might have multiple 'polygons' (islands or holes)
        for coords in path.to_polygons():
            if len(coords) < 3:
                continue
            
            poly = Polygon(coords)
            if not poly.is_valid:
                poly = poly.buffer(0)

            # Clip the polygon to the split boxes.
            poly_below = poly.intersection(bottom_half_box)
            poly_above = poly.intersection(top_half_box)

            area_below += poly_below.area
            area_above += poly_above.area

    # Calculate final weighted metric.
    weighted_area = (area_below * weight_below) + area_above
    
    return weighted_area


def get_weighted_mean_oaspl(
    oaspl_grid: ArrayLike,
    size: float,
    weight_below: float,
) -> float:
    """Return the spatial mean OASPL, averaging acoustic energy over area."""

    levels_db = np.asarray(oaspl_grid, dtype=float)
    if levels_db.ndim != 2:
        raise ValueError("oaspl_grid must be a two-dimensional array.")
    if not np.all(np.isfinite(levels_db)):
        raise ValueError("oaspl_grid must contain only finite values.")

    ny, nx = levels_db.shape
    x = np.linspace(-size, size, nx)
    y = np.linspace(-size, size, ny)
    weights = np.where(y < 0.0, weight_below, 1.0)[:, np.newaxis]
    power_ratio = np.power(10.0, levels_db / 10.0)

    weighted_power = np.trapezoid(
        np.trapezoid(power_ratio * weights, x=x, axis=1),
        x=y,
    )
    weighted_area = np.trapezoid(
        np.trapezoid(np.broadcast_to(weights, levels_db.shape), x=x, axis=1),
        x=y,
    )
    return float(10.0 * np.log10(weighted_power / weighted_area))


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
            ``nurbs``, ``area_spline``, or ``apc_bezier``).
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
            Eleven chord variables define a positive, single-peaked degree-9
            Bezier curve for ``c/R``. Four twist variables define a decreasing
            inverse-power law. Physical bounds are inferred from the local APC
            corpus; the configured peak ``c/R`` upper bound may deliberately
            extend beyond the catalogue population.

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
        raise ValueError(
            "n_airfoils must be an integer greater than or equal to 1."
        )
    n_airfoil_params = n_airfoils * (latent_dim + noise_dim)
    z_bounds = parametrization_kwargs.get('z_bounds', (-1.5, 1.5))

    def _set_airfoil_bounds(bounds_array: NDArray[np.floating]) -> None:
        offset = 0
        for _ in range(n_airfoils):
            bounds_array[offset:offset + latent_dim] = latent_bounds_array
            offset += latent_dim
            if noise_dim > 0:
                bounds_array[offset:offset + noise_dim] = z_bounds
                offset += noise_dim
    
    if normalized_parametrization == 'parametric':
        # Airfoil parameters + 7 geometric parameters
        twist_root_bounds = parametrization_kwargs.get('twist_root_bounds', (20, 60))
        twist_tip_bounds = parametrization_kwargs.get('twist_tip_bounds', (1, 20))
        chord_root_bounds = parametrization_kwargs.get('chord_root_bounds', (0.01, 0.03))
        chord_tip_bounds = parametrization_kwargs.get('chord_tip_bounds', (0.002, 0.01))
        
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

    if normalized_parametrization == 'pca':
        # Airfoil parameters + PCA parameters (chord + twist)
        pca_path = parametrization_kwargs.get('pca_path')
        n_pca_components = parametrization_kwargs.get('n_pca_components', 3)
        
        if pca_path is None:
            raise ValueError('pca_path must be provided for PCA parametrization')
        
        pca_data = np.load(pca_path)
        chord_bounds_pca = pca_data['chord_bounds']  # shape (2, n_components)
        twist_bounds_pca = pca_data['twist_bounds']  # shape (2, n_components)
        
        n_params = n_airfoil_params + 2 * n_pca_components
        bounds = np.zeros((n_params, 2))
        
        _set_airfoil_bounds(bounds)
        
        # PCA components for chord
        bounds[
            n_airfoil_params:n_airfoil_params + n_pca_components, 0
        ] = chord_bounds_pca[0, :n_pca_components]
        bounds[
            n_airfoil_params:n_airfoil_params + n_pca_components, 1
        ] = chord_bounds_pca[1, :n_pca_components]
        
        # PCA components for twist
        bounds[
            n_airfoil_params + n_pca_components:n_airfoil_params
            + 2 * n_pca_components,
            0,
        ] = twist_bounds_pca[0, :n_pca_components]
        bounds[
            n_airfoil_params + n_pca_components:n_airfoil_params
            + 2 * n_pca_components,
            1,
        ] = twist_bounds_pca[1, :n_pca_components]
        
        return bounds

    if normalized_parametrization == 'nurbs':
        # Airfoil parameters + NURBS control points (chord + twist)
        n_nurbs_control_points = parametrization_kwargs.get(
            'n_nurbs_control_points',
            DEFAULT_NURBS_CONTROL_POINTS,
        )
        if (
            isinstance(n_nurbs_control_points, (bool, np.bool_))
            or not isinstance(n_nurbs_control_points, (int, np.integer))
            or n_nurbs_control_points <= 0
        ):
            raise ValueError("n_nurbs_control_points must be a positive integer.")
        twist_nurbs_bounds = parametrization_kwargs.get('twist_nurbs_bounds', (10, 60))
        chord_nurbs_bounds = parametrization_kwargs.get('chord_nurbs_bounds', (1e-3, 3e-2))
        
        n_params = n_airfoil_params + 2 * n_nurbs_control_points
        bounds = np.zeros((n_params, 2))
        
        _set_airfoil_bounds(bounds)
        
        # Chord control points
        bounds[
            n_airfoil_params:n_airfoil_params + n_nurbs_control_points
        ] = chord_nurbs_bounds
        
        # Twist control points
        bounds[
            n_airfoil_params + n_nurbs_control_points:n_airfoil_params
            + 2 * n_nurbs_control_points
        ] = twist_nurbs_bounds
        
        return bounds

    if normalized_parametrization == 'area_spline':
        n_spline_control_points = parametrization_kwargs.get(
            'n_spline_control_points',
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

    if normalized_parametrization == 'apc_bezier':
        n_bezier_control_points = parametrization_kwargs.get(
            'n_bezier_control_points',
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

        inferred_bounds = (
            parametrization_kwargs.get(
                'chord_peak_fraction_bounds',
                (1.0 / 9.0, 5.0 / 9.0),
            ),
            parametrization_kwargs.get(
                'chord_peak_over_radius_bounds',
                (0.16370313, 1.25419788),
            ),
            parametrization_kwargs.get(
                'chord_root_peak_ratio_bounds',
                (0.51396218, 1.0),
            ),
            parametrization_kwargs.get(
                'chord_tip_peak_ratio_bounds',
                (0.07384148, 0.19442740),
            ),
        )
        twist_bounds = (
            parametrization_kwargs.get(
                'twist_root_bounds',
                (24.4765, 53.1006),
            ),
            parametrization_kwargs.get(
                'twist_tip_bounds',
                (5.6191, 19.1600),
            ),
            parametrization_kwargs.get(
                'twist_exponent_bounds',
                (0.05, 7.66838106),
            ),
            parametrization_kwargs.get(
                'twist_offset_bounds',
                (0.13449954, 2.0),
            ),
        )
        named_bounds = (
            ('chord_peak_fraction_bounds', inferred_bounds[0]),
            ('chord_peak_over_radius_bounds', inferred_bounds[1]),
            ('chord_root_peak_ratio_bounds', inferred_bounds[2]),
            ('chord_tip_peak_ratio_bounds', inferred_bounds[3]),
            ('twist_root_bounds', twist_bounds[0]),
            ('twist_tip_bounds', twist_bounds[1]),
            ('twist_exponent_bounds', twist_bounds[2]),
            ('twist_offset_bounds', twist_bounds[3]),
        )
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
        if validated['chord_peak_fraction_bounds'][0] < 1.0 / 9.0 or (
            validated['chord_peak_fraction_bounds'][1] > 5.0 / 9.0
        ):
            raise ValueError(
                "chord_peak_fraction_bounds must remain within [1/9, 5/9]."
            )
        for name in (
            'chord_peak_over_radius_bounds',
            'chord_root_peak_ratio_bounds',
            'chord_tip_peak_ratio_bounds',
        ):
            if validated[name][0] <= 0.0:
                raise ValueError(f"{name} must be positive.")
        for name in (
            'chord_root_peak_ratio_bounds',
            'chord_tip_peak_ratio_bounds',
        ):
            if validated[name][1] > 1.0:
                raise ValueError(f"{name} must lie within (0, 1].")
        if validated['twist_tip_bounds'][1] >= validated['twist_root_bounds'][0]:
            raise ValueError(
                "twist_tip_bounds must remain strictly below twist_root_bounds."
            )
        if validated['twist_exponent_bounds'][0] <= 0.0:
            raise ValueError("twist_exponent_bounds must be positive.")
        if validated['twist_offset_bounds'][0] < 0.0:
            raise ValueError("twist_offset_bounds must be nonnegative.")

        n_chord_variables = n_bezier_control_points + 1
        n_twist_variables = 4
        n_params = n_airfoil_params + n_chord_variables + n_twist_variables
        bounds = np.zeros((n_params, 2))
        _set_airfoil_bounds(bounds)
        offset = n_airfoil_params
        bounds[offset] = validated['chord_peak_fraction_bounds']
        bounds[offset + 1] = validated['chord_peak_over_radius_bounds']
        bounds[offset + 2] = validated['chord_root_peak_ratio_bounds']
        bounds[offset + 3] = validated['chord_tip_peak_ratio_bounds']
        bounds[offset + 4:offset + n_chord_variables] = (0.0, 1.0)
        offset += n_chord_variables
        bounds[offset] = validated['twist_root_bounds']
        bounds[offset + 1] = validated['twist_tip_bounds']
        bounds[offset + 2] = validated['twist_exponent_bounds']
        bounds[offset + 3] = validated['twist_offset_bounds']
        return bounds

    raise ValueError(
        f'Unknown parametrization mode: {parametrization}. '
        'Must be "parametric", "pca", "nurbs", "area_spline", or '
        '"apc_bezier".'
    )
