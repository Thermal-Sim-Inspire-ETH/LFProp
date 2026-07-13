from typing import Sequence, Union

from matplotlib.figure import Figure
import numpy as np
from numpy.typing import NDArray
from shapely.geometry import Polygon, box

ArrayLike = Union[NDArray[np.floating], Sequence[float]]
DEFAULT_NURBS_CONTROL_POINTS = 5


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


def generate_bounds(
    parametrization: str,
    latent_dim: int,
    noise_dim: int = 0,
    *,
    latent_bounds: ArrayLike = (0.0, 1.0),
    **parametrization_kwargs,
) -> NDArray[np.floating]:
    """Generate parameter bounds for optimization by parametrization mode.

    The GAN dimensions are always at the beginning in this order:
    [root_c(latent_dim), root_z(noise_dim), tip_c(latent_dim), tip_z(noise_dim)],
    followed by parametrization-specific bounds.

    Args:
        parametrization: Parametrization mode ('parametric', 'pca', or 'nurbs').
        latent_dim: Latent dimension used by the GAN for airfoil generation.
        noise_dim: Noise dimension used by the GAN for airfoil generation.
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

        For GAN noise (all modes):
            z_bounds (tuple): Bounds for noise dimensions (default: (-1.5, 1.5)).

    Returns:
        Array of shape (n_params, 2) with lower/upper bounds for each parameter.
        For parametric mode: (2 * latent_dim + 2 * noise_dim + 7, 2).
        For pca mode: (2 * latent_dim + 2 * noise_dim + 2 * n_pca_components, 2).
        For nurbs mode: (2 * latent_dim + 2 * noise_dim + 2 * n_nurbs_control_points, 2).
    """
    normalized_parametrization = parametrization.strip().lower()
    latent_bounds_array = np.asarray(latent_bounds, dtype=float)
    if latent_bounds_array.shape != (2,):
        raise ValueError("latent_bounds must contain exactly two values.")
    if not np.all(np.isfinite(latent_bounds_array)):
        raise ValueError("latent_bounds must contain only finite values.")
    if latent_bounds_array[0] > latent_bounds_array[1]:
        raise ValueError("latent_bounds lower value must not exceed its upper value.")

    n_gan_params = 2 * latent_dim + 2 * noise_dim
    z_bounds = parametrization_kwargs.get('z_bounds', (-1.5, 1.5))

    def _set_gan_bounds(bounds_array: NDArray[np.floating]) -> None:
        offset = 0
        bounds_array[offset:offset + latent_dim] = latent_bounds_array
        offset += latent_dim

        if noise_dim > 0:
            bounds_array[offset:offset + noise_dim] = z_bounds
            offset += noise_dim

        bounds_array[offset:offset + latent_dim] = latent_bounds_array
        offset += latent_dim

        if noise_dim > 0:
            bounds_array[offset:offset + noise_dim] = z_bounds
    
    if normalized_parametrization == 'parametric':
        # GAN parameters + 7 geometric parameters
        twist_root_bounds = parametrization_kwargs.get('twist_root_bounds', (20, 60))
        twist_tip_bounds = parametrization_kwargs.get('twist_tip_bounds', (1, 20))
        chord_root_bounds = parametrization_kwargs.get('chord_root_bounds', (0.01, 0.03))
        chord_tip_bounds = parametrization_kwargs.get('chord_tip_bounds', (0.002, 0.01))
        
        n_params = n_gan_params + 7
        bounds = np.zeros((n_params, 2))
        
        # GAN latent/noise dimensions
        _set_gan_bounds(bounds)
        
        # Geometric parameters
        bounds[n_gan_params + 0] = chord_root_bounds
        bounds[n_gan_params + 1] = (1, 50)
        bounds[n_gan_params + 2] = chord_tip_bounds
        bounds[n_gan_params + 3] = (-0.005, 0.02)
        bounds[n_gan_params + 4] = twist_root_bounds
        bounds[n_gan_params + 5] = (0.1, 10)
        bounds[n_gan_params + 6] = twist_tip_bounds
        
        return bounds

    if normalized_parametrization == 'pca':
        # GAN parameters + PCA parameters (chord + twist)
        pca_path = parametrization_kwargs.get('pca_path')
        n_pca_components = parametrization_kwargs.get('n_pca_components', 3)
        
        if pca_path is None:
            raise ValueError('pca_path must be provided for PCA parametrization')
        
        pca_data = np.load(pca_path)
        chord_bounds_pca = pca_data['chord_bounds']  # shape (2, n_components)
        twist_bounds_pca = pca_data['twist_bounds']  # shape (2, n_components)
        
        n_params = n_gan_params + 2 * n_pca_components
        bounds = np.zeros((n_params, 2))
        
        # GAN latent/noise dimensions
        _set_gan_bounds(bounds)
        
        # PCA components for chord
        bounds[
            n_gan_params:n_gan_params + n_pca_components, 0
        ] = chord_bounds_pca[0, :n_pca_components]
        bounds[
            n_gan_params:n_gan_params + n_pca_components, 1
        ] = chord_bounds_pca[1, :n_pca_components]
        
        # PCA components for twist
        bounds[
            n_gan_params + n_pca_components:n_gan_params
            + 2 * n_pca_components,
            0,
        ] = twist_bounds_pca[0, :n_pca_components]
        bounds[
            n_gan_params + n_pca_components:n_gan_params
            + 2 * n_pca_components,
            1,
        ] = twist_bounds_pca[1, :n_pca_components]
        
        return bounds

    if normalized_parametrization == 'nurbs':
        # GAN parameters + NURBS control points (chord + twist)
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
        
        n_params = n_gan_params + 2 * n_nurbs_control_points
        bounds = np.zeros((n_params, 2))
        
        # GAN latent/noise dimensions
        _set_gan_bounds(bounds)
        
        # Chord control points
        bounds[
            n_gan_params:n_gan_params + n_nurbs_control_points
        ] = chord_nurbs_bounds
        
        # Twist control points
        bounds[
            n_gan_params + n_nurbs_control_points:n_gan_params
            + 2 * n_nurbs_control_points
        ] = twist_nurbs_bounds
        
        return bounds

    raise ValueError(
        f'Unknown parametrization mode: {parametrization}. '
        'Must be "parametric", "pca", or "nurbs".'
    )
