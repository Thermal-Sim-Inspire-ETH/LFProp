from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from shapely.geometry import Polygon, box

ArrayLike = Union[NDArray[np.floating], Sequence[float]]


def get_oaspl_contour_area(
    propeller: Any,
    target_level: float,
    size: float,
    weight_below: float,
) -> float:
    """Compute weighted area where OASPL >= target_level.

    The area is clipped to the data bounds and split at x = 0 with
    a separate weight for the x < 0 region.

    Args:
        propeller: Object exposing third_octave_total_oaspl and observer_positions.
        target_level: OASPL level threshold.
        size: Size of the observer domain [-size, size] x [-size, size].
        weight_below: Weight factor for area below x = 0.

    Returns:
        Weighted contour area in the observer plane.
    """
    if (
        propeller.third_octave_total_oaspl is None
        or propeller.observer_positions is None
    ):
        raise ValueError('Data not initialized.')

    z_grid = propeller.third_octave_total_oaspl  # Shape: (2*ny-1, nx) after vstack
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
    fig, ax = plt.subplots()
    contour_set = ax.contourf(x_vals, y_vals, z_grid, levels=[target_level, max_val])
    plt.close(fig)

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
    twist_root_bounds: Tuple[float, float] = (20, 60),
    twist_tip_bounds: Tuple[float, float] = (1, 20),
    chord_root_bounds: Tuple[float, float] = (0.01, 0.03),
    chord_tip_bounds: Tuple[float, float] = (0.002, 0.01),
    pca_path: Optional[Path] = None,
    n_pca_components: int = 3,
) -> NDArray[np.floating]:
    """Generate parameter bounds for optimization by parametrization mode.

    The GAN latent dimensions (2 * latent_dim) are always at the beginning with
    bounds (0, 1), followed by parametrization-specific bounds.

    Args:
        parametrization: Parametrization mode ('parametric' or 'pca').
        latent_dim: Latent dimension used by the GAN for airfoil generation.
        twist_root_bounds: Bounds for the root twist parameter (parametric mode).
        twist_tip_bounds: Bounds for the tip twist parameter (parametric mode).
        chord_root_bounds: Bounds for the root chord parameter (parametric mode).
        chord_tip_bounds: Bounds for the tip chord parameter (parametric mode).
        pca_path: Path to PCA data file (required for 'pca' mode).
        n_pca_components: Number of PCA components to use (pca mode).

    Returns:
        Array of shape (n_params, 2) with lower/upper bounds for each parameter.
        For parametric mode: (2 * latent_dim + 7, 2) - GAN params first, then 7 geometric params.
        For pca mode: (2 * latent_dim + 2 * n_pca_components, 2) - GAN params first, then PCA params.
    """
    n_gan_params = 2 * latent_dim
    
    if parametrization == 'parametric':
        # GAN parameters + 7 geometric parameters
        n_params = n_gan_params + 7
        bounds = np.zeros((n_params, 2))
        
        # GAN latent dimensions (0, 1)
        bounds[:n_gan_params] = (0, 1)
        
        # Geometric parameters
        bounds[n_gan_params + 0] = chord_root_bounds
        bounds[n_gan_params + 1] = (1, 50)
        bounds[n_gan_params + 2] = chord_tip_bounds
        bounds[n_gan_params + 3] = (-0.005, 0.02)
        bounds[n_gan_params + 4] = twist_root_bounds
        bounds[n_gan_params + 5] = (0.1, 10)
        bounds[n_gan_params + 6] = twist_tip_bounds
        
        return bounds

    if parametrization == 'pca':
        # GAN parameters + PCA parameters (chord + twist)
        if pca_path is None:
            raise ValueError('pca_path must be provided for PCA parametrization')
        
        pca_data = np.load(pca_path)
        chord_bounds_pca = pca_data['chord_bounds']  # shape (2, n_components)
        twist_bounds_pca = pca_data['twist_bounds']  # shape (2, n_components)
        
        n_params = n_gan_params + 2 * n_pca_components
        bounds = np.zeros((n_params, 2))
        
        # GAN latent dimensions (0, 1)
        bounds[:n_gan_params] = (0, 1)
        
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

    raise ValueError(
        f'Unknown parametrization mode: {parametrization}. '
        'Must be "parametric" or "pca".'
    )