from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from AirfoilGAN.GANTorch import GAN
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from shapely.geometry import Polygon, box
import torch

ArrayLike = Union[NDArray[np.floating], Sequence[float]]


def twist_function(
    r: NDArray[np.floating],
    r_hub: float,
    r_tip: float,
    a: ArrayLike,
    b: ArrayLike,
    c: ArrayLike,
) -> NDArray[np.floating]:
    """Compute the twist distribution across the span.

    Args:
        r: Radial stations along the blade span.
        r_hub: Hub radius.
        r_tip: Tip radius.
        a: Root twist magnitude per candidate.
        b: Twist exponent per candidate.
        c: Tip twist magnitude per candidate.

    Returns:
        Array of twist angles with shape (n_sections, n_candidates).
    """
    x_ratio = (r - r_hub) / (r_tip - r_hub)
    x_ratio = x_ratio[:, np.newaxis]
    a = np.asarray(a)[np.newaxis, :]
    b = np.asarray(b)[np.newaxis, :]
    c = np.asarray(c)[np.newaxis, :]
    return a * (1 - x_ratio**b) + c * x_ratio**b


def chord_function(
    r: NDArray[np.floating],
    r_hub: float,
    r_tip: float,
    a: ArrayLike,
    b: ArrayLike,
    c: ArrayLike,
    d: ArrayLike,
) -> NDArray[np.floating]:
    """Compute the chord distribution across the span.

    Args:
        r: Radial stations along the blade span.
        r_hub: Hub radius.
        r_tip: Tip radius.
        a: Root chord magnitude per candidate.
        b: Chord exponent per candidate.
        c: Tip chord magnitude per candidate.
        d: Log correction magnitude per candidate.

    Returns:
        Array of chord values with shape (n_sections, n_candidates).
    """
    x_ratio = (r - r_hub) / (r_tip - r_hub)
    x_ratio = x_ratio[:, np.newaxis]
    a = np.asarray(a)[np.newaxis, :]
    b = np.asarray(b)[np.newaxis, :]
    c = np.asarray(c)[np.newaxis, :]
    d = np.asarray(d)[np.newaxis, :]
    return a * (1 - x_ratio**b) + c * x_ratio**b - d * x_ratio * np.log(x_ratio)


def modified_power_law2(
    r: NDArray[np.floating],
    r_hub: float,
    r_tip: float,
    a: ArrayLike,
    b: ArrayLike,
    d: ArrayLike,
) -> NDArray[np.floating]:
    """Compute the modified power law distribution across the span.

    Args:
        r: Radial stations along the blade span.
        r_hub: Hub radius.
        r_tip: Tip radius.
        a: Root magnitude per candidate.
        b: Power law exponent per candidate.
        d: Log correction magnitude per candidate.

    Returns:
        Array of values with shape (n_sections, n_candidates).
    """
    x_ratio = (r - r_hub) / (r_tip - r_hub)
    x_ratio = x_ratio[:, np.newaxis]
    a = np.asarray(a)[np.newaxis, :]
    b = np.asarray(b)[np.newaxis, :]
    d = np.asarray(d)[np.newaxis, :]
    return a * x_ratio**b - d * x_ratio * np.log(x_ratio)


def params_to_blade_dict(
    x: NDArray[np.floating],
    gan: GAN,
    r_hub: Optional[float] = None,
    r_tip: Optional[float] = None,
    n_sections: int = 30,
    n_blades: int = 2,
    **kwargs: Any,
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """Convert parameter vectors to blade dictionaries.

    Accepts legacy keyword names rHub/rTip for backward compatibility.

    Args:
        x: Parameter array of shape (n_candidates, 7 + 2 * latent_dim).
        gan: GAN model used to decode airfoil parameters.
        r_hub: Hub radius. If omitted, reads rHub from kwargs.
        r_tip: Tip radius. If omitted, reads rTip from kwargs.
        n_sections: Number of radial sections used to build the blade.
        n_blades: Number of blades in the propeller.
        **kwargs: Legacy radius keyword arguments.

    Returns:
        A single blade dictionary or a list of dictionaries when multiple
        candidates are provided.
    """
    if r_hub is None:
        r_hub = kwargs.get("rHub")
    if r_tip is None:
        r_tip = kwargs.get("rTip")
    if r_hub is None or r_tip is None:
        raise ValueError("Both r_hub and r_tip must be provided.")

    if x.ndim == 1:
        x = np.expand_dims(x, axis=0)

    samples_list: List[Dict[str, Any]] = []
    span_positions = np.linspace(r_hub + 0.001, r_tip - 0.001, n_sections)
    r_list = span_positions
    dr_list = np.zeros_like(r_list)
    dr_list[1:-1] = (r_list[2:] - r_list[:-2]) / 2
    dr_list[0] = (r_list[1] - r_list[0]) / 2
    dr_list[-1] = (r_list[-1] - r_list[-2]) / 2
    percent_span = (r_list - r_hub) / (r_tip - r_hub)

    a_c = x[:, 0]
    b_c = x[:, 1]
    c_c = x[:, 2]
    d_c = x[:, 3]
    a = x[:, 4]
    b = x[:, 5]
    c = x[:, 6]
    root_latent = x[:, 7 : 7 + gan.latent_dim]
    tip_latent = x[:, -gan.latent_dim :]

    twist_list = twist_function(span_positions, r_hub, r_tip, a, b, c)
    chord_list = chord_function(span_positions, r_hub, r_tip, a_c, b_c, c_c, d_c)

    root_airfoil = gan.get_airfoil(root_latent)
    tip_airfoil = gan.get_airfoil(tip_latent)

    if torch.is_tensor(root_airfoil) and root_airfoil.dim() == 2:
        root_airfoil = root_airfoil.unsqueeze(0)
    elif isinstance(root_airfoil, np.ndarray) and root_airfoil.ndim == 2:
        root_airfoil = root_airfoil[np.newaxis, ...]

    if torch.is_tensor(tip_airfoil) and tip_airfoil.dim() == 2:
        tip_airfoil = tip_airfoil.unsqueeze(0)
    elif isinstance(tip_airfoil, np.ndarray) and tip_airfoil.ndim == 2:
        tip_airfoil = tip_airfoil[np.newaxis, ...]

    for idx in range(x.shape[0]):
        com_shift = list(zip(np.zeros(n_sections), np.zeros(n_sections)))
        airfoil_list = [
            root_airfoil[idx, ...] * (1 - p) + tip_airfoil[idx, ...] * p
            for p in percent_span
        ]
        sample_dict = {
            "r": r_list.tolist(),
            "dr": dr_list.tolist(),
            "chord": chord_list[:, idx].tolist(),
            "twist": twist_list[:, idx].tolist(),
            "airfoil": airfoil_list,
            "COM_shift": com_shift,
            "n_blades": n_blades,
            "tip_radius": r_tip,
            "hub_radius": r_hub,
        }
        samples_list.append(sample_dict)

    if len(samples_list) == 1:
        return samples_list[0]
    return samples_list


def get_oaspl_contour_area(
    propeller: Any,
    target_level: float,
    weight_below: float,
) -> float:
    """
    Compute the weighted area where OASPL >= target_level, 
    clipped to the data boundaries and split at x = 0.
    """
    if (propeller.third_octave_total_oaspl is None 
        or propeller.observer_positions is None):
        raise ValueError("Data not initialized.")

    # 1. Prepare Grid Data
    x_coords = propeller.observer_positions[:, 0]
    y_coords = propeller.observer_positions[:, 1]
    x_vals = np.sort(np.unique(x_coords))
    y_vals = np.sort(np.unique(y_coords))
    
    z_grid = propeller.third_octave_total_oaspl
    x_grid, y_grid = np.meshgrid(x_vals, y_vals)

    # 2. Define Bounding Boxes for Clipping
    x_min, x_max = x_vals.min(), x_vals.max()
    y_min, y_max = y_vals.min(), y_vals.max()
    
    # Box for x < 0 and x >= 0
    # Note: box(minx, miny, maxx, maxy)
    bottom_half_box = box(x_min, y_min, 0.0, y_max)
    top_half_box = box(0.0, y_min, x_max, y_max)

    # 3. Extract Filled Contours
    # We use levels=[target_level, max_val] to get the area "inside" the contour
    max_val = max(z_grid.max(), target_level + 1)
    fig, ax = plt.subplots()
    contour_set = ax.contourf(y_grid, x_grid, z_grid, levels=[target_level, max_val])
    plt.close(fig) # Prevent ghost plots in memory¨

    area_above = 0.0
    area_below = 0.0

    # 4. Process Geometry
    # contourf returns a list of collections; we look at the first one (our target level)
    for path in contour_set.get_paths():
        # Convert paths to Shapely polygons
        # Each path might have multiple 'polygons' (islands or holes)
        for coords in path.to_polygons():
            if len(coords) < 3:
                continue
            
            poly = Polygon(coords)
            if not poly.is_valid:
                poly = poly.buffer(0)

            # Clip the polygon to our split boxes
            poly_below = poly.intersection(bottom_half_box)
            poly_above = poly.intersection(top_half_box)

            area_below += poly_below.area
            area_above += poly_above.area

    # 5. Calculate Final Weighted Metric
    weighted_area = (area_below * weight_below) + area_above
    
    return weighted_area


def generate_bounds(
    latent_dim: int,
    twist_root_bounds: Tuple[float, float] = (20, 60),
    twist_tip_bounds: Tuple[float, float] = (1, 20),
    chord_root_bounds: Tuple[float, float] = (0.01, 0.03),
    chord_tip_bounds: Tuple[float, float] = (0.002, 0.01),
) -> NDArray[np.floating]:
    """Generate parameter bounds for optimization.

    Args:
        latent_dim: Latent dimension used by the GAN.
        twist_root_bounds: Bounds for the root twist parameter.
        twist_tip_bounds: Bounds for the tip twist parameter.
        chord_root_bounds: Bounds for the root chord parameter.
        chord_tip_bounds: Bounds for the tip chord parameter.

    Returns:
        Array of shape (7 + 2 * latent_dim, 2) with lower/upper bounds.
    """
    bounds = np.zeros((7 + 2 * latent_dim, 2))
    bounds[0] = chord_root_bounds
    bounds[1] = (1, 50)
    bounds[2] = chord_tip_bounds
    bounds[3] = (-0.005, 0.02)
    bounds[4] = twist_root_bounds
    bounds[5] = (0.1, 10)
    bounds[6] = twist_tip_bounds
    bounds[7:] = (0, 1)
    return bounds