from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from AirfoilGAN.GANTorch import GAN
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from shapely.geometry import Polygon, box


ArrayLike = Union[NDArray[np.floating], Sequence[float]]


def twist_function(
    r: NDArray[np.floating],
    r_hub: float,
    r_tip: float,
    a: ArrayLike,
    b: ArrayLike,
    c: ArrayLike,
) -> NDArray[np.floating]:
    """Compute the twist distribution across the span."""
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
    """Compute the chord distribution across the span."""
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
    """Compute the modified power law distribution across the span."""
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


def compute_weighted_oaspl_countour_area(
    propeller: Any,
    target_level: float,
    weight_below: float,
) -> float:
    """Compute weighted contour area split at x=0."""
    if (
        propeller.third_octave_total_oaspl is None
        or propeller.observer_positions is None
    ):
        raise ValueError("Data not initialized.")

    x_coords = propeller.observer_positions[:, 0]
    y_coords = propeller.observer_positions[:, 1]
    x_vals = np.unique(x_coords)
    y_vals = np.unique(y_coords)

    num_expected = len(x_vals) * len(y_vals)
    num_actual = len(propeller.third_octave_total_oaspl)

    if num_actual != num_expected:
        raise ValueError(
            f"Grid mismatch: Have {num_actual} values but coordinates imply a "
            f"{len(y_vals)}x{len(x_vals)} grid ({num_expected} points)."
        )

    sort_idx = np.lexsort((x_coords, y_coords))
    z_grid = propeller.third_octave_total_oaspl[sort_idx].reshape(
        len(y_vals), len(x_vals)
    )
    x_grid, y_grid = np.meshgrid(x_vals, y_vals)

    fig, ax = plt.subplots()
    contour_set = ax.contour(x_grid, y_grid, z_grid, levels=[target_level])
    plt.close(fig)

    min_x, max_x = x_vals.min(), x_vals.max()
    min_y, max_y = y_vals.min(), y_vals.max()

    box_below = box(min_x, min_y, 0.0, max_y)
    box_above = box(0.0, min_y, max_x, max_y)

    area_below = 0.0
    area_above = 0.0

    for path in contour_set.get_paths():
        for seg in path.to_polygons():
            if len(seg) > 2:
                poly = Polygon(seg)
                if poly.is_valid:
                    area_below += poly.intersection(box_below).area
                    area_above += poly.intersection(box_above).area

    return (area_below * weight_below) + area_above


def generate_bounds(
    latent_dim: int,
    twist_root_bounds: Tuple[float, float] = (20, 60),
    twist_tip_bounds: Tuple[float, float] = (1, 20),
    chord_root_bounds: Tuple[float, float] = (0.01, 0.03),
    chord_tip_bounds: Tuple[float, float] = (0.002, 0.01),
) -> NDArray[np.floating]:
    """Generate parameter bounds for optimization."""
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