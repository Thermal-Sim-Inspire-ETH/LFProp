"""Plot sampled chord and twist distributions for the configured APC design space."""

import tomllib
from math import comb
from pathlib import Path

import matplotlib as mpl
import numpy as np
import scienceplots  # noqa: F401 - registers the Matplotlib styles
from cycler import cycler
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from LFProp.Optimize.design_space import APC_CONTINUOUS_SHAPE_PARAMETER_COUNT
from LFProp.Optimize.problem import (
    APC_CONTINUOUS_LOG_Q_SHAPE_BASELINE,
    _apc_bezier_chord_controls,
    _apc_turning_chord_distribution,
)

plt.style.use(["science", "no-latex"])
SET1_COLORS = mpl.colormaps["Set1"].colors
mpl.rcParams.update(
    {
        "font.size": 12,
        "axes.prop_cycle": cycler(color=SET1_COLORS),
    }
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "optimization_config.toml"
if not CONFIG_PATH.exists():
    CONFIG_PATH = ROOT / "Datasets" / "SDSC" / "optimization_config.toml"
OUTPUT_BASE_PATH = ROOT / "Figures" / "chord_twist_envelope"
OUTPUT_SUFFIXES = (".pdf", ".png")
SAMPLE_COUNT = 1_000
RANDOM_SEED = 42


def _peak_tail_twist_distribution(
    span: np.ndarray, parameters: np.ndarray
) -> np.ndarray:
    """Evaluate the smooth APC peak-and-tail twist parametrization.

    Parameters are ``(root, peak, tip, peak_span, tail_exponent)``.  The
    inboard segment is a cubic Hermite transition and the outboard segment is
    a power-law tail whose slope is matched at the peak.
    """
    root, peak, tip, peak_span, exponent = np.asarray(parameters, dtype=float)
    u = np.clip(span / peak_span, 0.0, 1.0)
    peak_slope = -exponent * (peak - tip) / (1.0 - peak_span)
    inner = (
        (2.0 * u**3 - 3.0 * u**2 + 1.0) * root
        + (-2.0 * u**3 + 3.0 * u**2) * peak
        + (u**3 - u**2) * peak_span * peak_slope
    )
    v = np.clip((span - peak_span) / (1.0 - peak_span), 0.0, 1.0)
    outer = tip + (peak - tip) * (1.0 - v) ** exponent
    return np.where(span <= peak_span, inner, outer)


def sample_distributions() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized radii and sampled dimensional planform curves."""
    with CONFIG_PATH.open("rb") as config_file:
        config = tomllib.load(config_file)

    geometry_config = config["geometry"]
    problem_config = config["problem"]
    bounds = problem_config["parametrization_kwargs"]
    n_sections = int(problem_config["n_sections"])

    continuous = problem_config.get("parametrization", "apc_continuous") == "apc_continuous"
    if continuous:
        chord_shape_bounds = np.asarray(
            bounds["chord_log_q_shape_offset_bounds"], dtype=float
        )
        chord_shape_bias = np.asarray(
            bounds["chord_log_q_shape_bias"], dtype=float
        )
        chord_turning_bounds = np.asarray(
            bounds["chord_turning_coordinate_bounds"], dtype=float
        )
        chord_progression_bounds = np.asarray(
            bounds["chord_progression_root_ratio_bounds"], dtype=float
        )
        fixed_root_chord = bounds.get("chord_root")
        root_chord_bounds = (
            None
            if fixed_root_chord is not None
            else np.asarray(bounds["chord_root_bounds"], dtype=float)
        )
    else:
        n_controls = int(bounds.get("n_bezier_control_points", 10))
        if n_controls != 10:
            raise ValueError("The APC-Bezier parametrization requires 10 controls.")
        chord_bounds = np.asarray(
            [bounds["chord_peak_fraction_bounds"], bounds["chord_peak_bounds"]],
            dtype=float,
        )
    tip_radius_bounds = np.asarray(geometry_config["r_tip_bounds"], dtype=float)

    rng = np.random.default_rng(RANDOM_SEED)
    if continuous:
        chord_shape_parameters = rng.uniform(
            *chord_shape_bounds,
            size=(SAMPLE_COUNT, APC_CONTINUOUS_SHAPE_PARAMETER_COUNT),
        )
        chord_turning_parameters = rng.uniform(
            *chord_turning_bounds, size=SAMPLE_COUNT
        )
        chord_progression_parameters = rng.uniform(
            *chord_progression_bounds, size=SAMPLE_COUNT
        )
        root_chords = (
            np.full(SAMPLE_COUNT, float(fixed_root_chord))
            if fixed_root_chord is not None
            else rng.uniform(*root_chord_bounds, size=SAMPLE_COUNT)
        )
    else:
        chord_parameters = np.column_stack(
            (
                rng.uniform(chord_bounds[:, 0], chord_bounds[:, 1], (SAMPLE_COUNT, 2)),
                rng.random((SAMPLE_COUNT, n_controls - 3)),
            )
        )
    # Enforce the hub closure convention theta(0) = 0 deg.  The first
    # aerodynamic stations can still rise smoothly toward the inboard peak.
    peak_twist = rng.uniform(10.0, 60.0, SAMPLE_COUNT)
    root_twist = np.zeros(SAMPLE_COUNT)
    tip_twist = np.minimum(rng.uniform(0.0, 20.0, SAMPLE_COUNT), peak_twist)
    peak_span = rng.uniform(0.05, 0.20, SAMPLE_COUNT)
    tail_exponent = rng.uniform(0.5, 4.0, SAMPLE_COUNT)
    twist_parameters = np.column_stack(
        (root_twist, peak_twist, tip_twist, peak_span, tail_exponent)
    )
    tip_radii = rng.uniform(*tip_radius_bounds, size=SAMPLE_COUNT)

    radius_fraction = np.linspace(0.0, 1.0, n_sections)
    if not continuous:
        degree = n_controls - 1
        indices = np.arange(n_controls)
        bernstein_basis = (
            np.asarray([comb(degree, index) for index in indices])
            * radius_fraction[:, None] ** indices
            * (1.0 - radius_fraction[:, None]) ** (degree - indices)
        )

    chord_mm = np.empty((SAMPLE_COUNT, n_sections))
    twist_deg = np.empty_like(chord_mm)
    hub_radius = 0.01016
    for sample_index, tip_radius in enumerate(tip_radii):
        if continuous:
            chord = _apc_turning_chord_distribution(
                radius_fraction,
                chord_shape_parameters[sample_index]
                + APC_CONTINUOUS_LOG_Q_SHAPE_BASELINE
                + chord_shape_bias,
                chord_turning_parameters[sample_index],
                root_chord=root_chords[sample_index],
                minimum_turning_point=float(
                    bounds["chord_minimum_turning_point"]
                ),
                turning_fraction_floor=float(
                    bounds["chord_turning_fraction_floor"]
                ),
                turning_coordinate_exponent=float(
                    bounds["chord_turning_coordinate_exponent"]
                ),
                progression_root_ratio=chord_progression_parameters[sample_index],
                root_blend_end_fraction=float(
                    bounds["chord_root_blend_end_fraction"]
                ),
            )[0]
        else:
            chord_controls = _apc_bezier_chord_controls(chord_parameters[sample_index])
            chord = bernstein_basis @ chord_controls
        radii = hub_radius + radius_fraction * (tip_radius - hub_radius)
        twist_deg[sample_index] = _peak_tail_twist_distribution(
            radius_fraction, twist_parameters[sample_index]
        )
        chord_mm[sample_index] = 1.0e3 * chord

    return radius_fraction, chord_mm, twist_deg


def main() -> None:
    """Render and save the sampled design envelope."""
    radius_fraction, chord_mm, twist_deg = sample_distributions()
    figure = Figure(figsize=(10.0, 4.0))
    FigureCanvasAgg(figure)
    chord_axis, twist_axis = figure.subplots(1, 2)

    for chord, twist in zip(chord_mm, twist_deg, strict=True):
        chord_axis.plot(
            radius_fraction,
            chord,
            color=SET1_COLORS[0],
            alpha=0.035,
            linewidth=0.6,
        )
        twist_axis.plot(
            radius_fraction,
            twist,
            color=SET1_COLORS[1],
            alpha=0.035,
            linewidth=0.6,
        )

    for percentile in (5, 95):
        chord_axis.plot(
            radius_fraction,
            np.percentile(chord_mm, percentile, axis=0),
            color=SET1_COLORS[0],
            linewidth=2.0,
        )
        twist_axis.plot(
            radius_fraction,
            np.percentile(twist_deg, percentile, axis=0),
            color=SET1_COLORS[1],
            linewidth=2.0,
        )

    chord_axis.set_ylabel(r"Sehnenlänge $c$ [mm]")
    twist_axis.set_ylabel(r"Verwindung $\theta$ [deg]")
    for axis in (chord_axis, twist_axis):
        axis.set_xlabel(r"Dimensionslose Radialkoordinate $x$ [-]")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(bottom=0.0)
        axis.grid(True, linestyle=":", linewidth=0.7, alpha=0.8)

    OUTPUT_BASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    for suffix in OUTPUT_SUFFIXES:
        figure.savefig(OUTPUT_BASE_PATH.with_suffix(suffix), bbox_inches="tight")


if __name__ == "__main__":
    main()
