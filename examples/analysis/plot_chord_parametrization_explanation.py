"""Explain the continuous chord parametrization and its root correction."""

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

from LFProp.Optimize.problem import (
    APC_CONTINUOUS_LOG_Q_SHAPE_BASELINE,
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
OUTPUT_BASE_PATH = ROOT / "Figures" / "chord_parametrization_explanation"
OUTPUT_SUFFIXES = (".pdf", ".png")
PLOT_POINT_COUNT = 501


def _midpoint(bounds: list[float]) -> float:
    """Return the midpoint of a two-sided parameter interval."""
    lower, upper = np.asarray(bounds, dtype=float)
    return float(0.5 * (lower + upper))


def _positive_shape(span: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Evaluate the gauge-fixed positive log-Bernstein shape function."""
    degree = coefficients.size
    complete_coefficients = np.concatenate((coefficients, np.zeros(1)))
    basis = np.stack(
        [
            comb(degree, index)
            * span**index
            * (1.0 - span) ** (degree - index)
            for index in range(degree + 1)
        ],
        axis=1,
    )
    return np.exp(basis @ complete_coefficients)


def _root_blend_weight(span: np.ndarray, blend_end: float) -> np.ndarray:
    """Return the compact C2 root-correction weight ``1 - H``."""
    coordinate = np.clip(span / blend_end, 0.0, 1.0)
    smoothstep = coordinate**3 * (
        10.0 - 15.0 * coordinate + 6.0 * coordinate**2
    )
    return 1.0 - smoothstep


def main() -> None:
    """Render the chord law and its constituent functions."""
    with CONFIG_PATH.open("rb") as config_file:
        config = tomllib.load(config_file)
    parameters = config["problem"]["parametrization_kwargs"]

    span = np.linspace(0.0, 1.0, PLOT_POINT_COUNT)
    root_chord = float(parameters["chord_root"])
    shape_coefficients = (
        APC_CONTINUOUS_LOG_Q_SHAPE_BASELINE
        + np.asarray(parameters["chord_log_q_shape_bias"], dtype=float)
    )
    turning_coordinate = _midpoint(parameters["chord_turning_coordinate_bounds"])
    progression_ratio = _midpoint(
        parameters["chord_progression_root_ratio_bounds"]
    )
    minimum_turning_point = float(parameters["chord_minimum_turning_point"])
    turning_fraction_floor = float(parameters["chord_turning_fraction_floor"])
    turning_exponent = float(parameters["chord_turning_coordinate_exponent"])
    blend_end = float(parameters["chord_root_blend_end_fraction"])

    chord, turning_point = _apc_turning_chord_distribution(
        span,
        shape_coefficients,
        turning_coordinate,
        root_chord=root_chord,
        minimum_turning_point=minimum_turning_point,
        turning_fraction_floor=turning_fraction_floor,
        turning_coordinate_exponent=turning_exponent,
        progression_root_ratio=progression_ratio,
        root_blend_end_fraction=blend_end,
    )
    progression_root = progression_ratio * root_chord
    virtual_chord = _apc_turning_chord_distribution(
        span,
        shape_coefficients,
        turning_coordinate,
        root_chord=progression_root,
        minimum_turning_point=minimum_turning_point,
        turning_fraction_floor=turning_fraction_floor,
        turning_coordinate_exponent=turning_exponent,
        progression_root_ratio=1.0,
        root_blend_end_fraction=blend_end,
    )[0]
    positive_shape = _positive_shape(span, shape_coefficients)
    normalized_shape = positive_shape / np.max(positive_shape)
    slope_kernel = (turning_point - span) * positive_shape
    normalized_slope_kernel = slope_kernel / np.max(np.abs(slope_kernel))
    blend_weight = _root_blend_weight(span, blend_end)

    figure = Figure(figsize=(10.0, 5.0))
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(2, 2, width_ratios=(1.65, 1.0))
    chord_axis = figure.add_subplot(grid[:, 0])
    shape_axis = figure.add_subplot(grid[0, 1])
    blend_axis = figure.add_subplot(grid[1, 1], sharex=shape_axis)

    chord_axis.axvspan(
        0.0,
        blend_end,
        color="0.85",
        alpha=0.65,
        label="Wurzelübergangsbereich",
    )
    chord_axis.fill_between(
        span,
        1.0e3 * virtual_chord,
        1.0e3 * chord,
        where=span <= blend_end,
        color=SET1_COLORS[2],
        alpha=0.25,
        label="Wurzelkorrektur",
    )
    chord_axis.plot(
        span,
        1.0e3 * chord,
        color=SET1_COLORS[0],
        linewidth=2.2,
        label=r"Physikalische Sehne $c$",
    )
    chord_axis.plot(
        span,
        1.0e3 * virtual_chord,
        color=SET1_COLORS[1],
        linestyle="--",
        linewidth=2.0,
        label="Virtuelle Progression",
    )
    chord_axis.scatter(
        [0.0, 0.0],
        [1.0e3 * root_chord, 1.0e3 * progression_root],
        color=(SET1_COLORS[0], SET1_COLORS[1]),
        edgecolor="white",
        linewidth=0.7,
        zorder=5,
    )
    chord_axis.text(
        0.035,
        1.0e3 * root_chord - 1.0,
        r"$c_{\mathrm{root}}$",
        color=SET1_COLORS[0],
    )
    chord_axis.text(
        0.035,
        1.0e3 * progression_root + 2.4,
        r"$\rho c_{\mathrm{root}}$",
        color=SET1_COLORS[1],
    )
    chord_axis.axvline(
        blend_end,
        color="0.25",
        linestyle=":",
        linewidth=1.4,
        label=r"Ende der Überblendung $x_b$",
    )
    if 0.0 < turning_point < 1.0:
        chord_axis.axvline(
            turning_point,
            color=SET1_COLORS[3],
            linestyle="-.",
            linewidth=1.4,
            label=r"Umkehrpunkt $\mu$",
        )
    chord_axis.set_xlabel(r"Dimensionslose Radialkoordinate $x$ [-]")
    chord_axis.set_ylabel(r"Sehnenlänge $c$ [mm]")
    chord_axis.set_xlim(0.0, 1.0)
    chord_axis.set_ylim(bottom=0.0)
    chord_axis.grid(True, linestyle=":", linewidth=0.7, alpha=0.8)
    chord_axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=2,
        frameon=True,
    )
    chord_axis.text(0.02, 0.97, "(a)", transform=chord_axis.transAxes, va="top")

    shape_axis.plot(
        span,
        normalized_shape,
        color=SET1_COLORS[4],
        linewidth=2.0,
        label=r"Normierte Formfunktion $q(x)$",
    )
    shape_axis.plot(
        span,
        normalized_slope_kernel,
        color=SET1_COLORS[1],
        linewidth=1.8,
        label=r"Normierter Steigungskern $(\mu-x)q$",
    )
    shape_axis.axhline(0.0, color="0.35", linewidth=0.8)
    if 0.0 < turning_point < 1.0:
        shape_axis.axvline(
            turning_point,
            color=SET1_COLORS[3],
            linestyle="-.",
            linewidth=1.4,
            label=r"Umkehrpunkt $\mu$",
        )
    shape_axis.set_ylabel(r"Normierte Funktionen [-]")
    shape_axis.set_xlim(0.0, 1.0)
    shape_axis.set_ylim(-1.05, 1.05)
    shape_axis.grid(True, linestyle=":", linewidth=0.7, alpha=0.8)
    shape_axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        frameon=True,
    )
    shape_axis.text(
        0.03,
        0.93,
        "(b)",
        transform=shape_axis.transAxes,
        va="top",
    )
    shape_axis.tick_params(labelbottom=False)

    blend_axis.plot(
        span,
        blend_weight,
        color=SET1_COLORS[2],
        linewidth=2.0,
        label=r"Korrekturgewicht $1-H(x/x_b)$",
    )
    blend_axis.fill_between(
        span,
        0.0,
        blend_weight,
        color=SET1_COLORS[2],
        alpha=0.18,
    )
    blend_axis.axvline(
        blend_end,
        color="0.25",
        linestyle=":",
        linewidth=1.4,
        label=r"Ende der Überblendung $x_b$",
    )
    blend_axis.set_xlabel(r"Dimensionslose Radialkoordinate $x$ [-]")
    blend_axis.set_ylabel(r"Korrekturgewicht [-]")
    blend_axis.set_xlim(0.0, 1.0)
    blend_axis.set_ylim(0.0, 1.05)
    blend_axis.grid(True, linestyle=":", linewidth=0.7, alpha=0.8)
    blend_axis.legend(loc="upper right", frameon=True)
    blend_axis.text(
        0.92,
        0.10,
        "(c)",
        transform=blend_axis.transAxes,
    )

    OUTPUT_BASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    for suffix in OUTPUT_SUFFIXES:
        figure.savefig(OUTPUT_BASE_PATH.with_suffix(suffix), bbox_inches="tight")


if __name__ == "__main__":
    main()
