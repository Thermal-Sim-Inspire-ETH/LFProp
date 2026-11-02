"""Plot the compact peak-and-tail twist space and its APC 10x7E fit.

The law permits a short root transition to an inboard twist maximum.  It is
strictly decreasing outside that transition, where the blade sections are
aerodynamically relevant.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib as mpl
import numpy as np
import scienceplots  # noqa: F401 - registers the Matplotlib styles
from cycler import cycler
from matplotlib import pyplot as plt
from scipy.optimize import least_squares

from LFProp.Optimize.problem import _apc_inverse_twist_distribution

plt.style.use(["science", "no-latex"])
SET1_COLORS = mpl.colormaps["Set1"].colors
mpl.rcParams.update({"font.size": 12, "axes.prop_cycle": cycler(color=SET1_COLORS)})

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_PATH = ROOT / "Data" / "10x7E.pkl"
OUTPUT_PATH = ROOT / "Figures" / "peak_tail_twist_reconstruction.pdf"
PREVIEW_PATH = OUTPUT_PATH.with_suffix(".png")
RANDOM_SEED = 42


def peak_tail_twist(span: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Evaluate a root transition followed by a strictly decreasing tail.

    ``parameters`` are ``(root, peak, tip, peak_span, tail_exponent)`` in
    degrees except for the two dimensionless shape values.  The cubic inner
    segment has zero slope at its endpoints; the outer power tail is strictly
    decreasing for ``peak > tip`` and a positive exponent.
    """
    root, peak, tip, peak_span, tail_exponent = np.asarray(parameters, float)
    s = np.asarray(span, float)
    inner_coordinate = np.clip(s / peak_span, 0.0, 1.0)
    smoothstep = 3.0 * inner_coordinate**2 - 2.0 * inner_coordinate**3
    inner = root + (peak - root) * smoothstep
    outer_coordinate = np.clip((s - peak_span) / (1.0 - peak_span), 0.0, 1.0)
    outer = tip + (peak - tip) * (1.0 - outer_coordinate) ** tail_exponent
    return np.where(s <= peak_span, inner, outer)


def fit_peak_tail(span: np.ndarray, twist: np.ndarray) -> np.ndarray:
    """Fit the five-parameter law, retaining physically ordered angles."""
    lower = np.array([0.0, 0.0, 0.0, 0.025, 0.1])
    upper = np.array([60.0, 70.0, 30.0, 0.30, 10.0])

    def residual(parameters: np.ndarray) -> np.ndarray:
        root, peak, tip, *_ = parameters
        # The penalties make the sampled and fitted law rise then decay.
        ordering_penalty = 100.0 * np.array(
            [max(0.0, root - peak), max(0.0, tip - peak)]
        )
        return np.concatenate(
            (peak_tail_twist(span, parameters) - twist, ordering_penalty)
        )

    rng = np.random.default_rng(RANDOM_SEED)
    starts = [np.array([twist[0], np.max(twist), twist[-1], 0.14, 2.0])]
    starts.extend(lower + rng.random(5) * (upper - lower) for _ in range(64))
    fit = min(
        (least_squares(residual, start, bounds=(lower, upper)) for start in starts),
        key=lambda result: np.sum(result.fun**2),
    )
    return fit.x


def fit_current_inverse_law(
    radii: np.ndarray, twist: np.ndarray, hub_radius: float, tip_radius: float
) -> np.ndarray:
    """Return the closest twist profile from the current monotone law."""
    lower = np.array([0.0, 10.0, 0.05, 0.13449954])
    upper = np.array([20.0, 50.0, 7.66838106, 2.0])

    def residual(parameters: np.ndarray) -> np.ndarray:
        return (
            _apc_inverse_twist_distribution(
                radii, parameters, r_hub=hub_radius, r_tip=tip_radius
            )
            - twist
        )

    rng = np.random.default_rng(RANDOM_SEED)
    starts = [0.5 * (lower + upper)]
    starts.extend(lower + rng.random(4) * (upper - lower) for _ in range(64))
    fit = min(
        (least_squares(residual, start, bounds=(lower, upper)) for start in starts),
        key=lambda result: np.sum(result.fun**2),
    )
    return fit.x


def main() -> None:
    """Render the feasible distributions and APC 10x7E reconstruction."""
    with REFERENCE_PATH.open("rb") as handle:
        reference = pickle.load(handle)
    radii = np.asarray(reference["r"], float)
    twists = np.asarray(reference["twist"], float)
    hub_radius = float(reference["hub_radius"])
    tip_radius = float(reference["tip_radius"])

    active_radii = np.linspace(hub_radius + 0.001, tip_radius - 0.001, 30)
    active_span = (active_radii - hub_radius) / (tip_radius - hub_radius)
    active_twists = np.interp(active_radii, radii, twists)
    peak_tail_parameters = fit_peak_tail(active_span, active_twists)
    inverse_parameters = fit_current_inverse_law(
        active_radii, active_twists, hub_radius, tip_radius
    )

    dense_span = np.linspace(0.0, 1.0, 400)
    dense_radii = hub_radius + dense_span * (tip_radius - hub_radius)
    target_twist = np.interp(dense_radii, radii, twists)
    peak_tail_fit = peak_tail_twist(dense_span, peak_tail_parameters)
    inverse_fit = _apc_inverse_twist_distribution(
        dense_radii, inverse_parameters, r_hub=hub_radius, r_tip=tip_radius
    )
    peak_tail_rms = np.sqrt(
        np.mean(
            (peak_tail_twist(active_span, peak_tail_parameters) - active_twists) ** 2
        )
    )
    inverse_rms = np.sqrt(
        np.mean(
            (
                _apc_inverse_twist_distribution(
                    active_radii, inverse_parameters, r_hub=hub_radius, r_tip=tip_radius
                )
                - active_twists
            )
            ** 2
        )
    )

    figure, (space_axis, fit_axis) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    rng = np.random.default_rng(RANDOM_SEED)
    for _ in range(250):
        tip = rng.uniform(5.0, 20.0)
        peak = rng.uniform(max(tip + 5.0, 30.0), 60.0)
        root = rng.uniform(10.0, peak)
        parameters = np.array(
            [root, peak, tip, rng.uniform(0.05, 0.20), rng.uniform(0.5, 4.0)]
        )
        space_axis.plot(
            dense_span,
            peak_tail_twist(dense_span, parameters),
            color=SET1_COLORS[0],
            alpha=0.035,
            linewidth=0.7,
        )
    space_axis.axvspan(0.0, 0.20, color="0.85", zorder=-2)
    space_axis.text(0.10, 6.0, "Wurzelübergang", ha="center", va="bottom", fontsize=10)
    space_axis.set_ylabel(r"Verwindung $\theta$ [deg]")
    space_axis.set_title("Erreichbare Verwindungsverteilungen")

    fit_axis.plot(
        dense_span, target_twist, color="black", linewidth=2.2, label="APC 10x7E"
    )
    fit_axis.plot(
        dense_span,
        peak_tail_fit,
        linewidth=2.0,
        label=rf"Spitze-Nachlauf-Modell (RMS {peak_tail_rms:.2f} deg)",
    )
    fit_axis.plot(
        dense_span,
        inverse_fit,
        linewidth=1.6,
        linestyle="--",
        label=rf"Aktuelles inverses Modell (RMS {inverse_rms:.2f} deg)",
    )
    fit_axis.scatter(active_span, active_twists, color="black", s=12, zorder=3)
    fit_axis.axvline(
        peak_tail_parameters[3], color=SET1_COLORS[1], linestyle=":", linewidth=1.2
    )
    fit_axis.set_title("APC-10x7E-Rekonstruktion")
    fit_axis.legend(fontsize=9, loc="best")

    for axis in (space_axis, fit_axis):
        axis.set_xlabel(r"Dimensionslose Radialkoordinate $s$ [-]")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 65.0)
        axis.grid(True, linestyle=":", linewidth=0.7, alpha=0.8)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(OUTPUT_PATH, bbox_inches="tight")
    figure.savefig(PREVIEW_PATH, dpi=180, bbox_inches="tight")
    print(f"Gespeichert: {OUTPUT_PATH}")
    print(
        "Spitze-Nachlauf-Parameter:", np.array2string(peak_tail_parameters, precision=5)
    )


if __name__ == "__main__":
    main()
