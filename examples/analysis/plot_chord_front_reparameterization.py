"""Compare archived APC-Bezier Pareto chords with continuous-law envelopes."""

from __future__ import annotations

import pickle
from math import comb
from pathlib import Path

import matplotlib as mpl
import numpy as np
import scienceplots  # noqa: F401 - registers the Matplotlib styles
from cycler import cycler
from matplotlib import pyplot as plt

from LFProp.Optimize.problem import (
    APC_CONTINUOUS_LOG_Q_BASELINE,
    _apc_bezier_chord_controls,
    _apc_continuous_chord_distribution,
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
RESULT_PATH = (
    ROOT
    / "Datasets/Optimization Results/NSGAII/APCBezier/multiJrelativestress/run_001.pkl"
)
OUTPUT_PATH = ROOT / "Figures/chord_front_reparameterization_comparison.pdf"
PNG_OUTPUT_PATH = OUTPUT_PATH.with_suffix(".png")
SAMPLE_COUNT = 1_000
RANDOM_SEED = 42
CURRENT_OFFSET_BOUNDS = (-2.0, 2.0)
PROPOSED_OFFSET_BOUNDS = (-8.0, 10.0)
ROOT_CHORD_BOUNDS = (0.01, 0.03)


def _archived_pareto_chords(span: np.ndarray) -> np.ndarray:
    """Return the degree-9 Bezier chords stored in the archived final front."""
    with RESULT_PATH.open("rb") as handle:
        result = pickle.load(handle)
    parameters = np.asarray(result["X"], dtype=float)
    basis = np.asarray(
        [
            comb(9, index) * (1.0 - span) ** (9 - index) * span**index
            for index in range(10)
        ]
    ).T
    return np.asarray(
        [basis @ _apc_bezier_chord_controls(values[8:17]) for values in parameters]
    )


def _continuous_chord_samples(
    span: np.ndarray,
    offset_bounds: tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample chords uniformly from the bounded continuous parametrization."""
    offsets = rng.uniform(*offset_bounds, size=(SAMPLE_COUNT, 9))
    root_chords = rng.uniform(*ROOT_CHORD_BOUNDS, size=SAMPLE_COUNT)
    return np.asarray(
        [
            _apc_continuous_chord_distribution(
                span,
                APC_CONTINUOUS_LOG_Q_BASELINE + offset,
                root_chord=root_chord,
            )[0]
            for offset, root_chord in zip(offsets, root_chords, strict=True)
        ]
    )


def _draw_panel(
    axis: plt.Axes,
    span: np.ndarray,
    pareto_chords_mm: np.ndarray,
    samples_mm: np.ndarray | None,
    *,
    log_scale: bool,
    label: str,
) -> None:
    """Draw Pareto curves and, when supplied, a sampled achievable envelope."""
    if samples_mm is not None:
        lower, median, upper = np.percentile(samples_mm, (5, 50, 95), axis=0)
        if log_scale:
            lower = np.where(lower > 0.0, lower, np.nan)
            median = np.where(median > 0.0, median, np.nan)
            upper = np.where(upper > 0.0, upper, np.nan)
        axis.fill_between(
            span,
            lower,
            upper,
            color=SET1_COLORS[0],
            alpha=0.28,
            label="Erreichbarer Bereich (5–95 %)",
        )
        axis.plot(
            span,
            median,
            color=SET1_COLORS[0],
            linewidth=1.4,
            label="Median der Stichprobe",
        )

    chord_data = pareto_chords_mm[:, :-1] if log_scale else pareto_chords_mm
    span_data = span[:-1] if log_scale else span
    for chord in chord_data:
        axis.plot(span_data, chord, color="0.2", alpha=0.32, linewidth=0.8)
    axis.plot([], [], color="0.2", linewidth=1.4, label="Archivierte Pareto-Sehnen")

    axis.text(
        0.03,
        0.94,
        label,
        transform=axis.transAxes,
        ha="left",
        va="top",
    )
    axis.set_xlabel(r"Dimensionslose Radialkoordinate $s$ [-]")
    axis.set_xlim(0.0, 1.0)
    axis.grid(True, which="both", linestyle=":", linewidth=0.7, alpha=0.8)
    if log_scale:
        axis.set_yscale("log")
        axis.set_ylim(1e-3, 3e4)
    else:
        axis.set_ylim(0.0, 60.0)


def main() -> None:
    """Create linear-detail and full-range chord comparisons."""
    span = np.linspace(0.0, 1.0, 301)
    pareto_chords_mm = 1e3 * _archived_pareto_chords(span)
    rng = np.random.default_rng(RANDOM_SEED)
    current_samples_mm = 1e3 * _continuous_chord_samples(
        span, CURRENT_OFFSET_BOUNDS, rng
    )
    proposed_samples_mm = 1e3 * _continuous_chord_samples(
        span, PROPOSED_OFFSET_BOUNDS, rng
    )

    figure, axes = plt.subplots(2, 3, figsize=(16.0, 8.0), sharex=True)
    panels = (
        (None, "Archivierte Pareto-Front"),
        (current_samples_mm, r"Aktuell: $q$-Offsets $[-2, 2]$"),
        (proposed_samples_mm, r"Vorgeschlagen: $q$-Offsets $[-8, 10]$"),
    )
    for column, (samples, label) in enumerate(panels):
        _draw_panel(
            axes[0, column],
            span,
            pareto_chords_mm,
            samples,
            log_scale=False,
            label=label,
        )
        _draw_panel(
            axes[1, column],
            span,
            pareto_chords_mm,
            samples,
            log_scale=True,
            label=label,
        )
        axes[0, column].set_ylabel(r"Sehnenlänge $c$ [mm]")
        axes[1, column].set_ylabel(r"Sehnenlänge $c$ [mm, logarithmisch]")

    axes[0, 1].legend(loc="upper right", fontsize=9)
    axes[0, 2].legend(loc="upper right", fontsize=9)
    figure.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, bbox_inches="tight")
    figure.savefig(PNG_OUTPUT_PATH, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
