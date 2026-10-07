"""Run numerical convergence and rotational-symmetry checks for LFProp F1A.

This complements ``tests/test_f1a_validation.py``.  The unit tests verify the
expanded F1A kernel against independently differentiated compact potentials;
this script exercises the complete BEMT -> F1A -> retarded-time interpolation
pipeline for the bundled APC 10x7E geometry.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from LFProp import Analyze, Propeller

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import scienceplots  # noqa: F401

    plt.style.use(["science", "no-latex"])
except ImportError:
    pass

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.prop_cycle": plt.cycler(color=plt.get_cmap("Set1").colors),
    }
)


def _evaluate(
    geometry: Path,
    samples_per_revolution: int,
    rpm: float,
    observers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    propeller = Propeller.from_file(
        geometry,
        simulation=Analyze.Simulation(
            revolutions=1,
            timesteps_per_revolution=samples_per_revolution,
            device="cpu",
        ),
    )
    bemt = Analyze.BEMT(propeller, rpm=rpm, v_inf=0.0)
    f1a = Analyze.F1A(propeller, bemt)
    f1a.run(
        observers,
        observer_duration=60.0 / rpm,
        n_observer_times=samples_per_revolution,
    )
    return f1a.p_tot.cpu().numpy(), f1a.ospl.cpu().numpy()


def _periodic_resample(values: np.ndarray, output_count: int) -> np.ndarray:
    input_count = values.shape[-1]
    source_phase = np.arange(input_count + 1) / input_count
    output_phase = np.arange(output_count) / output_count
    return np.stack(
        [np.interp(output_phase, source_phase, np.r_[row, row[0]]) for row in values]
    )


def run_validation(
    geometry: Path,
    output_directory: Path,
    rpm: float,
    resolutions: tuple[int, ...],
) -> pd.DataFrame:
    output_directory.mkdir(parents=True, exist_ok=True)
    observers = np.array(
        [
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.4, 0.0],
        ]
    )
    solutions = {
        resolution: _evaluate(geometry, resolution, rpm, observers)
        for resolution in resolutions
    }
    reference_resolution = resolutions[-1]
    reference_pressure, reference_ospl = solutions[reference_resolution]
    reference_norm = np.linalg.norm(reference_pressure, axis=1)

    rows: list[dict[str, float | int]] = []
    for resolution in resolutions:
        pressure, ospl = solutions[resolution]
        resampled = _periodic_resample(pressure, reference_resolution)
        relative_l2 = (
            np.linalg.norm(resampled - reference_pressure, axis=1) / reference_norm
        )
        rows.append(
            {
                "samples_per_revolution": resolution,
                "maximum_relative_pressure_l2_error": float(relative_l2.max()),
                "observer_0_relative_pressure_l2_error": float(relative_l2[0]),
                "observer_1_relative_pressure_l2_error": float(relative_l2[1]),
                "observer_2_relative_pressure_l2_error": float(relative_l2[2]),
                "maximum_ospl_error_db": float(np.max(np.abs(ospl - reference_ospl))),
                "azimuthal_symmetry_ospl_error_db": float(abs(ospl[0] - ospl[1])),
                "observer_0_ospl_db": float(ospl[0]),
                "observer_1_ospl_db": float(ospl[1]),
                "observer_2_ospl_db": float(ospl[2]),
            }
        )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(
        output_directory / "f1a_numerical_validation_metrics.csv", index=False
    )

    figure, axis = plt.subplots(figsize=(5.2, 3.5))
    non_reference = metrics.iloc[:-1]
    observer_labels = (
        r"Beobachter $(1{,}0;\,1{,}0;\,0{,}0)$ m",
        r"Beobachter $(1{,}0;\,0{,}0;\,1{,}0)$ m",
        r"Beobachter $(0{,}0;\,1{,}4;\,0{,}0)$ m",
    )
    for observer_index, label in enumerate(observer_labels):
        axis.plot(
            non_reference["samples_per_revolution"],
            non_reference[f"observer_{observer_index}_relative_pressure_l2_error"],
            marker="o",
            label=label,
        )
    axis.set_xscale("log")
    axis.set_yscale("log")
    exact_ticks = non_reference["samples_per_revolution"].to_numpy()
    axis.set_xticks(exact_ticks)
    axis.set_xticklabels([str(value) for value in exact_ticks])
    axis.minorticks_off()
    axis.set_xlabel("Zeitschritte pro Umdrehung")
    axis.set_ylabel("Relativer $L_2$-Fehler des Druckverlaufs")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_directory / "f1a_numerical_convergence.png", dpi=300)
    figure.savefig(output_directory / "f1a_numerical_convergence.pdf")
    plt.close(figure)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("Data/10x7E.pkl"))
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("Figures/acoustic_validation"),
    )
    parser.add_argument("--rpm", type=float, default=7000.0)
    parser.add_argument(
        "--resolutions",
        type=int,
        nargs="+",
        default=(90, 180, 360, 720),
    )
    arguments = parser.parse_args()
    resolutions = tuple(sorted(set(arguments.resolutions)))
    if len(resolutions) < 2 or resolutions[0] <= 0:
        parser.error("--resolutions requires at least two positive values")
    metrics = run_validation(
        arguments.geometry,
        arguments.output_directory,
        arguments.rpm,
        resolutions,
    )
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
