#!/usr/bin/env python3
"""Create post-processing artefacts for one LFProp optimisation run.

The figures, reconstructed blade dictionaries, and a copy of the TOML
configuration are written next to the supplied ``run_*.pkl`` file.
"""

from __future__ import annotations

import argparse
import pickle
import shutil
from pathlib import Path

import aerosandbox as asb
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401 -- registers the styles
from cycler import cycler
from matplotlib.colors import Normalize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from LFProp.Analyze import BEMT
from LFProp.Optimize import (
    build_optimized_blade_section_mesh_numpy,
    build_problem_from_config,
)
from LFProp.Optimize.plotting import _resample_closed_profile
from LFProp.propeller import Propeller

plt.style.use(["science", "no-latex"])
plt.rcParams.update(
    {"font.size": 12, "axes.prop_cycle": cycler(color=plt.get_cmap("Set1").colors)}
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Path to a run_*.pkl file.")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="TOML configuration used to reconstruct the geometries.",
    )
    parser.add_argument(
        "--lowest-noise-only",
        action="store_true",
        help="Export only the feasible Pareto blade dictionary with the lowest noise.",
    )
    return parser.parse_args()


def save_figure(figure: plt.Figure, output_dir: Path, stem: str) -> None:
    for suffix in ("png", "pdf"):
        figure.savefig(output_dir / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(figure)


def feasible_pareto_indices(F: np.ndarray, G: np.ndarray | None) -> np.ndarray:
    if G is None or G.size == 0:
        feasible = np.ones(len(F), dtype=bool)
    else:
        feasible = np.all(np.asarray(G) <= 0.0, axis=1)
    feasible_indices = np.flatnonzero(feasible)
    if not len(feasible_indices):
        return np.empty(0, dtype=int)
    front = NonDominatedSorting().do(F[feasible], only_non_dominated_front=True)
    return feasible_indices[front]


def finish_axis(axis: plt.Axes) -> None:
    axis.grid(True, linestyle=":")
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(top=False, right=False, which="both")


def plot_pareto(F: np.ndarray, G: np.ndarray | None, output_dir: Path) -> np.ndarray:
    indices = feasible_pareto_indices(F, G)
    if not len(indices):
        raise ValueError("The optimisation contains no feasible Pareto designs.")
    figure, axis = plt.subplots(figsize=(4.5, 3))
    axis.scatter(F[indices, 1], -F[indices, 0], s=28, alpha=0.8)
    axis.set_xlabel("Normierte Schallintensität [-]")
    axis.set_ylabel("Normierter Wirkungsgrad [-]")
    finish_axis(axis)
    figure.tight_layout()
    save_figure(figure, output_dir, "pareto_front")
    return indices


def plot_hypervolume(history: list[float], output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(4.5, 3))
    axis.plot(np.arange(1, len(history) + 1), history, linewidth=1.8)
    axis.set_xlabel("Generation [-]")
    axis.set_ylabel("Normiertes Hypervolumen [-]")
    axis.set_ylim(bottom=0)
    finish_axis(axis)
    figure.tight_layout()
    save_figure(figure, output_dir, "hypervolume")


def plot_constraints(history: list[dict], output_dir: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(4.8, 5.2), sharex=True)
    labels = ("Schubbedingung [-]", "Spannungsbedingung [-]")
    for column, (axis, label) in enumerate(zip(axes, labels, strict=True)):
        # Each history entry holds both constraint columns; retain the selected one.
        values = []
        for entry in history:
            G = entry.get("G")
            values.append(
                None
                if G is None or np.asarray(G).size == 0
                else np.asarray(G, dtype=float)[:, column]
            )
        valid = [(i + 1, item) for i, item in enumerate(values) if item is not None]
        gens = np.asarray([item[0] for item in valid])
        stacked_mean = np.asarray([np.mean(item[1]) for item in valid])
        stacked_low = np.asarray([np.min(item[1]) for item in valid])
        stacked_high = np.asarray([np.max(item[1]) for item in valid])
        axis.plot(gens, stacked_mean, linewidth=1.8)
        axis.fill_between(gens, stacked_low, stacked_high, alpha=0.2, linewidth=0)
        axis.axhline(0, color="black", linestyle="--", linewidth=1)
        axis.set_ylabel(label)
        finish_axis(axis)
    axes[1].set_xlabel("Generation [-]")
    figure.tight_layout()
    save_figure(figure, output_dir, "constraint_history")


def plot_infeasibility(history: list[dict], output_dir: Path) -> None:
    generations, percentages = [], []
    for generation, entry in enumerate(history, start=1):
        G = entry.get("G")
        if G is None or np.asarray(G).size == 0:
            continue
        generations.append(generation)
        percentages.append(100 * np.mean(np.any(np.asarray(G) > 0.0, axis=1)))
    figure, axis = plt.subplots(figsize=(4.5, 3))
    axis.plot(generations, percentages, linewidth=1.8)
    axis.set_xlabel("Generation [-]")
    axis.set_ylabel("Unzulässige Entwürfe [%]")
    axis.set_ylim(0, 100)
    finish_axis(axis)
    figure.tight_layout()
    save_figure(figure, output_dir, "infeasible_designs")


def plot_objectives(history: list[dict], output_dir: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(4.8, 5.2), sharex=True)
    labels = ("Normierter Wirkungsgrad [-]", "Normierte Schallintensität [-]")
    signs = (-1.0, 1.0)
    for column, (axis, label, sign) in enumerate(zip(axes, labels, signs, strict=True)):
        valid = []
        for generation, entry in enumerate(history, start=1):
            F = entry.get("F")
            if F is not None and np.asarray(F).size:
                valid.append((generation, sign * np.asarray(F, dtype=float)[:, column]))
        generations = np.asarray([item[0] for item in valid])
        mean = np.asarray([np.mean(item[1]) for item in valid])
        low = np.asarray([np.min(item[1]) for item in valid])
        high = np.asarray([np.max(item[1]) for item in valid])
        axis.plot(generations, mean, linewidth=1.8)
        axis.fill_between(generations, low, high, alpha=0.2, linewidth=0)
        axis.set_ylabel(label)
        finish_axis(axis)
    axes[1].set_xlabel("Generation [-]")
    figure.tight_layout()
    save_figure(figure, output_dir, "objective_history")


def blade_pressure_coefficients(problem: object, blade: dict) -> np.ndarray:
    """Map NeuralFoil surface pressures at the selected BEMT operating point."""
    propeller = Propeller(
        blade, environment=problem.environment, simulation=problem.simulation
    )
    rpm = float(blade.get("condition_rpms", [blade["design_rpm"]])[0])
    if problem.advance_ratios is None:
        bemt = BEMT(propeller, rpm=rpm, v_inf=problem.v_inf)
    else:
        bemt = BEMT(propeller, rpm=rpm, J=float(problem.advance_ratios[0]))
    solution = bemt.solution_for()
    profiles = np.stack(
        [_resample_closed_profile(profile, 100) for profile in blade["airfoils"]]
    )
    pressure = np.full(profiles.shape[:2], np.nan)
    stations = (np.arange(32) + 0.5) / 32.0
    for index, profile in enumerate(profiles):
        row = solution.iloc[index]
        if not np.isfinite(row["angle_of_attack_deg"]):
            continue
        result = asb.Airfoil(
            coordinates=np.asarray(blade["airfoils"])[index]
        ).get_aero_from_neuralfoil(
            alpha=float(row["angle_of_attack_deg"]),
            Re=float(row["reynolds_number"]),
            mach=float(row["mach_number"]),
            n_crit=bemt.neuralfoil_config.n_crit,
            xtr_upper=bemt.neuralfoil_config.xtr_upper,
            xtr_lower=bemt.neuralfoil_config.xtr_lower,
            model_size=bemt.neuralfoil_config.model_size,
        )
        leading_edge = int(np.argmin(profile[:, 0]))
        upper_first = np.mean(profile[: leading_edge + 1, 1]) > np.mean(
            profile[leading_edge:, 1]
        )
        for side, segment in (
            ("upper" if upper_first else "lower", slice(None, leading_edge + 1)),
            ("lower" if upper_first else "upper", slice(leading_edge, None)),
        ):
            edge_speed = np.array(
                [
                    float(np.asarray(result[f"{side}_bl_ue/vinf_{j}"]).item())
                    for j in range(32)
                ]
            )
            # Bernoulli at the boundary-layer edge: Cp0 = 1 - (ue/Uinf)^2.
            # The surface pressure equals edge pressure in the thin-layer limit.
            cp = 1.0 - edge_speed**2
            pressure[index, segment] = np.interp(profile[segment, 0], stations, cp)
    return np.concatenate((pressure, pressure[:, :1]), axis=1)


def plot_propellers(
    problem: object, X: np.ndarray, indices: np.ndarray, output_dir: Path
) -> None:
    """Plot up to three Pareto blades colored by NeuralFoil pressure coefficient."""
    if len(indices) > 3:
        indices = indices[np.linspace(0, len(indices) - 1, 3, dtype=int)]
    blades = problem.generate_blade_dicts(X[indices])
    meshes = [
        build_optimized_blade_section_mesh_numpy(
            blade, airfoil_points=100, span_interpolation_factor=1, verbose=False
        )
        for blade in blades
    ]
    pressures = [blade_pressure_coefficients(problem, blade) for blade in blades]
    finite = np.concatenate([values[np.isfinite(values)] for values in pressures])
    if not finite.size:
        raise ValueError("No finite NeuralFoil surface pressures were computed.")
    norm = Normalize(vmin=float(np.min(finite)), vmax=float(np.max(finite)))
    cmap = plt.get_cmap("coolwarm")
    columns = min(3, len(meshes))
    rows = int(np.ceil(len(meshes) / columns))
    figure = plt.figure(figsize=(4 * columns, 3.2 * rows))
    for number, (mesh, pressure, blade) in enumerate(
        zip(meshes, pressures, blades, strict=True), start=1
    ):
        axis = figure.add_subplot(rows, columns, number, projection="3d")
        face_pressure = 0.25 * (
            pressure[:-1, :-1]
            + pressure[1:, :-1]
            + pressure[:-1, 1:]
            + pressure[1:, 1:]
        )
        # Display meshes use (profile point, radial station) axis order.
        face_pressure = face_pressure.T
        colors = cmap(norm(np.nan_to_num(face_pressure, nan=norm.vmax)))
        colors[~np.isfinite(face_pressure)] = (0.7, 0.7, 0.7, 1.0)
        axis.plot_surface(
            *mesh,
            facecolors=colors,
            rstride=1,
            cstride=1,
            linewidth=0,
            antialiased=True,
            shade=False,
        )
        points = np.column_stack([coordinates.ravel() for coordinates in mesh])
        lower = np.min(points, axis=0)
        upper = np.max(points, axis=0)
        spans = np.maximum(upper - lower, np.finfo(float).eps)
        padding = 0.08 * spans
        axis.set_xlim(lower[0] - padding[0], upper[0] + padding[0])
        axis.set_ylim(lower[1] - padding[1], upper[1] + padding[1])
        axis.set_zlim(lower[2] - padding[2], upper[2] + padding[2])
        axis.set_box_aspect(spans, zoom=1.25)
        axis.view_init(elev=20, azim=-60)
        axis.set_axis_off()
        axis.text2D(
            0.5,
            0.01,
            f"{blade.get('condition_rpms', [blade['design_rpm']])[0]:.0f} U/min",
            transform=axis.transAxes,
            ha="center",
            va="bottom",
        )
    figure.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=figure.axes,
        shrink=0.65,
        pad=0.02,
        label="Druckbeiwert $C_p$ [-]",
    )
    save_figure(figure, output_dir, "pareto_propeller")


def export_lowest_noise_blades(
    problem: object,
    X: np.ndarray,
    F: np.ndarray,
    pareto_indices: np.ndarray,
    output_dir: Path,
) -> list[Path]:
    """Save every feasible Pareto design tied for the lowest noise objective."""
    lowest_noise = np.min(F[pareto_indices, 1])
    indices = pareto_indices[np.isclose(F[pareto_indices, 1], lowest_noise)]
    blades = problem.generate_blade_dicts(X[indices])
    blade_dir = output_dir / "lowest_noise_propellers"
    blade_dir.mkdir(exist_ok=True)
    paths = []
    for number, blade in enumerate(blades, start=1):
        path = blade_dir / f"lowest_noise_pareto_{number:02d}.pkl"
        with path.open("wb") as handle:
            pickle.dump(blade, handle, protocol=pickle.HIGHEST_PROTOCOL)
        paths.append(path)
    return paths


def main() -> None:
    args = parse_args()
    result_path = args.result.resolve()
    config_path = args.config.resolve()
    if not result_path.is_file() or not config_path.is_file():
        raise FileNotFoundError("Result file or configuration file was not found.")
    output_dir = result_path.parent
    with result_path.open("rb") as handle:
        result = pickle.load(handle)
    F = np.asarray(result["F"], dtype=float)
    X = np.asarray(result["X"], dtype=float)
    G = None if result.get("G") is None else np.asarray(result["G"], dtype=float)
    history = result.get("points_history", [])
    copied_config = output_dir / "optimization_config.toml"
    if config_path != copied_config.resolve():
        shutil.copy2(config_path, copied_config)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    pareto_indices = plot_pareto(F, G, plot_dir)
    if args.lowest_noise_only:
        problem = build_problem_from_config(config_path)
        paths = export_lowest_noise_blades(problem, X, F, pareto_indices, output_dir)
        print("Exported lowest-noise blade dictionaries:")
        print(*paths, sep="\n")
        return
    plot_hypervolume(result.get("hv_history", []), plot_dir)
    plot_constraints(history, plot_dir)
    plot_infeasibility(history, plot_dir)
    plot_objectives(history, plot_dir)
    problem = build_problem_from_config(config_path)
    plot_propellers(problem, X, pareto_indices, plot_dir)
    print(f"Post-processing completed: {output_dir}")


if __name__ == "__main__":
    main()
