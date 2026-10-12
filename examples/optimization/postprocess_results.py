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

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401 -- registers the styles
from cycler import cycler
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from LFProp.Optimize import (
    build_optimized_blade_section_mesh_numpy,
    build_problem_from_config,
)


plt.style.use(["science", "no-latex"])
plt.rcParams.update({"font.size": 12, "axes.prop_cycle": cycler(color=plt.get_cmap("Set1").colors)})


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
        figure.savefig(output_dir / f"{stem}.{suffix}", dpi=200, bbox_inches="tight")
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
    axis.set_xlabel("Normalised acoustic intensity [-]")
    axis.set_ylabel("Normalised efficiency [-]")
    finish_axis(axis)
    figure.tight_layout()
    save_figure(figure, output_dir, "pareto_front")
    return indices


def plot_hypervolume(history: list[float], output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(4.5, 3))
    axis.plot(np.arange(1, len(history) + 1), history, linewidth=1.8)
    axis.set_xlabel("Generation [-]")
    axis.set_ylabel("Normalised hypervolume [-]")
    axis.set_ylim(bottom=0)
    finish_axis(axis)
    figure.tight_layout()
    save_figure(figure, output_dir, "hypervolumen")


def plot_constraints(history: list[dict], output_dir: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(4.5, 4), sharex=True)
    labels = ("Thrust constraint [-]", "Stress constraint [-]")
    for column, (axis, label) in enumerate(zip(axes, labels, strict=True)):
        # Each history entry holds both constraint columns; retain the selected one.
        values = []
        for entry in history:
            G = entry.get("G")
            values.append(None if G is None or np.asarray(G).size == 0 else np.asarray(G, dtype=float)[:, column])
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
    save_figure(figure, output_dir, "nebenbedingungen")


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
    axis.set_ylabel("Infeasible designs [%]")
    axis.set_ylim(0, 100)
    finish_axis(axis)
    figure.tight_layout()
    save_figure(figure, output_dir, "unzulassige_entwurfe")


def plot_objectives(history: list[dict], output_dir: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(4.5, 4), sharex=True)
    labels = ("Normalised efficiency [-]", "Normalised acoustic intensity [-]")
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
    save_figure(figure, output_dir, "zielgroessen")


def plot_propellers(problem: object, X: np.ndarray, indices: np.ndarray, output_dir: Path) -> None:
    """Plot up to three evenly distributed Pareto geometries."""
    if len(indices) > 3:
        indices = indices[np.linspace(0, len(indices) - 1, 3, dtype=int)]
    blades = problem.generate_blade_dicts(X[indices])
    meshes = [build_optimized_blade_section_mesh_numpy(blade, airfoil_points=100, span_interpolation_factor=1, verbose=False) for blade in blades]
    columns = min(3, len(meshes))
    rows = int(np.ceil(len(meshes) / columns))
    figure = plt.figure(figsize=(4 * columns, 3.2 * rows))
    radii = [float(blade["tip_radius"]) for blade in blades]
    extent = 1.08 * max(radii)
    axial_extent = max(0.12 * extent, *(float(np.max(np.abs(mesh[2]))) for mesh in meshes))
    for number, mesh in enumerate(meshes, start=1):
        axis = figure.add_subplot(rows, columns, number, projection="3d")
        axis.plot_surface(*mesh, color=plt.get_cmap("Set1")(0), linewidth=0, antialiased=True, alpha=0.95)
        axis.set_xlim(-extent, extent)
        axis.set_ylim(-extent, extent)
        axis.set_zlim(-axial_extent, axial_extent)
        axis.set_box_aspect((extent, extent, axial_extent), zoom=1.35)
        axis.view_init(elev=28, azim=-55)
        axis.set_axis_off()
    figure.tight_layout()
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
    pareto_indices = plot_pareto(F, G, output_dir)
    if args.lowest_noise_only:
        problem = build_problem_from_config(config_path)
        paths = export_lowest_noise_blades(problem, X, F, pareto_indices, output_dir)
        print("Exported lowest-noise blade dictionaries:")
        print(*paths, sep="\n")
        return
    plot_hypervolume(result.get("hv_history", []), output_dir)
    plot_constraints(history, output_dir)
    plot_infeasibility(history, output_dir)
    plot_objectives(history, output_dir)
    problem = build_problem_from_config(config_path)
    plot_propellers(problem, X, pareto_indices, output_dir)
    print(f"Post-processing completed: {output_dir}")


if __name__ == "__main__":
    main()
