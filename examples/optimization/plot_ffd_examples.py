"""Plot the configured APC blade, FFD lattice, and illustrative deformations.

Run with ``uv run python examples/optimization/plot_ffd_examples.py``.
Examples use the configured displacement limits and fixed reference radius;
these are geometric demonstrations, not evaluated optimization results.
"""

from __future__ import annotations

import argparse
import tomllib
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from LFProp.geometry import load_propeller_geometry
from LFProp.Optimize.deformative import FFDBox

ROOT = Path(__file__).resolve().parents[2]
COLORS = plt.colormaps["Set1"].colors


def example_displacements(box: FFDBox) -> dict[str, tuple[str, np.ndarray]]:
    """Return bounded control motions with distinct physical effects."""
    examples = {"reference": ("Ausgangsgeometrie", np.zeros(box.dim))}
    for name, label in (
        ("sweep", "Tangentiale Biegung"),
        ("rake", "Axiale Biegung"),
        ("twist", "Verwindung"),
    ):
        values = np.zeros(box.dim)
        for index, (i, j, _, axis) in enumerate(box.active):
            span = j / (box.control_points[1] - 1)
            amplitude = box.max_displacement * span
            if name == "sweep" and axis == 0:
                values[index] = amplitude
            elif name == "rake" and axis == 2:
                values[index] = amplitude
            elif name == "twist" and axis == 2:
                values[index] = amplitude * (2 * i / (box.control_points[0] - 1) - 1)
        examples[name] = label, values
    return examples


def lattice_points(box: FFDBox, values: np.ndarray) -> np.ndarray:
    """Return displaced control nodes, retaining the fixed inboard plane."""
    coordinates = np.meshgrid(
        *(np.linspace(0, 1, count) for count in box.control_points), indexing="ij"
    )
    nodes = box.origin + np.stack(coordinates, axis=-1) * box.length
    for (i, j, k, axis), displacement in zip(box.active, values, strict=True):
        nodes[i, j, k, axis] += displacement
    return nodes


def plot_coordinates(points: np.ndarray) -> np.ndarray:
    """Display radial, tangential, axial coordinates in millimetres."""
    return points[..., [1, 0, 2]] * 1000


def draw_lattice(ax, nodes: np.ndarray, *, color: str, alpha: float) -> None:
    nodes = plot_coordinates(nodes)
    for axis in range(3):
        other_axes = [index for index in range(3) if index != axis]
        for indices in product(*(range(nodes.shape[index]) for index in other_axes)):
            selection = [slice(None)] * 3
            for index, value in zip(other_axes, indices, strict=True):
                selection[index] = value
            line = nodes[tuple(selection)]
            ax.plot(*line.T, color=color, alpha=alpha, linewidth=0.7)
    ax.scatter(
        *nodes.reshape(-1, 3).T, color=color, s=10, alpha=alpha, depthshade=False
    )


def draw_blade(ax, sections: list[np.ndarray], color, *, alpha: float) -> None:
    profiles = plot_coordinates(np.asarray(sections))
    faces = []
    for inner, outer in zip(profiles[:-1], profiles[1:], strict=True):
        for index in range(len(inner) - 1):
            faces.append(
                [inner[index], inner[index + 1], outer[index + 1], outer[index]]
            )
    ax.add_collection3d(
        Poly3DCollection(faces, facecolor=color, edgecolor="none", alpha=alpha)
    )
    for profile in profiles[:: max(1, len(profiles) // 12)]:
        ax.plot(*profile.T, color=color, linewidth=0.5, alpha=0.9)


def save_figure(fig, output_dir: Path, name: str) -> None:
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"{name}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "optimization_ffd_config.toml"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "Data/plots")
    args = parser.parse_args()
    config_path = args.config.resolve()
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    problem = config["problem"]
    options = dict(problem["parametrization_kwargs"])
    reference_path = Path(
        options.pop("reference_blade_path", problem["reference_blade_path"])
    )
    if not reference_path.is_absolute():
        reference_path = config_path.parent / reference_path
    box = FFDBox(load_propeller_geometry(reference_path), **options)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update({"font.size": 12, "axes.prop_cycle": plt.cycler(color=COLORS)})

    examples = example_displacements(box)
    zero = np.zeros(box.dim)
    original_nodes = lattice_points(box, zero)
    all_nodes = np.concatenate(
        [lattice_points(box, values).reshape(-1, 3) for _, values in examples.values()]
    )
    limits = plot_coordinates(all_nodes)
    lower, upper = limits.min(axis=0) - 2, limits.max(axis=0) + 2
    overview = plt.figure(figsize=(15, 10))
    comparison, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for number, (name, (label, values)) in enumerate(examples.items()):
        # Plot the physical FFD mapping directly, avoiding profile resampling.
        sections = []
        for points, weights in zip(box.points, box.weights, strict=True):
            moved = points.copy()
            for axis in box.moving_axes:
                mask = np.array([coordinate == axis for *_, coordinate in box.active])
                moved[:, axis] += weights[:, mask] @ values[mask]
            sections.append(moved)
        color = COLORS[number]
        for fig, ax in (
            (overview, overview.add_subplot(2, 2, number + 1, projection="3d")),
            (plt.figure(figsize=(9, 6)), None),
        ):
            if ax is None:
                ax = fig.add_subplot(projection="3d")
            if name != "reference":
                draw_blade(ax, box.points, "0.6", alpha=0.13)
                draw_lattice(ax, original_nodes, color="0.65", alpha=0.3)
            draw_blade(ax, sections, color, alpha=0.8)
            draw_lattice(ax, lattice_points(box, values), color="0.25", alpha=0.65)
            fixed = plot_coordinates(original_nodes[:, 0]).reshape(-1, 3)
            ax.scatter(*fixed.T, color=COLORS[0], marker="s", s=23, depthshade=False)
            ax.set(
                xlim=(lower[0], upper[0]),
                ylim=(lower[1], upper[1]),
                zlim=(lower[2], upper[2]),
                xlabel="Radius [mm]",
                ylabel="Tangential [mm]",
                zlabel="Axial [mm]",
            )
            ax.set_box_aspect(upper - lower, zoom=0.82)
            ax.grid(False)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_major_locator(MaxNLocator(4))
                axis.set_minor_locator(NullLocator())
                axis.labelpad = 12
                axis.pane.fill = False
            ax.tick_params(pad=1)
            # 3D axis labels can extend beyond the exported figure bounding box.
            ax.set_ylabel("")
            ax.set_zlabel("")
            ax.text2D(0.72, 0.16, "Tangential [mm]", transform=ax.transAxes)
            ax.text2D(0.87, 0.63, "Axial [mm]", transform=ax.transAxes)
            ax.view_init(elev=28, azim=-65)
            ax.legend(
                handles=[
                    Line2D([], [], color=color, lw=3, label=label),
                    Line2D(
                        [], [], color="0.25", marker="o", lw=0.7, label="FFD-Gitter"
                    ),
                    Line2D(
                        [],
                        [],
                        color=COLORS[0],
                        marker="s",
                        ls="",
                        label="Fixierte Knoten",
                    ),
                ],
                loc="upper left",
                frameon=False,
            )
            if fig is not overview:
                save_figure(fig, args.output_dir, f"ffd_{name}")
        blade = box.deform(values)
        radii = np.asarray(blade["r"]) * 1000
        for ax, key, scale in zip(axes, ("chord", "twist"), (1000, 1), strict=True):
            ax.plot(radii, np.asarray(blade[key]) * scale, color=color, label=label)
    overview.subplots_adjust(
        left=0, right=0.95, bottom=0.02, top=0.98, hspace=0.05, wspace=0.05
    )
    save_figure(overview, args.output_dir, "ffd_examples")
    for ax, ylabel in zip(
        axes, ("Sehnenlänge [mm]", "Verwindungswinkel [°]"), strict=True
    ):
        ax.set(xlabel="Radius [mm]", ylabel=ylabel)
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    save_figure(comparison, args.output_dir, "ffd_distributions")
    print(f"Plots saved to {args.output_dir}")


if __name__ == "__main__":
    main()
