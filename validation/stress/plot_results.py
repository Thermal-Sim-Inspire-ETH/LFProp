"""Rebuild stress presentation figures on connected section surfaces.

Run from any working directory. Frozen loads avoid a fresh aerodynamic solve.
The recovered enriched stresses retain both traces at element boundaries.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import scienceplots  # noqa: F401
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from LFProp import Propeller
from LFProp.Analyze import BladeStressCalculator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "figures"
PRESSURE_COLOR_LIMIT_KPA = 2.0


def triangles(points, side):
    """Use known contour/span connectivity; never triangulate sample clouds."""
    nr, nc = points.shape[:2]
    start, stop = (0, nc // 2) if side == 0 else (nc // 2, nc - 1)
    cells = []
    for i in range(nr - 1):
        if abs(points[i + 1, 0, 1] - points[i, 0, 1]) < 1e-12:
            continue  # independent stress traces at a shared element boundary
        for j in range(start, stop):
            a, b = i * nc + j, (i + 1) * nc + j
            cells.extend(((a, b, b + 1), (a, b + 1, a + 1)))
    return np.asarray(cells)


def save(fig, name):
    bbox = "tight"
    if name in {"deformed_blade", "pressure_distribution"}:
        # Match the reference script's crop around rendered content. Hidden
        # 3D axes otherwise leave large empty margins in tight bounding boxes.
        fig.canvas.draw()
        pixels = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        rows, columns = np.nonzero(np.any(pixels < 250, axis=2))
        if rows.size:
            margin = 8
            height, width = pixels.shape[:2]
            bbox = matplotlib.transforms.Bbox.from_extents(
                max(0, columns.min() - margin) / fig.dpi,
                max(0, height - rows.max() - margin - 1) / fig.dpi,
                min(width, columns.max() + margin + 1) / fig.dpi,
                min(height, height - rows.min() + margin) / fig.dpi,
            )
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches=bbox)
    plt.close(fig)


def project_fem(samples, values, target, saved, side):
    """Interpolate the sampled FEM field in radius/chord coordinates.

    Boundary values outside the quadrature cloud use nearest sample extension;
    this is a visualization only, never the peak/convergence measurement.
    """

    def coordinates(p):
        r = p[:, 1]
        theta = np.deg2rad(np.interp(r, saved["r"], saved["twist"]))
        x = p[:, 0] + np.interp(r, saved["r"], saved["sweep"])
        z = p[:, 2] - np.interp(r, saved["r"], saved["rake"])
        chord = np.interp(r, saved["r"], saved["chord"])
        return np.c_[
            r / float(saved["tip_radius"]),
            (np.cos(theta) * x - np.sin(theta) * z) / chord,
        ], (np.sin(theta) * x + np.cos(theta) * z) / chord

    uv, height = coordinates(samples)
    # Interpolate the actual upper/lower camber at each sample radius.
    lo = np.clip(np.searchsorted(saved["r"], samples[:, 1]) - 1, 0, len(saved["r"]) - 2)
    fraction = (samples[:, 1] - saved["r"][lo]) / (saved["r"][lo + 1] - saved["r"][lo])
    camber = np.zeros(len(samples))
    for k in np.unique(lo):
        ids = np.flatnonzero(lo == k)
        for station, weight in ((k, 1 - fraction[ids]), (k + 1, fraction[ids])):
            af = saved["airfoils"][station]
            le = np.argmin(af[:, 0])
            upper = np.interp(uv[ids, 1], af[: le + 1, 0][::-1], af[: le + 1, 1][::-1])
            lower = np.interp(uv[ids, 1], af[le:, 0], af[le:, 1])
            camber[ids] += weight * (upper + lower) / 2
    selected = (height >= camber) if side == 0 else (height < camber)
    uv_target, _ = coordinates(target)
    linear = LinearNDInterpolator(uv[selected], values[selected])(uv_target)
    missing = ~np.isfinite(linear)
    linear[missing] = NearestNDInterpolator(uv[selected], values[selected])(
        uv_target[missing]
    )
    return linear


def configure_style():
    OUT.mkdir(exist_ok=True)
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 12,
            "legend.fontsize": 12,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "axes.prop_cycle": plt.cycler(color=plt.cm.Set1.colors),
        }
    )


def load_fields():
    with np.load(HERE / "solid_fem/loads.npz") as archive:
        saved = dict(archive)
    propeller = Propeller.from_file(ROOT / "Data/10x7E.pkl")
    calculator = BladeStressCalculator(propeller)
    bemt = SimpleNamespace(
        collective_deg=0.0, resolve_operating_point=lambda rpm, v: (7000.0, 0.0)
    )
    result = calculator.compute_enriched_stress(
        1700.0,
        bemt,
        21.37e9,
        0.35,
        pressure=saved["pressure"],
        pressure_x=saved["x_nf"],
        span_subdivisions=4,
    )
    nc = saved["profiles"].shape[1]
    points = result.points.reshape(-1, nc, 3)
    displacement = result.displacement.reshape(points.shape)
    vm = result.von_mises_stress / 1e6
    np.savez_compressed(
        HERE / "enriched/presentation_result.npz",
        points=result.points,
        displacement=result.displacement,
        vm=result.von_mises_stress,
    )
    with np.load(HERE / "solid_fem/p2_s0.5_combined/solution.npz") as fem:
        fem_points, fem_vm = fem["points"], fem["vm"]
    fem_fields = [
        project_fem(fem_points, fem_vm / 1e6, result.points, saved, side)
        for side in (0, 1)
    ]
    return (
        saved,
        propeller,
        result,
        points,
        displacement,
        vm,
        fem_fields,
        float(fem_vm.max() / 1e6),
        centrifugal_arrow_data(calculator),
    )


def plot_comparison(points, vm, fem_fields, fem_peak):
    fig, axes = plt.subplots(2, 2, figsize=(12, 3.6), layout="compressed", sharex=True)
    vmax = max(float(vm.max()), fem_peak)
    for col, (fields, label) in enumerate(
        (([vm] * 2, "Analytisch"), (fem_fields, "FEM"))
    ):
        for side in (0, 1):
            ax = axes[side, col]
            flat = points.reshape(-1, 3)
            tri = mtri.Triangulation(
                flat[:, 1] * 1000,
                (-1 if side == 0 else 1) * flat[:, 0] * 1000,
                triangles(points, side),
            )
            im = ax.tripcolor(
                tri,
                fields[side],
                shading="gouraud",
                cmap="inferno",
                vmin=0,
                vmax=vmax,
                rasterized=True,
            )
            ax.set_aspect("equal")
            ax.set_xlim(0, 127)
            ax.text(
                0.98,
                0.95,
                label + "\n" + ("Oberseite" if side == 0 else "Unterseite"),
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=12,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
            )
            if side == 1:
                ax.set_xlabel("Radialkoordinate $r$ [mm]")
    fig.supylabel("Tangentialkoordinate [mm]", fontsize=12)
    fig.colorbar(
        im, ax=axes, label="Von-Mises-Spannung [MPa]", shrink=1.0, aspect=10, pad=0.015
    )
    save(fig, "surface_comparison")


def plot_surface_stress(points, vm):
    fig, axes = plt.subplots(2, 1, figsize=(10, 3.6), layout="compressed", sharex=True)
    for side, ax in enumerate(axes):
        flat = points.reshape(-1, 3)
        tri = mtri.Triangulation(
            flat[:, 1] * 1000,
            (-1 if side == 0 else 1) * flat[:, 0] * 1000,
            triangles(points, side),
        )
        im = ax.tripcolor(
            tri,
            vm,
            shading="gouraud",
            cmap="inferno",
            vmin=0,
            vmax=float(vm.max()),
            rasterized=True,
        )
        ax.set_aspect("equal")
        ax.set_ylabel("Tangential [mm]")
        ax.text(
            0.98,
            0.95,
            "Oberseite" if side == 0 else "Unterseite",
            transform=ax.transAxes,
            ha="right",
            va="top",
        )
    axes[-1].set_xlabel("Radialkoordinate $r$ [mm]")
    fig.colorbar(im, ax=axes, label="Von-Mises-Spannung [MPa]", shrink=0.85)
    save(fig, "surface_stress")


def plot_static_deformation(points, displacement):
    nc = points.shape[1]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    deformed = points + displacement  # physical scale, no amplification
    for column, label in ((0, "Hinterkante"), (nc // 2, "Vorderkante")):
        ax.plot(
            points[:, column, 1] * 1000,
            points[:, column, 2] * 1000,
            ls="--",
            label=f"{label}, unverformt",
        )
        ax.plot(
            deformed[:, column, 1] * 1000,
            deformed[:, column, 2] * 1000,
            label=f"{label}, verformt",
        )
    ax.set(xlabel="Radialkoordinate [mm]", ylabel="Axialkoordinate [mm]")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best")
    ax.text(
        0.02,
        0.98,
        r"$7000\,\mathrm{min}^{-1}$; Verformungsfaktor 1",
        transform=ax.transAxes,
        va="top",
    )
    save(fig, "static_deformation")


def centrifugal_arrow_data(calculator):
    """Exact outboard centrifugal force / section area for schematic arrows."""
    sections = calculator._section_geometry()
    return dict(
        radius=np.asarray(calculator.geometry["r"]),
        centroids=sections.centroids,
        stress=calculator.compute_centrifugal_stress(1700.0, 7000.0 * 2 * np.pi / 60),
    )


def selected_sections(points, hub_radius, tip_radius):
    """Choose 38 evenly spaced physical sections, omitting duplicate traces."""
    aerodynamic = np.flatnonzero(
        (points[:, 0, 1] > hub_radius) & (points[:, 0, 1] < tip_radius)
    )
    _, first = np.unique(points[aerodynamic, 0, 1], return_index=True)
    available = aerodynamic[first]
    radii = points[available, 0, 1]
    targets = np.linspace(radii[0], radii[-1], 38)
    return available[np.abs(radii[:, None] - targets).argmin(axis=0)]


def contour_figure():
    fig = plt.figure(figsize=(6.5, 4.0), facecolor="white")
    ax = fig.add_subplot(111, projection="3d", proj_type="ortho")
    ax.set_axis_off()
    ax.view_init(elev=12.0, azim=45.0, roll=0.0)
    return fig, ax


def fit_contour_view(ax, points):
    flat = np.asarray(points).reshape(-1, 3)
    ax.auto_scale_xyz(flat[:, 0], flat[:, 1], flat[:, 2])
    ax.set_box_aspect(np.ptp(flat, axis=0), zoom=1.45)


def plot_deformed_blade(points, displacement, hub_radius, tip_radius):
    """Undeformed and actual deformed section contours, displacement factor 1."""
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    selected = selected_sections(points, hub_radius, tip_radius)
    original = points[selected]
    deformed = original + displacement[selected]
    fig, ax = contour_figure()
    ax.add_collection3d(
        Line3DCollection(original, colors="0.65", linewidths=0.7, linestyles="--")
    )
    ax.add_collection3d(
        Line3DCollection(deformed, colors=plt.cm.Set1.colors[1], linewidths=1.0)
    )
    fit_contour_view(ax, np.concatenate((original, deformed)))
    ax.legend(
        handles=[
            Line2D([0], [0], color="0.65", ls="--", linewidth=0.7, label="Unverformt"),
            Line2D(
                [0],
                [0],
                color=plt.cm.Set1.colors[1],
                linewidth=1.0,
                label="Verformt",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.02, 0.28),
        ncol=2,
        columnspacing=1.5,
        handlelength=2.3,
        frameon=False,
        fontsize=12,
    )
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    save(fig, "deformed_blade")


def contour_pressure(points, saved):
    """Interpolate the frozen gauge pressure onto physical section contours."""
    output = np.empty(points.shape[:2])
    for i, section in enumerate(points):
        radius = section[0, 1]
        theta = np.deg2rad(np.interp(radius, saved["r"], saved["twist"]))
        chord = np.interp(radius, saved["r"], saved["chord"])
        x = section[:, 0] + np.interp(radius, saved["r"], saved["sweep"])
        z = section[:, 2] - np.interp(radius, saved["r"], saved["rake"])
        xc = (np.cos(theta) * x - np.sin(theta) * z) / chord
        leading_edge = np.argmin(xc)
        for side, indices in enumerate(
            (np.arange(leading_edge + 1), np.arange(leading_edge + 1, len(xc)))
        ):
            pressure = np.array(
                [
                    np.interp(radius, saved["r"], saved["pressure"][:, side, j])
                    for j in range(len(saved["x_nf"]))
                ]
            )
            output[i, indices] = np.interp(xc[indices], saved["x_nf"], pressure)
    return output


def plot_pressure_distribution(points, saved, hub_radius, tip_radius, arrows):
    """Undeformed contours coloured by pressure, with centrifugal stress arrows."""
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    selected = selected_sections(points, hub_radius, tip_radius)
    sections = points[selected]
    pressure = contour_pressure(sections, saved) / 1000  # gauge pressure, kPa
    limit = PRESSURE_COLOR_LIMIT_KPA
    norm = matplotlib.colors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    fig, ax = contour_figure()
    for section, values in zip(sections, pressure, strict=True):
        segments = np.stack((section[:-1], section[1:]), axis=1)
        collection = Line3DCollection(
            segments, cmap="viridis", norm=norm, linewidth=1.0
        )
        collection.set_array(0.5 * (values[:-1] + values[1:]))
        ax.add_collection3d(collection)
    radii = sections[:, 0, 1]
    stress = np.interp(radii, arrows["radius"], arrows["stress"])
    lengths = 0.012 * stress / max(float(stress.max()), 1e-30)
    for radius, length in zip(radii, lengths, strict=True):
        centroid = np.array(
            [
                np.interp(radius, arrows["radius"], arrows["centroids"][:, j])
                for j in range(3)
            ]
        )
        ax.quiver(
            *centroid,
            0.0,
            length,
            0.0,
            color=plt.cm.Set1.colors[2],
            linewidth=0.75,
            arrow_length_ratio=0.28,
        )
    fit_contour_view(ax, sections)
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=plt.cm.Set1.colors[2],
                linewidth=1.2,
                label="Zentrifugalspannung",
            )
        ],
        loc="lower left",
        bbox_to_anchor=(0.02, 0.28),
        frameon=False,
        fontsize=12,
    )
    colorbar = fig.colorbar(
        matplotlib.cm.ScalarMappable(norm=norm, cmap="viridis"),
        ax=ax,
        shrink=0.58,
        aspect=18,
        pad=0.0,
        extend="both",
        ticks=[-2, -1, 0, 1, 2],
    )
    colorbar.set_label("Oberflächendruck [kPa]", fontsize=12)
    colorbar.ax.tick_params(labelsize=12, direction="in")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    save(fig, "pressure_distribution")


def plot_refinement():
    runs = sorted(
        [
            json.loads(p.read_text())
            for p in (HERE / "solid_fem").glob("p2_*_combined/metrics.json")
        ],
        key=lambda x: x["cells"],
    )
    enriched = json.loads((HERE / "enriched/validation_results.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].plot(
        [r["cells"] for r in runs],
        [r["peak_surface_MPa"] for r in runs],
        "o-",
        label="Volumen-FEM, quadratisch",
    )
    axes[0].set(
        xlabel="Anzahl Volumenelemente",
        ylabel="Maximale von-Mises-Spannung [MPa]",
        xscale="log",
    )
    for order in (4, 6):
        group = [r for r in enriched if r["order"] == order]
        axes[1].plot(
            [r["span_subdivisions"] for r in group],
            [r["peak_surface_MPa"] for r in group],
            "o-",
            label=f"Analytisch, Ordnung {order}",
        )
    axes[1].set(
        xlabel="Unterteilungen je radialem Intervall",
        ylabel="Maximale von-Mises-Spannung [MPa]",
    )
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    save(fig, "mesh_independence")


def write_provenance(vm, displacement):
    metadata = {
        "formulation": "enriched",
        "comparison_layout": "2x2: analytical/FEM columns; upper/lower rows",
        "deformation_style": "orthographic section contours; undeformed vs deformed at scale 1",
        "order": 4,
        "span_subdivisions": 4,
        "rpm": 7000,
        "deformation_scale": 1,
        "arrows": "pressure_distribution only; schematic centrifugal axial stress (outboard force / area)",
        "pressure": "frozen NeuralFoil gauge pressure, interpolated in radius and chord; kPa",
        "pressure_color_limits_kPa": [
            -PRESSURE_COLOR_LIMIT_KPA,
            PRESSURE_COLOR_LIMIT_KPA,
        ],
        "pressure_colorbar_extend": "both",
        "peak_MPa": float(vm.max()),
        "max_displacement_mm": float(np.linalg.norm(displacement, axis=2).max() * 1000),
        "surface": "connected native section contours; independent traces at shared knots",
        "FEM_visualization": "interpolation in radius/chord; nearest extrapolation to boundary; not used for metrics",
        "original_plot": "Artifacts/lfprop_enriched/plot_results.py, recovered from session 2026-10-23T16:03:54.787Z; scatter s=2",
    }
    (OUT / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


def main():
    configure_style()
    saved, propeller, _, points, displacement, vm, fem_fields, fem_peak, arrows = (
        load_fields()
    )
    plot_comparison(points, vm, fem_fields, fem_peak)
    plot_surface_stress(points, vm)
    plot_static_deformation(points, displacement)
    plot_deformed_blade(
        points,
        displacement,
        propeller.geometry["hub_radius"],
        propeller.geometry["tip_radius"],
    )
    plot_pressure_distribution(
        points,
        saved,
        propeller.geometry["hub_radius"],
        propeller.geometry["tip_radius"],
        arrows,
    )
    plot_refinement()
    write_provenance(vm, displacement)


if __name__ == "__main__":
    main()
