"""Render APC 10x7E blade-section stresses and stress-scaled arrows."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import scienceplots  # noqa: F401 - registers the Matplotlib styles
from cycler import cycler
from matplotlib import style
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from LFProp import Propeller
from LFProp.Analyze import (
    BEMT,
    BladeStressCalculator,
    BladeStressResult,
    Environment,
    Simulation,
)
from LFProp.geometry import load_propeller_geometry

style.use(["science", "no-latex"])
SET1_COLORS = mpl.colormaps["Set1"].colors
mpl.rcParams.update(
    {
        "font.size": 12,
        "axes.prop_cycle": cycler(color=SET1_COLORS),
    }
)

GEOMETRY_PATH = Path("Data/10x7E.pkl")
OUTPUT_PATHS = (
    Path("Figures/apc_10x7e_blade_stress.svg"),
    Path("Figures/apc_10x7e_blade_stress.pdf"),
)
RPM = 7000.0
MATERIAL_DENSITY = 1700.0
PLOTTED_SECTION_COUNT = 38
MAX_CENTRIFUGAL_ARROW_LENGTH = 0.012
MAX_BENDING_ARROW_LENGTH = 0.018
CENTRIFUGAL_COLOR = SET1_COLORS[2]
BENDING_COLOR = SET1_COLORS[3]


def solve_stress(geometry: dict) -> BladeStressResult:
    """Return the full stress state for 7000 RPM hover."""
    propeller = Propeller(
        geometry,
        Environment(),
        Simulation(revolutions=1, timesteps_per_revolution=100, device="cpu"),
    )
    bemt = BEMT(propeller, rpm=RPM, v_inf=0.0)
    return BladeStressCalculator(propeller).compute_full_stress(MATERIAL_DENSITY, bemt)


def stored_section_coordinates(geometry: dict, index: int) -> np.ndarray:
    """Return one stored section in the blade-fixed 3D coordinate system."""
    radius = geometry["r"][index]
    chord = geometry["chord"][index]
    theta = np.radians(geometry["twist"][index])
    airfoil = np.asarray(geometry["airfoils"][index])
    x_local = airfoil[:, 0] * chord
    z_local = airfoil[:, 1] * chord
    x = -geometry["sweep"][index] + np.cos(theta) * x_local + np.sin(theta) * z_local
    z = geometry["rake"][index] - np.sin(theta) * x_local + np.cos(theta) * z_local
    return np.column_stack((x, np.full_like(x, radius), z))


def interpolate_stations(
    geometry: dict,
    stored_centroids: np.ndarray,
    stored_quarter_chords: np.ndarray,
    centrifugal_stress: np.ndarray,
    bending_stress: np.ndarray,
    color_stress: np.ndarray,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Interpolate geometry and stress onto uniformly spaced plotted stations."""
    radii = np.asarray(geometry["r"])
    aerodynamic = np.flatnonzero(
        (radii > geometry["hub_radius"]) & (radii < geometry["tip_radius"])
    )
    stored_radii = radii[aerodynamic]
    target_radii = np.linspace(stored_radii[0], stored_radii[-1], PLOTTED_SECTION_COUNT)
    stored_sections = np.stack(
        [stored_section_coordinates(geometry, index) for index in aerodynamic]
    )
    aerodynamic_centroids = stored_centroids[aerodynamic]
    aerodynamic_quarter_chords = stored_quarter_chords[aerodynamic]
    stored_color_stress = color_stress[aerodynamic]
    stored_bending_peak = np.max(np.abs(bending_stress[aerodynamic]), axis=1)

    sections = []
    section_stresses = []
    centroids = []
    quarter_chords = []
    for target_radius in target_radii:
        section = np.empty_like(stored_sections[0])
        stress = np.empty_like(stored_color_stress[0])
        for point_index in range(section.shape[0]):
            stress[point_index] = np.interp(
                target_radius,
                stored_radii,
                stored_color_stress[:, point_index],
            )
            for coordinate_index in range(section.shape[1]):
                section[point_index, coordinate_index] = np.interp(
                    target_radius,
                    stored_radii,
                    stored_sections[:, point_index, coordinate_index],
                )
        sections.append(section)
        section_stresses.append(stress)
        centroids.append(
            np.array(
                [
                    np.interp(
                        target_radius,
                        stored_radii,
                        aerodynamic_centroids[:, coordinate_index],
                    )
                    for coordinate_index in range(3)
                ]
            )
        )
        quarter_chords.append(
            np.array(
                [
                    np.interp(
                        target_radius,
                        stored_radii,
                        aerodynamic_quarter_chords[:, coordinate_index],
                    )
                    for coordinate_index in range(3)
                ]
            )
        )

    centrifugal = np.interp(target_radii, stored_radii, centrifugal_stress[aerodynamic])
    bending_peak = np.interp(target_radii, stored_radii, stored_bending_peak)
    return (
        sections,
        section_stresses,
        np.stack(centroids),
        np.stack(quarter_chords),
        centrifugal,
        bending_peak,
    )


def draw_stress_sections(axis, sections, section_stresses):
    """Draw sections by local von Mises stress and return its color mappable."""
    stress_values = np.concatenate(section_stresses) / 1.0e6
    peak_stress = float(np.percentile(stress_values, 95.0))
    norm = mpl.colors.Normalize(vmin=0.0, vmax=peak_stress)

    for section, stress in zip(sections, section_stresses, strict=True):
        segments = np.stack((section[:-1], section[1:]), axis=1)
        segment_stress = 0.5 * (stress[:-1] + stress[1:]) / 1.0e6
        collection = Line3DCollection(
            segments,
            cmap="inferno",
            norm=norm,
            linewidth=1.0,
        )
        collection.set_array(segment_stress)
        axis.add_collection3d(collection)

    mappable = mpl.cm.ScalarMappable(norm=norm, cmap="inferno")
    mappable.set_array(stress_values)
    return mappable


def draw_stress_arrows(
    axis,
    centroids: np.ndarray,
    quarter_chords: np.ndarray,
    centrifugal_stress: np.ndarray,
    bending_stress: np.ndarray,
) -> None:
    """Draw radial centrifugal and axial bending-stress arrows."""
    centrifugal_scale = MAX_CENTRIFUGAL_ARROW_LENGTH / np.max(centrifugal_stress)
    bending_scale = MAX_BENDING_ARROW_LENGTH / np.max(bending_stress)

    for centroid, quarter_chord, centrifugal, bending in zip(
        centroids,
        quarter_chords,
        centrifugal_stress,
        bending_stress,
        strict=True,
    ):
        axis.quiver(
            *centroid,
            0.0,
            centrifugal_scale * centrifugal,
            0.0,
            color=CENTRIFUGAL_COLOR,
            linewidth=0.75,
            arrow_length_ratio=0.28,
        )
        axis.quiver(
            *quarter_chord,
            0.0,
            0.0,
            bending_scale * bending,
            color=BENDING_COLOR,
            linewidth=0.75,
            arrow_length_ratio=0.28,
        )


def content_bbox_inches(figure: Figure, margin_pixels: int = 8):
    """Return a tight figure bounding box based on rendered non-white pixels."""
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[:, :, :3]
    ink = np.any(image < 250, axis=2)
    rows, columns = np.nonzero(ink)
    if rows.size == 0:
        return figure.bbox_inches

    dpi = figure.dpi
    height, width = ink.shape
    left = max(0, int(columns.min()) - margin_pixels) / dpi
    right = min(width, int(columns.max()) + margin_pixels + 1) / dpi
    bottom = max(0, height - int(rows.max()) - margin_pixels - 1) / dpi
    top = min(height, height - int(rows.min()) + margin_pixels) / dpi
    return mpl.transforms.Bbox.from_extents(left, bottom, right, top)


def main() -> None:
    geometry = load_propeller_geometry(GEOMETRY_PATH)
    stress_result = solve_stress(geometry)
    sections, stresses, centroids, quarter_chords, centrifugal, bending = (
        interpolate_stations(
            geometry,
            stress_result.section_centroids,
            stress_result.quarter_chords,
            stress_result.centrifugal_stress,
            stress_result.bending_stress,
            stress_result.von_mises_stress,
        )
    )

    figure = Figure(figsize=(5.1, 3.2), facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111, projection="3d", proj_type="ortho")
    stress_mappable = draw_stress_sections(axis, sections, stresses)
    draw_stress_arrows(axis, centroids, quarter_chords, centrifugal, bending)

    points = np.concatenate(sections)
    axis.auto_scale_xyz(points[:, 0], points[:, 1], points[:, 2])
    axis.set_box_aspect(np.ptp(points, axis=0), zoom=1.45)
    axis.view_init(elev=12.0, azim=45.0, roll=0.0)
    axis.set_axis_off()

    axis.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=CENTRIFUGAL_COLOR,
                linewidth=1.2,
                label="Zentrifugalspannung",
            ),
            Line2D(
                [0],
                [0],
                color=BENDING_COLOR,
                linewidth=1.2,
                label="Biegespannung an der Viertelsehne",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.02, 0.25),
        frameon=False,
        fontsize=12,
    )

    colorbar = figure.colorbar(
        stress_mappable,
        ax=axis,
        shrink=0.58,
        aspect=18,
        pad=0.0,
        extend="max",
    )
    colorbar.set_label("von-Mises-Spannung [MPa]", fontsize=12)
    colorbar.ax.tick_params(labelsize=12, direction="in")

    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    crop_bbox = content_bbox_inches(figure)
    for output_path in OUTPUT_PATHS:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(
            output_path,
            dpi=300,
            bbox_inches=crop_bbox,
            pad_inches=0.0,
            facecolor="white",
        )
    figure.clear()


if __name__ == "__main__":
    main()
