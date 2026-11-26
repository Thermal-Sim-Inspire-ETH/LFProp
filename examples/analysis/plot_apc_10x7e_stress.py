"""Render APC 10x7E blade-section stresses and stress-scaled arrows."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from _apc_10x7e_render import (
    GEOMETRY_PATH,
    MATERIAL_DENSITY,
    RPM,
    SET1_COLORS,
    blade_figure,
    build_propeller,
    frame_blade,
    interpolate_columns,
    plotted_stations,
    save_cropped,
    stored_section_coordinates,
)
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from LFProp.Analyze import BEMT, BladeStressCalculator, BladeStressResult
from LFProp.geometry import load_propeller_geometry

OUTPUT_PATHS = (
    Path("Figures/apc_10x7e_blade_stress.svg"),
    Path("Figures/apc_10x7e_blade_stress.pdf"),
)
MAX_CENTRIFUGAL_ARROW_LENGTH = 0.012
MAX_BENDING_ARROW_LENGTH = 0.018
CENTRIFUGAL_COLOR = SET1_COLORS[2]
BENDING_COLOR = SET1_COLORS[3]


def solve_stress(geometry: dict) -> BladeStressResult:
    """Return the full stress state for 7000 RPM hover."""
    propeller = build_propeller(geometry)
    bemt = BEMT(propeller, rpm=RPM, v_inf=0.0)
    return BladeStressCalculator(propeller).compute_full_stress(MATERIAL_DENSITY, bemt)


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
    aerodynamic, stored_radii, targets = plotted_stations(geometry)
    stored_sections = np.stack(
        [stored_section_coordinates(geometry, index) for index in aerodynamic]
    )

    def resample(values: np.ndarray) -> np.ndarray:
        return interpolate_columns(values, stored_radii, targets)

    return (
        list(resample(stored_sections)),
        list(resample(color_stress[aerodynamic])),
        resample(stored_centroids[aerodynamic]),
        resample(stored_quarter_chords[aerodynamic]),
        resample(centrifugal_stress[aerodynamic]),
        resample(np.max(np.abs(bending_stress[aerodynamic]), axis=1)),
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

    figure, axis = blade_figure()
    stress_mappable = draw_stress_sections(axis, sections, stresses)
    draw_stress_arrows(axis, centroids, quarter_chords, centrifugal, bending)

    points = np.concatenate(sections)
    frame_blade(axis, points, zoom=1.45)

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

    save_cropped(figure, OUTPUT_PATHS)


if __name__ == "__main__":
    main()
