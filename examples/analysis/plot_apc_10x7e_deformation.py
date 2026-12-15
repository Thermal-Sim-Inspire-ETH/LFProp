"""Plot the amplified static deformation of one APC 10x7E blade."""

from pathlib import Path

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

from LFProp.Analyze import BEMT, BladeDeformationResult, BladeStressCalculator
from LFProp.geometry import load_propeller_geometry

OUTPUT_PATHS = (
    Path("Figures/apc_10x7e_blade_deformation.svg"),
    Path("Figures/apc_10x7e_blade_deformation.pdf"),
)
# APC quotes 3.1 MSI flexural modulus for its long-glass-fiber composite.
YOUNGS_MODULUS = 21.37e9
POISSON_RATIO = 0.30
SHEAR_MODULUS = YOUNGS_MODULUS / (2.0 * (1.0 + POISSON_RATIO))
DEFORMATION_SCALE = 3.0
UNDEFORMED_COLOR = "0.65"
DEFORMED_COLOR = SET1_COLORS[1]


def rotation_matrix(rotation_vector: np.ndarray) -> np.ndarray:
    """Return the Rodrigues matrix for a global-axis rotation vector."""
    angle = np.linalg.norm(rotation_vector)
    if angle <= np.finfo(float).eps:
        return np.eye(3)
    axis = rotation_vector / angle
    cross_matrix = np.asarray(
        (
            (0.0, -axis[2], axis[1]),
            (axis[2], 0.0, -axis[0]),
            (-axis[1], axis[0], 0.0),
        )
    )
    return (
        np.eye(3)
        + np.sin(angle) * cross_matrix
        + (1.0 - np.cos(angle)) * cross_matrix @ cross_matrix
    )


def plotted_sections(
    geometry: dict,
    centroids: np.ndarray,
    deformation: BladeDeformationResult,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    """Return undeformed and amplified sections at uniform blade stations."""
    aerodynamic, stored_radii, targets = plotted_stations(geometry)
    stored_sections = np.stack(
        [stored_section_coordinates(geometry, index) for index in aerodynamic]
    )
    undeformed_sections = list(
        interpolate_columns(stored_sections, stored_radii, targets)
    )
    target_centroids = interpolate_columns(
        centroids[aerodynamic], stored_radii, targets
    )
    target_displacement = interpolate_columns(
        deformation.displacement[aerodynamic], stored_radii, targets
    )
    target_rotation = interpolate_columns(
        deformation.rotation[aerodynamic], stored_radii, targets
    )
    deformed_sections = []
    for section, centroid, displacement, rotation in zip(
        undeformed_sections,
        target_centroids,
        target_displacement,
        target_rotation,
        strict=True,
    ):
        relative = section - centroid
        displayed_rotation = rotation_matrix(DEFORMATION_SCALE * rotation)
        deformed_sections.append(
            relative @ displayed_rotation.T
            + centroid
            + DEFORMATION_SCALE * displacement
        )

    displayed_centroids = target_centroids + DEFORMATION_SCALE * target_displacement
    return undeformed_sections, deformed_sections, target_centroids, displayed_centroids


def main() -> None:
    geometry = load_propeller_geometry(GEOMETRY_PATH)
    propeller = build_propeller(geometry)
    bemt = BEMT(propeller, rpm=RPM, v_inf=0.0)
    calculator = BladeStressCalculator(propeller)
    stress = calculator.compute_full_stress(MATERIAL_DENSITY, bemt)
    deformation = calculator.compute_static_deformation(
        MATERIAL_DENSITY,
        bemt,
        YOUNGS_MODULUS,
        SHEAR_MODULUS,
        stress_result=stress,
    )
    sections, deformed_sections, centroids, deformed_centroids = plotted_sections(
        geometry,
        stress.section_centroids,
        deformation,
    )

    figure, axis = blade_figure()
    axis.set_position((0.0, 0.10, 1.0, 0.90))
    for section in sections:
        axis.plot(*section.T, color=UNDEFORMED_COLOR, linewidth=0.55, alpha=0.85)
    for section in deformed_sections:
        axis.plot(*section.T, color=DEFORMED_COLOR, linewidth=1.05)
    axis.plot(*centroids.T, color=UNDEFORMED_COLOR, linewidth=0.65, alpha=0.85)
    axis.plot(*deformed_centroids.T, color=DEFORMED_COLOR, linewidth=0.85)

    points = np.concatenate((*sections, *deformed_sections))
    frame_blade(axis, points, zoom=1.52)

    maximum_displacement = np.max(np.linalg.norm(deformation.displacement, axis=1))
    figure.legend(
        handles=[
            Line2D([0], [0], color=UNDEFORMED_COLOR, linewidth=1.0, label="Unverformt"),
            Line2D(
                [0],
                [0],
                color=DEFORMED_COLOR,
                linewidth=1.4,
                label=f"Verformt ({DEFORMATION_SCALE:g}-fach überhöht)",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.14),
        ncol=2,
        frameon=False,
        fontsize=12,
    )

    save_cropped(figure, OUTPUT_PATHS)

    print(f"Maximum displacement: {maximum_displacement * 1.0e3:.3f} mm")
    print(f"Tip displacement [mm]: {deformation.displacement[-1] * 1.0e3}")
    print(f"Tip rotation [deg]: {np.degrees(deformation.rotation[-1])}")


if __name__ == "__main__":
    main()
