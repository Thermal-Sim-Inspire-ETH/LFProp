"""Plot the amplified static deformation of one APC 10x7E blade."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import scienceplots  # noqa: F401 - registers the Matplotlib styles
from cycler import cycler
from matplotlib import style
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from LFProp import Propeller
from LFProp.Analyze import (
    BEMT,
    BladeDeformationResult,
    BladeStressCalculator,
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
    Path("Figures/apc_10x7e_blade_deformation.svg"),
    Path("Figures/apc_10x7e_blade_deformation.pdf"),
)
RPM = 7000.0
MATERIAL_DENSITY = 1700.0
# APC quotes 3.1 MSI flexural modulus for its long-glass-fiber composite.
YOUNGS_MODULUS = 21.37e9
POISSON_RATIO = 0.30
SHEAR_MODULUS = YOUNGS_MODULUS / (2.0 * (1.0 + POISSON_RATIO))
DEFORMATION_SCALE = 3.0
PLOTTED_SECTION_COUNT = 38
UNDEFORMED_COLOR = "0.65"
DEFORMED_COLOR = SET1_COLORS[1]


def stored_section_coordinates(geometry: dict, index: int) -> np.ndarray:
    """Return one stored section in blade-fixed Cartesian coordinates."""
    radius = geometry["r"][index]
    chord = geometry["chord"][index]
    theta = np.radians(geometry["twist"][index])
    airfoil = np.asarray(geometry["airfoils"][index])
    x_local = airfoil[:, 0] * chord
    z_local = airfoil[:, 1] * chord
    x = -geometry["sweep"][index] + np.cos(theta) * x_local + np.sin(theta) * z_local
    z = geometry["rake"][index] - np.sin(theta) * x_local + np.cos(theta) * z_local
    return np.column_stack((x, np.full_like(x, radius), z))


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


def interpolate_vector(
    values: np.ndarray, radii: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    """Interpolate a station-wise vector field onto target radii."""
    return np.column_stack(
        [np.interp(targets, radii, values[:, component]) for component in range(3)]
    )


def plotted_sections(
    geometry: dict,
    centroids: np.ndarray,
    deformation: BladeDeformationResult,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    """Return undeformed and amplified sections at uniform blade stations."""
    radii = np.asarray(geometry["r"], dtype=float)
    aerodynamic = np.flatnonzero(
        (radii > geometry["hub_radius"]) & (radii < geometry["tip_radius"])
    )
    stored_radii = radii[aerodynamic]
    targets = np.linspace(stored_radii[0], stored_radii[-1], PLOTTED_SECTION_COUNT)
    stored_sections = np.stack(
        [stored_section_coordinates(geometry, index) for index in aerodynamic]
    )

    undeformed_sections = []
    for target in targets:
        section = np.empty_like(stored_sections[0])
        for point_index in range(section.shape[0]):
            for component in range(3):
                section[point_index, component] = np.interp(
                    target,
                    stored_radii,
                    stored_sections[:, point_index, component],
                )
        undeformed_sections.append(section)

    target_centroids = interpolate_vector(centroids[aerodynamic], stored_radii, targets)
    target_displacement = interpolate_vector(
        deformation.displacement[aerodynamic],
        stored_radii,
        targets,
    )
    target_rotation = interpolate_vector(
        deformation.rotation[aerodynamic],
        stored_radii,
        targets,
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


def content_bbox_inches(figure: Figure, margin_pixels: int = 8):
    """Return a tight vector-output bounding box from rendered non-white pixels."""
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
    propeller = Propeller(
        geometry,
        Environment(),
        Simulation(revolutions=1, timesteps_per_revolution=100, device="cpu"),
    )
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

    figure = Figure(figsize=(5.1, 3.2), facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111, projection="3d", proj_type="ortho")
    axis.set_position((0.0, 0.10, 1.0, 0.90))
    for section in sections:
        axis.plot(*section.T, color=UNDEFORMED_COLOR, linewidth=0.55, alpha=0.85)
    for section in deformed_sections:
        axis.plot(*section.T, color=DEFORMED_COLOR, linewidth=1.05)
    axis.plot(*centroids.T, color=UNDEFORMED_COLOR, linewidth=0.65, alpha=0.85)
    axis.plot(*deformed_centroids.T, color=DEFORMED_COLOR, linewidth=0.85)

    points = np.concatenate((*sections, *deformed_sections))
    axis.auto_scale_xyz(points[:, 0], points[:, 1], points[:, 2])
    axis.set_box_aspect(np.ptp(points, axis=0), zoom=1.52)
    axis.view_init(elev=12.0, azim=45.0, roll=0.0)
    axis.set_axis_off()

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

    print(f"Maximum displacement: {maximum_displacement * 1.0e3:.3f} mm")
    print(f"Tip displacement [mm]: {deformation.displacement[-1] * 1.0e3}")
    print(f"Tip rotation [deg]: {np.degrees(deformation.rotation[-1])}")


if __name__ == "__main__":
    main()
