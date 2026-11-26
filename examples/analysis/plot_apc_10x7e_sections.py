"""Render the APC 10x7E blade sections with BEMT force vectors."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from LFProp import Propeller
from LFProp.Analyze import BEMT, Environment, Simulation
from LFProp.geometry import load_propeller_geometry

GEOMETRY_PATH = Path("Data/APC Dicts/10x7E.pkl")
OUTPUT_PATHS = (
    Path("Figures/apc_10x7e_blade_sections.svg"),
    Path("Figures/apc_10x7e_blade_sections.pdf"),
)
RPM = 7000.0
THRUST_VISUAL_SCALE = 20.0
DRAG_VISUAL_SCALE = 50.0
BASE_FORCE_LENGTH_PER_NEWTON = 0.003


def section_coordinates(geometry: dict) -> list[np.ndarray]:
    """Return the physical 3D coordinates of the aerodynamic blade sections."""
    radii = np.asarray(geometry["r"])
    aerodynamic = np.flatnonzero(
        (radii > geometry["hub_radius"]) & (radii < geometry["tip_radius"])
    )
    stored_sections = []
    for index in aerodynamic:
        radius = geometry["r"][index]
        chord = geometry["chord"][index]
        twist = geometry["twist"][index]
        sweep = geometry["sweep"][index]
        rake = geometry["rake"][index]
        airfoil = geometry["airfoils"][index]
        theta = np.radians(twist)
        x_local = np.asarray(airfoil)[:, 0] * chord
        z_local = np.asarray(airfoil)[:, 1] * chord
        x = -sweep + np.cos(theta) * x_local + np.sin(theta) * z_local
        z = rake - np.sin(theta) * x_local + np.cos(theta) * z_local
        stored_sections.append(np.column_stack((x, np.full_like(x, radius), z)))

    stored_sections = np.stack(stored_sections)
    stored_radii = radii[aerodynamic]
    target_radii = np.linspace(stored_radii[0], stored_radii[-1], 38)
    sections = []
    for target_radius in target_radii:
        section = np.empty_like(stored_sections[0])
        for point_index in range(section.shape[0]):
            for coordinate_index in range(section.shape[1]):
                section[point_index, coordinate_index] = np.interp(
                    target_radius,
                    stored_radii,
                    stored_sections[:, point_index, coordinate_index],
                )
        sections.append(section)
    return sections


def solve_section_forces(geometry: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return radius, per-blade thrust, and per-blade drag at 7000 RPM."""
    propeller = Propeller(
        geometry,
        Environment(),
        Simulation(revolutions=1, timesteps_per_revolution=100, device="cpu"),
    )
    solution = BEMT(propeller, rpm=RPM, v_inf=0.0).solution_for()
    radius = solution["r"].to_numpy()
    thrust = solution["section_thrust"].to_numpy() / propeller.n_blades
    drag = (
        np.divide(
            solution["section_torque"].to_numpy(),
            radius,
            out=np.full_like(radius, np.nan),
            where=radius > 0.0,
        )
        / propeller.n_blades
    )
    valid = np.isfinite(thrust) & np.isfinite(drag)
    return radius[valid], thrust[valid], drag[valid]


def draw_force_arrows(axis, sections: list[np.ndarray], geometry: dict) -> None:
    """Draw one pair of BEMT thrust and drag vectors per plotted section."""
    force_radius, thrust, drag = solve_section_forces(geometry)
    thrust_length_scale = THRUST_VISUAL_SCALE * BASE_FORCE_LENGTH_PER_NEWTON
    drag_length_scale = DRAG_VISUAL_SCALE * BASE_FORCE_LENGTH_PER_NEWTON

    for section in sections:
        radius = float(section[0, 1])
        anchor = 0.5 * (np.min(section, axis=0) + np.max(section, axis=0))
        thrust_length = thrust_length_scale * np.interp(radius, force_radius, thrust)
        drag_length = drag_length_scale * np.interp(radius, force_radius, drag)

        axis.quiver(
            *anchor,
            0.0,
            0.0,
            thrust_length,
            color="tab:blue",
            linewidth=0.75,
            arrow_length_ratio=0.28,
        )
        axis.quiver(
            *anchor,
            drag_length,
            0.0,
            0.0,
            color="tab:red",
            linewidth=0.75,
            arrow_length_ratio=0.28,
        )


def main() -> None:
    geometry = load_propeller_geometry(GEOMETRY_PATH)
    sections = section_coordinates(geometry)

    figure = Figure(figsize=(4.6, 3.2), facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111, projection="3d", proj_type="ortho")
    for section in sections:
        axis.plot(
            section[:, 0],
            section[:, 1],
            section[:, 2],
            color="black",
            linewidth=1,
            solid_capstyle="round",
            solid_joinstyle="round",
        )
    draw_force_arrows(axis, sections, geometry)

    points = np.concatenate(sections)
    extents = np.ptp(points, axis=0)
    axis.set_box_aspect(extents, zoom=1.45)
    axis.view_init(elev=12.0, azim=45.0, roll=0.0)
    axis.set_axis_off()

    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    for output_path in OUTPUT_PATHS:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor="white",
        )
    figure.clear()


if __name__ == "__main__":
    main()
