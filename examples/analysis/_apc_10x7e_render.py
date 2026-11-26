"""Shared setup and geometry helpers for the APC 10x7E 3D blade renderings."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from LFProp import Propeller
from LFProp.Analyze import Environment, Simulation
from LFProp.plot_style import apply_plot_style

SET1_COLORS = apply_plot_style()


GEOMETRY_PATH = Path("Data/APC Dicts/10x7E.pkl")
RPM = 7000.0
MATERIAL_DENSITY = 1700.0
PLOTTED_SECTION_COUNT = 38


def build_propeller(geometry: dict) -> Propeller:
    """Return the CPU propeller model used by both renderings."""
    return Propeller(
        geometry,
        Environment(),
        Simulation(revolutions=1, timesteps_per_revolution=100, device="cpu"),
    )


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


def interpolate_columns(
    values: np.ndarray, radii: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    """Interpolate a station-wise field with trailing axes onto target radii."""
    columns = values.reshape(len(radii), -1).T
    result = np.column_stack([np.interp(targets, radii, column) for column in columns])
    return result.reshape(len(targets), *values.shape[1:])


def plotted_stations(geometry: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return aerodynamic station indices, their radii and uniform plot radii."""
    radii = np.asarray(geometry["r"], dtype=float)
    aerodynamic = np.flatnonzero(
        (radii > geometry["hub_radius"]) & (radii < geometry["tip_radius"])
    )
    stored_radii = radii[aerodynamic]
    targets = np.linspace(stored_radii[0], stored_radii[-1], PLOTTED_SECTION_COUNT)
    return aerodynamic, stored_radii, targets


def blade_figure() -> tuple[Figure, "mpl.axes.Axes"]:
    """Create the shared orthographic 3D figure."""
    figure = Figure(figsize=(5.1, 3.2), facecolor="white")
    FigureCanvasAgg(figure)
    return figure, figure.add_subplot(111, projection="3d", proj_type="ortho")


def frame_blade(axis, points: np.ndarray, zoom: float) -> None:
    """Scale the axes to the blade, set the common view and hide the axes."""
    axis.auto_scale_xyz(points[:, 0], points[:, 1], points[:, 2])
    axis.set_box_aspect(np.ptp(points, axis=0), zoom=zoom)
    axis.view_init(elev=12.0, azim=45.0, roll=0.0)
    axis.set_axis_off()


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


def save_cropped(figure: Figure, output_paths: tuple[Path, ...]) -> None:
    """Save the figure cropped to its content, then release it."""
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    crop_bbox = content_bbox_inches(figure)
    for output_path in output_paths:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(
            output_path,
            dpi=300,
            bbox_inches=crop_bbox,
            pad_inches=0.0,
            facecolor="white",
        )
    figure.clear()
