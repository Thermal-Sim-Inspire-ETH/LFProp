from __future__ import annotations

from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

_SUPERSAMPLE_FACTOR = 2


def _save_antialiased(figure: Figure, path: Path, *, dpi: int) -> None:
    """Render above the output resolution, then smooth edges on downsampling."""
    with BytesIO() as buffer:
        figure.savefig(
            buffer,
            format="png",
            dpi=dpi * _SUPERSAMPLE_FACTOR,
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor="white",
        )
        buffer.seek(0)
        with Image.open(buffer) as rendered:
            size = tuple(
                round(length / _SUPERSAMPLE_FACTOR) for length in rendered.size
            )
            result = rendered.convert("RGB").resize(size, Image.Resampling.LANCZOS)
            result.save(path, dpi=(dpi, dpi))


def _lfprop_preview_coordinates(vertices: np.ndarray) -> np.ndarray:
    """Map LFProp ``(axial, radial, motion)`` into the established preview view.

    Preview PNGs historically used the APC source axes.  Since LFProp's
    positive motion axis is the negative APC motion axis, the proper rotation
    is ``(-motion, radial, axial)``. Geometry and STL exports remain in LFProp.
    """
    result = np.asarray(vertices, dtype=float)[:, (2, 1, 0)].copy()
    result[:, 0] *= -1.0
    return result


def _axis_limits(vertices: np.ndarray) -> tuple[np.ndarray, float]:
    bounds = np.column_stack((vertices.min(axis=0), vertices.max(axis=0)))
    center = bounds.mean(axis=1)
    radius = 0.58 * float(np.max(bounds[:, 1] - bounds[:, 0]))
    return center, max(radius, 1e-6)


def _draw_mesh(
    axis,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    color: str,
    view_elevation: float = 12.0,
) -> None:
    vertices = _lfprop_preview_coordinates(vertices)
    faces = np.asarray(faces, dtype=np.int64)
    triangles = vertices[faces]
    collection = Poly3DCollection(
        triangles,
        facecolors=color,
        edgecolors="none",
        linewidths=0.0,
        # Suppress seams where adjacent triangles meet; image downsampling
        # smooths the visible silhouette instead.
        antialiased=False,
        alpha=1.0,
    )
    axis.add_collection3d(collection)
    center, radius = _axis_limits(vertices)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_box_aspect((1.0, 1.0, 1.0), zoom=1.25)
    # In preview coordinates the LFProp upper-surface normal points primarily
    # toward -X.  View the blade from that side and roll the camera so the root
    # remains on the left and the tip on the right.
    # Absolute-pitch APC blades need a more axial view (higher elevation).
    # The historical elevation is appropriate for root-aligned blades only.
    axis.view_init(elev=view_elevation, azim=180.0, roll=180.0)
    axis.set_axis_off()


def render_propeller_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    path: str | Path,
    *,
    figsize: tuple[float, float] = (4.8, 3.4),
    color: str = "#3f3f46",
    view_elevation: float = 12.0,
) -> Path:
    """Render a generated normalized propeller blade mesh to a PNG image."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure = Figure(figsize=figsize, facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111, projection="3d", proj_type="ortho")
    _draw_mesh(axis, vertices, faces, color=color, view_elevation=view_elevation)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    _save_antialiased(figure, output_path, dpi=300)
    figure.clear()
    return output_path


def render_propeller_grid(
    meshes: list[tuple[np.ndarray, np.ndarray]],
    path: str | Path,
    *,
    columns: int = 4,
    figsize_per_sample: tuple[float, float] = (3.4, 2.7),
    color: str = "#3f3f46",
    view_elevation: float = 12.0,
) -> Path:
    """Render several generated normalized propeller blades in one PNG grid."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not meshes:
        raise ValueError("At least one mesh is required to render a grid.")

    columns = max(1, min(columns, len(meshes)))
    rows = int(np.ceil(len(meshes) / columns))
    figure = Figure(
        figsize=(figsize_per_sample[0] * columns, figsize_per_sample[1] * rows),
        facecolor="white",
    )
    FigureCanvasAgg(figure)
    for index, (vertices, faces) in enumerate(meshes):
        axis = figure.add_subplot(
            rows, columns, index + 1, projection="3d", proj_type="ortho"
        )
        _draw_mesh(axis, vertices, faces, color=color, view_elevation=view_elevation)

    figure.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.0, hspace=0.0)
    _save_antialiased(figure, output_path, dpi=240)
    figure.clear()
    return output_path
