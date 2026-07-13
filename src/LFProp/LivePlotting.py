from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PropGen.STLGenerator import M_PER_INCH, build_blade_section_mesh_numpy
from PropGen.Utils.HubGeometry import HUB_GEOMETRY_TYPES

from .ProblemOutputs import CandidateEvaluation


_NON_INTERACTIVE_BACKENDS = {
    "agg",
    "cairo",
    "pdf",
    "pgf",
    "ps",
    "svg",
    "template",
}


@dataclass(frozen=True, slots=True)
class _ObjectivePoint:
    """Lightweight history record that does not retain blade geometry."""

    figure_of_merit: float
    contour_area: float
    feasible: bool
    error: str | None
    run_index: int | None
    generation: int | None

    @classmethod
    def from_event(cls, event: CandidateEvaluation) -> _ObjectivePoint:
        return cls(
            figure_of_merit=event.figure_of_merit,
            contour_area=event.contour_area,
            feasible=event.feasible,
            error=event.error,
            run_index=event.run_index,
            generation=event.generation,
        )


class LiveOptimizationPlotter:
    """Update objective-space and propeller-geometry views per evaluation."""

    def __init__(
        self,
        *,
        contour_level: float,
        pause: float = 0.001,
        airfoil_points: int = 100,
    ) -> None:
        if pause < 0.0:
            raise ValueError("plotting pause must be non-negative.")
        if airfoil_points < 8:
            raise ValueError("plotting airfoil_points must be at least 8.")

        self.contour_level = float(contour_level)
        self.pause = float(pause)
        self.airfoil_points = int(airfoil_points)
        self.backend = str(plt.get_backend())
        self.is_interactive = _is_interactive_backend(self.backend)
        self._was_interactive = plt.isinteractive()
        self.events: list[_ObjectivePoint] = []
        self.run_index: int | None = None
        self._closed = False

        self.figure = plt.figure(figsize=(12.0, 5.5), layout="constrained")
        self.objective_axis = self.figure.add_subplot(1, 2, 1)
        self.geometry_axis = self.figure.add_subplot(1, 2, 2, projection="3d")
        self.figure.canvas.mpl_connect("close_event", self._on_close)
        self.reset()

        if self.is_interactive:
            plt.ion()
            plt.show(block=False)

    def reset(self, run_index: int | None = None) -> None:
        """Clear accumulated points before a new optimization run."""
        if self._closed:
            return
        self.run_index = run_index
        self.events.clear()
        self._draw_objective_space(current=None)
        self._prepare_empty_geometry_axis()
        self._refresh()

    def update(self, event: CandidateEvaluation) -> None:
        """Append and render one candidate as soon as evaluation completes."""
        if self._closed or not plt.fignum_exists(self.figure.number):
            self._closed = True
            return

        if event.run_index != self.run_index:
            self.reset(event.run_index)

        point = _ObjectivePoint.from_event(event)
        self.events.append(point)
        self._draw_objective_space(current=point)
        try:
            self._draw_propeller(event)
        except Exception as exc:
            self._draw_geometry_error(event, exc)
        self._refresh()

    def close(self) -> None:
        """Close the live figure and ignore subsequent updates."""
        self._closed = True
        if plt.fignum_exists(self.figure.number):
            plt.close(self.figure)
        self._restore_interactive_state()

    def finish(self) -> None:
        """Restore Matplotlib state while leaving the final frame visible."""
        self._restore_interactive_state()

    def _draw_objective_space(
        self,
        current: _ObjectivePoint | None,
    ) -> None:
        axis = self.objective_axis
        axis.clear()

        successful = [event for event in self.events if event.error is None]
        feasible = [event for event in successful if event.feasible]
        infeasible = [event for event in successful if not event.feasible]
        failed = [event for event in self.events if event.error is not None]

        self._scatter_events(
            axis,
            feasible,
            color="tab:blue",
            marker="o",
            label="Feasible",
            alpha=0.45,
        )
        self._scatter_events(
            axis,
            infeasible,
            color="tab:orange",
            marker="x",
            label="Infeasible",
            alpha=0.55,
        )
        self._scatter_events(
            axis,
            failed,
            color="tab:red",
            marker="X",
            label="Failed",
            alpha=0.75,
        )

        pareto = _pareto_front(feasible)
        if pareto:
            pareto_area = [event.contour_area for event in pareto]
            pareto_fom = [event.figure_of_merit for event in pareto]
            axis.plot(
                pareto_area,
                pareto_fom,
                color="tab:blue",
                linewidth=1.4,
                alpha=0.9,
                zorder=3,
            )
            axis.scatter(
                pareto_area,
                pareto_fom,
                s=34,
                color="tab:blue",
                marker="D",
                edgecolors="white",
                linewidths=0.5,
                label="Feasible Pareto front",
                zorder=4,
            )

        if current is not None:
            color = (
                "tab:red"
                if current.error is not None
                else "tab:green" if current.feasible else "tab:orange"
            )
            axis.scatter(
                [current.contour_area],
                [current.figure_of_merit],
                s=155,
                color=color,
                marker="*" if current.error is None else "X",
                edgecolors="black",
                linewidths=0.9,
                label="Current candidate",
                zorder=6,
            )

        axis.annotate(
            "",
            xy=(0.02, 0.98),
            xycoords="axes fraction",
            xytext=(0.02, 0.82),
            arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.3},
        )
        axis.annotate(
            "",
            xy=(0.82, 0.03),
            xycoords="axes fraction",
            xytext=(0.98, 0.03),
            arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.3},
        )
        axis.set_xlabel(
            f"Contour Area @ {self.contour_level:g} dB(A) [m$^2$]"
        )
        axis.set_ylabel("FoM [-]")
        axis.set_title(_objective_title(current, self.run_index))
        axis.grid(True, linestyle=":", alpha=0.65)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(top=False, right=False, which="both")
        axis.margins(x=0.12, y=0.12)

        handles, labels = axis.get_legend_handles_labels()
        if handles:
            unique = dict(zip(labels, handles))
            axis.legend(
                unique.values(),
                unique.keys(),
                loc="best",
                frameon=False,
                fontsize=9,
            )

    @staticmethod
    def _scatter_events(
        axis: Any,
        events: list[_ObjectivePoint],
        **style: Any,
    ) -> None:
        if not events:
            return
        axis.scatter(
            [event.contour_area for event in events],
            [event.figure_of_merit for event in events],
            s=28,
            linewidths=0.9,
            zorder=2,
            **style,
        )

    def _prepare_empty_geometry_axis(self) -> None:
        axis = self.geometry_axis
        axis.clear()
        axis.set_axis_off()
        title = "Processed propeller"
        if self.run_index is not None:
            title += f" - run {self.run_index}"
        axis.set_title(title)

    def _draw_propeller(self, event: CandidateEvaluation) -> None:
        axis = self.geometry_axis
        axis.clear()

        x_mesh, y_mesh, z_mesh = build_blade_section_mesh_numpy(
            dict(event.geometry),
            airfoil_points=self.airfoil_points,
            span_interpolation_factor=1,
            verbose=False,
        )

        n_blades = int(event.geometry["n_blades"])
        colors = plt.colormaps["Blues"](
            np.linspace(0.55, 0.85, max(n_blades, 2))
        )
        radial_extent = 0.0
        for blade_index in range(n_blades):
            angle = 2.0 * np.pi * blade_index / n_blades
            cos_angle = np.cos(angle)
            sin_angle = np.sin(angle)
            x_rotated = cos_angle * x_mesh - sin_angle * y_mesh
            y_rotated = sin_angle * x_mesh + cos_angle * y_mesh
            radial_extent = max(
                radial_extent,
                float(np.max(np.abs(x_rotated))),
                float(np.max(np.abs(y_rotated))),
            )
            axis.plot_surface(
                x_rotated,
                y_rotated,
                z_mesh,
                color=colors[blade_index],
                linewidth=0.0,
                antialiased=True,
                shade=True,
                alpha=0.92,
            )
            self._draw_blade_cap(
                x_rotated[:, 0],
                y_rotated[:, 0],
                z_mesh[:, 0],
                colors[blade_index],
            )
            self._draw_blade_cap(
                x_rotated[:, -1],
                y_rotated[:, -1],
                z_mesh[:, -1],
                colors[blade_index],
            )

        hub_radius, hub_half_height = _hub_dimensions(event.geometry)
        self._draw_hub(hub_radius, hub_half_height)

        tip_radius = float(event.geometry.get("tip_radius", radial_extent))
        plot_radius = 1.08 * max(radial_extent, tip_radius, hub_radius)
        axial_extent = max(
            float(np.max(np.abs(z_mesh))),
            hub_half_height,
            0.15 * plot_radius,
        )
        axis.set_xlim(-plot_radius, plot_radius)
        axis.set_ylim(-plot_radius, plot_radius)
        axis.set_zlim(-axial_extent, axial_extent)
        axis.set_box_aspect(
            (plot_radius, plot_radius, axial_extent),
            zoom=1.35,
        )
        axis.view_init(elev=28.0, azim=-55.0)
        axis.set_axis_off()
        axis.set_title(_geometry_title(event), fontsize=10)

    def _draw_geometry_error(
        self,
        event: CandidateEvaluation,
        error: Exception,
    ) -> None:
        axis = self.geometry_axis
        axis.clear()
        axis.set_axis_off()
        axis.set_title(_geometry_title(event), fontsize=10)
        message = f"{type(error).__name__}: {error}"
        if len(message) > 180:
            message = message[:177] + "..."
        axis.text2D(
            0.5,
            0.5,
            f"3D preview unavailable\n{message}",
            transform=axis.transAxes,
            ha="center",
            va="center",
            color="tab:red",
            wrap=True,
        )

    def _draw_blade_cap(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        color: np.ndarray,
    ) -> None:
        vertices = np.column_stack((x[:-1], y[:-1], z[:-1]))
        cap = Poly3DCollection(
            [vertices],
            facecolors=[color],
            edgecolors="none",
            alpha=0.92,
        )
        self.geometry_axis.add_collection3d(cap)

    def _draw_hub(self, radius: float, half_height: float) -> None:
        theta = np.linspace(0.0, 2.0 * np.pi, 64)
        axial = np.array([-half_height, half_height])
        theta_side, axial_side = np.meshgrid(theta, axial)
        self.geometry_axis.plot_surface(
            radius * np.cos(theta_side),
            radius * np.sin(theta_side),
            axial_side,
            color="0.35",
            linewidth=0.0,
            shade=True,
            alpha=1.0,
        )

        radial = np.linspace(0.0, radius, 12)
        theta_cap, radial_cap = np.meshgrid(theta, radial)
        cap_x = radial_cap * np.cos(theta_cap)
        cap_y = radial_cap * np.sin(theta_cap)
        for z_value in (-half_height, half_height):
            self.geometry_axis.plot_surface(
                cap_x,
                cap_y,
                np.full_like(cap_x, z_value),
                color="0.42",
                linewidth=0.0,
                shade=True,
                alpha=1.0,
            )

    def _refresh(self) -> None:
        self.figure.canvas.draw_idle()
        if self.is_interactive:
            self.figure.canvas.flush_events()
            if self.pause > 0.0:
                plt.pause(self.pause)
        else:
            self.figure.canvas.draw()

    def _on_close(self, _event: Any) -> None:
        self._closed = True
        self._restore_interactive_state()

    def _restore_interactive_state(self) -> None:
        if self.is_interactive and not self._was_interactive:
            plt.ioff()


def _is_interactive_backend(backend: str) -> bool:
    normalized = backend.lower()
    if "inline" in normalized:
        return False
    return normalized not in _NON_INTERACTIVE_BACKENDS


def _pareto_front(
    events: list[_ObjectivePoint],
) -> list[_ObjectivePoint]:
    finite = [
        event
        for event in events
        if np.isfinite(event.contour_area) and np.isfinite(event.figure_of_merit)
    ]
    if not finite:
        return []

    area = np.asarray([event.contour_area for event in finite])
    fom = np.asarray([event.figure_of_merit for event in finite])
    order = np.lexsort((-fom, area))
    front_indices: list[int] = []
    best_fom = -np.inf
    for index in order:
        if fom[index] > best_fom:
            front_indices.append(int(index))
            best_fom = float(fom[index])
    return [finite[index] for index in front_indices]


def _hub_dimensions(geometry: Mapping[str, Any]) -> tuple[float, float]:
    hub_geometry = HUB_GEOMETRY_TYPES.get(
        str(geometry.get("hub_geometry_key", ""))
    )
    if hub_geometry is not None:
        outer_radius_in, _, thickness_in = hub_geometry
        return (
            float(outer_radius_in) * M_PER_INCH,
            0.5 * float(thickness_in) * M_PER_INCH,
        )

    radius = float(geometry["hub_radius"])
    return radius, 0.2 * radius


def _objective_title(
    current: _ObjectivePoint | None,
    run_index: int | None,
) -> str:
    parts = ["Live objective space"]
    if run_index is not None:
        parts.append(f"run {run_index}")
    if current is not None and current.generation is not None:
        parts.append(f"generation {current.generation}")
    return " - ".join(parts)


def _geometry_title(event: CandidateEvaluation) -> str:
    context = []
    if event.evaluation_number is not None:
        context.append(f"evaluation {event.evaluation_number}")
    context.append(f"candidate {event.batch_index}/{event.batch_size}")

    if event.error is not None:
        metrics = "failed evaluation"
    else:
        status = "feasible" if event.feasible else "infeasible"
        metrics = (
            f"FoM {event.figure_of_merit:.4f} | "
            f"area {event.contour_area:.4f} m$^2$ | {status}"
        )
    return f"Processed propeller - {', '.join(context)}\n{metrics}"
