from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .geometry_generation import HUB_GEOMETRY_TYPES
from .problem import CandidateEvaluation

M_PER_INCH = 0.0254

_OBJECTIVE_INTENSITY_MAX = 1.0e-4
_OBJECTIVE_INTENSITY_MIN_SPAN = 1.0e-6
_OBJECTIVE_AXIS_HEADROOM = 1.12


def build_optimized_blade_section_mesh_numpy(
    blade_dict: Mapping[str, Any],
    *,
    airfoil_points: int | None = None,
    span_interpolation_factor: int = 1,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a display mesh restricted to the stored optimized stations.

    Only optimized span stations are included; no hub-construction sections
    are added to this preview mesh.
    """
    required = ("r", "chord", "twist", "sweep", "rake", "airfoils")
    missing = [key for key in required if key not in blade_dict]
    if missing:
        raise KeyError(f"blade_dict is missing required keys: {missing}")

    radii, chord, twist, sweep, rake = (
        np.asarray(blade_dict[key], dtype=float) for key in required[:-1]
    )
    profiles = np.asarray(blade_dict["airfoils"], dtype=float)
    if (
        radii.ndim != 1
        or radii.size < 2
        or not np.all(np.isfinite(radii))
        or np.any(np.diff(radii) <= 0.0)
    ):
        raise ValueError("blade_dict['r'] must be finite and increasing.")
    if any(values.shape != radii.shape for values in (chord, twist, sweep, rake)):
        raise ValueError("Blade distributions must match blade_dict['r'].")
    if profiles.ndim != 3 or profiles.shape[0] != radii.size or profiles.shape[2] != 2:
        raise ValueError(
            "blade_dict['airfoils'] must have shape (n_sections, n_points, 2)."
        )
    if not all(
        np.all(np.isfinite(values)) for values in (chord, twist, sweep, rake, profiles)
    ):
        raise ValueError("Blade geometry must contain only finite values.")
    if span_interpolation_factor < 1:
        raise ValueError("span_interpolation_factor must be at least 1.")

    source_counts = [
        profile.shape[0] - int(np.linalg.norm(profile[0] - profile[-1]) <= 1.0e-12)
        for profile in profiles
    ]
    point_count = min(source_counts) if airfoil_points is None else int(airfoil_points)
    if point_count < 8:
        raise ValueError("airfoil_points must be at least 8.")

    sections = []
    for radius, local_chord, local_twist, local_sweep, local_rake, profile in zip(
        radii, chord, twist, sweep, rake, profiles, strict=True
    ):
        profile = _resample_closed_profile(profile, point_count)
        theta = np.radians(local_twist)
        x_local = profile[:, 0] * local_chord
        z_local = profile[:, 1] * local_chord
        sections.append(
            np.column_stack(
                (
                    -local_sweep + np.cos(theta) * x_local + np.sin(theta) * z_local,
                    np.full(point_count, radius),
                    local_rake - np.sin(theta) * x_local + np.cos(theta) * z_local,
                )
            )
        )

    section_stack = np.stack(sections)
    if span_interpolation_factor > 1:
        new_count = (radii.size - 1) * span_interpolation_factor + 1
        query = np.linspace(radii[0], radii[-1], new_count)
        interpolated = np.empty((new_count, point_count, 3), dtype=float)
        for point_index in range(point_count):
            for coordinate_index in range(3):
                interpolated[:, point_index, coordinate_index] = np.interp(
                    query,
                    radii,
                    section_stack[:, point_index, coordinate_index],
                )
        section_stack = interpolated

    closed = np.concatenate((section_stack, section_stack[:, :1]), axis=1)
    if verbose:
        print(
            f"Built preview mesh with {closed.shape[0]} sections and "
            f"{closed.shape[1]} closed profile points."
        )
    return tuple(np.transpose(closed[:, :, axis]) for axis in range(3))


def _resample_closed_profile(profile: np.ndarray, point_count: int) -> np.ndarray:
    """Linearly resample a profile at equal arc-length intervals."""
    if profile.shape[0] < 4:
        raise ValueError("Each airfoil profile must contain at least four points.")
    if np.linalg.norm(profile[0] - profile[-1]) <= 1.0e-12:
        profile = profile[:-1]
    closed = np.vstack((profile, profile[0]))
    distance = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1)))
    )
    if distance[-1] <= np.finfo(float).eps:
        raise ValueError("Airfoil profile perimeter must be positive.")
    query = np.linspace(0.0, distance[-1], point_count, endpoint=False)
    return np.column_stack(
        tuple(np.interp(query, distance, closed[:, axis]) for axis in range(2))
    )


@dataclass(frozen=True, slots=True)
class _ObjectivePoint:
    """Lightweight history record that does not retain blade geometry."""

    figure_of_merit: float
    acoustic_intensity: float
    feasible: bool
    violates_thrust: bool
    violates_stress: bool
    error: str | None
    run_index: int | None
    generation: int | None

    @classmethod
    def from_event(cls, event: CandidateEvaluation) -> _ObjectivePoint:
        return cls(
            figure_of_merit=event.figure_of_merit,
            acoustic_intensity=event.acoustic_intensity,
            feasible=event.feasible,
            violates_thrust=event.violates_thrust,
            violates_stress=event.violates_stress,
            error=event.error,
            run_index=event.run_index,
            generation=event.generation,
        )


class LiveOptimizationPlotter:
    """Overwrite a headless optimization-progress image per evaluation."""

    def __init__(
        self,
        *,
        output_path: str | Path,
        airfoil_points: int = 100,
    ) -> None:
        if airfoil_points < 8:
            raise ValueError("plotting airfoil_points must be at least 8.")

        self.output_path = Path(output_path).resolve()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.airfoil_points = int(airfoil_points)
        self.events: list[_ObjectivePoint] = []
        self.run_index: int | None = None
        self._closed = False

        self.figure = plt.figure(figsize=(14.0, 8.0), layout="constrained")
        grid = self.figure.add_gridspec(2, 2)
        self.objective_axis = self.figure.add_subplot(grid[0, 0])
        self.geometry_axis = self.figure.add_subplot(
            grid[0, 1],
            projection="3d",
        )
        self.chord_axis = self.figure.add_subplot(grid[1, 0])
        self.twist_axis = self.figure.add_subplot(grid[1, 1])
        self.reset()

    def reset(self, run_index: int | None = None) -> None:
        """Clear accumulated points before a new optimization run."""
        if self._closed:
            return
        self.run_index = run_index
        self.events.clear()
        self._draw_objective_space(current=None)
        self._prepare_empty_geometry_axis()
        self._prepare_empty_distribution_axes()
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
        try:
            self._draw_spanwise_distributions(event)
        except Exception as exc:
            self._draw_distribution_error(exc)
        self._refresh()

    def close(self) -> None:
        """Close the headless figure and ignore subsequent updates."""
        self._closed = True
        if plt.fignum_exists(self.figure.number):
            plt.close(self.figure)

    def finish(self) -> None:
        """Close the figure after preserving the last written frame."""
        self.close()

    def _draw_objective_space(
        self,
        current: _ObjectivePoint | None,
    ) -> None:
        axis = self.objective_axis
        axis.clear()

        successful = [event for event in self.events if event.error is None]
        feasible = [event for event in successful if event.feasible]
        thrust_infeasible = [
            event
            for event in successful
            if event.violates_thrust and not event.violates_stress
        ]
        stress_infeasible = [
            event
            for event in successful
            if event.violates_stress and not event.violates_thrust
        ]
        both_infeasible = [
            event
            for event in successful
            if event.violates_thrust and event.violates_stress
        ]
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
            thrust_infeasible,
            color="tab:orange",
            marker="v",
            label="Thrust violation",
            alpha=0.65,
        )
        self._scatter_events(
            axis,
            stress_infeasible,
            color="tab:purple",
            marker="s",
            label="Stress violation",
            alpha=0.65,
        )
        self._scatter_events(
            axis,
            both_infeasible,
            color="tab:red",
            marker="X",
            label="Thrust + stress violations",
            alpha=0.7,
        )
        self._scatter_events(
            axis,
            failed,
            color="0.35",
            marker="x",
            label="Failed evaluation",
            alpha=0.75,
        )

        pareto = _pareto_front(feasible)
        if pareto:
            pareto_noise = [event.acoustic_intensity for event in pareto]
            pareto_fom = [event.figure_of_merit for event in pareto]
            axis.plot(
                pareto_noise,
                pareto_fom,
                color="tab:blue",
                linewidth=1.4,
                alpha=0.9,
                zorder=3,
            )
            axis.scatter(
                pareto_noise,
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
            axis.scatter(
                [current.acoustic_intensity],
                [current.figure_of_merit],
                s=155,
                color=_constraint_color(current),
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
        axis.set_xlabel(r"$I_{a,\mathrm{down}}$ [W/m$^2$]")
        axis.set_ylabel("FoM [-]")
        axis.set_title(_objective_title(current, self.run_index))
        axis.grid(True, linestyle=":", alpha=0.65)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(top=False, right=False, which="both")
        axis.margins(x=0.12, y=0.12)
        finite_intensities = [
            event.acoustic_intensity
            for event in successful
            if np.isfinite(event.acoustic_intensity) and event.acoustic_intensity >= 0.0
        ]
        if finite_intensities:
            intensity_upper = min(
                _OBJECTIVE_INTENSITY_MAX,
                max(
                    _OBJECTIVE_INTENSITY_MIN_SPAN,
                    _OBJECTIVE_AXIS_HEADROOM * max(finite_intensities),
                ),
            )
        else:
            intensity_upper = _OBJECTIVE_INTENSITY_MAX
        axis.set_xlim(0.0, intensity_upper)
        axis.set_ylim(0.0, 1.0)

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
            [event.acoustic_intensity for event in events],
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

    def _prepare_empty_distribution_axes(self) -> None:
        for axis, title, ylabel in (
            (self.chord_axis, "Chord distribution", "Chord [mm]"),
            (self.twist_axis, "Twist distribution", "Twist [deg]"),
        ):
            axis.clear()
            axis.set_xlim(0.0, 1.0)
            axis.set_xlabel("Radial position $r/R$ [-]")
            axis.set_ylabel(ylabel)
            axis.set_title(title)
            axis.grid(True, linestyle=":", alpha=0.65)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(top=False, right=False, which="both")

    def _draw_spanwise_distributions(
        self,
        event: CandidateEvaluation,
    ) -> None:
        radii = np.asarray(event.geometry["r"], dtype=float)
        chord = np.asarray(event.geometry["chord"], dtype=float)
        twist = np.asarray(event.geometry["twist"], dtype=float)
        if (
            radii.ndim != 1
            or radii.size < 2
            or chord.shape != radii.shape
            or twist.shape != radii.shape
        ):
            raise ValueError("r, chord, and twist must be matching 1D arrays.")
        if not all(np.all(np.isfinite(values)) for values in (radii, chord, twist)):
            raise ValueError("r, chord, and twist must contain finite values.")
        if not np.isfinite(event.tip_radius) or event.tip_radius <= 0.0:
            raise ValueError("tip radius must be finite and positive.")

        radial_position = radii / event.tip_radius
        color = _constraint_color(event)
        distributions = (
            (self.chord_axis, 1e3 * chord, "Chord distribution", "Chord [mm]"),
            (self.twist_axis, twist, "Twist distribution", "Twist [deg]"),
        )
        for axis, values, title, ylabel in distributions:
            axis.clear()
            axis.plot(
                radial_position,
                values,
                color=color,
                linewidth=2.0,
                marker="o",
                markersize=2.8,
                markeredgewidth=0.0,
            )
            axis.set_xlim(0.0, 1.0)
            axis.set_xlabel("Radial position $r/R$ [-]")
            axis.set_ylabel(ylabel)
            axis.set_title(title)
            axis.grid(True, linestyle=":", alpha=0.65)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(top=False, right=False, which="both")
            axis.margins(y=0.12)

        self.chord_axis.set_ylim(bottom=0.0)

    def _draw_distribution_error(self, error: Exception) -> None:
        self._prepare_empty_distribution_axes()
        message = f"Distribution unavailable\n{type(error).__name__}: {error}"
        if len(message) > 180:
            message = message[:177] + "..."
        for axis in (self.chord_axis, self.twist_axis):
            axis.text(
                0.5,
                0.5,
                message,
                transform=axis.transAxes,
                ha="center",
                va="center",
                color="tab:red",
                wrap=True,
            )

    def _draw_propeller(self, event: CandidateEvaluation) -> None:
        axis = self.geometry_axis
        axis.clear()

        x_mesh, y_mesh, z_mesh = build_optimized_blade_section_mesh_numpy(
            dict(event.geometry),
            airfoil_points=self.airfoil_points,
            span_interpolation_factor=1,
            verbose=False,
        )

        blade_color = plt.colormaps["Blues"](0.72)
        radial_extent = max(
            float(np.max(np.abs(x_mesh))),
            float(np.max(np.abs(y_mesh))),
        )
        axis.plot_surface(
            x_mesh,
            y_mesh,
            z_mesh,
            color=blade_color,
            linewidth=0.0,
            antialiased=True,
            shade=True,
            alpha=0.92,
        )
        self._draw_blade_cap(
            x_mesh[:, 0],
            y_mesh[:, 0],
            z_mesh[:, 0],
            blade_color,
        )
        self._draw_blade_cap(
            x_mesh[:, -1],
            y_mesh[:, -1],
            z_mesh[:, -1],
            blade_color,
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
        self.figure.savefig(self.output_path, dpi=150)


def _pareto_front(
    events: list[_ObjectivePoint],
) -> list[_ObjectivePoint]:
    finite = [
        event
        for event in events
        if np.isfinite(event.acoustic_intensity) and np.isfinite(event.figure_of_merit)
    ]
    if not finite:
        return []

    noise = np.asarray([event.acoustic_intensity for event in finite])
    fom = np.asarray([event.figure_of_merit for event in finite])
    order = np.lexsort((-fom, noise))
    front_indices: list[int] = []
    best_fom = -np.inf
    for index in order:
        if fom[index] > best_fom:
            front_indices.append(int(index))
            best_fom = float(fom[index])
    return [finite[index] for index in front_indices]


def _hub_dimensions(geometry: Mapping[str, Any]) -> tuple[float, float]:
    hub_geometry = HUB_GEOMETRY_TYPES.get(str(geometry.get("hub_geometry_key", "")))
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
        status = _constraint_status(event)
        metrics = (
            f"FoM {event.figure_of_merit:.4f} | "
            r"$I_{a,\mathrm{down}}$ "
            f"{event.acoustic_intensity:.3e} W/m$^2$ | {status}\n"
            f"{event.rpm:.0f} RPM | radius {event.tip_radius:.4f} m"
        )
    return f"Processed propeller - {', '.join(context)}\n{metrics}"


def _constraint_status(event: CandidateEvaluation | _ObjectivePoint) -> str:
    if event.error is not None:
        return "failed evaluation"
    if event.feasible:
        return "feasible"
    if event.violates_thrust and event.violates_stress:
        return "thrust + stress violations"
    if event.violates_thrust:
        return "thrust violation"
    if event.violates_stress:
        return "stress violation"
    return "infeasible"


def _constraint_color(event: CandidateEvaluation | _ObjectivePoint) -> str:
    status = _constraint_status(event)
    return {
        "feasible": "tab:blue",
        "thrust violation": "tab:orange",
        "stress violation": "tab:purple",
        "thrust + stress violations": "tab:red",
    }.get(status, "0.35")
