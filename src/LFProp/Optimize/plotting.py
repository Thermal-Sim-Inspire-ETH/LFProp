from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from .problem import CandidateEvaluation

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


def _resample_closed_values(
    profile: np.ndarray,
    values: np.ndarray,
    point_count: int,
) -> np.ndarray:
    """Resample point values with the same perimeter coordinates as a profile."""
    profile = np.asarray(profile, dtype=float)
    values = np.asarray(values, dtype=float)
    if values.shape != (profile.shape[0],):
        raise ValueError("Surface values must match the airfoil point count.")
    if np.linalg.norm(profile[0] - profile[-1]) <= 1.0e-12:
        profile = profile[:-1]
        values = values[:-1]
    closed_profile = np.vstack((profile, profile[0]))
    closed_values = np.concatenate((values, values[:1]))
    distance = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(closed_profile, axis=0), axis=1)))
    )
    if distance[-1] <= np.finfo(float).eps:
        raise ValueError("Airfoil profile perimeter must be positive.")
    query = np.linspace(0.0, distance[-1], point_count, endpoint=False)
    return np.interp(query, distance, closed_values)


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
    objectives_are_relative: bool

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
            objectives_are_relative=event.objectives_are_relative,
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
        self._updating = False
        self._stress_colorbar: Any | None = None

        # Keep this canvas deliberately simple.  In particular, do not put a
        # colorbar in a nested GridSpec next to a 3D axes: recent Matplotlib
        # versions can recursively resolve the nested axes locators while
        # saving a figure after the colorbar is replaced many times.
        self.figure = plt.figure(figsize=(14.0, 8.0))
        self.figure.subplots_adjust(
            left=0.055,
            right=0.965,
            bottom=0.075,
            top=0.94,
            wspace=0.24,
            hspace=0.30,
        )
        grid = self.figure.add_gridspec(2, 2)
        self.objective_axis = self.figure.add_subplot(grid[0, 0])
        self.geometry_axis = self.figure.add_subplot(grid[0, 1], projection="3d")
        self.geometry_axis.set_anchor("C")
        # A manually positioned axes has no GridSpec locator, so repeatedly
        # creating/removing its colorbar cannot trigger layout recursion.
        self.stress_colorbar_axis = self.figure.add_axes((0.948, 0.565, 0.012, 0.34))
        self.stress_colorbar_axis.set_visible(False)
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
        if self._updating:
            return

        try:
            self._updating = True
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
        except RecursionError:
            # A plotting observer must never make the optimizer recurse.  The
            # canvas is no longer trustworthy after this point; retain its
            # last image and make later callbacks no-ops.
            self.close()
        finally:
            self._updating = False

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
        relative_objectives = any(
            event.objectives_are_relative for event in successful
        ) or (current is not None and current.objectives_are_relative)
        if relative_objectives:
            axis.axvline(
                1.0,
                color="red",
                linestyle="--",
                linewidth=1.2,
                alpha=0.8,
                zorder=1,
            )
            axis.axhline(
                1.0,
                color="red",
                linestyle="--",
                linewidth=1.2,
                alpha=0.8,
                zorder=1,
            )
            axis.set_xlabel(r"$I_{a,\mathrm{down}}/I_{a,\mathrm{down,APC}}$ [-]")
            axis.set_ylabel(r"$\eta/\eta_{\mathrm{APC}}$ [-]")
        else:
            axis.set_xlabel(r"$I_{a,\mathrm{down}}$ [W/m$^2$]")
            axis.set_ylabel("FoM [-]")
        axis.set_xscale("log")
        axis.set_title(_objective_title(current, self.run_index))
        axis.grid(True, linestyle=":", alpha=0.65)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(top=False, right=False, which="both")
        axis.margins(x=0.12, y=0.12)
        finite_intensities = [
            event.acoustic_intensity
            for event in successful
            if np.isfinite(event.acoustic_intensity) and event.acoustic_intensity > 0.0
        ]
        if relative_objectives and finite_intensities:
            intensity_upper = max(
                1.0,
                _OBJECTIVE_AXIS_HEADROOM * max(finite_intensities),
            )
        elif finite_intensities:
            intensity_upper = min(
                _OBJECTIVE_INTENSITY_MAX,
                max(
                    _OBJECTIVE_INTENSITY_MIN_SPAN,
                    _OBJECTIVE_AXIS_HEADROOM * max(finite_intensities),
                ),
            )
        else:
            intensity_upper = _OBJECTIVE_INTENSITY_MAX
        intensity_lower = (
            min(finite_intensities) / _OBJECTIVE_AXIS_HEADROOM
            if finite_intensities
            else intensity_upper / 100.0
        )
        if relative_objectives:
            intensity_lower = min(
                intensity_lower,
                1.0 / _OBJECTIVE_AXIS_HEADROOM,
            )
        intensity_upper = max(
            intensity_upper,
            _OBJECTIVE_AXIS_HEADROOM * min(finite_intensities, default=intensity_upper),
        )
        axis.set_xlim(intensity_lower, intensity_upper)
        if relative_objectives:
            finite_fom = [
                event.figure_of_merit
                for event in successful
                if np.isfinite(event.figure_of_merit)
                and event.figure_of_merit >= 0.0
            ]
            fom_upper = (
                max(1.0, _OBJECTIVE_AXIS_HEADROOM * max(finite_fom))
                if finite_fom
                else 1.0
            )
            axis.set_ylim(0.0, fom_upper)
        else:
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
        self._remove_stress_colorbar()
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
        self._remove_stress_colorbar()
        axis = self.geometry_axis
        axis.clear()

        x_mesh, y_mesh, z_mesh = build_optimized_blade_section_mesh_numpy(
            dict(event.geometry),
            airfoil_points=self.airfoil_points,
            span_interpolation_factor=1,
            verbose=False,
        )

        sections = np.stack((x_mesh.T, y_mesh.T, z_mesh.T), axis=2)
        stress_mpa = self._stress_mesh(event)
        if stress_mpa is None:
            for section in sections:
                axis.plot(*section.T, color=plt.colormaps["Blues"](0.72), linewidth=1.0)
        else:
            cmap = plt.colormaps["inferno"]
            stress_max = max(
                float(np.percentile(stress_mpa, 95.0)),
                np.finfo(float).eps,
            )
            norm = matplotlib.colors.Normalize(vmin=0.0, vmax=stress_max)
            for section, section_stress in zip(
                sections,
                stress_mpa.T,
                strict=True,
            ):
                segments = np.stack((section[:-1], section[1:]), axis=1)
                segment_stress = 0.5 * (section_stress[:-1] + section_stress[1:])
                collection = Line3DCollection(
                    segments,
                    cmap=cmap,
                    norm=norm,
                    linewidth=1.0,
                )
                collection.set_array(segment_stress)
                axis.add_collection3d(collection)

            mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
            mappable.set_array(stress_mpa)
            self.stress_colorbar_axis.set_visible(True)
            self._stress_colorbar = self.figure.colorbar(
                mappable,
                cax=self.stress_colorbar_axis,
                extend="max",
            )
            self._stress_colorbar.set_label("Von-Mises-Spannung [MPa]")

        points = sections.reshape(-1, 3)
        axis.auto_scale_xyz(points[:, 0], points[:, 1], points[:, 2])
        axis.set_box_aspect(np.ptp(points, axis=0), zoom=1.45)
        axis.view_init(elev=12.0, azim=45.0, roll=0.0)
        axis.set_axis_off()
        axis.set_title(_geometry_title(event), fontsize=10)

    def _draw_geometry_error(
        self,
        event: CandidateEvaluation,
        error: Exception,
    ) -> None:
        self._remove_stress_colorbar()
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

    def _stress_mesh(self, event: CandidateEvaluation) -> np.ndarray | None:
        """Resample candidate von Mises stress onto the preview surface."""
        if event.von_mises_stress is None:
            return None
        profiles = np.asarray(event.geometry["airfoils"], dtype=float)
        stress = np.asarray(event.von_mises_stress, dtype=float)
        if stress.shape != profiles.shape[:2]:
            raise ValueError(
                "Von Mises stress must match the blade airfoil-point grid."
            )
        if not np.all(np.isfinite(stress)) or np.any(stress < 0.0):
            raise ValueError("Von Mises stress must be finite and nonnegative.")
        sections = np.stack(
            [
                _resample_closed_values(profile, values, self.airfoil_points)
                for profile, values in zip(profiles, stress, strict=True)
            ]
        )
        closed = np.concatenate((sections, sections[:, :1]), axis=1)
        return (closed / 1.0e6).T

    def _remove_stress_colorbar(self) -> None:
        if self._stress_colorbar is not None:
            self._stress_colorbar.ax.clear()
            self._stress_colorbar = None
        self.stress_colorbar_axis.set_visible(False)

    def _refresh(self) -> None:
        try:
            self.figure.savefig(self.output_path, dpi=150)
        except RecursionError:
            # Retain a recovery path for figures created by older callers or
            # custom Matplotlib layout engines.  A second recursion is left
            # for ``update`` to contain and retire the broken canvas.
            try:
                self.figure.set_layout_engine(None)
            except AttributeError:
                pass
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
        if event.objectives_are_relative:
            objective_metrics = (
                f"eta/APC {event.figure_of_merit:.4f} | "
                f"I/APC {event.acoustic_intensity:.4f}"
            )
        else:
            objective_metrics = (
                f"FoM {event.figure_of_merit:.4f} | "
                r"$I_{a,\mathrm{down}}$ "
                f"{event.acoustic_intensity:.3e} W/m$^2$"
            )
        metrics = (
            f"{objective_metrics} | {status}\n"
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
