from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from .problem import (
    CandidateEvaluation,
    _apc_continuous_chord_distribution,
    _apc_inverse_twist_distribution,
    _apc_peak_tail_twist_distribution,
    _apc_turning_chord_distribution,
)

try:
    import scienceplots  # noqa: F401
except ImportError:
    pass
else:
    plt.style.use(["science", "no-latex"])

matplotlib.rcParams.update(
    {
        "font.size": 12,
        "axes.prop_cycle": matplotlib.cycler(color=plt.colormaps["Set1"].colors),
    }
)

_OBJECTIVE_INTENSITY_MAX = 1.0e-4
_OBJECTIVE_INTENSITY_MIN_SPAN = 1.0e-6
_OBJECTIVE_AXIS_HEADROOM = 1.12
_HUB_COLOR = "0.68"
_HUB_SPAN_COLOR = "0.90"


def build_optimized_blade_section_mesh_numpy(
    blade_dict: Mapping[str, Any],
    *,
    airfoil_points: int | None = None,
    span_interpolation_factor: int = 1,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a display mesh over the stored radial interval.

    Existing hub-construction sections are retained. When
    ``span_interpolation_factor`` is greater than one, chord and twist are
    evaluated from the parametrization stored in the blade metadata;
    normalized airfoil coordinates are interpolated between the generated
    stations.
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
    if (
        isinstance(span_interpolation_factor, (bool, np.bool_))
        or not isinstance(span_interpolation_factor, (int, np.integer))
        or span_interpolation_factor < 1
    ):
        raise ValueError("span_interpolation_factor must be a positive integer.")

    source_counts = [
        profile.shape[0] - int(np.linalg.norm(profile[0] - profile[-1]) <= 1.0e-12)
        for profile in profiles
    ]
    point_count = min(source_counts) if airfoil_points is None else int(airfoil_points)
    if point_count < 8:
        raise ValueError("airfoil_points must be at least 8.")

    resampled_profiles = np.stack(
        [_resample_closed_profile(profile, point_count) for profile in profiles]
    )
    if span_interpolation_factor > 1:
        new_count = (radii.size - 1) * span_interpolation_factor + 1
        query_radii = np.linspace(radii[0], radii[-1], new_count)
        chord, twist = sample_parametrized_chord_twist(blade_dict, query_radii)
        resampled_profiles = _interpolate_spanwise_profiles(
            radii,
            resampled_profiles,
            query_radii,
        )
        offset_metadata = blade_dict.get("metadata", {}).get("sweep_rake")
        if offset_metadata is not None:
            from .sweep_rake import offsets
            controls = np.r_[offset_metadata["sweep_controls_over_radius"],
                             offset_metadata["rake_controls_over_radius"]]
            sweep, rake = offsets(query_radii, chord, twist, controls,
                                  offset_metadata["hub_radius_m"],
                                  offset_metadata["tip_radius_m"])
        elif blade_dict.get("section_alignment") == "midchord":
            theta = np.radians(twist)
            sweep = 0.5 * chord * np.cos(theta)
            rake = 0.5 * chord * np.sin(theta)
        else:
            sweep = np.interp(query_radii, radii, sweep)
            rake = np.interp(query_radii, radii, rake)
        radii = query_radii

    sections = []
    for radius, local_chord, local_twist, local_sweep, local_rake, profile in zip(
        radii, chord, twist, sweep, rake, resampled_profiles, strict=True
    ):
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
    closed = np.concatenate((section_stack, section_stack[:, :1]), axis=1)
    if verbose:
        print(
            f"Built preview mesh with {closed.shape[0]} sections and "
            f"{closed.shape[1]} closed profile points."
        )
    return tuple(np.transpose(closed[:, :, axis]) for axis in range(3))


def sample_parametrized_chord_twist(
    blade_dict: Mapping[str, Any],
    radii: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a stored blade's chord and twist parametrizations at radii.

    Parametrization metadata is written by :class:`ProblemOutputs`. Keeping
    the evaluator input in the blade dictionary makes exported optimized
    blades independently oversampleable without the original design vector.
    """
    query = np.asarray(radii, dtype=float)
    if query.ndim != 1 or query.size == 0 or not np.all(np.isfinite(query)):
        raise ValueError("radii must be a non-empty finite one-dimensional array.")
    if np.any(np.diff(query) <= 0.0):
        raise ValueError("radii must be strictly increasing.")

    if blade_dict.get("metadata", {}).get("parametrization") == "ffd":
        return tuple(
            np.interp(radii, blade_dict["r"], blade_dict[key])
            for key in ("chord", "twist")
        )
    metadata = blade_dict.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError(
            "Blade metadata is required for parametrization-aware oversampling."
        )
    geometry = metadata.get("geometry")
    chord_metadata = metadata.get("chord")
    twist_metadata = metadata.get("twist")
    if not all(
        isinstance(value, Mapping)
        for value in (geometry, chord_metadata, twist_metadata)
    ):
        raise ValueError(
            "Blade metadata does not contain chord and twist parametrizations."
        )

    hub_radius = float(geometry["hub_radius_m"])
    extension_radius = float(geometry.get("inboard_extension_radius_m", hub_radius))
    tip_radius = float(geometry["tip_radius_m"])
    if np.any(query < extension_radius) or np.any(query > tip_radius):
        raise ValueError("radii must lie between the inboard extension and tip.")
    parametrized_query = np.maximum(query, hub_radius)
    span = (parametrized_query - hub_radius) / (tip_radius - hub_radius)

    chord_family = chord_metadata.get("family")
    if chord_family == "continuous_turning_point":
        chord = _apc_turning_chord_distribution(
            span,
            np.asarray(chord_metadata["log_q_shape_coefficients"], dtype=float),
            float(chord_metadata["turning_coordinate"]),
            root_chord=float(chord_metadata["root_chord_m"]),
            minimum_turning_point=float(chord_metadata["minimum_turning_point"]),
            turning_fraction_floor=float(chord_metadata["turning_fraction_floor"]),
            turning_coordinate_exponent=float(
                chord_metadata["turning_coordinate_exponent"]
            ),
            progression_root_ratio=float(chord_metadata["progression_root_ratio"]),
            root_blend_end_fraction=float(chord_metadata["root_blend_end_fraction"]),
        )[0]
    elif chord_family == "positive_derivative_factor":
        chord = _apc_continuous_chord_distribution(
            span,
            np.asarray(chord_metadata["log_q_coefficients"], dtype=float),
            root_chord=float(chord_metadata["root_chord_m"]),
            progression_root_chord=chord_metadata.get("progression_root_chord_m"),
            root_blend_end_fraction=float(
                chord_metadata.get("root_blend_end_fraction", 0.2)
            ),
        )[0]
    elif chord_family == "degree_9_single_peak_bezier":
        controls = np.asarray(chord_metadata["control_points_m"], dtype=float)
        if controls.shape != (10,):
            raise ValueError("Degree-9 chord metadata requires ten control points.")
        chord = _evaluate_bezier(controls, span)
    else:
        raise ValueError(f"Unsupported stored chord parametrization: {chord_family!r}.")

    twist_family = twist_metadata.get("family")
    if twist_family == "zero_hub_peak_tail":
        parameters = np.array(
            [
                twist_metadata["peak_deg"],
                twist_metadata["tip_deg"],
                twist_metadata["peak_span_fraction"],
                twist_metadata["exponent"],
            ],
            dtype=float,
        )
        twist = _apc_peak_tail_twist_distribution(
            query,
            parameters,
            r_hub=hub_radius,
            r_tip=tip_radius,
        )
    elif twist_family == "normalized_inverse_power":
        parameters = np.array(
            [
                twist_metadata["tip_deg"],
                twist_metadata["root_tip_difference_deg"],
                twist_metadata["exponent"],
                twist_metadata["offset"],
            ],
            dtype=float,
        )
        twist = _apc_inverse_twist_distribution(
            parametrized_query,
            parameters,
            r_hub=hub_radius,
            r_tip=tip_radius,
        )
    else:
        raise ValueError(f"Unsupported stored twist parametrization: {twist_family!r}.")

    inboard = query < hub_radius
    if np.any(inboard):
        stored_radii = np.asarray(blade_dict["r"], dtype=float)
        chord[inboard] = np.interp(
            query[inboard], stored_radii, np.asarray(blade_dict["chord"], dtype=float)
        )
        if twist_family != "zero_hub_peak_tail":
            twist[inboard] = np.interp(
                query[inboard], stored_radii, np.asarray(blade_dict["twist"], dtype=float)
            )

    return np.asarray(chord, dtype=float), np.asarray(twist, dtype=float)


def _evaluate_bezier(control_points: np.ndarray, span: np.ndarray) -> np.ndarray:
    """Evaluate scalar Bezier control points on the normalized span."""
    degree = control_points.size - 1
    basis = np.stack(
        [
            comb(degree, index) * (1.0 - span) ** (degree - index) * span**index
            for index in range(degree + 1)
        ],
        axis=1,
    )
    return basis @ control_points


def _interpolate_spanwise_profiles(
    source_radii: np.ndarray,
    profiles: np.ndarray,
    query_radii: np.ndarray,
) -> np.ndarray:
    """Interpolate normalized profile coordinates over the blade span."""
    result = np.empty((query_radii.size, profiles.shape[1], 2), dtype=float)
    for point_index in range(profiles.shape[1]):
        for coordinate_index in range(2):
            result[:, point_index, coordinate_index] = np.interp(
                query_radii,
                source_radii,
                profiles[:, point_index, coordinate_index],
            )
    return result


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


def section_thickness_ratios(profiles: np.ndarray) -> np.ndarray:
    """Measure maximum upper-minus-lower thickness relative to section chord."""
    profiles = np.asarray(profiles, dtype=float)
    if profiles.ndim != 3 or profiles.shape[2] != 2 or not np.isfinite(profiles).all():
        raise ValueError("Airfoils must be finite section-by-point coordinate arrays.")
    ratios = []
    for profile in profiles:
        le = int(np.argmin(profile[:, 0]))
        sides = []
        for side in (profile[:le+1], profile[le:]):
            order = np.argsort(side[:, 0], kind="stable")
            x, indices = np.unique(side[order, 0], return_index=True)
            if len(x) < 2:
                raise ValueError("Each airfoil surface needs at least two chord stations.")
            sides.append((x, side[order, 1][indices]))
        lo = max(sides[0][0][0], sides[1][0][0])
        hi = min(sides[0][0][-1], sides[1][0][-1])
        chord = np.ptp(profile[:, 0])
        if hi <= lo or chord <= 0:
            raise ValueError("Airfoil surfaces need overlapping positive chord lengths.")
        grid = np.unique(np.concatenate([side[0] for side in sides]))
        grid = grid[(grid >= lo) & (grid <= hi)]
        upper, lower = [np.interp(grid, x, y) for x, y in sides]
        ratios.append(float(np.max(np.abs(upper-lower))/chord))
    return np.asarray(ratios)


class LiveOptimizationPlotter:
    """Overwrite a headless optimization-progress image per population."""

    def __init__(
        self,
        *,
        output_path: str | Path,
        airfoil_points: int = 100,
        ref_point: tuple[float, float] | list[float] = (0.0, 1.0),
    ) -> None:
        if airfoil_points < 8:
            raise ValueError("plotting airfoil_points must be at least 8.")

        self.output_path = Path(output_path).resolve()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.airfoil_points = int(airfoil_points)
        self.ref_point = np.asarray(ref_point, dtype=float)
        if self.ref_point.shape != (2,) or not np.all(np.isfinite(self.ref_point)):
            raise ValueError("plotting ref_point must contain two finite values.")
        self.events: list[_ObjectivePoint] = []
        self._pending_events: list[CandidateEvaluation] = []
        self._pareto_candidates: list[CandidateEvaluation] = []
        self.run_index: int | None = None
        self._closed = False
        self._updating = False
        self._stress_colorbar: Any | None = None

        # Keep this canvas deliberately simple.  In particular, do not put a
        # colorbar in a nested GridSpec next to a 3D axes: recent Matplotlib
        # versions can recursively resolve the nested axes locators while
        # saving a figure after the colorbar is replaced many times.
        self.figure = plt.figure(figsize=(16.0, 8.0))
        self.figure.subplots_adjust(
            left=0.055,
            right=0.965,
            bottom=0.075,
            top=0.94,
            wspace=0.24,
            hspace=0.30,
        )
        grid = self.figure.add_gridspec(2, 6)
        self.objective_axis = self.figure.add_subplot(grid[0, :3])
        self.geometry_axis = self.figure.add_subplot(grid[0, 3:], projection="3d")
        self.geometry_axis.set_anchor("C")
        # A manually positioned axes has no GridSpec locator, so repeatedly
        # creating/removing its colorbar cannot trigger layout recursion.
        self.stress_colorbar_axis = self.figure.add_axes((0.948, 0.565, 0.012, 0.34))
        self.stress_colorbar_axis.set_visible(False)
        self.chord_axis = self.figure.add_subplot(grid[1, :2])
        self.twist_axis = self.figure.add_subplot(grid[1, 2:4])
        self.thickness_axis = self.figure.add_subplot(grid[1, 4:])
        self.reset()

    def reset(self, run_index: int | None = None) -> None:
        """Clear accumulated points before a new optimization run."""
        if self._closed:
            return
        self.run_index = run_index
        self.events.clear()
        self._pending_events.clear()
        self._pareto_candidates.clear()
        self._draw_objective_space(current=None)
        self._prepare_empty_geometry_axis()
        self._prepare_empty_distribution_axes()
        self._refresh()

    def update(self, event: CandidateEvaluation) -> None:
        """Buffer candidates and render the complete evaluation batch once."""
        if self._closed or not plt.fignum_exists(self.figure.number):
            self._closed = True
            return
        if self._updating:
            return

        try:
            self._updating = True
            if event.run_index != self.run_index:
                self.reset(event.run_index)

            self._pending_events.append(event)
            if event.batch_index < event.batch_size:
                return

            batch = self._pending_events
            self._pending_events = []
            self.events.extend(_ObjectivePoint.from_event(item) for item in batch)
            # Keep geometry only for the feasible historical front, matching the
            # front drawn from objective history rather than just new offspring.
            self._pareto_candidates = _feasible_candidate_front(
                self._pareto_candidates + batch
            )
            selected = _highest_hypervolume_contributor(
                self._pareto_candidates, self.ref_point
            )
            current = None if selected is None else _ObjectivePoint.from_event(selected)
            self._draw_objective_space(current=current)
            if selected is None:
                self._prepare_empty_geometry_axis()
                self._prepare_empty_distribution_axes()
                self.geometry_axis.set_title(
                    "Kein zulässiger Kandidat mit positivem Hypervolumen"
                )
                self._refresh()
                return
            try:
                self._draw_propeller(selected)
            except Exception as exc:
                self._draw_geometry_error(selected, exc)
            try:
                self._draw_spanwise_distributions(selected)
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
            label="Zulässig",
            alpha=0.45,
        )
        self._scatter_events(
            axis,
            thrust_infeasible,
            color="tab:orange",
            marker="v",
            label="Schubverletzung",
            alpha=0.65,
        )
        self._scatter_events(
            axis,
            stress_infeasible,
            color="tab:purple",
            marker="s",
            label="Spannungsverletzung",
            alpha=0.65,
        )
        self._scatter_events(
            axis,
            both_infeasible,
            color="tab:red",
            marker="X",
            label="Schub- und Spannungsverletzung",
            alpha=0.7,
        )
        self._scatter_events(
            axis,
            failed,
            color="0.35",
            marker="x",
            label="Fehlgeschlagene Auswertung",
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
                label="Zulässige Pareto-Front",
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
                label="Größter Hypervolumenbeitrag",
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
                if np.isfinite(event.figure_of_merit) and event.figure_of_merit >= 0.0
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
        title = "Ausgewählter Propeller"
        if self.run_index is not None:
            title += f" - Lauf {self.run_index}"
        axis.set_title(title)

    def _prepare_empty_distribution_axes(self) -> None:
        for axis, ylabel in (
            (self.chord_axis, "Chord [mm]"),
            (self.twist_axis, "Twist [°]"),
            (self.thickness_axis, "Thickness-to-chord ratio [%]"),
        ):
            axis.clear()
            axis.set_xlim(0.0, 1.0)
            axis.set_xlabel("Radial position $r/R$ [-]")
            axis.set_ylabel(ylabel)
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
        thickness = section_thickness_ratios(event.geometry["airfoils"])
        if (
            radii.ndim != 1
            or radii.size < 2
            or chord.shape != radii.shape
            or twist.shape != radii.shape
            or thickness.shape != radii.shape
        ):
            raise ValueError("r, chord, and twist must be matching 1D arrays.")
        if not all(np.all(np.isfinite(values)) for values in (radii, chord, twist)):
            raise ValueError("r, chord, and twist must contain finite values.")
        if not np.isfinite(event.tip_radius) or event.tip_radius <= 0.0:
            raise ValueError("tip radius must be finite and positive.")

        radial_position = radii / event.tip_radius
        hub_radius = float(event.geometry.get("hub_radius", 0.0))
        if not np.isfinite(hub_radius) or not 0.0 <= hub_radius < event.tip_radius:
            raise ValueError("hub radius must lie between zero and the tip radius.")
        hub_fraction = hub_radius / event.tip_radius
        in_hub = radii <= hub_radius
        outboard = radii >= hub_radius
        color = _constraint_color(event)
        distributions = (
            (
                self.chord_axis,
                1e3 * chord,
                "Chord [mm]",
            ),
            (self.twist_axis, twist, "Twist [°]"),
            (self.thickness_axis, 100.0*thickness, "Thickness-to-chord ratio [%]"),
        )
        for axis, values, ylabel in distributions:
            axis.clear()
            if hub_fraction > 0.0:
                axis.axvspan(
                    0.0,
                    hub_fraction,
                    color=_HUB_SPAN_COLOR,
                    linewidth=0.0,
                    zorder=0,
                )
            if np.any(outboard):
                axis.plot(
                    radial_position[outboard],
                    values[outboard],
                    color=color,
                    linewidth=2.0,
                    marker="o",
                    markersize=2.8,
                    markeredgewidth=0.0,
                    zorder=2,
                )
            if np.any(in_hub):
                axis.plot(
                    radial_position[in_hub],
                    values[in_hub],
                    color=_HUB_COLOR,
                    linewidth=2.0,
                    marker="o",
                    markersize=2.8,
                    markeredgewidth=0.0,
                    zorder=3,
                )
            axis.set_xlim(0.0, 1.0)
            axis.set_xlabel("Radial position $r/R$ [-]")
            axis.set_ylabel(ylabel)
            axis.grid(True, linestyle=":", alpha=0.65)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(top=False, right=False, which="both")
            axis.margins(y=0.12)

        self.chord_axis.set_ylim(bottom=0.0)
        self.thickness_axis.set_ylim(bottom=0.0)

    def _draw_distribution_error(self, error: Exception) -> None:
        self._prepare_empty_distribution_axes()
        message = f"Distribution unavailable\n{type(error).__name__}: {error}"
        if len(message) > 180:
            message = message[:177] + "..."
        for axis in (self.chord_axis, self.twist_axis, self.thickness_axis):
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
        radii = np.asarray(event.geometry["r"], dtype=float)
        hub_radius = float(event.geometry.get("hub_radius", 0.0))
        if radii.shape != (sections.shape[0],):
            raise ValueError("Preview sections must match the blade radial stations.")
        if not np.isfinite(hub_radius) or hub_radius < 0.0:
            raise ValueError("hub radius must be finite and nonnegative.")
        in_hub = radii <= hub_radius
        stress_mpa = self._stress_mesh(event)
        if stress_mpa is None:
            for section, section_in_hub in zip(sections, in_hub, strict=True):
                color = _HUB_COLOR if section_in_hub else plt.colormaps["Blues"](0.72)
                axis.plot(*section.T, color=color, linewidth=1.0)
        else:
            cmap = plt.colormaps["inferno"]
            outboard_stress = stress_mpa[:, ~in_hub]
            if outboard_stress.size == 0:
                raise ValueError("Stress preview requires a section outside the hub.")
            stress_max = max(
                float(np.percentile(outboard_stress, 95.0)),
                np.finfo(float).eps,
            )
            norm = matplotlib.colors.Normalize(vmin=0.0, vmax=stress_max)
            for section, section_stress, section_in_hub in zip(
                sections,
                stress_mpa.T,
                in_hub,
                strict=True,
            ):
                if section_in_hub:
                    axis.plot(*section.T, color=_HUB_COLOR, linewidth=1.0)
                    continue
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
            mappable.set_array(outboard_stress)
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
            f"3D-Vorschau nicht verfügbar\n{message}",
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


def _feasible_candidate_front(
    events: list[CandidateEvaluation],
) -> list[CandidateEvaluation]:
    """Retain one candidate per distinct feasible nondominated objective pair."""
    feasible = [
        event
        for event in events
        if event.feasible
        and event.error is None
        and np.isfinite(event.figure_of_merit)
        and np.isfinite(event.acoustic_intensity)
    ]
    # Stable sorting retains the earlier geometry when objectives coincide.
    feasible.sort(key=lambda event: (event.acoustic_intensity, -event.figure_of_merit))
    front = []
    best_fom = -np.inf
    for event in feasible:
        if event.figure_of_merit > best_fom:
            front.append(event)
            best_fom = event.figure_of_merit
    return front


def _highest_hypervolume_contributor(
    events: list[CandidateEvaluation],
    ref_point: np.ndarray,
) -> CandidateEvaluation | None:
    """Return the largest exclusive contributor on the distinct feasible front."""
    front = [
        event
        for event in _feasible_candidate_front(events)
        if -event.figure_of_merit < ref_point[0]
        and event.acoustic_intensity < ref_point[1]
    ]
    if not front:
        return None

    # With increasing noise and efficiency, each exclusive rectangle lies
    # between the previous efficiency and the next noise (or the reference).
    # Direct products avoid cancellation from subtracting nearly equal HVs.
    fom = np.asarray([event.figure_of_merit for event in front])
    noise = np.asarray([event.acoustic_intensity for event in front])
    previous_fom = np.r_[-ref_point[0], fom[:-1]]
    next_noise = np.r_[noise[1:], ref_point[1]]
    contributions = (fom - previous_fom) * (next_noise - noise)
    return front[int(np.argmax(contributions))]


def _objective_title(
    current: _ObjectivePoint | None,
    run_index: int | None,
) -> str:
    parts = ["Live-Zielraum"]
    if run_index is not None:
        parts.append(f"Lauf {run_index}")
    if current is not None and current.generation is not None:
        parts.append(f"Generation {current.generation}")
    return " - ".join(parts)


def _geometry_title(event: CandidateEvaluation) -> str:
    context = []
    if event.evaluation_number is not None:
        context.append(f"Auswertung {event.evaluation_number}")
    context.append(f"Kandidat {event.batch_index}/{event.batch_size}")

    if event.error is not None:
        metrics = "fehlgeschlagene Auswertung"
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
            f"{event.rpm:.0f} RPM | Radius {event.tip_radius:.4f} m"
        )
    return f"Größter Hypervolumenbeitrag - {', '.join(context)}\n{metrics}"


def _constraint_status(event: CandidateEvaluation | _ObjectivePoint) -> str:
    if event.error is not None:
        return "fehlgeschlagene Auswertung"
    if event.feasible:
        return "zulässig"
    if event.violates_thrust and event.violates_stress:
        return "Schub- und Spannungsverletzung"
    if event.violates_thrust:
        return "Schubverletzung"
    if event.violates_stress:
        return "Spannungsverletzung"
    return "unzulässig"


def _constraint_color(event: CandidateEvaluation | _ObjectivePoint) -> str:
    status = _constraint_status(event)
    return {
        "zulässig": "tab:blue",
        "Schubverletzung": "tab:orange",
        "Spannungsverletzung": "tab:purple",
        "Schub- und Spannungsverletzung": "tab:red",
    }.get(status, "0.35")
