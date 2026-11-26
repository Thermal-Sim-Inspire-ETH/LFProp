import multiprocessing as mp
import pickle
import sys
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ...Analyze._aerodynamic_cache import BEMTAerodynamicCache
from ...Analyze.acoustic_metrics import (
    get_downward_hemisphere_acoustic_intensity,
    get_oaspl_contour_area,
)
from ...Analyze.aeroacoustics.amiet import Amiet
from ...Analyze.aeroacoustics.batch import run_bpm_batch, run_f1a_batch
from ...Analyze.aeroacoustics.bpm import BPM
from ...Analyze.aeroacoustics.f1a import F1A
from ...Analyze.aerodynamics import BEMT
from ...Analyze.environment import Environment
from ...Analyze.observers import (
    axisymmetric_downward_hemisphere,
    uniform_observer_grid,
)
from ...Analyze.simulation import Simulation
from ...Analyze.stress import BladeStressCalculator, BladeStressResult
from ...propeller import Propeller
from ..generative.design_space import (
    APC_10X7E_ROOT_CHORD,
    APC_CONTINUOUS_CHORD_PARAMETER_COUNT,
    APC_CONTINUOUS_SHAPE_PARAMETER_COUNT,
    DEFAULT_APC_CONTINUOUS_SHAPE_BIAS,
    DEFAULT_NURBS_CONTROL_POINTS,
    generate_bounds,
)
from ..generative.geometry_generation import (
    _centroid_aligned_sweep_and_rake,
    apply_chord_tip_closure,
    assemble_blade_dict,
    bspline_function,
    extend_hub_section_with_ellipses,
    generate_blade_dict,
    radial_stations,
)
from ..generative.thickness import (
    distribution_metadata,
    scale_airfoils,
    thickness_ratio,
)
from ..generative.thickness import enabled as thickness_enabled
from . import sweep_rake

APC_CONTINUOUS_LOG_Q_BASELINE = np.array(
    [
        -6.16802596,
        4.0,
        -9.84735015,
        4.0,
        -6.42655721,
        -5.85731660,
        4.0,
        -10.38099330,
        -1.06330235,
    ],
    dtype=float,
)
APC_CONTINUOUS_LOG_Q_SHAPE_BASELINE = (
    APC_CONTINUOUS_LOG_Q_BASELINE[:-1] - APC_CONTINUOUS_LOG_Q_BASELINE[-1]
)
_CHORD_GAUSS_NODES, _CHORD_GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(32)


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    """One completed candidate evaluation for progress reporting or plotting."""

    geometry: Mapping[str, Any]
    rpm: float
    tip_radius: float
    figure_of_merit: float
    acoustic_intensity: float
    thrust: float | None
    max_stress: float | None
    von_mises_stress: np.ndarray | None
    feasible: bool
    violates_thrust: bool
    violates_stress: bool
    error: str | None
    run_index: int | None
    generation: int | None
    evaluation_number: int | None
    batch_index: int
    batch_size: int
    objectives_are_relative: bool = False


@dataclass(slots=True)
class _CandidateWork:
    """Mutable state for one staged population evaluation."""

    shape: np.ndarray
    nominal_rpm: float
    tip_radius: float
    geometry: Mapping[str, Any]
    propeller: Propeller | None = None
    rpm: float | None = None
    bemts: list[BEMT] | None = None
    performances: list[Any] | None = None
    thrust_margins: np.ndarray | None = None
    thrust: float | None = None
    condition_results: (
        list[tuple[float, float, float | None, float, np.ndarray]] | None
    ) = None
    output: list[float] | None = None
    error: str | None = None
    thrust_failure: bool = False


@dataclass(slots=True)
class _StressConditionBatch:
    """Candidate-scoped lazy results for all its operating conditions."""

    propeller: Propeller
    bemts: tuple[BEMT, ...]
    results: list[BladeStressResult] | None = None


@dataclass(frozen=True, slots=True)
class _BemtWorkerConfig:
    """Picklable configuration bundle for ProcessPoolExecutor BEMT workers.

    Contains all scalar/array state required to reconstruct a ``Propeller``
    and run the RPM search in a subprocess without sending ``self``.
    """

    geometry: dict[str, Any]
    environment_state: dict[str, Any]
    sim_revolutions: int
    sim_timesteps: int
    rpm: float
    rpm_bounds: tuple[float, float] | None
    rpm_search_mode: str
    rpm_search_tolerance: float
    rpm_search_max_iterations: int
    advance_ratios: np.ndarray | None
    v_inf: float
    min_thrust: np.ndarray
    bemt_polar_workers: int
    neuralfoil_device: str


def _refine_rpm_bracket_fn(
    lower: float,
    upper: float,
    lower_margin: float,
    upper_margin: float,
    evaluate: "Callable[[float], float]",
    *,
    tolerance: float,
    max_iterations: int,
) -> float:
    """Refine an infeasible/feasible RPM bracket, returning its feasible endpoint.

    Thrust is approximately quadratic in RPM at fixed advance ratio.  Uses
    interpolation in RPM squared with periodic bisection for irregular polars
    and near-endpoint probes to close the bracket to the configured tolerance.
    """
    for iteration in range(max_iterations):
        if upper - lower <= tolerance:
            break
        candidate = 0.5 * (lower + upper)
        if (
            iteration % 4 != 3
            and np.isfinite(lower_margin)
            and np.isfinite(upper_margin)
            and upper_margin > lower_margin
        ):
            fraction = -lower_margin / (upper_margin - lower_margin)
            estimate = np.sqrt(lower**2 + fraction * (upper**2 - lower**2))
            if np.isfinite(estimate) and lower <= estimate <= upper:
                if upper - estimate < tolerance:
                    candidate = upper - 0.99 * tolerance
                elif estimate - lower < tolerance:
                    candidate = lower + 0.99 * tolerance
                else:
                    candidate = float(estimate)
        margin = evaluate(candidate)
        if np.isfinite(margin) and margin >= 0.0:
            upper, upper_margin = candidate, margin
        else:
            lower, lower_margin = candidate, margin
    return float(upper)


def _select_shared_rpm_fn(
    cfg: "_BemtWorkerConfig",
    propeller: "Propeller",
    aerodynamic_cache: "BEMTAerodynamicCache",
) -> "tuple[float, list[BEMT], list[Any]]":
    """Module-level implementation of shared-RPM search (all conditions at once).

    Factored out of ``ProblemOutputs._select_shared_rpm_for_thrust`` so it can
    be called both by the instance method and by the subprocess worker.
    """
    feasible_solution = None
    last_solution = None

    def evaluate_thrust(rpm: float) -> list[Any]:
        nonlocal feasible_solution, last_solution
        condition = (
            {"v_inf": cfg.v_inf}
            if cfg.advance_ratios is None
            else {"J": cfg.advance_ratios}
        )
        bemt = BEMT(
            propeller=propeller,
            rpm=float(rpm),
            **condition,
            calculate_boundary_layer=False,
            polar_workers=cfg.bemt_polar_workers,
            aerodynamic_cache=aerodynamic_cache,
        )
        performances = [
            bemt.performance_for(float(point_rpm), float(speed))
            for point_rpm, speed in bemt.operating_points
        ]
        last_solution = bemt
        if np.all(np.asarray([p.thrust for p in performances]) >= cfg.min_thrust):
            feasible_solution = bemt
        return performances

    def margin(rpm: float) -> float:
        thrusts = np.asarray([float(p.thrust) for p in evaluate_thrust(rpm)])
        return float(np.min(thrusts / cfg.min_thrust - 1.0))

    full = True
    rpm = cfg.rpm
    if cfg.rpm_bounds is not None:
        lower, upper = float(cfg.rpm_bounds[0]), float(cfg.rpm_bounds[1])
        geom = getattr(propeller, "geometry", None)
        nominal = float(cfg.rpm if geom is None else geom.get("design_rpm", cfg.rpm))
        if lower < nominal < upper:
            nom_margin = margin(nominal)
            if nom_margin >= 0.0:
                upper, upper_margin = nominal, nom_margin
                pred_lower = max(lower, nominal / np.sqrt(max(1.0 + nom_margin, 1e-4)))
                pred_m = margin(pred_lower) if pred_lower > lower else margin(lower)
                if pred_m >= 0.0:
                    upper, upper_margin = (
                        (pred_lower, pred_m) if pred_lower > lower else (lower, pred_m)
                    )
                    lower_m = margin(lower) if upper > lower else pred_m
                    if lower_m >= 0.0:
                        rpm = lower
                    else:
                        rpm = _refine_rpm_bracket_fn(
                            lower,
                            upper,
                            lower_m,
                            upper_margin,
                            margin,
                            tolerance=cfg.rpm_search_tolerance,
                            max_iterations=cfg.rpm_search_max_iterations,
                        )
                else:
                    lower, lower_margin = pred_lower, pred_m
                    rpm = _refine_rpm_bracket_fn(
                        lower,
                        upper,
                        lower_margin,
                        upper_margin,
                        margin,
                        tolerance=cfg.rpm_search_tolerance,
                        max_iterations=cfg.rpm_search_max_iterations,
                    )
            else:
                lower, lower_margin = nominal, nom_margin
                pred_upper = min(upper, nominal / np.sqrt(max(1.0 + nom_margin, 1e-4)))
                pred_m = margin(pred_upper) if pred_upper < upper else margin(upper)
                if pred_m >= 0.0:
                    upper, upper_margin = (
                        (pred_upper, pred_m) if pred_upper < upper else (upper, pred_m)
                    )
                    rpm = _refine_rpm_bracket_fn(
                        lower,
                        upper,
                        lower_margin,
                        upper_margin,
                        margin,
                        tolerance=cfg.rpm_search_tolerance,
                        max_iterations=cfg.rpm_search_max_iterations,
                    )
                else:
                    lower, lower_margin = pred_upper, pred_m
                    upper_m = margin(upper) if upper > lower else pred_m
                    if not upper_m >= 0.0:
                        rpm = upper
                        full = False
                    else:
                        rpm = _refine_rpm_bracket_fn(
                            lower,
                            upper,
                            lower_margin,
                            upper_m,
                            margin,
                            tolerance=cfg.rpm_search_tolerance,
                            max_iterations=cfg.rpm_search_max_iterations,
                        )
        else:
            lower_margin = margin(lower)
            if lower_margin >= 0.0:
                rpm = lower
            else:
                upper_margin = margin(upper)
                if not upper_margin >= 0.0:
                    rpm = upper
                    full = False
                else:
                    rpm = _refine_rpm_bracket_fn(
                        lower,
                        upper,
                        lower_margin,
                        upper_margin,
                        margin,
                        tolerance=cfg.rpm_search_tolerance,
                        max_iterations=cfg.rpm_search_max_iterations,
                    )

    ratios = [None] if cfg.advance_ratios is None else cfg.advance_ratios
    bemts = []
    for ratio in ratios:
        condition = {"v_inf": cfg.v_inf} if ratio is None else {"J": float(ratio)}
        bemts.append(
            BEMT(
                propeller=propeller,
                rpm=float(rpm),
                **condition,
                calculate_boundary_layer=full,
                polar_workers=cfg.bemt_polar_workers,
                aerodynamic_cache=aerodynamic_cache,
                _load_solution=feasible_solution if full else last_solution,
            )
        )
    return rpm, bemts, [bemt.performance_for() for bemt in bemts]


def _select_per_condition_rpm_fn(
    cfg: "_BemtWorkerConfig",
    propeller: "Propeller",
    aerodynamic_cache: "BEMTAerodynamicCache",
) -> "tuple[float, list[BEMT], list[Any]]":
    """Module-level implementation of per-condition RPM search.

    Factored out of ``ProblemOutputs._select_rpm_for_thrust_cached`` so it can
    be called both by the instance method and by the subprocess worker.
    """
    ratios = [None] if cfg.advance_ratios is None else cfg.advance_ratios
    selected = []
    for index, ratio in enumerate(ratios):
        feasible_solution = None

        def evaluate(
            rpm: float, *, full: bool = False, _ratio=ratio, _index=index
        ) -> "tuple[BEMT, Any]":
            nonlocal feasible_solution
            condition = {"v_inf": cfg.v_inf} if _ratio is None else {"J": float(_ratio)}
            bemt = BEMT(
                propeller=propeller,
                rpm=float(rpm),
                **condition,
                calculate_boundary_layer=full,
                polar_workers=cfg.bemt_polar_workers,
                aerodynamic_cache=aerodynamic_cache,
                _load_solution=feasible_solution if full else None,
            )
            performance = bemt.performance_for()
            if not full and float(performance.thrust) >= cfg.min_thrust[_index]:
                feasible_solution = bemt
            return bemt, performance

        if cfg.rpm_bounds is None:
            selected.append((cfg.rpm, *evaluate(cfg.rpm, full=True)))
            continue

        target = cfg.min_thrust[index]
        lower, upper = float(cfg.rpm_bounds[0]), float(cfg.rpm_bounds[1])
        geom = getattr(propeller, "geometry", None)
        nominal = float(cfg.rpm if geom is None else geom.get("design_rpm", cfg.rpm))

        def margin(rpm: float, _target=target) -> float:
            _, performance = evaluate(rpm)
            return float(performance.thrust) / _target - 1.0

        if lower < nominal < upper:
            nom_m = margin(nominal)
            if nom_m >= 0.0:
                upper, upper_m = nominal, nom_m
                pred_lower = max(lower, nominal / np.sqrt(max(1.0 + nom_m, 1e-4)))
                pred_m = margin(pred_lower) if pred_lower > lower else margin(lower)
                if pred_m >= 0.0:
                    upper, upper_m = (
                        (pred_lower, pred_m) if pred_lower > lower else (lower, pred_m)
                    )
                    lower_m = margin(lower) if upper > lower else pred_m
                    if lower_m >= 0.0:
                        selected.append((lower, *evaluate(lower, full=True)))
                        continue
                    upper = _refine_rpm_bracket_fn(
                        lower,
                        upper,
                        lower_m,
                        upper_m,
                        margin,
                        tolerance=cfg.rpm_search_tolerance,
                        max_iterations=cfg.rpm_search_max_iterations,
                    )
                else:
                    lower, lower_m = pred_lower, pred_m
                    upper = _refine_rpm_bracket_fn(
                        lower,
                        upper,
                        lower_m,
                        upper_m,
                        margin,
                        tolerance=cfg.rpm_search_tolerance,
                        max_iterations=cfg.rpm_search_max_iterations,
                    )
                selected.append((upper, *evaluate(upper, full=True)))
                continue
            else:
                lower, lower_m = nominal, nom_m
                pred_upper = min(upper, nominal / np.sqrt(max(1.0 + nom_m, 1e-4)))
                pred_m = margin(pred_upper) if pred_upper < upper else margin(upper)
                if pred_m >= 0.0:
                    upper, upper_m = (
                        (pred_upper, pred_m) if pred_upper < upper else (upper, pred_m)
                    )
                    upper = _refine_rpm_bracket_fn(
                        lower,
                        upper,
                        lower_m,
                        upper_m,
                        margin,
                        tolerance=cfg.rpm_search_tolerance,
                        max_iterations=cfg.rpm_search_max_iterations,
                    )
                    selected.append((upper, *evaluate(upper, full=True)))
                    continue
                else:
                    lower, lower_m = pred_upper, pred_m
                    upper_m = margin(upper) if upper > lower else pred_m
                    if not upper_m >= 0.0:
                        bemt_up, perf_up = evaluate(upper)
                        selected.append((upper, bemt_up, perf_up))
                        continue
                    upper = _refine_rpm_bracket_fn(
                        lower,
                        upper,
                        lower_m,
                        upper_m,
                        margin,
                        tolerance=cfg.rpm_search_tolerance,
                        max_iterations=cfg.rpm_search_max_iterations,
                    )
                    selected.append((upper, *evaluate(upper, full=True)))
                    continue

        _, performance = evaluate(lower)
        lower_margin = float(performance.thrust) / target - 1.0
        if float(performance.thrust) >= target:
            selected.append((lower, *evaluate(lower, full=True)))
            continue

        bemt, performance = evaluate(upper)
        if not float(performance.thrust) >= target:
            selected.append((upper, bemt, performance))
            continue

        upper = _refine_rpm_bracket_fn(
            lower,
            upper,
            lower_margin,
            float(performance.thrust) / target - 1.0,
            margin,
            tolerance=cfg.rpm_search_tolerance,
            max_iterations=cfg.rpm_search_max_iterations,
        )
        selected.append((upper, *evaluate(upper, full=True)))

    return (
        max(item[0] for item in selected),
        [item[1] for item in selected],
        [item[2] for item in selected],
    )


def _bemt_worker(task: "tuple[int, _BemtWorkerConfig]") -> dict[str, Any]:
    """Module-level worker for ``ProcessPoolExecutor`` candidate BEMT solving.

    Receives a picklable ``(candidate_idx, _BemtWorkerConfig)`` task, rebuilds
    the ``Propeller`` in the subprocess, runs the RPM search, and returns only
    scalar outputs — no BEMT objects cross the process boundary, avoiding the
    ~11 MB/BEMT serialisation overhead on the return path.
    """
    candidate_idx, cfg = task
    # Lazy imports so the spawn worker only loads what it needs.
    from LFProp.Analyze._aerodynamic_cache import BEMTAerodynamicCache  # noqa: PLC0415
    from LFProp.Analyze.environment import Environment  # noqa: PLC0415
    from LFProp.Analyze.simulation import Simulation  # noqa: PLC0415
    from LFProp.propeller import Propeller  # noqa: PLC0415

    env = Environment(**cfg.environment_state)
    # BEMT uses CPU arrays; GPU simulation tensors would create a CUDA
    # context in every worker even when NeuralFoil inference is shared.
    sim = Simulation(
        revolutions=cfg.sim_revolutions,
        timesteps_per_revolution=cfg.sim_timesteps,
        device="cpu",
    )
    propeller = Propeller(geometry=cfg.geometry, environment=env, simulation=sim)
    cache = BEMTAerodynamicCache(cfg.neuralfoil_device)
    try:
        if cfg.rpm_search_mode == "shared":
            rpm, bemts, performances = _select_shared_rpm_fn(cfg, propeller, cache)
        else:
            rpm, bemts, performances = _select_per_condition_rpm_fn(
                cfg, propeller, cache
            )
        thrusts = np.asarray([float(p.thrust) for p in performances])
        thrust_margins = (cfg.min_thrust - thrusts) / cfg.min_thrust
        critical = int(np.argmax(thrust_margins))
        condition_rpms = np.asarray(
            [bemt.operating_points[0][0] for bemt in bemts], dtype=float
        )
        return {
            "candidate_idx": candidate_idx,
            "rpm": rpm,
            "condition_rpms": condition_rpms,
            "thrust_margins": thrust_margins,
            "thrust": float(thrusts[critical]),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "candidate_idx": candidate_idx,
            "rpm": None,
            "condition_rpms": None,
            "thrust_margins": None,
            "thrust": None,
            "error": str(exc),
        }
    finally:
        cache.clear_tables()


def _report_bemt_progress(
    *,
    label: str,
    completed: int,
    total: int,
    errors: int,
    thrust_failures: int,
    rejected: int | None = None,
    elapsed: float,
    stage: str = "BEMT",
) -> None:
    """Render BEMT error categories or final evaluation rejections."""
    fraction = 1.0 if total == 0 else completed / total
    bar_width = 30
    filled = min(bar_width, int(fraction * bar_width))
    bar = "#" * filled + "-" * (bar_width - filled)
    status = (
        f"Error: {errors} | Failed: {thrust_failures}"
        if stage == "BEMT"
        else f"rejected {rejected}"
    )
    message = (
        f"{stage} {label} [{bar}] {completed}/{total} "
        f"({100.0 * fraction:5.1f}%) | {status} | {elapsed:.1f} s"
    )
    if sys.stdout.isatty():
        print(f"\r{message}", end="\n" if completed >= total else "", flush=True)
    else:
        print(message, flush=True)


class ProblemOutputs:
    """Compute low-fidelity propeller performance and acoustics outputs."""

    def __init__(
        self,
        environment: Environment,
        simulation: Simulation,
        rpm: float,
        gan: Any,
        n_downward_hemisphere_observers: int = 8,
        sphere_radius: float = 1.88,
        min_thrust: float | Sequence[float] | None = None,
        material_strength: float | None = None,
        n_observers_per_side: int = 20,
        size: float = 5.0,
        contour_level: float = 60.0,
        downwards_surface_weight: float = 10.0,
        calculate_contour_area: bool = False,
        material_density: float = 1700.0,
        r_hub: float = 0.02794,
        r_tip: float = 0.127,
        rpm_bounds: tuple[float, float] | None = None,
        rpm_search_tolerance: float = 1.0,
        rpm_search_max_iterations: int = 50,
        r_tip_bounds: tuple[float, float] | None = None,
        parametrization: str = "parametric",
        parametrization_kwargs: dict[str, Any] | None = None,
        n_airfoils: int = 2,
        airfoil_interpolation: str = "coordinates",
        pca_path: Path | None = None,
        n_pca_components: int = 3,
        n_sections: int = 30,
        n_blades: int = 2,
        v_inf: float = 0.0,
        advance_ratios: Sequence[float] | None = None,
        advance_ratio_weights: Sequence[float] | None = None,
        reference_aerodynamic_efficiency: Sequence[float] | None = None,
        reference_acoustic_intensity: Sequence[float] | None = None,
        reference_max_stress: Sequence[float] | None = None,
        reference_blade_path: str | Path | None = None,
        reference_rpm: float | None = None,
        tbl_noise_model: str = "bpm",
        bpm_turbulence_length_scale: float = 1,
        bpm_turbulence_intensity: float = 1e-4,
        observer_batch_size: int | None = 16,
        bemt_workers: int = 1,
        bemt_polar_workers: int = 1,
        acoustic_batch_size: int = 1,
        neuralfoil_device: str = "auto",
        candidate_callback: Callable[[CandidateEvaluation], None] | None = None,
        stress_model: str = "enriched",
        youngs_modulus: float = 21.37e9,
        poisson_ratio: float = 0.35,
        rpm_search_mode: str = "shared",
    ) -> None:
        """Initialize the output evaluator.

        Args:
            environment: Atmospheric and acoustic environment properties.
            simulation: Time discretization and compute device.
            rpm: Propeller rotational speed.
            gan: GAN model used to decode airfoil parameters.
            n_downward_hemisphere_observers: Number of Gauss-Legendre observer
                samples along a downstream x < 0 meridian, assuming axial symmetry.
            sphere_radius: Radius of the observer sphere in metres.
            min_thrust: Minimum thrust constraint value, or one value per
                configured advance ratio. Omit when ``reference_blade_path``
                is used.
            stress_model: "enriched" (default) or legacy "beam" formulation.
            youngs_modulus: Isotropic elastic modulus in Pa for enriched stress.
            poisson_ratio: Isotropic Poisson ratio for enriched stress.
            material_strength: Maximum allowable stress in MPa. Mutually
                exclusive with ``reference_max_stress``.
            n_observers_per_side: Resolution of the planar grid used only for
                the reported acoustic contour area.
            size: Half-width of that observer grid in metres.
            contour_level: A-weighted OASPL threshold for acoustic area.
            downwards_surface_weight: Multiplier applied to the mirrored
                downward half of the acoustic contour area.
            calculate_contour_area: Whether to evaluate and report the planar
                acoustic contour area. Disabled by default because it is not
                used by the optimization objectives or constraints.
            material_density: Propeller material density in kg/m^3.
            r_hub: Fixed physical blade hub radius in metres.
            r_tip: Fixed blade tip radius in metres, or the nominal/fallback
                value when ``r_tip_bounds`` is provided. Ignored by
                ``apc_bezier``, which requires optimized radius bounds.
            rpm_bounds: Optional lower/upper bounds for an inner binary search
                that selects the smallest RPM satisfying ``min_thrust``
                according to ``rpm_search_mode``.
                Without bounds, ``rpm`` remains fixed.
            rpm_search_mode: ``shared`` (default) selects one RPM meeting all
                thrust targets; ``per_condition`` selects one RPM per J.
            rpm_search_tolerance: Stop the RPM binary search when its bracket
                is no wider than this value.
            rpm_search_max_iterations: Maximum binary-search iterations.
            r_tip_bounds: Optional lower/upper blade tip-radius bounds in
                metres. Providing them appends tip radius to the optimization
                vector. They are required by ``apc_bezier``.
            parametrization: Parametrization for blade dictionary generation (default: 'parametric').
            parametrization_kwargs: Additional keyword arguments to pass to generate_blade_dict.
                Optional ``sweep_rake`` dictionary enables quartic mid-chord
                offsets after native geometry generation. Its ``sweep_bounds``
                and ``rake_bounds`` are dimensionless control bounds (pairs or
                five pairs each). Ten controls are appended after all native
                shape/thickness variables, before the optional tip radius.
                Omission preserves native geometry and variable counts.
            n_airfoils: Number of GAN airfoil anchors distributed over the span.
            airfoil_interpolation: ``coordinates`` or ``latent`` span interpolation.
            pca_path: Path to PCA data file (required for 'pca' parametrization).
            n_pca_components: Number of PCA components to use (default: 3).
            n_sections: Number of generated radial sections.
            n_blades: Number of propeller blades.
            v_inf: Freestream velocity passed to BEMT.
            advance_ratios: Optional advance-ratio operating points. When
                provided, these replace the single ``v_inf`` condition.
            advance_ratio_weights: Optional non-negative objective weights for
                the advance-ratio conditions. Equal weights are used by default.
            reference_aerodynamic_efficiency: APC reference FoM in hover and
                propulsive efficiency at each nonzero advance ratio. Providing
                reference objectives makes both objectives dimensionless.
            reference_acoustic_intensity: APC reference downward acoustic
                intensity at each configured advance ratio.
            reference_max_stress: APC reference maximum von Mises stress in
                MPa at each configured advance ratio. When provided, the
                stress constraint is the worst per-condition relative margin.
            reference_blade_path: Optional blade dictionary evaluated before
                optimization to set aerodynamic, acoustic, thrust, and stress
                references. Mutually exclusive with manual reference values.
            reference_rpm: RPM used to evaluate ``reference_blade_path``.
                Defaults to ``rpm``.
            tbl_noise_model: TBL noise model: ``"bpm"``,
                ``"amiet"``.
            bpm_turbulence_length_scale: BPM turbulence length scale.
            bpm_turbulence_intensity: BPM turbulence intensity.
            observer_batch_size: Optional observer batch size for the acoustic
                solvers.
            bemt_workers: CPU worker threads used to solve independent
                candidates in an optimizer population.
            bemt_polar_workers: CPU worker threads used to generate independent
                section polars within each BEMT solve.
            neuralfoil_device: ``"auto"`` (default) selects CUDA when available
                with supported dependencies, otherwise CPU. ``"cpu"`` or an
                explicit CUDA device overrides the automatic choice.
            acoustic_batch_size: Number of candidates evaluated together by
                the tensorized F1A and BPM kernels.
            candidate_callback: Optional function called after every candidate.
        """
        self.environment = environment
        self.simulation = simulation
        self.rpm = float(rpm)
        if not np.isfinite(self.rpm) or self.rpm <= 0.0:
            raise ValueError("rpm must be a finite value greater than zero.")
        self.rpm_bounds = _validate_optional_bounds(
            rpm_bounds,
            name="rpm_bounds",
            lower_limit=0.0,
        )
        if rpm_search_mode not in {"shared", "per_condition"}:
            raise ValueError("rpm_search_mode must be 'shared' or 'per_condition'.")
        self.rpm_search_mode = rpm_search_mode
        self.rpm_search_tolerance = float(rpm_search_tolerance)
        self.rpm_search_max_iterations = int(rpm_search_max_iterations)
        if (
            not np.isfinite(self.rpm_search_tolerance)
            or self.rpm_search_tolerance <= 0.0
        ):
            raise ValueError("rpm_search_tolerance must be finite and positive.")
        if self.rpm_search_max_iterations <= 0:
            raise ValueError("rpm_search_max_iterations must be positive.")
        self.v_inf = float(v_inf)
        self.advance_ratios = _validate_advance_ratios(advance_ratios)
        self.device = simulation.device
        self.gan = gan
        self.n_downward_hemisphere_observers = int(n_downward_hemisphere_observers)
        self.sphere_radius = float(sphere_radius)
        if self.n_downward_hemisphere_observers < 2:
            raise ValueError("n_downward_hemisphere_observers must be at least 2.")
        if not np.isfinite(self.sphere_radius) or self.sphere_radius <= 0.0:
            raise ValueError("sphere_radius must be finite and positive.")
        self.n_observers_per_side = int(n_observers_per_side)
        self.size = float(size)
        self.contour_level = float(contour_level)
        self.downwards_surface_weight = float(downwards_surface_weight)
        self.calculate_contour_area = bool(calculate_contour_area)
        if self.n_observers_per_side < 2:
            raise ValueError("n_observers_per_side must be at least 2.")
        if not np.isfinite(self.size) or self.size <= 0.0:
            raise ValueError("size must be finite and positive.")
        if not np.isfinite(self.contour_level):
            raise ValueError("contour_level must be finite.")
        if (
            not np.isfinite(self.downwards_surface_weight)
            or self.downwards_surface_weight < 0.0
        ):
            raise ValueError(
                "downwards_surface_weight must be finite and non-negative."
            )
        n_conditions = 1 if self.advance_ratios is None else self.advance_ratios.size
        self.reference_blade_path = (
            None if reference_blade_path is None else Path(reference_blade_path)
        )
        dynamic_reference = self.reference_blade_path is not None
        manual_reference_values = (
            min_thrust,
            reference_aerodynamic_efficiency,
            reference_acoustic_intensity,
            reference_max_stress,
        )
        if dynamic_reference and any(
            value is not None for value in manual_reference_values
        ):
            raise ValueError(
                "reference_blade_path is mutually exclusive with min_thrust and "
                "manual objective/stress references."
            )
        if not dynamic_reference and reference_rpm is not None:
            raise ValueError("reference_rpm requires reference_blade_path.")
        if not dynamic_reference and min_thrust is None:
            raise ValueError("min_thrust is required without reference_blade_path.")
        self.reference_rpm = self.rpm if reference_rpm is None else float(reference_rpm)
        if not np.isfinite(self.reference_rpm) or self.reference_rpm <= 0.0:
            raise ValueError("reference_rpm must be finite and positive.")
        self.min_thrust = (
            None
            if dynamic_reference
            else _validate_condition_values(
                min_thrust,
                n_conditions=n_conditions,
                name="min_thrust",
                positive=True,
            )
        )
        self.advance_ratio_weights = _validate_condition_weights(
            advance_ratio_weights,
            n_conditions=n_conditions,
        )
        if (reference_aerodynamic_efficiency is None) != (
            reference_acoustic_intensity is None
        ):
            raise ValueError(
                "reference_aerodynamic_efficiency and "
                "reference_acoustic_intensity must be provided together."
            )
        self.reference_aerodynamic_efficiency = _validate_optional_condition_reference(
            reference_aerodynamic_efficiency,
            n_conditions=n_conditions,
            name="reference_aerodynamic_efficiency",
        )
        self.reference_acoustic_intensity = _validate_optional_condition_reference(
            reference_acoustic_intensity,
            n_conditions=n_conditions,
            name="reference_acoustic_intensity",
        )
        self.objectives_are_relative = self.reference_aerodynamic_efficiency is not None
        self.stress_model = str(stress_model).strip().lower()
        if self.stress_model not in {"enriched", "beam"}:
            raise ValueError('stress_model must be "enriched" or "beam".')
        self.youngs_modulus = float(youngs_modulus)
        self.poisson_ratio = float(poisson_ratio)
        if not np.isfinite(self.youngs_modulus) or self.youngs_modulus <= 0:
            raise ValueError("youngs_modulus must be finite and positive.")
        if not np.isfinite(self.poisson_ratio) or not -1 < self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must be finite and between -1 and 0.5.")
        self.material_density = float(material_density)
        if not np.isfinite(self.material_density) or self.material_density <= 0.0:
            raise ValueError("material_density must be finite and positive.")
        if dynamic_reference and material_strength is not None:
            raise ValueError(
                "material_strength cannot be combined with reference_blade_path."
            )
        if not dynamic_reference and (
            (material_strength is None) == (reference_max_stress is None)
        ):
            raise ValueError(
                "Exactly one of material_strength and reference_max_stress "
                "must be provided."
            )
        self.material_strength = (
            None if material_strength is None else float(material_strength)
        )
        if self.material_strength is not None and (
            not np.isfinite(self.material_strength) or self.material_strength <= 0.0
        ):
            raise ValueError("material_strength must be finite and positive.")
        self.reference_max_stress = _validate_optional_condition_reference(
            reference_max_stress,
            n_conditions=n_conditions,
            name="reference_max_stress",
        )
        self.parametrization = parametrization.strip().lower()
        self.parametrization_kwargs = dict(parametrization_kwargs or {})
        self.n_airfoils = n_airfoils
        self.airfoil_interpolation = str(airfoil_interpolation).strip().lower()
        if self.airfoil_interpolation not in {"coordinates", "latent"}:
            raise ValueError('airfoil_interpolation must be "coordinates" or "latent".')
        self.pca_path = pca_path
        self.n_pca_components = n_pca_components
        self.n_sections = int(n_sections)
        if self.n_airfoils > self.n_sections:
            raise ValueError("n_airfoils must not exceed n_sections.")
        self.n_blades = int(n_blades)
        self.tbl_noise_model = _normalize_tbl_noise_model(tbl_noise_model)
        self.bpm_turbulence_length_scale = float(bpm_turbulence_length_scale)
        self.bpm_turbulence_intensity = float(bpm_turbulence_intensity)
        self.observer_batch_size = observer_batch_size
        self.bemt_workers = int(bemt_workers)
        from ...Analyze._neuralfoil_torch import resolve_inference_device

        self.neuralfoil_device = resolve_inference_device(neuralfoil_device)
        self.bemt_polar_workers = int(bemt_polar_workers)
        self.acoustic_batch_size = int(acoustic_batch_size)
        if self.bemt_workers <= 0:
            raise ValueError("bemt_workers must be positive.")
        if self.bemt_polar_workers <= 0:
            raise ValueError("bemt_polar_workers must be positive.")
        if self.acoustic_batch_size <= 0:
            raise ValueError("acoustic_batch_size must be positive.")
        self.candidate_callback = candidate_callback
        self.last_design_rpms: np.ndarray | None = None
        self.last_condition_rpms: np.ndarray | None = None
        self.r_hub = float(r_hub)
        self.fixed_root_chord = (
            APC_10X7E_ROOT_CHORD
            if self.parametrization == "apc_bezier"
            else (
                float(self.parametrization_kwargs["chord_root"])
                if self.parametrization == "apc_continuous"
                and "chord_root" in self.parametrization_kwargs
                else None
            )
        )
        if not np.isfinite(self.r_hub) or self.r_hub < 0.0:
            raise ValueError("r_hub must be finite and nonnegative.")
        if self.parametrization not in {"apc_bezier", "apc_continuous"} and (
            self.r_hub == 0.0
        ):
            raise ValueError("Non-APC parametrizations require a positive r_hub.")
        self.r_tip_bounds = _validate_optional_bounds(
            r_tip_bounds,
            name="r_tip_bounds",
            lower_limit=self.r_hub + 0.002,
        )
        if (
            self.parametrization in {"apc_bezier", "apc_continuous"}
            and self.r_tip_bounds is None
        ):
            raise ValueError(
                f"r_tip_bounds are required for {self.parametrization} because "
                "tip radius is an optimization variable."
            )
        self.r_tip: float | None = None
        if self.parametrization not in {"apc_bezier", "apc_continuous"}:
            self.r_tip = float(r_tip)
            if not np.isfinite(self.r_tip):
                raise ValueError("r_tip must be finite.")
            if not self.r_hub < self.r_tip - 0.002:
                raise ValueError("Geometry radii must satisfy r_hub < r_tip - 0.002 m.")
        self.reference_planform_area: float | None = None
        self.reference_planform_distribution: tuple[np.ndarray, np.ndarray] | None = (
            None
        )
        self.reference_tip_radius: float | None = None
        self.reference_twist_bounds: tuple[float, float] | None = None

        # Generate bounds based on parametrization mode
        if self.parametrization == "pca":
            self.parametrization_kwargs["pca_path"] = self.pca_path
            self.parametrization_kwargs["n_pca_components"] = self.n_pca_components
        elif self.parametrization == "nurbs":
            self.parametrization_kwargs.setdefault(
                "n_nurbs_control_points",
                DEFAULT_NURBS_CONTROL_POINTS,
            )
        elif self.parametrization == "area_spline":
            self._configure_area_spline_reference()

        if self.parametrization == "ffd":
            from ...geometry import load_propeller_geometry
            from ..deformative.ffd import FFDBox

            options = sweep_rake.base_options(self.parametrization_kwargs)
            reference = options.pop("reference_blade_path", self.reference_blade_path)
            if reference is None:
                raise ValueError("FFD requires reference_blade_path.")
            self.ffd = FFDBox(load_propeller_geometry(reference), **options)
            if self.ffd.allow_radial_movement and self.r_tip_bounds is not None:
                raise ValueError(
                    "Radial FFD determines blade length; omit r_tip_bounds."
                )
            self.r_hub = float(self.ffd.geometry["hub_radius"])
            self.r_tip = float(self.ffd.geometry["tip_radius"])
            self.n_sections = len(self.ffd.geometry["r"])
            shape_bounds = self.ffd.bounds
        else:
            shape_bounds = generate_bounds(
                parametrization=self.parametrization,
                latent_dim=self.gan.latent_dim,
                noise_dim=getattr(self.gan, "noise_dim", 0),
                n_airfoils=self.n_airfoils,
                latent_bounds=self.gan.bounds,
                **sweep_rake.base_options(self.parametrization_kwargs),
            )
        offset_bounds = sweep_rake.parameter_bounds(self.parametrization_kwargs)
        if len(offset_bounds):
            shape_bounds = np.vstack([shape_bounds, offset_bounds])
        self.shape_dim = int(shape_bounds.shape[0])
        complete_bounds = [shape_bounds]
        self.rpm_index: int | None = None
        self.r_tip_index: int | None = None
        if self.r_tip_bounds is not None:
            self.r_tip_index = sum(len(values) for values in complete_bounds)
            complete_bounds.append(np.asarray([self.r_tip_bounds], dtype=float))

        self.bounds = torch.tensor(
            np.vstack(complete_bounds).T,
            dtype=torch.float64,
            device=self.device,
        )

        self.dim = self.bounds.shape[1]
        largest_tip_radius = (
            self.r_tip_bounds[1] if self.r_tip_bounds is not None else self.r_tip
        )
        if largest_tip_radius is None:
            raise RuntimeError("A fixed or bounded tip radius is required.")
        if self.sphere_radius <= largest_tip_radius:
            raise ValueError(
                "sphere_radius must be greater than the largest blade tip radius."
            )
        self.hemisphere_observers, self.hemisphere_weights = (
            axisymmetric_downward_hemisphere(
                radius=self.sphere_radius,
                n_points=self.n_downward_hemisphere_observers,
            )
        )
        if self.calculate_contour_area:
            self.acoustic_area_observers = uniform_observer_grid(
                size=self.size,
                nx=self.n_observers_per_side,
                ny=self.n_observers_per_side,
            )
            self.r_observers = np.vstack(
                (self.hemisphere_observers, self.acoustic_area_observers)
            )
        else:
            self.acoustic_area_observers = None
            self.r_observers = self.hemisphere_observers
        if dynamic_reference:
            self._calibrate_reference_blade()

    def _calibrate_reference_blade(self) -> None:
        """Evaluate one blade to define all relative objectives and constraints."""
        path = self.reference_blade_path
        if path is None:
            raise RuntimeError("No dynamic reference blade is configured.")
        if not path.is_file():
            raise FileNotFoundError(f"Reference blade dictionary not found: {path}")
        with path.open("rb") as handle:
            geometry = pickle.load(handle)
        if not isinstance(geometry, Mapping):
            raise ValueError("Reference blade pickle must contain a mapping.")

        propeller = Propeller(
            geometry=geometry,
            environment=self.environment,
            simulation=self.simulation,
        )
        condition_ratios = (
            np.zeros(1, dtype=float)
            if self.advance_ratios is None
            else self.advance_ratios
        )
        thrust = []
        efficiency = []
        intensity = []
        stress = []
        bemts = []
        reference_device = getattr(self, "neuralfoil_device", "cpu")
        reference_cache = (
            BEMTAerodynamicCache(reference_device)
            if reference_device != "cpu"
            else None
        )
        for advance_ratio in condition_ratios:
            if self.advance_ratios is None:
                bemt = BEMT(
                    propeller=propeller,
                    rpm=self.reference_rpm,
                    v_inf=self.v_inf,
                    polar_workers=getattr(self, "bemt_polar_workers", 1),
                    aerodynamic_cache=reference_cache,
                )
            else:
                bemt = BEMT(
                    propeller=propeller,
                    rpm=self.reference_rpm,
                    J=float(advance_ratio),
                    polar_workers=getattr(self, "bemt_polar_workers", 1),
                    aerodynamic_cache=reference_cache,
                )
            bemts.append(bemt)
        self._register_stress_conditions(propeller, bemts)
        try:
            for advance_ratio, bemt in zip(condition_ratios, bemts, strict=True):
                performance = bemt.performance_for()
                result = self._evaluate_operating_point(
                    propeller,
                    bemt,
                    performance,
                    advance_ratio=float(advance_ratio),
                )
                thrust.append(float(performance.thrust))
                efficiency.append(result[0])
                intensity.append(result[1])
                stress.append(result[3])

        finally:
            self._clear_stress_conditions(propeller)

        n_conditions = len(condition_ratios)
        self.min_thrust = _validate_condition_values(
            thrust,
            n_conditions=n_conditions,
            name="calibrated reference thrust",
            positive=True,
        )
        self.reference_aerodynamic_efficiency = _validate_optional_condition_reference(
            efficiency,
            n_conditions=n_conditions,
            name="calibrated aerodynamic efficiency",
        )
        self.reference_acoustic_intensity = _validate_optional_condition_reference(
            intensity,
            n_conditions=n_conditions,
            name="calibrated acoustic intensity",
        )
        self.reference_max_stress = _validate_optional_condition_reference(
            stress,
            n_conditions=n_conditions,
            name="calibrated maximum stress",
        )
        self.objectives_are_relative = True

    def _configure_area_spline_reference(self) -> None:
        """Load active-span reference area and twist envelope for area splines."""
        reference_path_value = self.parametrization_kwargs.get("reference_blade_path")
        if reference_path_value is None:
            raise ValueError(
                "reference_blade_path is required for reference-area parametrizations."
            )
        reference_path = Path(reference_path_value)
        if not reference_path.is_file():
            raise FileNotFoundError(
                f"Reference blade dictionary not found: {reference_path}"
            )
        with reference_path.open("rb") as handle:
            reference = pickle.load(handle)
        if not isinstance(reference, Mapping):
            raise ValueError("Reference blade pickle must contain a mapping.")

        try:
            radii = np.asarray(reference["r"], dtype=float)
            chords = np.asarray(reference["chord"], dtype=float)
            twists = np.asarray(reference["twist"], dtype=float)
            hub_radius = float(reference["hub_radius"])
            tip_radius = float(reference["tip_radius"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Reference blade must contain valid r, chord, twist, "
                "hub_radius, and tip_radius values."
            ) from exc
        if (
            radii.ndim != 1
            or chords.shape != radii.shape
            or twists.shape != radii.shape
            or len(radii) < 2
            or not np.all(np.isfinite(radii))
            or not np.all(np.isfinite(chords))
            or not np.all(np.isfinite(twists))
            or np.any(np.diff(radii) <= 0.0)
        ):
            raise ValueError(
                "Reference r, chord, and twist must be finite one-dimensional "
                "arrays on a strictly increasing radial grid."
            )
        if not radii[0] <= hub_radius < tip_radius <= radii[-1]:
            raise ValueError("Reference hub/tip radii must lie within its radial grid.")
        if not hub_radius <= self.r_hub < tip_radius:
            raise ValueError(
                "Configured r_hub must lie between the reference blade's "
                "hub and tip radii for the selected parametrization."
            )
        reference_r_over_R = radii / tip_radius
        nominal_lower = (self.r_hub + 0.001) / self.r_tip
        nominal_upper = (self.r_tip - 0.001) / self.r_tip
        area_grid = np.concatenate(
            (
                [nominal_lower],
                reference_r_over_R[
                    (reference_r_over_R > nominal_lower)
                    & (reference_r_over_R < nominal_upper)
                ],
                [nominal_upper],
            )
        )
        area_radii = area_grid * tip_radius
        area_chords = np.interp(area_grid, reference_r_over_R, chords)
        reference_area = float(np.trapezoid(area_chords, x=area_radii))
        if not np.isfinite(reference_area) or reference_area <= 0.0:
            raise ValueError("Reference blade planform area must be positive.")

        aerodynamic_mask = (radii > hub_radius) & (radii < tip_radius)
        aerodynamic_twists = twists[aerodynamic_mask]
        if aerodynamic_twists.size == 0:
            raise ValueError(
                "Reference blade needs at least one aerodynamic twist station."
            )
        twist_lower = float(np.min(aerodynamic_twists))
        twist_upper = float(np.max(aerodynamic_twists))
        if twist_upper <= twist_lower:
            raise ValueError("Reference blade twist must span more than one angle.")

        self.reference_planform_area = reference_area
        self.reference_planform_distribution = (
            reference_r_over_R,
            chords.copy(),
        )
        self.reference_tip_radius = tip_radius
        self.reference_twist_bounds = (twist_lower, twist_upper)
        self.parametrization_kwargs["reference_blade_path"] = reference_path

    def decode_design_variables(
        self,
        x: torch.Tensor | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split designs into shape parameters, nominal RPM, and tip radii."""
        if torch.is_tensor(x):
            values = x.detach().cpu().numpy()
        else:
            values = np.asarray(x, dtype=float)
        if values.ndim == 1:
            values = values[np.newaxis, :]
        if values.ndim != 2:
            raise ValueError("x must be a one- or two-dimensional array.")
        if values.shape[1] != self.dim:
            raise ValueError(
                f"Expected {self.dim} design variables, got {values.shape[1]}."
            )

        batch_size = values.shape[0]
        shape_parameters = values[:, : self.shape_dim]
        rpms = np.full(batch_size, self.rpm, dtype=float)
        tip_radii = (
            np.full(batch_size, self.r_tip, dtype=float)
            if self.r_tip_index is None
            else values[:, self.r_tip_index]
        )
        return shape_parameters, rpms, tip_radii

    def generate_blade_dicts(
        self,
        x: torch.Tensor | np.ndarray,
    ) -> list[dict[str, Any]]:
        """Reconstruct geometries and resolve each design's operating RPM."""
        shape_parameters, rpms, tip_radii = self.decode_design_variables(x)
        blade_dicts = []
        for shape, rpm, tip_radius in zip(shape_parameters, rpms, tip_radii):
            blade_dict = self._generate_blade_dict(shape, rpm, tip_radius)
            propeller = Propeller(
                geometry=blade_dict,
                environment=self.environment,
                simulation=self.simulation,
            )
            selected_rpm, bemts, _ = self._select_rpm_for_thrust(propeller)
            blade_dict["design_rpm"] = selected_rpm
            blade_dict["condition_rpms"] = self._condition_rpms(bemts)
            blade_dicts.append(blade_dict)
        return blade_dicts

    def __call__(
        self,
        x: torch.Tensor,
        *,
        run_index: int | None = None,
        generation: int | None = None,
        evaluation_start: int | None = None,
    ) -> torch.Tensor:
        """Evaluate the objectives and constraints for input parameters.

        Returns objectives and constraints for each blade configuration:
        - Hover FoM / nonzero-J propulsive efficiency (higher is better)
        - Negative A-weighted downward-hemisphere acoustic intensity contribution
        - Constraint: min_thrust - actual_thrust (feasible when <= 0)
        - Constraint: worst normalized stress margin (feasible when <= 0)

        Args:
            x: Tensor of blade parameters with shape (batch_size, n_params).
            run_index: One-based optimization run number, when available.
            generation: One-based Pymoo generation number, when available.
            evaluation_start: One-based number assigned to the first candidate.

        Returns:
            Tensor of shape (batch_size, 4) with
            [aerodynamic_efficiency, -I_A_down, thrust_margin, stress_margin].
            When APC references are configured, the first two values are
            weighted sums of per-condition reference ratios.
        """
        self.last_design_rpms = None
        self.last_condition_rpms = None
        if (
            x.ndim > 1
            and x.shape[0] > 1
            and (self.bemt_workers > 1 or self.acoustic_batch_size > 1)
        ):
            return self._evaluate_population(
                x,
                run_index=run_index,
                generation=generation,
                evaluation_start=evaluation_start,
            )

        outputs: list[list[float]] = []
        shape_parameters, rpms, tip_radii = self.decode_design_variables(x)
        batch_size = len(shape_parameters)
        selected_rpms = np.full(batch_size, np.nan, dtype=float)
        condition_rpms = np.full((batch_size, len(self.min_thrust)), np.nan)

        for idx, (shape, rpm, tip_radius) in enumerate(
            zip(shape_parameters, rpms, tip_radii)
        ):
            error_message: str | None = None
            von_mises_stress: np.ndarray | None = None
            blade_dict: Mapping[str, Any] = {
                "hub_radius": self._hub_radius_for_tip(float(tip_radius)),
                "tip_radius": float(tip_radius),
                "design_rpm": float(rpm),
            }
            try:
                blade_dict = self._generate_blade_dict(
                    shape,
                    float(rpm),
                    float(tip_radius),
                )
                tip_radius = float(blade_dict["tip_radius"])
                propeller = Propeller(
                    geometry=blade_dict,
                    environment=self.environment,
                    simulation=self.simulation,
                )
                rpm, bemts, performances = self._select_rpm_for_thrust(propeller)
                selected_rpms[idx] = float(rpm)
                condition_rpms[idx] = self._condition_rpms(bemts)
                blade_dict["condition_rpms"] = condition_rpms[idx].copy()
                blade_dict["design_rpm"] = float(rpm)
                thrusts = np.asarray(
                    [float(performance.thrust) for performance in performances]
                )
                thrust_margins = (self.min_thrust - thrusts) / self.min_thrust
                critical_condition = int(np.argmax(thrust_margins))
                thrust = float(thrusts[critical_condition])
                if thrust_margins[critical_condition] > 0.0:
                    raise ValueError(
                        f"Maximum evaluated RPM ({rpm:.0f}) misses the thrust "
                        f"baseline at condition {critical_condition + 1}: "
                        f"{thrust:.4f} N < "
                        f"{self.min_thrust[critical_condition]:.4f} N; "
                        "skipping acoustics and stress."
                    )
                condition_advance_ratios = (
                    np.zeros(1, dtype=float)
                    if self.advance_ratios is None
                    else self.advance_ratios
                )
                self._register_stress_conditions(propeller, bemts)
                try:
                    condition_results = [
                        self._evaluate_operating_point(
                            propeller,
                            bemt,
                            performance,
                            advance_ratio=float(advance_ratio),
                        )
                        for bemt, performance, advance_ratio in zip(
                            bemts,
                            performances,
                            condition_advance_ratios,
                            strict=True,
                        )
                    ]
                finally:
                    self._clear_stress_conditions(propeller)
                condition_aerodynamic_efficiency = np.asarray(
                    [result[0] for result in condition_results], dtype=float
                )
                condition_acoustic_intensity = np.asarray(
                    [result[1] for result in condition_results], dtype=float
                )
                if self.objectives_are_relative:
                    condition_aerodynamic_efficiency /= (
                        self.reference_aerodynamic_efficiency
                    )
                    condition_acoustic_intensity /= self.reference_acoustic_intensity
                aerodynamic_efficiency = float(
                    np.dot(
                        self.advance_ratio_weights,
                        condition_aerodynamic_efficiency,
                    )
                )
                acoustic_intensity = float(
                    np.dot(
                        self.advance_ratio_weights,
                        condition_acoustic_intensity,
                    )
                )
                stress_margin, stress_condition = self._stress_constraint(
                    [result[3] for result in condition_results]
                )
                max_stress = condition_results[stress_condition][3]
                von_mises_stress = condition_results[stress_condition][4]
                values = np.array(
                    [aerodynamic_efficiency, acoustic_intensity, thrust, max_stress],
                    dtype=float,
                )
                if not np.all(np.isfinite(values)):
                    raise ValueError(f"Non-finite evaluation results: {values}.")

                output = [
                    aerodynamic_efficiency,
                    -acoustic_intensity,
                    float(np.max(thrust_margins)),
                    stress_margin,
                ]
                outputs.append(output)
            except Exception as e:
                print(f"Error processing blade {idx}: {e}")
                error_message = str(e)
                aerodynamic_efficiency = 0.0
                # Keep the optimization penalty finite while reporting the
                # unavailable physical metric as NaN to callbacks/plots.
                acoustic_intensity = np.nan
                thrust = None
                max_stress = None
                output = [0.0, -1e6, 1.0, 10.0]
                outputs.append(output)

            evaluation_number = (
                None if evaluation_start is None else evaluation_start + idx
            )
            self._notify_candidate(
                CandidateEvaluation(
                    geometry=blade_dict,
                    rpm=float(rpm),
                    tip_radius=float(tip_radius),
                    figure_of_merit=float(aerodynamic_efficiency),
                    acoustic_intensity=float(acoustic_intensity),
                    thrust=None if thrust is None else float(thrust),
                    max_stress=(None if max_stress is None else float(max_stress)),
                    von_mises_stress=von_mises_stress,
                    feasible=(
                        error_message is None and output[2] <= 0.0 and output[3] <= 0.0
                    ),
                    violates_thrust=(error_message is None and output[2] > 0.0),
                    violates_stress=(error_message is None and output[3] > 0.0),
                    error=error_message,
                    run_index=run_index,
                    generation=generation,
                    evaluation_number=evaluation_number,
                    batch_index=idx + 1,
                    batch_size=batch_size,
                    objectives_are_relative=self.objectives_are_relative,
                )
            )
        self.last_design_rpms = selected_rpms
        self.last_condition_rpms = condition_rpms
        return torch.tensor(outputs, dtype=torch.float64, device=self.device)

    def _evaluate_population(
        self,
        x: torch.Tensor,
        *,
        run_index: int | None,
        generation: int | None,
        evaluation_start: int | None,
    ) -> torch.Tensor:
        """Evaluate a Pymoo population with staged BEMT and acoustic batches."""
        evaluation_stage_start = time.perf_counter()
        shape_parameters, rpms, tip_radii = self.decode_design_variables(x)
        work = [
            _CandidateWork(
                shape=np.asarray(shape),
                nominal_rpm=float(rpm),
                tip_radius=float(tip_radius),
                geometry={
                    "hub_radius": self._hub_radius_for_tip(float(tip_radius)),
                    "tip_radius": float(tip_radius),
                    "design_rpm": float(rpm),
                },
            )
            for shape, rpm, tip_radius in zip(
                shape_parameters, rpms, tip_radii, strict=True
            )
        ]

        for candidate in work:
            try:
                candidate.geometry = self._generate_blade_dict(
                    candidate.shape,
                    candidate.nominal_rpm,
                    candidate.tip_radius,
                )
                candidate.tip_radius = float(candidate.geometry["tip_radius"])
                simulation = Simulation(
                    revolutions=self.simulation.revolutions,
                    timesteps_per_revolution=(self.simulation.timesteps_per_revolution),
                    device=self.simulation.device,
                )
                candidate.propeller = Propeller(
                    geometry=candidate.geometry,
                    environment=self.environment,
                    simulation=simulation,
                )
            except Exception as error:
                candidate.error = str(error)

        ready = [candidate for candidate in work if candidate.error is None]
        stage_label = "population" if generation is None else f"generation {generation}"
        bemt_stage_start = time.perf_counter()
        _report_bemt_progress(
            label=stage_label,
            completed=0,
            total=len(ready),
            errors=0,
            thrust_failures=0,
            elapsed=0.0,
        )

        def solve_bemt(candidate: _CandidateWork, selected=None) -> None:
            if candidate.propeller is None:
                return
            try:
                if selected is None:
                    rpm, bemts, performances = self._select_rpm_for_thrust(
                        candidate.propeller
                    )
                else:
                    rpm = selected["rpm"]
                    ratios = (
                        [None] if self.advance_ratios is None else self.advance_ratios
                    )
                    cache = BEMTAerodynamicCache(self.neuralfoil_device)
                    try:
                        bemts = [
                            BEMT(
                                propeller=candidate.propeller,
                                rpm=float(point_rpm),
                                **(
                                    {"v_inf": self.v_inf}
                                    if ratio is None
                                    else {"J": float(ratio)}
                                ),
                                polar_workers=self.bemt_polar_workers,
                                aerodynamic_cache=cache,
                            )
                            for ratio, point_rpm in zip(
                                ratios, selected["condition_rpms"]
                            )
                        ]
                        performances = [bemt.performance_for() for bemt in bemts]
                    finally:
                        cache.clear_tables()
                candidate.rpm = rpm
                candidate.bemts = bemts
                candidate.performances = performances
                candidate.geometry["design_rpm"] = float(rpm)
                candidate.geometry["condition_rpms"] = self._condition_rpms(bemts)
                thrusts = np.asarray(
                    [float(performance.thrust) for performance in performances]
                )
                candidate.thrust_margins = (self.min_thrust - thrusts) / self.min_thrust
                critical = int(np.argmax(candidate.thrust_margins))
                candidate.thrust = float(thrusts[critical])
                if candidate.thrust_margins[critical] > 0.0:
                    candidate.thrust_failure = True
                    raise ValueError(
                        f"Maximum evaluated RPM ({rpm:.0f}) misses the thrust "
                        f"baseline at condition {critical + 1}: "
                        f"{candidate.thrust:.4f} N < "
                        f"{self.min_thrust[critical]:.4f} N; skipping "
                        "acoustics and stress."
                    )
                candidate.condition_results = []
            except Exception as error:
                candidate.error = str(error)

        if self.bemt_workers == 1:
            for completed, candidate in enumerate(ready, start=1):
                solve_bemt(candidate)
                _report_bemt_progress(
                    label=stage_label,
                    completed=completed,
                    total=len(ready),
                    errors=sum(
                        item.error is not None and not item.thrust_failure
                        for item in ready[:completed]
                    ),
                    thrust_failures=sum(
                        item.thrust_failure for item in ready[:completed]
                    ),
                    elapsed=time.perf_counter() - bemt_stage_start,
                )
        else:
            from ...Analyze._neuralfoil_service import NeuralFoilService, connect_worker

            shared_cuda = self.neuralfoil_device.startswith("cuda")
            with (
                NeuralFoilService() if shared_cuda else nullcontext() as service,
                ProcessPoolExecutor(
                    max_workers=self.bemt_workers,
                    mp_context=mp.get_context("spawn"),
                    initializer=connect_worker if shared_cuda else None,
                    initargs=(service.address, service.authkey) if shared_cuda else (),
                ) as executor,
            ):
                futures = {
                    executor.submit(
                        _bemt_worker,
                        (index, self._make_worker_config(candidate.geometry)),
                    ): candidate
                    for index, candidate in enumerate(ready)
                }
                for completed, future in enumerate(as_completed(futures), start=1):
                    candidate = futures[future]
                    result = future.result()
                    if result["error"] is not None:
                        candidate.error = result["error"]
                    elif np.any(result["thrust_margins"] > 0.0):
                        candidate.thrust_failure = True
                        candidate.error = "Maximum evaluated RPM misses the thrust baseline; skipping acoustics and stress."
                    else:
                        solve_bemt(candidate, result)
                    _report_bemt_progress(
                        label=stage_label,
                        completed=completed,
                        total=len(ready),
                        errors=sum(
                            item.error is not None and not item.thrust_failure
                            for item in ready
                        ),
                        thrust_failures=sum(item.thrust_failure for item in ready),
                        elapsed=time.perf_counter() - bemt_stage_start,
                    )

        for candidate in work:
            if candidate.error is None and candidate.bemts is not None:
                self._register_stress_conditions(candidate.propeller, candidate.bemts)

        condition_ratios = (
            np.zeros(1, dtype=float)
            if self.advance_ratios is None
            else self.advance_ratios
        )
        for condition_index, advance_ratio in enumerate(condition_ratios):
            condition_candidates = [
                candidate
                for candidate in work
                if candidate.error is None
                and candidate.propeller is not None
                and candidate.bemts is not None
                and candidate.performances is not None
            ]
            for start in range(0, len(condition_candidates), self.acoustic_batch_size):
                batch = condition_candidates[start : start + self.acoustic_batch_size]
                self._evaluate_acoustic_batch(
                    batch,
                    condition_index=condition_index,
                    advance_ratio=float(advance_ratio),
                )

        _report_bemt_progress(
            label=stage_label,
            completed=0,
            total=len(work),
            errors=0,
            thrust_failures=0,
            rejected=0,
            elapsed=time.perf_counter() - evaluation_stage_start,
            stage="Evaluation",
        )
        for completed, candidate in enumerate(work, start=1):
            if candidate.error is None:
                try:
                    self._finalize_population_candidate(candidate)
                except Exception as error:
                    candidate.error = str(error)
            if candidate.error is not None:
                candidate.output = [0.0, -1e6, 1.0, 10.0]
            _report_bemt_progress(
                label=stage_label,
                completed=completed,
                total=len(work),
                errors=0,
                thrust_failures=0,
                rejected=sum(
                    item.error is not None
                    or item.output[2] > 0.0
                    or item.output[3] > 0.0
                    for item in work[:completed]
                ),
                elapsed=time.perf_counter() - evaluation_stage_start,
                stage="Evaluation",
            )

        for candidate in work:
            if candidate.propeller is not None:
                self._clear_stress_conditions(candidate.propeller)

        for index, candidate in enumerate(work):
            self._report_population_candidate(
                candidate,
                index=index,
                batch_size=len(work),
                run_index=run_index,
                generation=generation,
                evaluation_start=evaluation_start,
            )
        self.last_condition_rpms = np.asarray(
            [
                candidate.geometry.get(
                    "condition_rpms", np.full(len(self.min_thrust), np.nan)
                )
                for candidate in work
            ],
            dtype=float,
        )
        self.last_design_rpms = np.asarray(
            [
                np.nan if candidate.rpm is None else float(candidate.rpm)
                for candidate in work
            ],
            dtype=float,
        )
        return torch.tensor(
            [candidate.output for candidate in work],
            dtype=torch.float64,
            device=self.device,
        )

    def _evaluate_acoustic_batch(
        self,
        candidates: list[_CandidateWork],
        *,
        condition_index: int,
        advance_ratio: float,
    ) -> None:
        """Vectorize F1A and BPM for one population chunk and condition."""
        if not candidates:
            return
        if self.tbl_noise_model != "bpm" or len(candidates) == 1:
            for candidate in candidates:
                try:
                    result = self._evaluate_operating_point(
                        candidate.propeller,
                        candidate.bemts[condition_index],
                        candidate.performances[condition_index],
                        advance_ratio=advance_ratio,
                    )
                    candidate.condition_results.append(result)
                except Exception as error:
                    candidate.error = str(error)
            return

        try:
            initial_result_counts = [
                len(candidate.condition_results) for candidate in candidates
            ]
            f1a_models = [
                F1A(candidate.propeller, candidate.bemts[condition_index])
                for candidate in candidates
            ]
            bpm_models = [
                BPM(
                    candidate.propeller,
                    candidate.bemts[condition_index],
                    kinematics=f1a.kinematics,
                    turbulence_length_scale=self.bpm_turbulence_length_scale,
                    turbulence_intensity=self.bpm_turbulence_intensity,
                )
                for candidate, f1a in zip(candidates, f1a_models, strict=True)
            ]
            acoustic_observer_batch_size = (
                max(1, len(self.r_observers) // len(candidates))
                if self.observer_batch_size is None
                else max(1, int(self.observer_batch_size) // len(candidates))
            )
            _f1a_ospl, f1a_oaspl = run_f1a_batch(
                f1a_models,
                self.r_observers,
                observer_batch_size=acoustic_observer_batch_size,
            )
            _bpm_ospl, bpm_oaspl = run_bpm_batch(
                bpm_models,
                self.r_observers,
                observer_batch_size=acoustic_observer_batch_size,
            )
            for index, candidate in enumerate(candidates):
                acoustic_intensity, acoustic_area = self._acoustic_metrics_from_levels(
                    f1a_oaspl[index],
                    bpm_oaspl[index],
                )
                stress_result = self._stress_result_for(
                    candidate.propeller, candidate.bemts[condition_index]
                )
                von_mises = np.asarray(stress_result.von_mises_stress, dtype=float)
                candidate.condition_results.append(
                    (
                        _aerodynamic_efficiency(
                            candidate.performances[condition_index], advance_ratio
                        ),
                        acoustic_intensity,
                        acoustic_area,
                        float(np.nanmax(von_mises) / 1e6),
                        self._stress_preview(candidate.propeller, stress_result),
                    )
                )
        except Exception:
            # Preserve per-candidate error isolation if a population cannot be
            # stacked (for example, because its valid section mask differs).
            for candidate, result_count in zip(
                candidates, initial_result_counts, strict=True
            ):
                del candidate.condition_results[result_count:]
                try:
                    result = self._evaluate_operating_point(
                        candidate.propeller,
                        candidate.bemts[condition_index],
                        candidate.performances[condition_index],
                        advance_ratio=advance_ratio,
                    )
                    candidate.condition_results.append(result)
                except Exception as error:
                    candidate.error = str(error)

    def _acoustic_metrics_from_levels(
        self,
        f1a_oaspl: torch.Tensor,
        broadband_oaspl: torch.Tensor,
    ) -> tuple[float, float | None]:
        """Return hemisphere intensity and, when enabled, contour area."""
        a_weighted_mean_square_pressure = float(self.environment.p_ref) ** 2 * (
            torch.pow(10.0, f1a_oaspl / 10.0) + torch.pow(10.0, broadband_oaspl / 10.0)
        )
        acoustic_intensity = get_downward_hemisphere_acoustic_intensity(
            a_weighted_mean_square_pressure[: self.n_downward_hemisphere_observers]
            .detach()
            .cpu()
            .numpy(),
            radius=self.sphere_radius,
            density=self.environment.rho,
            speed_of_sound=self.environment.a_inf,
            weights=self.hemisphere_weights,
        )
        if not self.calculate_contour_area:
            return float(acoustic_intensity), None
        total_oaspl = 10.0 * torch.log10(
            (
                torch.pow(10.0, f1a_oaspl / 10.0)
                + torch.pow(10.0, broadband_oaspl / 10.0)
            ).clamp_min(torch.finfo(f1a_oaspl.dtype).tiny)
        )
        grid = (
            total_oaspl[self.n_downward_hemisphere_observers :]
            .detach()
            .cpu()
            .numpy()
            .reshape(self.n_observers_per_side, self.n_observers_per_side)
        )
        mirrored = np.vstack((grid[::-1, :], grid[1:, :]))
        area = get_oaspl_contour_area(
            mirrored,
            self.contour_level,
            self.size,
            self.downwards_surface_weight,
        )
        return float(acoustic_intensity), float(area)

    def _finalize_population_candidate(self, candidate: _CandidateWork) -> None:
        results = candidate.condition_results
        if results is None or len(results) != self.min_thrust.size:
            raise RuntimeError("Not every operating condition was evaluated.")
        efficiency = np.asarray([result[0] for result in results], dtype=float)
        intensity = np.asarray([result[1] for result in results], dtype=float)
        if self.objectives_are_relative:
            efficiency /= self.reference_aerodynamic_efficiency
            intensity /= self.reference_acoustic_intensity
        weighted_efficiency = float(np.dot(self.advance_ratio_weights, efficiency))
        weighted_intensity = float(np.dot(self.advance_ratio_weights, intensity))
        stress_margin, stress_condition = self._stress_constraint(
            [result[3] for result in results]
        )
        max_stress = float(results[stress_condition][3])
        values = np.asarray(
            [weighted_efficiency, weighted_intensity, candidate.thrust, max_stress]
        )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite evaluation results: {values}.")
        candidate.output = [
            weighted_efficiency,
            -weighted_intensity,
            float(np.max(candidate.thrust_margins)),
            stress_margin,
        ]

    def _report_population_candidate(
        self,
        candidate: _CandidateWork,
        *,
        index: int,
        batch_size: int,
        run_index: int | None,
        generation: int | None,
        evaluation_start: int | None,
    ) -> None:
        if candidate.error is not None:
            print(f"Error processing blade {index}: {candidate.error}")
        results = candidate.condition_results or []
        max_stress = None
        von_mises = None
        # A candidate can fail after one or more operating points have already
        # been evaluated.  Those partial results cannot be compared with the
        # per-condition stress references, so report stress only when the full
        # condition vector is available.
        if len(results) == self.min_thrust.size:
            _, stress_condition = self._stress_constraint(
                [result[3] for result in results]
            )
            max_stress = float(results[stress_condition][3])
            von_mises = results[stress_condition][4]
        output = candidate.output
        efficiency = 0.0 if candidate.error is not None else float(output[0])
        intensity = np.nan if candidate.error is not None else float(-output[1])
        self._notify_candidate(
            CandidateEvaluation(
                geometry=candidate.geometry,
                rpm=float(candidate.rpm or candidate.nominal_rpm),
                tip_radius=candidate.tip_radius,
                figure_of_merit=efficiency,
                acoustic_intensity=intensity,
                thrust=candidate.thrust,
                max_stress=max_stress,
                von_mises_stress=von_mises,
                feasible=(
                    candidate.error is None and output[2] <= 0.0 and output[3] <= 0.0
                ),
                violates_thrust=candidate.error is None and output[2] > 0.0,
                violates_stress=candidate.error is None and output[3] > 0.0,
                error=candidate.error,
                run_index=run_index,
                generation=generation,
                evaluation_number=(
                    None if evaluation_start is None else evaluation_start + index
                ),
                batch_index=index + 1,
                batch_size=batch_size,
                objectives_are_relative=self.objectives_are_relative,
            )
        )

    def _stress_constraint(self, stresses: Sequence[float]) -> tuple[float, int]:
        """Return the worst normalized stress margin and its condition index."""
        stress_values = np.asarray(stresses, dtype=float)
        if stress_values.shape != self.min_thrust.shape:
            raise ValueError("Stress values must match the operating conditions.")
        if self.reference_max_stress is not None:
            margins = stress_values / self.reference_max_stress - 1.0
        else:
            if self.material_strength is None:
                raise RuntimeError("No stress constraint reference is configured.")
            margins = stress_values / self.material_strength - 1.0
        critical_condition = int(np.argmax(margins))
        return float(margins[critical_condition]), critical_condition

    def _register_stress_conditions(
        self, propeller: Propeller, bemts: Sequence[BEMT]
    ) -> None:
        """Register one geometry's cases without calculating unused stresses."""
        batches = getattr(self, "_condition_stress_batches", None)
        if batches is None:
            batches = self._condition_stress_batches = {}
        batches[id(propeller)] = _StressConditionBatch(propeller, tuple(bemts))

    def _clear_stress_conditions(self, propeller: Propeller) -> None:
        getattr(self, "_condition_stress_batches", {}).pop(id(propeller), None)

    def _stress_result_for(self, propeller: Propeller, bemt: BEMT):
        """Prepare geometry once and reuse per-condition stress in all paths."""
        batch = getattr(self, "_condition_stress_batches", {}).get(id(propeller))
        if batch is not None and batch.propeller is propeller:
            for index, source in enumerate(batch.bemts):
                if source is bemt:
                    if batch.results is None:
                        calculator = BladeStressCalculator(propeller)
                        batch.results = self._compute_stress_batch(
                            calculator, batch.bemts
                        )
                    return batch.results[index]
        return self._compute_stress_batch(BladeStressCalculator(propeller), [bemt])[0]

    def _compute_stress_batch(self, calculator, bemts):
        if self.stress_model == "beam":
            return calculator.compute_full_stress_batch(self.material_density, bemts)
        # A CPU simulation must not silently initialize CUDA for stress recovery.
        # This also prevents independent dataset workers from each creating a
        # GPU context when their simulation is explicitly configured for CPU.
        simulation = getattr(self, "simulation", None)
        options = {"recover_displacement": False}
        from ...Analyze._stress_service import shared_stress_device

        if shared_stress_device() is not None:
            options["recovery_device"] = shared_stress_device()
        elif simulation is not None and torch.device(simulation.device).type == "cpu":
            options["recovery_device"] = "cpu"
        return calculator.compute_enriched_stress_batch(
            self.material_density,
            bemts,
            self.youngs_modulus,
            self.poisson_ratio,
            **options,
        )

    @staticmethod
    def _stress_preview(propeller, result):
        """Map unaveraged enriched traces onto the native preview section grid.

        At shared knots use the larger trace at each contour vertex. The
        constraint itself always uses every original unaveraged stress sample.
        """
        values = np.asarray(result.von_mises_stress, dtype=float)
        if values.ndim == 2:
            return values
        npoints = np.asarray(propeller.geometry["airfoils"]).shape[1]
        contours = values.reshape(-1, npoints)
        radii = np.asarray(result.points).reshape(-1, npoints, 3)[:, 0, 1]
        return np.stack(
            [
                contours[np.isclose(radii, radius, rtol=1e-9, atol=1e-12)].max(axis=0)
                for radius in propeller.geometry["r"]
            ]
        )

    def _evaluate_operating_point(
        self,
        propeller: Propeller,
        bemt: BEMT,
        performance: Any,
        *,
        advance_ratio: float,
    ) -> tuple[float, float, float | None, float, np.ndarray]:
        """Evaluate objectives and stress for one scalar operating point."""
        acoustic_intensity, acoustic_area = self._evaluate_acoustic_operating_point(
            propeller, bemt
        )
        stress_result = self._stress_result_for(propeller, bemt)
        von_mises_stress = np.asarray(stress_result.von_mises_stress, dtype=float)
        max_stress = float(np.nanmax(von_mises_stress) / 1e6)
        return (
            _aerodynamic_efficiency(performance, advance_ratio),
            float(acoustic_intensity),
            None if acoustic_area is None else float(acoustic_area),
            max_stress,
            self._stress_preview(propeller, stress_result),
        )

    def _evaluate_acoustic_operating_point(
        self,
        propeller: Propeller,
        bemt: BEMT,
    ) -> tuple[float, float | None]:
        """Evaluate acoustic metrics independently of aerodynamic/stress feasibility."""
        f1a = F1A(propeller=propeller, bemt=bemt)
        f1a.run(
            observers=self.r_observers,
            observer_duration=propeller.simulation.observer_duration,
            n_observer_times=propeller.simulation.n_timesteps,
            observer_batch_size=self.observer_batch_size,
        )
        tbl_noise = self._build_tbl_noise_model(propeller, bemt, f1a)
        tbl_noise.run(
            observers=self.r_observers,
            observer_duration=propeller.simulation.observer_duration,
            n_observer_times=propeller.simulation.n_timesteps,
            observer_batch_size=self.observer_batch_size,
        )

        # F1A and TBL noise are incoherent, so their A-weighted mean-square
        # pressures add. This also calibrates the reference blade's objective.
        total_a_weighted_mean_square_pressure = float(
            self.environment.p_ref
        ) ** 2 * torch.sum(
            torch.pow(
                10.0,
                torch.stack((f1a.oaspl, tbl_noise.oaspl)) / 10.0,
            ),
            dim=0,
        )
        acoustic_intensity = get_downward_hemisphere_acoustic_intensity(
            total_a_weighted_mean_square_pressure[
                : self.n_downward_hemisphere_observers
            ]
            .detach()
            .cpu()
            .numpy(),
            radius=self.sphere_radius,
            density=self.environment.rho,
            speed_of_sound=self.environment.a_inf,
            weights=self.hemisphere_weights,
        )
        acoustic_area = None
        if self.calculate_contour_area:
            total_oaspl = 10.0 * torch.log10(
                torch.sum(
                    torch.pow(
                        10.0,
                        torch.stack((f1a.oaspl, tbl_noise.oaspl)) / 10.0,
                    ),
                    dim=0,
                ).clamp_min(torch.finfo(f1a.oaspl.dtype).tiny)
            )
            acoustic_area_grid = (
                total_oaspl[self.n_downward_hemisphere_observers :]
                .detach()
                .cpu()
                .numpy()
                .reshape(self.n_observers_per_side, self.n_observers_per_side)
            )
            mirrored_oaspl = np.vstack(
                (acoustic_area_grid[::-1, :], acoustic_area_grid[1:, :])
            )
            acoustic_area = get_oaspl_contour_area(
                mirrored_oaspl,
                self.contour_level,
                self.size,
                self.downwards_surface_weight,
            )
        return float(acoustic_intensity), acoustic_area

    def _build_tbl_noise_model(
        self,
        propeller: Propeller,
        bemt: BEMT,
        f1a: F1A,
    ) -> Amiet | BPM:
        """Build the configured TBL solver at the selected operating point."""
        common = {
            "propeller": propeller,
            "bemt": bemt,
            "kinematics": f1a.kinematics,
        }
        if self.tbl_noise_model == "bpm":
            return BPM(
                **common,
                turbulence_length_scale=self.bpm_turbulence_length_scale,
                turbulence_intensity=self.bpm_turbulence_intensity,
            )
        return Amiet(**common)

    def _make_worker_config(self, geometry):
        return _BemtWorkerConfig(
            geometry=geometry,
            environment_state=asdict(self.environment),
            sim_revolutions=self.simulation.revolutions,
            sim_timesteps=self.simulation.timesteps_per_revolution,
            rpm=self.rpm,
            rpm_bounds=self.rpm_bounds,
            rpm_search_mode=self.rpm_search_mode,
            rpm_search_tolerance=self.rpm_search_tolerance,
            rpm_search_max_iterations=self.rpm_search_max_iterations,
            advance_ratios=self.advance_ratios,
            v_inf=self.v_inf,
            min_thrust=self.min_thrust,
            bemt_polar_workers=self.bemt_polar_workers,
            neuralfoil_device=self.neuralfoil_device,
        )

    def _select_rpm_for_thrust(
        self,
        propeller: Propeller,
    ) -> tuple[float, list[BEMT], list[Any]]:
        """Search one candidate with shared fits/polars, releasing trial tables."""
        cache = BEMTAerodynamicCache(getattr(self, "neuralfoil_device", "cpu"))
        try:
            return self._select_rpm_for_thrust_cached(propeller, cache)
        finally:
            cache.clear_tables()

    def _select_rpm_for_thrust_cached(
        self,
        propeller: Propeller,
        aerodynamic_cache: BEMTAerodynamicCache,
    ) -> tuple[float, list[BEMT], list[Any]]:
        """Select thrust-feasible RPMs using the configured search mode.

        Return the maximum selected RPM as a legacy summary, plus one BEMT
        and performance per condition in advance-ratio order. Each BEMT carries
        its own selected RPM for downstream acoustics and stress calculations.
        An infeasible condition stays at the upper bound for caller rejection.
        """
        if self.rpm_search_mode == "shared":
            return self._select_shared_rpm_for_thrust(propeller, aerodynamic_cache)
        ratios = [None] if self.advance_ratios is None else self.advance_ratios
        selected = []
        for index, ratio in enumerate(ratios):
            feasible_solution = None

            def evaluate(rpm: float, *, full: bool = False) -> tuple[BEMT, Any]:
                nonlocal feasible_solution
                condition = (
                    {"v_inf": self.v_inf} if ratio is None else {"J": float(ratio)}
                )
                bemt = BEMT(
                    propeller=propeller,
                    rpm=float(rpm),
                    **condition,
                    calculate_boundary_layer=full,
                    polar_workers=self.bemt_polar_workers,
                    aerodynamic_cache=aerodynamic_cache,
                    _load_solution=feasible_solution if full else None,
                )
                performance = bemt.performance_for()
                if not full and float(performance.thrust) >= self.min_thrust[index]:
                    feasible_solution = bemt
                return bemt, performance

            if self.rpm_bounds is None:
                selected.append((self.rpm, *evaluate(self.rpm, full=True)))
                continue

            target = self.min_thrust[index]
            lower, upper = float(self.rpm_bounds[0]), float(self.rpm_bounds[1])
            geom = getattr(propeller, "geometry", None)
            nominal = float(
                self.rpm if geom is None else geom.get("design_rpm", self.rpm)
            )

            def margin(rpm):
                _, performance = evaluate(rpm)
                return float(performance.thrust) / target - 1.0

            if lower < nominal < upper:
                nom_m = margin(nominal)
                if nom_m >= 0.0:
                    upper, upper_m = nominal, nom_m
                    pred_lower = max(lower, nominal / np.sqrt(max(1.0 + nom_m, 1e-4)))
                    pred_m = margin(pred_lower) if pred_lower > lower else margin(lower)
                    if pred_m >= 0.0:
                        upper, upper_m = (
                            (pred_lower, pred_m)
                            if pred_lower > lower
                            else (lower, pred_m)
                        )
                        lower_m = margin(lower) if upper > lower else pred_m
                        if lower_m >= 0.0:
                            selected.append((lower, *evaluate(lower, full=True)))
                            continue
                        upper = self._refine_rpm_bracket(
                            lower, upper, lower_m, upper_m, margin
                        )
                    else:
                        lower, lower_m = pred_lower, pred_m
                        upper = self._refine_rpm_bracket(
                            lower, upper, lower_m, upper_m, margin
                        )
                    selected.append((upper, *evaluate(upper, full=True)))
                    continue
                else:
                    lower, lower_m = nominal, nom_m
                    pred_upper = min(upper, nominal / np.sqrt(max(1.0 + nom_m, 1e-4)))
                    pred_m = margin(pred_upper) if pred_upper < upper else margin(upper)
                    if pred_m >= 0.0:
                        upper, upper_m = (
                            (pred_upper, pred_m)
                            if pred_upper < upper
                            else (upper, pred_m)
                        )
                        upper = self._refine_rpm_bracket(
                            lower, upper, lower_m, upper_m, margin
                        )
                        selected.append((upper, *evaluate(upper, full=True)))
                        continue
                    else:
                        lower, lower_m = pred_upper, pred_m
                        upper_m = margin(upper) if upper > lower else pred_m
                        if not upper_m >= 0.0:
                            bemt_up, perf_up = evaluate(upper)
                            selected.append((upper, bemt_up, perf_up))
                            continue
                        upper = self._refine_rpm_bracket(
                            lower, upper, lower_m, upper_m, margin
                        )
                        selected.append((upper, *evaluate(upper, full=True)))
                        continue

            _, performance = evaluate(lower)
            lower_margin = float(performance.thrust) / target - 1.0
            if float(performance.thrust) >= target:
                selected.append((lower, *evaluate(lower, full=True)))
                continue

            bemt, performance = evaluate(upper)
            if not float(performance.thrust) >= target:
                selected.append((upper, bemt, performance))
                continue

            upper = self._refine_rpm_bracket(
                lower,
                upper,
                lower_margin,
                float(performance.thrust) / target - 1.0,
                margin,
            )
            selected.append((upper, *evaluate(upper, full=True)))

        return (
            max(item[0] for item in selected),
            [item[1] for item in selected],
            [item[2] for item in selected],
        )

    def _refine_rpm_bracket(self, lower, upper, lower_margin, upper_margin, evaluate):
        """Refine an infeasible/feasible bracket, returning its feasible endpoint.

        Thrust is approximately quadratic in RPM at fixed advance ratio. Use
        interpolation in RPM squared, with periodic bisection for irregular
        polars and near-endpoint probes to close the bracket to RPM tolerance.
        No thrust-residual stopping criterion replaces the configured RPM bound.
        """
        tolerance = self.rpm_search_tolerance
        for iteration in range(self.rpm_search_max_iterations):
            if upper - lower <= tolerance:
                break
            candidate = 0.5 * (lower + upper)
            if (
                iteration % 4 != 3
                and np.isfinite(lower_margin)
                and np.isfinite(upper_margin)
                and upper_margin > lower_margin
            ):
                fraction = -lower_margin / (upper_margin - lower_margin)
                estimate = np.sqrt(lower**2 + fraction * (upper**2 - lower**2))
                if np.isfinite(estimate) and lower <= estimate <= upper:
                    if upper - estimate < tolerance:
                        candidate = upper - 0.99 * tolerance
                    elif estimate - lower < tolerance:
                        candidate = lower + 0.99 * tolerance
                    else:
                        candidate = float(estimate)
            margin = evaluate(candidate)
            if np.isfinite(margin) and margin >= 0.0:
                upper, upper_margin = candidate, margin
            else:
                lower, lower_margin = candidate, margin
        return float(upper)

    def _select_shared_rpm_for_thrust(
        self,
        propeller: Propeller,
        aerodynamic_cache: BEMTAerodynamicCache,
    ) -> tuple[float, list[BEMT], list[Any]]:
        """Find one RPM satisfying all conditions, batching thrust-only solves."""
        feasible_solution = None
        last_solution = None

        def evaluate_thrust(rpm: float) -> list[Any]:
            nonlocal feasible_solution, last_solution
            condition = (
                {"v_inf": self.v_inf}
                if self.advance_ratios is None
                else {"J": self.advance_ratios}
            )
            bemt = BEMT(
                propeller=propeller,
                rpm=float(rpm),
                **condition,
                calculate_boundary_layer=False,
                polar_workers=self.bemt_polar_workers,
                aerodynamic_cache=aerodynamic_cache,
            )
            performances = [
                bemt.performance_for(float(point_rpm), float(speed))
                for point_rpm, speed in bemt.operating_points
            ]
            last_solution = bemt
            if np.all(np.asarray([p.thrust for p in performances]) >= self.min_thrust):
                feasible_solution = bemt
            return performances

        def margin(rpm):
            thrusts = np.asarray([float(p.thrust) for p in evaluate_thrust(rpm)])
            return float(np.min(thrusts / self.min_thrust - 1.0))

        full = True
        rpm = self.rpm
        if self.rpm_bounds is not None:
            lower, upper = float(self.rpm_bounds[0]), float(self.rpm_bounds[1])
            geom = getattr(propeller, "geometry", None)
            nominal = float(
                self.rpm if geom is None else geom.get("design_rpm", self.rpm)
            )
            if lower < nominal < upper:
                nom_margin = margin(nominal)
                if nom_margin >= 0.0:
                    upper, upper_margin = nominal, nom_margin
                    pred_lower = max(
                        lower, nominal / np.sqrt(max(1.0 + nom_margin, 1e-4))
                    )
                    pred_m = margin(pred_lower) if pred_lower > lower else margin(lower)
                    if pred_m >= 0.0:
                        upper, upper_margin = (
                            (pred_lower, pred_m)
                            if pred_lower > lower
                            else (lower, pred_m)
                        )
                        lower_m = margin(lower) if upper > lower else pred_m
                        if lower_m >= 0.0:
                            rpm = lower
                        else:
                            rpm = self._refine_rpm_bracket(
                                lower, upper, lower_m, upper_margin, margin
                            )
                    else:
                        lower, lower_margin = pred_lower, pred_m
                        rpm = self._refine_rpm_bracket(
                            lower, upper, lower_margin, upper_margin, margin
                        )
                else:
                    lower, lower_margin = nominal, nom_margin
                    pred_upper = min(
                        upper, nominal / np.sqrt(max(1.0 + nom_margin, 1e-4))
                    )
                    pred_m = margin(pred_upper) if pred_upper < upper else margin(upper)
                    if pred_m >= 0.0:
                        upper, upper_margin = (
                            (pred_upper, pred_m)
                            if pred_upper < upper
                            else (upper, pred_m)
                        )
                        rpm = self._refine_rpm_bracket(
                            lower, upper, lower_margin, upper_margin, margin
                        )
                    else:
                        lower, lower_margin = pred_upper, pred_m
                        upper_m = margin(upper) if upper > lower else pred_m
                        if not upper_m >= 0.0:
                            rpm = upper
                            full = False
                        else:
                            rpm = self._refine_rpm_bracket(
                                lower, upper, lower_margin, upper_m, margin
                            )
            else:
                lower_margin = margin(lower)
                if lower_margin >= 0.0:
                    rpm = lower
                else:
                    upper_margin = margin(upper)
                    if not upper_margin >= 0.0:
                        rpm = upper
                        full = False
                    else:
                        rpm = self._refine_rpm_bracket(
                            lower,
                            upper,
                            lower_margin,
                            upper_margin,
                            margin,
                        )

        ratios = [None] if self.advance_ratios is None else self.advance_ratios
        bemts = []
        for ratio in ratios:
            condition = {"v_inf": self.v_inf} if ratio is None else {"J": float(ratio)}
            bemts.append(
                BEMT(
                    propeller=propeller,
                    rpm=float(rpm),
                    **condition,
                    calculate_boundary_layer=full,
                    polar_workers=self.bemt_polar_workers,
                    aerodynamic_cache=aerodynamic_cache,
                    _load_solution=feasible_solution if full else last_solution,
                )
            )
        return rpm, bemts, [bemt.performance_for() for bemt in bemts]

    @staticmethod
    def _condition_rpms(bemts: Sequence[BEMT]) -> np.ndarray:
        """Read the selected RPMs in condition order."""
        return np.asarray([bemt.operating_points[0][0] for bemt in bemts], dtype=float)

    def _generate_blade_dict(
        self,
        shape_parameters: np.ndarray,
        rpm: float,
        tip_radius: float,
    ) -> dict[str, Any]:
        offset_bounds = sweep_rake.parameter_bounds(self.parametrization_kwargs)
        if not len(offset_bounds):
            return self._generate_base_blade_dict(shape_parameters, rpm, tip_radius)
        values = np.asarray(shape_parameters, dtype=float)
        if values.ndim != 1 or values.size != self.shape_dim:
            raise ValueError(f"Expected {self.shape_dim} shape parameters.")
        blade = self._generate_base_blade_dict(values[:-10], rpm, tip_radius)
        return sweep_rake.apply(blade, values[-10:])

    def _generate_base_blade_dict(
        self,
        shape_parameters: np.ndarray,
        rpm: float,
        tip_radius: float,
    ) -> dict[str, Any]:
        if self.parametrization == "ffd":
            blade = self.ffd.deform(
                shape_parameters,
                tip_radius=None if self.ffd.allow_radial_movement else tip_radius,
                n_blades=self.n_blades,
            )
            blade["design_rpm"] = float(rpm)
            blade["metadata"]["reference_blade_path"] = str(
                self.parametrization_kwargs.get(
                    "reference_blade_path", self.reference_blade_path
                )
            )
            return blade
        hub_radius = self._hub_radius_for_tip(tip_radius)
        shape_parameters = np.asarray(shape_parameters, dtype=float)
        thickness_parameters = None
        if thickness_enabled(self.parametrization_kwargs):
            thickness_parameters = shape_parameters[-5:].copy()
            shape_parameters = shape_parameters[:-5]
        if self.parametrization == "area_spline":
            blade_dict = self._generate_area_spline_blade_dict(
                shape_parameters,
                hub_radius=hub_radius,
                tip_radius=tip_radius,
            )
        elif self.parametrization in {"apc_bezier", "apc_continuous"}:
            blade_dict = self._generate_apc_blade_dict(
                shape_parameters,
                hub_radius=hub_radius,
                tip_radius=tip_radius,
            )
        else:
            generated = generate_blade_dict(
                x=shape_parameters,
                parametrization=self.parametrization,
                gan=self.gan,
                r_hub=hub_radius,
                r_tip=tip_radius,
                n_sections=self.n_sections,
                n_blades=self.n_blades,
                parametrization_kwargs={
                    key: value
                    for key, value in self.parametrization_kwargs.items()
                    if key not in {"thickness_parametrization", "sweep_rake"}
                },
                n_airfoils=self.n_airfoils,
                airfoil_interpolation=self.airfoil_interpolation,
            )
            if isinstance(generated, list):
                if len(generated) != 1:
                    raise ValueError(
                        "Expected one blade dictionary for one design candidate."
                    )
                generated = generated[0]
            blade_dict = dict(generated)
        if thickness_parameters is not None:
            span = (np.asarray(blade_dict["r"]) - hub_radius) / (
                tip_radius - hub_radius
            )
            targets = thickness_ratio(
                np.clip(span, 0.0, 1.0),
                thickness_parameters,
                family=self.parametrization_kwargs["thickness_parametrization"],
            )
            blade_dict["airfoils"] = scale_airfoils(blade_dict["airfoils"], targets)
            # Centroid placement must use the final scaled profiles.
            blade_dict["sweep"], blade_dict["rake"] = _centroid_aligned_sweep_and_rake(
                airfoils=blade_dict["airfoils"],
                chords=blade_dict["chord"],
                twists=blade_dict["twist"],
            )
        if self.parametrization in {"apc_bezier", "apc_continuous"}:
            blade_dict = extend_hub_section_with_ellipses(blade_dict)
            if self.parametrization_kwargs.get("twist_parametrization") == "peak_tail":
                blade_dict["twist"] = _apc_peak_tail_twist_distribution(
                    blade_dict["r"],
                    shape_parameters[-4:],
                    r_hub=hub_radius,
                    r_tip=tip_radius,
                )
        if self.parametrization == "area_spline":
            blade_dict = self._align_sections_midchord(blade_dict)
            blade_dict = self._normalize_planform_area(blade_dict)
        elif self.parametrization in {"apc_bezier", "apc_continuous"}:
            blade_dict = self._align_sections_midchord(blade_dict)
            blade_dict = self._annotate_apc_planform(blade_dict)
        blade_dict["metadata"] = self._parametrization_metadata(
            shape_parameters,
            hub_radius=hub_radius,
            tip_radius=tip_radius,
        )
        blade_dict["design_rpm"] = float(rpm)
        if thickness_parameters is not None:
            blade_dict["metadata"]["thickness"] = distribution_metadata(
                thickness_parameters, self.parametrization_kwargs
            )
            blade_dict["metadata"]["airfoil"]["decoder_n_points"] = blade_dict[
                "metadata"
            ]["airfoil"]["n_points"]
            blade_dict["metadata"]["airfoil"]["n_points"] = int(
                np.asarray(blade_dict["airfoils"]).shape[1]
            )
        return blade_dict

    def _parametrization_metadata(
        self,
        shape_parameters: np.ndarray,
        *,
        hub_radius: float,
        tip_radius: float,
    ) -> dict[str, Any]:
        """Describe the inputs needed to reproduce a blade parametrization."""
        values = np.asarray(shape_parameters, dtype=float)
        latent_dim = int(self.gan.latent_dim)
        noise_dim = int(getattr(self.gan, "noise_dim", 0))
        code_dim = latent_dim + noise_dim
        n_airfoil_parameters = self.n_airfoils * code_dim
        codes = values[:n_airfoil_parameters].reshape(self.n_airfoils, code_dim)
        anchors = []
        for span_fraction, code in zip(
            np.linspace(0.0, 1.0, self.n_airfoils), codes, strict=True
        ):
            anchors.append(
                {
                    "span_fraction": float(span_fraction),
                    "latent": code[:latent_dim].tolist(),
                    "noise": code[latent_dim:].tolist(),
                }
            )
        has_inboard_extension = (
            self.parametrization in {"apc_bezier", "apc_continuous"}
            and hub_radius > 0.0
        )
        inboard_section_count = 0
        if has_inboard_extension:
            aerodynamic_radii = radial_stations(
                hub_radius,
                tip_radius,
                self.n_sections,
                root_section_margin=0.0,
            )
            inboard_section_count = max(
                2,
                int(np.ceil(hub_radius / float(np.min(np.diff(aerodynamic_radii))))),
            )

        metadata: dict[str, Any] = {
            "schema_version": 4,
            "airfoil": {
                "family": "AirfoilGAN",
                "architecture": getattr(
                    self.gan, "_checkpoint_architecture", "unknown"
                ),
                "interpolation": self.airfoil_interpolation,
                "latent_dim": latent_dim,
                "noise_dim": noise_dim,
                "bezier_degree": (
                    None
                    if not hasattr(self.gan, "bezier_degree")
                    else int(self.gan.bezier_degree)
                ),
                "n_points": (
                    None
                    if not hasattr(self.gan, "n_points")
                    else int(self.gan.n_points)
                ),
                "anchors": anchors,
            },
            "geometry": {
                "parametrization": self.parametrization,
                "parameters": values[n_airfoil_parameters:].tolist(),
                "parametrization_kwargs": dict(self.parametrization_kwargs),
                "hub_radius_m": float(hub_radius),
                "inboard_extension_radius_m": (
                    0.0 if has_inboard_extension else float(hub_radius)
                ),
                "inboard_extension_family": (
                    "apc_elliptical_hermite" if has_inboard_extension else None
                ),
                "tip_radius_m": float(tip_radius),
                "n_sections": self.n_sections + inboard_section_count,
                "n_aerodynamic_sections": self.n_sections,
            },
        }

        geometry_values = values[n_airfoil_parameters:]
        if self.parametrization in {"apc_bezier", "apc_continuous"}:
            chord_values = geometry_values[:9]
            twist_values = geometry_values[-4:]
            if self.parametrization == "apc_continuous":
                chord_values = geometry_values[:APC_CONTINUOUS_CHORD_PARAMETER_COUNT]
                root_chord = (
                    float(self.parametrization_kwargs["chord_root"])
                    if "chord_root" in self.parametrization_kwargs
                    else float(geometry_values[APC_CONTINUOUS_CHORD_PARAMETER_COUNT])
                )
                shape_coefficients = (
                    APC_CONTINUOUS_LOG_Q_SHAPE_BASELINE
                    + np.asarray(
                        self.parametrization_kwargs.get(
                            "chord_log_q_shape_bias",
                            DEFAULT_APC_CONTINUOUS_SHAPE_BIAS,
                        ),
                        dtype=float,
                    )
                    + chord_values[:APC_CONTINUOUS_SHAPE_PARAMETER_COUNT]
                )
                turning_point = _apc_turning_chord_distribution(
                    np.array([0.0, 1.0]),
                    shape_coefficients,
                    chord_values[APC_CONTINUOUS_SHAPE_PARAMETER_COUNT],
                    root_chord=root_chord,
                    minimum_turning_point=float(
                        self.parametrization_kwargs["chord_minimum_turning_point"]
                    ),
                    turning_fraction_floor=float(
                        self.parametrization_kwargs["chord_turning_fraction_floor"]
                    ),
                    turning_coordinate_exponent=float(
                        self.parametrization_kwargs["chord_turning_coordinate_exponent"]
                    ),
                    progression_root_ratio=chord_values[
                        APC_CONTINUOUS_SHAPE_PARAMETER_COUNT + 1
                    ],
                    root_blend_end_fraction=float(
                        self.parametrization_kwargs["chord_root_blend_end_fraction"]
                    ),
                )[1]
                metadata["chord"] = {
                    "family": "continuous_turning_point",
                    "formula_latex": (
                        r"c(s)=p+A\int_0^s(\mu-u)q(u)\,du"
                        r"+(c_0-p)[1-H(s/s_b)]"
                    ),
                    "log_q_shape_offsets": chord_values[
                        :APC_CONTINUOUS_SHAPE_PARAMETER_COUNT
                    ].tolist(),
                    "log_q_shape_bias": list(
                        self.parametrization_kwargs.get(
                            "chord_log_q_shape_bias",
                            DEFAULT_APC_CONTINUOUS_SHAPE_BIAS,
                        )
                    ),
                    "log_q_shape_coefficients": shape_coefficients.tolist(),
                    "turning_coordinate": float(
                        chord_values[APC_CONTINUOUS_SHAPE_PARAMETER_COUNT]
                    ),
                    "turning_span_fraction": float(turning_point),
                    "minimum_turning_point": float(
                        self.parametrization_kwargs["chord_minimum_turning_point"]
                    ),
                    "turning_fraction_floor": float(
                        self.parametrization_kwargs["chord_turning_fraction_floor"]
                    ),
                    "turning_coordinate_exponent": float(
                        self.parametrization_kwargs["chord_turning_coordinate_exponent"]
                    ),
                    "root_chord_m": root_chord,
                    "progression_root_ratio": float(
                        chord_values[APC_CONTINUOUS_SHAPE_PARAMETER_COUNT + 1]
                    ),
                    "progression_root_chord_m": (
                        root_chord
                        * chord_values[APC_CONTINUOUS_SHAPE_PARAMETER_COUNT + 1]
                    ),
                    "root_blend_end_fraction": float(
                        self.parametrization_kwargs["chord_root_blend_end_fraction"]
                    ),
                    "tip_chord_m": 0.0,
                    "evaluation": "direct_at_radial_stations",
                }
            else:
                metadata["chord"] = {
                    "family": "degree_9_single_peak_bezier",
                    "formula_latex": (
                        r"c(s)=\sum_{i=0}^{9}\binom{9}{i}(1-s)^{9-i}s^i C_i"
                    ),
                    "span_coordinate_latex": (
                        r"s=(r-r_{\rm hub})/(r_{\rm tip}-r_{\rm hub})"
                    ),
                    "peak_span_fraction": float(chord_values[0]),
                    "peak_chord_m": float(chord_values[1]),
                    "shape_coordinates": chord_values[2:].tolist(),
                    "control_points_m": _apc_bezier_chord_controls(
                        chord_values
                    ).tolist(),
                    "evaluation": "direct_at_radial_stations",
                }
            if self.parametrization_kwargs.get("twist_parametrization") == "peak_tail":
                metadata["twist"] = {
                    "family": "zero_hub_peak_tail",
                    "peak_deg": float(twist_values[0]),
                    "tip_deg": float(twist_values[1]),
                    "peak_span_fraction": float(twist_values[2]),
                    "exponent": float(twist_values[3]),
                    "origin_deg": 0.0,
                    "evaluation": "direct_at_radial_stations",
                }
            else:
                metadata["twist"] = {
                    "family": "normalized_inverse_power",
                    "formula_latex": (
                        r"\theta(x)=\theta_{\rm tip}"
                        r"+\Delta\theta_{\rm root-tip}"
                        r"\frac{(x+\delta)^{-p}-(1+\delta)^{-p}}"
                        r"{(x_0+\delta)^{-p}-(1+\delta)^{-p}}"
                    ),
                    "radial_coordinate_latex": r"x=r/r_{\rm tip}",
                    "root_coordinate_latex": r"x_0=r_{\rm hub}/r_{\rm tip}",
                    "tip_deg": float(twist_values[0]),
                    "root_tip_difference_deg": float(twist_values[1]),
                    "root_deg": float(twist_values[0] + twist_values[1]),
                    "exponent": float(twist_values[2]),
                    "offset": float(twist_values[3]),
                    "x0": float(hub_radius / tip_radius),
                    "evaluation": "direct_at_radial_stations",
                }
        return metadata

    def _hub_radius_for_tip(self, tip_radius: float) -> float:
        """Return the candidate hub radius for the active parametrization."""
        return self.r_hub

    @staticmethod
    def _align_sections_midchord(
        blade_dict: dict[str, Any],
    ) -> dict[str, Any]:
        """Place the twisted geometric midchord of every section on the axis."""
        chords = np.asarray(blade_dict["chord"], dtype=float)
        twists = np.asarray(blade_dict["twist"], dtype=float)
        if (
            chords.ndim != 1
            or twists.shape != chords.shape
            or not np.all(np.isfinite(chords))
            or not np.all(np.isfinite(twists))
        ):
            raise ValueError(
                "Generated chord and twist must be finite matching vectors."
            )

        theta = np.radians(twists)
        half_chord = 0.5 * chords
        aligned = dict(blade_dict)
        # bladeGeometry places a section as x = -sweep + x_body and
        # z = rake + z_body.  These offsets therefore put the chord-line point
        # (x/c, z/c) = (0.5, 0.0) at (0, 0) after twist is applied.
        aligned["sweep"] = half_chord * np.cos(theta)
        aligned["rake"] = half_chord * np.sin(theta)
        aligned["section_alignment"] = "midchord"
        return aligned

    def _generate_area_spline_blade_dict(
        self,
        shape_parameters: np.ndarray,
        *,
        hub_radius: float,
        tip_radius: float,
    ) -> dict[str, Any]:
        """Evaluate the area-spline parametrization on its final radial grid."""
        n_control_points = int(
            self.parametrization_kwargs.get("n_spline_control_points", 6)
        )
        code_dim = int(self.gan.latent_dim) + int(getattr(self.gan, "noise_dim", 0))
        n_airfoil_parameters = self.n_airfoils * code_dim
        n_chord_variables = n_control_points
        expected_size = n_airfoil_parameters + n_chord_variables + n_control_points
        if shape_parameters.shape != (expected_size,):
            raise ValueError(
                f"Expected {expected_size} area-spline shape parameters, got "
                f"{shape_parameters.shape}."
            )

        chord_coordinates = shape_parameters[
            n_airfoil_parameters : n_airfoil_parameters + n_chord_variables
        ]
        twist_coordinates = shape_parameters[n_airfoil_parameters + n_chord_variables :]

        chord_control_points = _single_peak_chord_controls(chord_coordinates)

        if self.reference_twist_bounds is None:
            raise RuntimeError("Area-spline reference twist bounds are not set.")
        twist_lower, twist_upper = self.reference_twist_bounds
        twist_control_points = _monotonic_twist_controls(
            twist_coordinates,
            lower=twist_lower,
            upper=twist_upper,
        )
        radii = radial_stations(
            hub_radius,
            tip_radius,
            self.n_sections,
            root_section_margin=float(
                self.parametrization_kwargs.get("root_section_margin", 0.001)
            ),
        )
        degree = int(self.parametrization_kwargs.get("spline_degree", 3))
        chord = bspline_function(
            radii,
            hub_radius,
            tip_radius,
            chord_control_points,
            degree=degree,
        )[0]
        twist = bspline_function(
            radii,
            hub_radius,
            tip_radius,
            twist_control_points,
            degree=degree,
        )[0]
        closure_keys = {
            "spline_tip_closure_start_fraction",
            "spline_tip_closure_p",
            "spline_tip_closure_q",
        }
        if closure_keys.intersection(self.parametrization_kwargs):
            chord = apply_chord_tip_closure(
                chord[np.newaxis, :],
                radii,
                tip_radius,
                start_radius_fraction=self.parametrization_kwargs.get(
                    "spline_tip_closure_start_fraction", 0.8
                ),
                p=self.parametrization_kwargs.get("spline_tip_closure_p", 1.0),
                q=self.parametrization_kwargs.get("spline_tip_closure_q", 1.0),
            )[0]
        assembled = assemble_blade_dict(
            shape_parameters,
            radii=radii,
            chord=chord,
            twist=twist,
            gan=self.gan,
            r_hub=hub_radius,
            r_tip=tip_radius,
            n_blades=self.n_blades,
            n_airfoils=self.n_airfoils,
            airfoil_interpolation=self.airfoil_interpolation,
        )
        if isinstance(assembled, list):
            raise RuntimeError("One area-spline candidate produced multiple blades.")
        return assembled

    def _generate_apc_blade_dict(
        self,
        shape_parameters: np.ndarray,
        *,
        hub_radius: float,
        tip_radius: float,
    ) -> dict[str, Any]:
        """Evaluate an APC parametrization directly on its final radial grid."""
        code_dim = int(self.gan.latent_dim) + int(getattr(self.gan, "noise_dim", 0))
        n_airfoil_parameters = self.n_airfoils * code_dim
        n_chord_variables = (
            APC_CONTINUOUS_CHORD_PARAMETER_COUNT
            + int("chord_root" not in self.parametrization_kwargs)
            if self.parametrization == "apc_continuous"
            else 9
        )
        n_twist_variables = 4
        expected_size = n_airfoil_parameters + n_chord_variables + n_twist_variables
        if shape_parameters.shape != (expected_size,):
            raise ValueError(
                f"Expected {expected_size} APC shape parameters, got "
                f"{shape_parameters.shape}."
            )

        chord_coordinates = shape_parameters[
            n_airfoil_parameters : n_airfoil_parameters + n_chord_variables
        ]
        twist_parameters = shape_parameters[n_airfoil_parameters + n_chord_variables :]
        radii = radial_stations(
            hub_radius,
            tip_radius,
            self.n_sections,
            root_section_margin=0.0,
        )
        span = (radii - hub_radius) / (tip_radius - hub_radius)

        if self.parametrization == "apc_bezier":
            chord = _evaluate_bezier_distribution(
                _apc_bezier_chord_controls(chord_coordinates),
                span,
            )
        else:
            root_chord = (
                float(self.parametrization_kwargs["chord_root"])
                if "chord_root" in self.parametrization_kwargs
                else float(chord_coordinates[APC_CONTINUOUS_CHORD_PARAMETER_COUNT])
            )
            chord = _apc_turning_chord_distribution(
                span,
                APC_CONTINUOUS_LOG_Q_SHAPE_BASELINE
                + np.asarray(
                    self.parametrization_kwargs.get(
                        "chord_log_q_shape_bias",
                        DEFAULT_APC_CONTINUOUS_SHAPE_BIAS,
                    ),
                    dtype=float,
                )
                + chord_coordinates[:APC_CONTINUOUS_SHAPE_PARAMETER_COUNT],
                chord_coordinates[APC_CONTINUOUS_SHAPE_PARAMETER_COUNT],
                root_chord=root_chord,
                minimum_turning_point=float(
                    self.parametrization_kwargs["chord_minimum_turning_point"]
                ),
                turning_fraction_floor=float(
                    self.parametrization_kwargs["chord_turning_fraction_floor"]
                ),
                turning_coordinate_exponent=float(
                    self.parametrization_kwargs["chord_turning_coordinate_exponent"]
                ),
                progression_root_ratio=chord_coordinates[
                    APC_CONTINUOUS_SHAPE_PARAMETER_COUNT + 1
                ],
                root_blend_end_fraction=float(
                    self.parametrization_kwargs["chord_root_blend_end_fraction"]
                ),
            )[0]

        if self.parametrization_kwargs.get("twist_parametrization") == "peak_tail":
            twist = _apc_peak_tail_twist_distribution(
                radii,
                twist_parameters,
                r_hub=hub_radius,
                r_tip=tip_radius,
            )
        else:
            twist = _apc_inverse_twist_distribution(
                radii,
                twist_parameters,
                r_hub=hub_radius,
                r_tip=tip_radius,
            )
        assembled = assemble_blade_dict(
            shape_parameters,
            radii=radii,
            chord=chord,
            twist=twist,
            gan=self.gan,
            r_hub=hub_radius,
            r_tip=tip_radius,
            n_blades=self.n_blades,
            n_airfoils=self.n_airfoils,
            airfoil_interpolation=self.airfoil_interpolation,
        )
        if isinstance(assembled, list):
            raise RuntimeError("One APC candidate produced multiple blades.")
        return assembled

    def _annotate_apc_planform(
        self,
        blade_dict: dict[str, Any],
    ) -> dict[str, Any]:
        """Record dimensional and normalized APC planform data."""
        radii = np.asarray(blade_dict["r"], dtype=float)
        chords = np.asarray(blade_dict["chord"], dtype=float)
        tip_radius = float(blade_dict["tip_radius"])
        hub_radius = float(blade_dict["hub_radius"])
        optimized_span = radii >= hub_radius
        area = float(np.trapezoid(chords[optimized_span], x=radii[optimized_span]))
        annotated = dict(blade_dict)
        annotated["chord_over_radius"] = chords / tip_radius
        annotated["planform_area"] = area
        annotated["hub_to_tip_ratio"] = hub_radius / tip_radius
        annotated["optimized_r_over_R_range"] = (
            float(hub_radius / tip_radius),
            float(radii[-1] / tip_radius),
        )
        return annotated

    def _normalize_planform_area(
        self,
        blade_dict: dict[str, Any],
    ) -> dict[str, Any]:
        """Match area over the optimized span to the same 10x7E r/R range."""
        if (
            self.reference_planform_distribution is None
            or self.reference_tip_radius is None
        ):
            raise RuntimeError("Area-spline reference planform is not set.")
        radii = np.asarray(blade_dict["r"], dtype=float)
        chords = np.asarray(blade_dict["chord"], dtype=float)
        tip_radius = float(blade_dict["tip_radius"])
        if (
            radii.ndim != 1
            or radii.size < 2
            or chords.shape != radii.shape
            or not np.all(np.isfinite(radii))
            or not np.all(np.isfinite(chords))
            or np.any(np.diff(radii) <= 0.0)
            or not np.isfinite(tip_radius)
            or tip_radius <= 0.0
        ):
            raise ValueError(
                "Generated r and chord must be finite matching vectors on a "
                "strictly increasing grid, and tip_radius must be positive."
            )

        optimized_r_over_R = radii / tip_radius
        reference_r_over_R, reference_chords = self.reference_planform_distribution
        lower = float(optimized_r_over_R[0])
        upper = float(optimized_r_over_R[-1])
        if (
            lower < reference_r_over_R[0]
            or upper > reference_r_over_R[-1]
            or upper <= lower
        ):
            raise ValueError(
                "Optimized r/R range lies outside the reference blade span."
            )

        reference_grid = np.concatenate(
            (
                [lower],
                reference_r_over_R[
                    (reference_r_over_R > lower) & (reference_r_over_R < upper)
                ],
                [upper],
            )
        )
        reference_area_radii = reference_grid * self.reference_tip_radius
        reference_area_chords = np.interp(
            reference_grid,
            reference_r_over_R,
            reference_chords,
        )
        target_area = float(np.trapezoid(reference_area_chords, x=reference_area_radii))
        current_area = float(np.trapezoid(chords, x=radii))
        if not np.isfinite(current_area) or current_area <= 0.0:
            raise ValueError("Generated chord distribution has non-positive area.")
        if not np.isfinite(target_area) or target_area <= 0.0:
            raise ValueError("Reference optimized-span area must be positive.")

        scale = target_area / current_area
        normalized = dict(blade_dict)
        normalized["chord"] = chords * scale
        # Midchord-aligned offsets scale linearly with section chord.
        normalized["sweep"] = np.asarray(blade_dict["sweep"], dtype=float) * scale
        normalized["rake"] = np.asarray(blade_dict["rake"], dtype=float) * scale
        normalized["planform_area"] = float(np.trapezoid(normalized["chord"], x=radii))
        normalized["reference_planform_area"] = target_area
        normalized["optimized_r_over_R_range"] = (lower, upper)
        return normalized

    def _notify_candidate(self, event: CandidateEvaluation) -> None:
        """Call the optional observer without changing optimization results."""
        if self.candidate_callback is None:
            return
        try:
            self.candidate_callback(event)
        except Exception as exc:
            warnings.warn(
                "Candidate plotting failed; the next candidate will retry the "
                f"update: {type(exc).__name__}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )


def _validate_optional_bounds(
    bounds: tuple[float, float] | None,
    *,
    name: str,
    lower_limit: float,
) -> tuple[float, float] | None:
    if bounds is None:
        return None
    values = np.asarray(bounds, dtype=float)
    if values.shape != (2,) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain two finite values.")
    lower, upper = (float(value) for value in values)
    if lower <= lower_limit or upper <= lower:
        raise ValueError(f"{name} must satisfy {lower_limit} < lower < upper.")
    return lower, upper


def _validate_advance_ratios(
    values: Sequence[float] | None,
) -> np.ndarray | None:
    if values is None:
        return None
    ratios = np.asarray(values, dtype=float)
    if ratios.ndim != 1 or ratios.size == 0 or not np.all(np.isfinite(ratios)):
        raise ValueError(
            "advance_ratios must be a non-empty sequence of finite values."
        )
    if np.any(ratios < 0.0):
        raise ValueError("advance_ratios must be non-negative.")
    if np.unique(ratios).size != ratios.size:
        raise ValueError("advance_ratios must not contain duplicates.")
    return ratios


def _validate_condition_values(
    values: float | Sequence[float],
    *,
    n_conditions: int,
    name: str,
    positive: bool,
) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim == 0:
        result = np.repeat(result.reshape(1), n_conditions)
    if result.shape != (n_conditions,) or not np.all(np.isfinite(result)):
        raise ValueError(
            f"{name} must be one finite value or contain one value per operating condition."
        )
    if positive and np.any(result <= 0.0):
        raise ValueError(f"{name} values must be positive.")
    return result


def _validate_condition_weights(
    values: Sequence[float] | None,
    *,
    n_conditions: int,
) -> np.ndarray:
    if values is None:
        return np.full(n_conditions, 1.0 / n_conditions)
    weights = np.asarray(values, dtype=float)
    if (
        weights.shape != (n_conditions,)
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.sum(weights) <= 0.0
    ):
        raise ValueError(
            "advance_ratio_weights must contain one non-negative finite value "
            "per operating condition and have a positive sum."
        )
    return weights / np.sum(weights)


def _validate_optional_condition_reference(
    values: Sequence[float] | None,
    *,
    n_conditions: int,
    name: str,
) -> np.ndarray | None:
    if values is None:
        return None
    result = np.asarray(values, dtype=float)
    if (
        result.shape != (n_conditions,)
        or not np.all(np.isfinite(result))
        or np.any(result <= 0.0)
    ):
        raise ValueError(
            f"{name} must contain one positive finite value per operating condition."
        )
    return result


def _aerodynamic_efficiency(performance: Any, advance_ratio: float) -> float:
    """Return hover FoM at J=0 and propulsive efficiency otherwise."""
    if advance_ratio == 0.0:
        return float(performance.figure_of_merit)
    return float(
        advance_ratio
        * performance.thrust_coefficient
        / (2.0 * np.pi * performance.torque_coefficient)
    )


def _normalize_tbl_noise_model(value: str) -> str:
    """Return the canonical name of a supported TBL noise model."""
    normalized = str(value).strip().lower().replace("_", "-").replace(" ", "-")
    if normalized not in {"amiet", "bpm"}:
        raise ValueError("tbl_noise_model must be 'amiet' or 'bpm'.")
    return normalized


def _apc_turning_chord_distribution(
    span: np.ndarray,
    shape_coefficients: np.ndarray,
    turning_coordinate: float,
    *,
    root_chord: float,
    minimum_turning_point: float,
    turning_fraction_floor: float,
    turning_coordinate_exponent: float,
    progression_root_ratio: float,
    root_blend_end_fraction: float,
) -> tuple[np.ndarray, float]:
    """Evaluate the continuous peaked/decreasing chord parametrization.

    Eight gauge-fixed log-Bernstein coefficients define the positive slope
    shape. A smooth power map of ``turning_coordinate`` continuously moves the
    derivative zero from the shape centroid toward ``minimum_turning_point``.
    The progression-root ratio retains the independently blended inboard
    progression while the physical root chord and zero-chord tip remain exact.
    """
    s = np.asarray(span, dtype=float)
    beta = np.asarray(shape_coefficients, dtype=float)
    eta = float(turning_coordinate)
    c0 = float(root_chord)
    mu_min = float(minimum_turning_point)
    tau_floor = float(turning_fraction_floor)
    tau_exponent = float(turning_coordinate_exponent)
    progression_ratio = float(progression_root_ratio)
    blend_end = float(root_blend_end_fraction)
    if s.ndim != 1 or not np.all(np.isfinite(s)) or np.any((s < 0) | (s > 1)):
        raise ValueError("Chord span must be a finite vector within [0, 1].")
    if beta.shape != (APC_CONTINUOUS_SHAPE_PARAMETER_COUNT,) or not np.all(
        np.isfinite(beta)
    ):
        raise ValueError("Turning chord requires eight finite shape coefficients.")
    if not np.isfinite(eta) or not 0.0 <= eta <= 1.0:
        raise ValueError("Turning coordinate must lie within [0, 1].")
    if not np.isfinite(c0) or c0 <= 0.0:
        raise ValueError("Root chord must be finite and positive.")
    if not np.isfinite(mu_min) or mu_min >= 0.0:
        raise ValueError("Minimum turning point must be finite and negative.")
    if not np.isfinite(tau_floor) or not 0.0 < tau_floor < 1.0:
        raise ValueError("Turning fraction floor must lie within (0, 1).")
    if not np.isfinite(tau_exponent) or tau_exponent <= 0.0:
        raise ValueError("Turning coordinate exponent must be finite and positive.")
    if not np.isfinite(progression_ratio) or progression_ratio <= 0.0:
        raise ValueError("Progression-root ratio must be finite and positive.")
    if not np.isfinite(blend_end) or not 0.0 < blend_end < 1.0:
        raise ValueError("Root blend end fraction must lie within (0, 1).")

    log_q_coefficients = np.concatenate((beta, np.zeros(1, dtype=float)))
    degree = APC_CONTINUOUS_SHAPE_PARAMETER_COUNT

    def q(points: np.ndarray) -> np.ndarray:
        basis = np.stack(
            [
                comb(degree, i) * points**i * (1.0 - points) ** (degree - i)
                for i in range(degree + 1)
            ],
            axis=-1,
        )
        return np.exp(basis @ log_q_coefficients)

    whole_nodes = (_CHORD_GAUSS_NODES + 1.0) / 2.0
    whole_weights = _CHORD_GAUSS_WEIGHTS / 2.0
    whole_q = q(whole_nodes)
    integral_q = np.sum(whole_weights * whole_q)
    integral_sq = np.sum(whole_weights * whole_nodes * whole_q)
    centroid = integral_sq / integral_q
    tau = tau_floor + (1.0 - tau_floor) * eta**tau_exponent
    mu = centroid - (centroid - mu_min) * tau
    progression_root = c0 * progression_ratio
    chord_scale = progression_root / (integral_sq - mu * integral_q)

    local_nodes = s[:, None] * whole_nodes[None, :]
    local_weights = s[:, None] * whole_weights[None, :]
    chord = progression_root + chord_scale * np.sum(
        local_weights * (mu - local_nodes) * q(local_nodes), axis=1
    )
    blend_coordinate = np.clip(s / blend_end, 0.0, 1.0)
    smoothstep = blend_coordinate**3 * (
        10.0 - 15.0 * blend_coordinate + 6.0 * blend_coordinate**2
    )
    chord += (c0 - progression_root) * (1.0 - smoothstep)
    chord[s == 0.0] = c0
    chord[s == 1.0] = 0.0
    return chord, float(mu)


def _apc_continuous_chord_distribution(
    span: np.ndarray,
    coefficients: np.ndarray,
    *,
    root_chord: float = APC_10X7E_ROOT_CHORD,
    progression_root_chord: float | None = None,
    root_blend_end_fraction: float = 0.2,
) -> tuple[np.ndarray, float]:
    """Evaluate the continuous chord law with an optional independent root.

    When ``progression_root_chord`` is provided, it defines the baseline
    positive-derivative curve and therefore its peak and outboard progression.
    ``root_chord`` is then applied through a C2-smooth correction which is
    identically zero beyond ``root_blend_end_fraction``.
    """
    s = np.asarray(span, dtype=float)
    a = np.asarray(coefficients, dtype=float)
    if s.ndim != 1 or not np.all(np.isfinite(s)) or np.any((s < 0) | (s > 1)):
        raise ValueError("Chord span must be a finite vector within [0, 1].")
    if a.shape != (9,) or not np.all(np.isfinite(a)):
        raise ValueError("Continuous chord requires nine finite coefficients.")
    if not np.isfinite(root_chord) or root_chord <= 0.0:
        raise ValueError("Root chord must be finite and positive.")
    progression_root = (
        root_chord if progression_root_chord is None else float(progression_root_chord)
    )
    if not np.isfinite(progression_root) or progression_root <= 0.0:
        raise ValueError("Progression root chord must be finite and positive.")
    blend_end = float(root_blend_end_fraction)
    if not np.isfinite(blend_end) or not 0.0 < blend_end < 1.0:
        raise ValueError("Root blend end fraction must lie within (0, 1).")

    def q(points: np.ndarray) -> np.ndarray:
        basis = np.stack(
            [comb(8, i) * points**i * (1.0 - points) ** (8 - i) for i in range(9)],
            axis=-1,
        )
        return np.exp(basis @ a)

    whole_nodes = (_CHORD_GAUSS_NODES + 1.0) / 2.0
    whole_weights = _CHORD_GAUSS_WEIGHTS / 2.0
    whole_q = q(whole_nodes)
    integral_q = np.sum(whole_weights * whole_q)
    integral_sq = np.sum(whole_weights * whole_nodes * whole_q)
    mu = (integral_sq - progression_root) / integral_q

    local_nodes = s[:, None] * whole_nodes[None, :]
    local_weights = s[:, None] * whole_weights[None, :]
    chord = progression_root + np.sum(
        local_weights * (mu - local_nodes) * q(local_nodes), axis=1
    )
    if progression_root_chord is not None:
        blend_coordinate = np.clip(s / blend_end, 0.0, 1.0)
        smoothstep = blend_coordinate**3 * (
            10.0 - 15.0 * blend_coordinate + 6.0 * blend_coordinate**2
        )
        chord += (root_chord - progression_root) * (1.0 - smoothstep)
    chord[s == 1.0] = 0.0
    return chord, float(mu)


def _apc_bezier_chord_controls(coordinates: np.ndarray) -> np.ndarray:
    """Build single-peaked degree-9 Bezier chord controls in metres.

    The root chord is fixed to the measured APC value and the tip control is
    fixed to zero, so the curve closes exactly at the physical tip.
    """
    values = np.asarray(coordinates, dtype=float)
    n_control_points = 10
    n_coordinates = n_control_points - 1
    if values.shape != (n_coordinates,) or not np.all(np.isfinite(values)):
        raise ValueError("APC-Bezier chord coordinates must contain 9 finite values.")

    peak_fraction, peak_chord = values[:2]
    if not 0.0 <= peak_fraction <= 1.0:
        raise ValueError("Chord peak fraction must lie within [0, 1].")
    if peak_chord <= 0.0:
        raise ValueError("Peak chord must be positive.")
    if peak_chord < APC_10X7E_ROOT_CHORD:
        raise ValueError(
            "Peak chord must be at least the fixed 10x7E root chord "
            f"({APC_10X7E_ROOT_CHORD:.8f} m)."
        )
    shape_coordinates = values[2:]
    if np.any((shape_coordinates < 0.0) | (shape_coordinates > 1.0)):
        raise ValueError("Chord shape coordinates must lie within [0, 1].")

    # The root chord and zero-chord tip are fixed, leaving all eight interior
    # control locations available for the single peak.
    peak_index = int(np.clip(np.rint(9.0 * peak_fraction), 1, 8))
    n_left_shape_coordinates = peak_index - 1
    left_coordinates = shape_coordinates[:n_left_shape_coordinates]
    right_coordinates = shape_coordinates[n_left_shape_coordinates:]
    left_weights = (
        np.ones(1, dtype=float)
        if left_coordinates.size == 0
        else _simplex_weights(left_coordinates)
    )
    right_weights = (
        np.ones(1, dtype=float)
        if right_coordinates.size == 0
        else _simplex_weights(right_coordinates)
    )

    controls = np.empty(n_control_points, dtype=float)
    root_ratio = APC_10X7E_ROOT_CHORD / peak_chord
    controls[0] = root_ratio
    controls[1 : peak_index + 1] = root_ratio + (1.0 - root_ratio) * np.cumsum(
        left_weights
    )
    controls[peak_index + 1 :] = 1.0 - np.cumsum(right_weights)
    controls[peak_index] = 1.0
    controls[-1] = 0.0
    return peak_chord * controls


def _evaluate_bezier_distribution(
    control_points: np.ndarray,
    span: np.ndarray,
) -> np.ndarray:
    """Evaluate one scalar Bezier curve on a normalized span."""
    controls = np.asarray(control_points, dtype=float)
    s = np.asarray(span, dtype=float)
    if controls.ndim != 1 or controls.size < 2:
        raise ValueError("Bezier control points must be a vector of length at least 2.")
    if np.any((s < 0.0) | (s > 1.0)) or not np.all(np.isfinite(s)):
        raise ValueError("Bezier span coordinates must be finite and lie in [0, 1].")
    degree = controls.size - 1
    basis = np.stack(
        [
            comb(degree, index) * s**index * (1.0 - s) ** (degree - index)
            for index in range(controls.size)
        ],
        axis=-1,
    )
    return basis @ controls


def _apc_peak_tail_twist_distribution(
    radii: np.ndarray,
    parameters: np.ndarray,
    *,
    r_hub: float,
    r_tip: float,
) -> np.ndarray:
    """Rise from zero at the axis, then join the peak-and-tail law."""
    peak, tip, peak_span, exponent = np.asarray(parameters, dtype=float)
    tip = min(tip, peak)
    span = (np.asarray(radii, dtype=float) - r_hub) / (r_tip - r_hub)
    inner_span = peak_span + r_hub / (r_tip - r_hub)
    u = np.clip(
        np.asarray(radii, dtype=float) / ((r_tip - r_hub) * inner_span), 0.0, 1.0
    )
    peak_slope = -exponent * (peak - tip) / (1.0 - peak_span)
    inner = (-2.0 * u**3 + 3.0 * u**2) * peak + (u**3 - u**2) * inner_span * peak_slope
    v = np.clip((span - peak_span) / (1.0 - peak_span), 0.0, 1.0)
    outer = tip + (peak - tip) * (1.0 - v) ** exponent
    return np.where(span <= peak_span, inner, outer)


def _apc_inverse_twist_distribution(
    radii: np.ndarray,
    parameters: np.ndarray,
    *,
    r_hub: float,
    r_tip: float,
) -> np.ndarray:
    """Evaluate the normalized decreasing inverse-power twist law at radii.

    ``parameters`` are ``(tip_twist, root_tip_difference, exponent, offset)``.
    """
    values = np.asarray(parameters, dtype=float)
    radial_positions = np.asarray(radii, dtype=float)
    if values.shape != (4,) or not np.all(np.isfinite(values)):
        raise ValueError("APC inverse-twist parameters must be four finite values.")
    if radial_positions.ndim != 1 or not np.all(np.isfinite(radial_positions)):
        raise ValueError("Twist radii must be a finite one-dimensional array.")
    if not np.isfinite(r_hub) or not np.isfinite(r_tip) or not 0.0 <= r_hub < r_tip:
        raise ValueError("Twist radii must satisfy 0 <= r_hub < r_tip.")
    if np.any(radial_positions < r_hub) or np.any(radial_positions > r_tip):
        raise ValueError("Twist evaluation radii must lie between hub and tip.")

    tip_twist, root_tip_difference, exponent, offset = values
    if root_tip_difference <= 0.0:
        raise ValueError("Root-to-tip twist difference must be positive.")
    if exponent <= 0.0 or offset < 0.0:
        raise ValueError("Twist exponent must be positive and offset nonnegative.")
    if r_hub == 0.0 and offset == 0.0:
        raise ValueError("A zero hub radius requires a positive twist offset.")

    x = radial_positions / r_tip
    x0 = r_hub / r_tip
    tip_term = (1.0 + offset) ** (-exponent)
    denominator = (x0 + offset) ** (-exponent) - tip_term
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("Inverse-twist normalization is not positive and finite.")
    shape = ((x + offset) ** (-exponent) - tip_term) / denominator
    return tip_twist + root_tip_difference * shape


def _single_peak_chord_controls(
    coordinates: np.ndarray,
) -> np.ndarray:
    """Map normalized coordinates to positive, single-peaked controls."""
    values = np.asarray(coordinates, dtype=float)
    n_control_points = values.size
    if values.ndim != 1 or n_control_points < 3:
        raise ValueError("Chord coordinates must contain at least 3 values.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Chord coordinates must be finite.")

    clipped = np.clip(values, 0.0, 1.0)
    n_peak_locations = n_control_points - 2
    peak_offset = min(
        int(clipped[0] * n_peak_locations),
        n_peak_locations - 1,
    )
    peak_index = peak_offset + 1

    epsilon = np.finfo(float).eps
    upper_ratio = np.nextafter(1.0, 0.0)
    edge_ratios = np.clip(clipped[1:], epsilon, upper_ratio)
    controls = np.ones(n_control_points, dtype=float)
    for edge_index in range(peak_index - 1, -1, -1):
        controls[edge_index] = controls[edge_index + 1] * edge_ratios[edge_index]
    for edge_index in range(peak_index, n_control_points - 1):
        controls[edge_index + 1] = controls[edge_index] * edge_ratios[edge_index]

    # Only relative values matter because the physical curve is area-normalized.
    return controls / np.sum(controls)


def _monotonic_twist_controls(
    coordinates: np.ndarray,
    *,
    lower: float,
    upper: float,
) -> np.ndarray:
    """Map normalized coordinates to root-to-tip nonincreasing twist."""
    values = np.asarray(coordinates, dtype=float)
    n_control_points = values.size
    if values.ndim != 1 or n_control_points < 3:
        raise ValueError("Twist coordinates must contain at least 3 values.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Twist coordinates must be finite.")
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError("Twist bounds must be finite and strictly increasing.")

    clipped = np.clip(values, 0.0, 1.0)
    root_fraction = clipped[0]
    tip_fraction = root_fraction * clipped[1]
    drop_weights = _simplex_weights(clipped[2:])
    total_drop = root_fraction - tip_fraction

    normalized = np.empty(n_control_points, dtype=float)
    normalized[0] = root_fraction
    normalized[1:] = root_fraction - total_drop * np.cumsum(drop_weights)
    normalized[-1] = tip_fraction
    return lower + normalized * (upper - lower)


def _simplex_weights(coordinates: np.ndarray) -> np.ndarray:
    """Map n bounded coordinates to n+1 positive weights summing to one."""
    values = np.asarray(coordinates, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Simplex coordinates must be a non-empty vector.")

    epsilon = np.finfo(float).eps
    clipped = np.clip(values, epsilon, 1.0 - epsilon)
    logits = np.concatenate(
        (
            np.log(clipped / (1.0 - clipped)),
            [0.0],
        )
    )
    logits -= np.max(logits)
    weights = np.exp(logits)
    return weights / np.sum(weights)
