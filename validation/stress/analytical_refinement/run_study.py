"""Analytical section/span/order refinement with fixed geometry and pressure.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. Use --plot-only to
regenerate figures from recorded results without repeating the solves.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from LFProp import Propeller
from LFProp.Analyze import BladeStressCalculator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SETTINGS = [(p, s) for p in (2, 4, 6) for s in (1, 2, 4, 8)] + [(8, 4), (8, 8)]


def von_mises(stress):
    return np.sqrt(
        0.5
        * sum(
            (stress[:, i, i] - stress[:, j, j]) ** 2
            for i, j in ((0, 1), (1, 2), (2, 0))
        )
        + 3 * sum(stress[:, i, j] ** 2 for i, j in ((0, 1), (1, 2), (0, 2)))
    )


def common_surface(calculator, subdivisions=16):
    """One fixed physical sampling grid on the original polygonal loft."""
    profiles = np.array(
        [calculator._physical_profile(i) for i in range(len(calculator.geometry["r"]))]
    )
    fractions = np.arange(subdivisions) / subdivisions
    sections = (
        (1 - fractions[None, :, None, None]) * profiles[:-1, None]
        + fractions[None, :, None, None] * profiles[1:, None]
    ).reshape(-1, profiles.shape[1], 3)
    return np.concatenate((sections, profiles[-1:]))


def write_tables(report):
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    rows = report["cases"]
    if not rows:
        return
    columns = [key for key, value in rows[0].items() if not isinstance(value, list)]
    with (HERE / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_summary(report):
    rows = report["cases"]
    by_setting = {(r["order"], r["span_subdivisions"]): r for r in rows}
    coarse, fine = by_setting[8, 4], by_setting[8, 8]
    change = 100 * (fine["peak_surface_MPa"] / coarse["peak_surface_MPa"] - 1)
    text = f"""# Analytical stress refinement and computation time

APC 10×7E, 7000 RPM, fixed saved NeuralFoil pressure, density 1700 kg/m³,
E = 21.37 GPa, nu = 0.35. This study uses the improved enriched solver
from commit `{report["commit"][:7]}`. Source and input hashes are recorded
in `results.json`.

![Analytische Verfeinerung und Rechenzeiten](plots/analytical_refinement.png)

**The sampled peak is not established as mesh-independent.** Order 8
changes from {coarse["peak_surface_MPa"]:.2f} to {fine["peak_surface_MPa"]:.2f} MPa
when subdivisions increase from four to eight ({change:+.2f}%). At eight
subdivisions, order 6 gives {by_setting[6, 8]["peak_surface_MPa"]:.2f} MPa.
The highest sampled peaks occur at the neck transition, r/R = 0.22.
Agreement of a particular setting with the saved solid-FEM peak does not
establish convergence. The highest-order displacement changes only from
{coarse["max_displacement_mm"]:.4f} to {fine["max_displacement_mm"]:.4f} mm
over the same span refinement; displacement stability does not certify a
local stress maximum.

## Discretization

The original **{report["input_sections"]} geometry/pressure sections** and
**{report["contour_points"]} contour points per section** remain unchanged.
Subdivisions refine the structural interpolation of that fixed polygonal
loft. They do not create a new aerodynamic solution or independent, finer
source geometry. Polynomial orders 2, 4 and 6 use subdivisions 1, 2, 4 and 8;
order 8 uses subdivisions 4 and 8. Four radial Gaussian points are used
throughout; this is not a quadrature- or contour-resolution study.

For s subdivisions and polynomial order p:

- Structural span elements: 50s.
- Structural section planes (element endpoints): 50s + 1.
- Quadratic radial nodes (including midpoints): 100s + 1.
- Displacement degrees of freedom: (100s + 1) × 3(p + 1)(p + 2)/2.

The total DOF count includes the clamped inner-section coefficients.
Free DOFs, radial nodes and exact surface sample counts are also in the CSV.
The 51/101/201/401 section planes therefore differ from the
101/201/401/801 quadratic radial nodes. Section count and subdivisions are
linked here, rather than independent refinement parameters.

## Recorded results

| Order | Subdivisions | Section planes | DOFs | Peak [MPa] | Preparation [s] | First call [s] | Repeated call [ms] |
|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for row in rows:
        text += (
            f"| {row['order']} | {row['span_subdivisions']} | "
            f"{row['structural_section_planes']} | {row['dofs']:,} | "
            f"{row['peak_surface_MPa']:.2f} | {row['preparation_median_s']:.3f} | "
            f"{row['cold_call_median_s']:.3f} | {row['warm_call_median_ms']:.2f} |\n"
        )
    text += f"""
Timing values are medians of **{report["cold_repeats"]} fresh preparations**
and **{report["warm_repeats"]} repeated public API calls** per setting,
with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. Preparation includes
geometry assembly, pressure projection, stiffness factorization and
recovery operators. The first-call column includes preparation and one
complete stress evaluation. Repeated calls reuse the preparation but
include public API geometry fingerprinting, load assembly, the solve,
full native stress/displacement recovery and section resultants.
The repeated-call error bars show the 10th–90th percentiles.
Raw timing samples are retained in JSON. Aerodynamic computation and the
extra common-grid comparison recovery are excluded from these timings;
the latter is recorded separately as `common_recovery_s`.

The optimization default is order 4/two subdivisions; the existing surface
comparison uses order 4/four subdivisions. These are the same solver
settings as before, measured here through the public API with the actual
stored pressures. Earlier prepared-model-only timings have a narrower scope.

## Sampling and checks

The peak column and top panels use native boundary samples at each element's
endpoints and midpoint, retaining both unaveraged traces at shared knots.
To separate changes in sampling from changes in the field, every solution
is also recovered at the **same {report["common_sample_planes"]} radial planes
and {report["common_sample_points"]:,} physical surface points**. At knots,
this common grid uses the outboard trace (inboard at the tip). Its sampled
peaks and the relative unweighted sample-vector RMS difference from the
order-8/eight-subdivision solution are recorded separately. That solution
is an internal comparison reference, not an exact solution.

![Radiale Spannungsverläufe auf einem gemeinsamen Raster](plots/radial_stress_refinement.png)

`samples/p*_s*.npz` stores the common-grid von Mises fields in MPa and radial
coordinates in m. The profiles above use the maximum over each common
contour. `results.csv` and `results.json` additionally record algebraic
residuals and independent stress/applied-load force and moment differences
at the cut nearest r/R = 0.24212. Small algebraic residuals do not establish
local stress convergence. `peak_converged` remains false.

## Reproduction

From the repository root:

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python validation/stress/analytical_refinement/run_study.py
MPLCONFIGDIR=/tmp/lfprop-mpl .venv/bin/python validation/stress/analytical_refinement/run_study.py --plot-only
```

PNG (300 dpi) and PDF figures are saved in `plots/`, using SciencePlots
with LaTeX disabled, 12 pt text, Set1 colors, German labels and no titles.

*Analytische Verfeinerungsstudie für APC 10×7E bei 7000 min⁻¹ unter
unveränderten Drucklasten: Einfluss der radialen Unterteilung und der
Polynomordnung auf die maximale von-Mises-Spannung sowie Vorbereitungs-
und Berechnungszeiten. Die lokale Spannungsspitze ist noch nicht als
netzunabhängig nachgewiesen.*
"""
    (HERE / "README.md").write_text(text)


def run(cold_repeats, warm_repeats):
    propeller = Propeller.from_file(ROOT / "Data/10x7E.pkl")
    load_path = ROOT / "validation/stress/solid_fem/loads.npz"
    with np.load(load_path) as saved:
        pressure, pressure_x = saved["pressure"], saved["x_nf"]
    source = SimpleNamespace(
        collective_deg=0.0,
        resolve_operating_point=lambda rpm, speed: (7000.0, 0.0),
    )
    section_points = np.asarray(propeller.geometry["airfoils"]).shape[1]
    input_sections = len(propeller.geometry["r"])
    tip_radius = float(np.max(propeller.geometry["r"]))
    common = common_surface(BladeStressCalculator(propeller))
    common_points = common.reshape(-1, 3)
    sample_dir = HERE / "samples"
    sample_dir.mkdir(exist_ok=True)
    report = dict(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        solver_sha256=hashlib.sha256(
            (ROOT / "src/LFProp/Analyze/enriched.py").read_bytes()
        ).hexdigest(),
        loads_sha256=hashlib.sha256(load_path.read_bytes()).hexdigest(),
        platform=platform.platform(),
        geometry_sha256=hashlib.sha256(
            (ROOT / "Data/10x7E.pkl").read_bytes()
        ).hexdigest(),
        python=platform.python_version(),
        numpy=np.__version__,
        thread_environment={
            name: os.environ.get(name)
            for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
        },
        cold_repeats=cold_repeats,
        warm_repeats=warm_repeats,
        input_sections=input_sections,
        contour_points=section_points,
        common_sample_planes=len(common),
        common_sample_points=len(common_points),
        tip_radius_m=tip_radius,
        rpm=7000,
        density_kg_m3=1700,
        youngs_modulus_Pa=21.37e9,
        poisson_ratio=0.35,
        radial_quadrature=4,
        geometry="Fixed original polygonal loft; no station deletion or remeshing",
        pressure="Fixed saved NeuralFoil pressure; no aerodynamic recomputation",
        peak_converged=False,
        cases=[],
    )
    common_fields = {}
    for order, subdivisions in SETTINGS:
        options = dict(
            pressure=pressure,
            pressure_x=pressure_x,
            order=order,
            span_subdivisions=subdivisions,
        )
        cold, prep = [], []
        for _ in range(cold_repeats):
            calc = BladeStressCalculator(propeller)
            start = perf_counter()
            result = calc.compute_enriched_stress(
                1700, source, 21.37e9, 0.35, **options
            )
            cold.append(perf_counter() - start)
            prep.append(result.metrics["preparation_seconds"])
        warm = []
        for _ in range(warm_repeats):
            start = perf_counter()
            result = calc.compute_enriched_stress(
                1700, source, 21.37e9, 0.35, **options
            )
            warm.append(perf_counter() - start)
            assert result.metrics["preparation_reused"]
        model = calc.prepare_enriched_stress(
            21.37e9,
            0.35,
            pressure_x=pressure_x,
            order=order,
            span_subdivisions=subdivisions,
        )
        recovery_start = perf_counter()
        common_vm = von_mises(
            model.recover_stress(common_points, result.generalized_displacement)
        )
        common_recovery_seconds = perf_counter() - recovery_start
        common_fields[order, subdivisions] = common_vm
        location = int(np.argmax(result.von_mises_stress))
        cut = int(np.argmin(abs(result.section_radius / tip_radius - 0.24212)))
        row = dict(
            order=order,
            span_subdivisions=subdivisions,
            input_sections=input_sections,
            contour_points=section_points,
            structural_section_planes=len(model.r),
            span_elements=len(model.r) - 1,
            quadratic_radial_nodes=model.nrad,
            dofs=model.ndof,
            free_dofs=model.ndof - model.fixed,
            factor_type=type(model.factor).__name__,
            native_surface_samples=len(result.points),
            peak_surface_MPa=float(result.von_mises_stress.max() / 1e6),
            peak_r_R=float(result.points[location, 1] / tip_radius),
            common_grid_peak_MPa=float(common_vm.max() / 1e6),
            max_displacement_mm=float(
                np.linalg.norm(result.displacement, axis=1).max() * 1e3
            ),
            relative_residual=result.metrics["relative_residual"],
            cut_r_R=float(result.section_radius[cut] / tip_radius),
            cut_force_relative_error=float(
                np.linalg.norm(
                    result.section_force[cut] - result.applied_section_force[cut]
                )
                / np.linalg.norm(result.applied_section_force[cut])
            ),
            cut_moment_relative_error=float(
                np.linalg.norm(
                    result.section_moment[cut] - result.applied_section_moment[cut]
                )
                / np.linalg.norm(result.applied_section_moment[cut])
            ),
            preparation_median_s=float(np.median(prep)),
            preparation_min_s=float(min(prep)),
            preparation_max_s=float(max(prep)),
            cold_call_median_s=float(np.median(cold)),
            warm_call_median_ms=float(np.median(warm) * 1e3),
            warm_call_p10_ms=float(np.percentile(warm, 10) * 1e3),
            warm_call_p90_ms=float(np.percentile(warm, 90) * 1e3),
            common_recovery_s=common_recovery_seconds,
            preparation_samples_s=prep,
            cold_call_samples_s=cold,
            warm_call_samples_s=warm,
        )
        report["cases"].append(row)
        np.savez_compressed(
            sample_dir / f"p{order}_s{subdivisions}.npz",
            r=common[:, 0, 1],
            common_vm_MPa=common_vm.reshape(common.shape[:2]) / 1e6,
        )
        write_tables(report)
        print(
            json.dumps(
                {
                    key: row[key]
                    for key in (
                        "order",
                        "span_subdivisions",
                        "structural_section_planes",
                        "dofs",
                        "peak_surface_MPa",
                        "preparation_median_s",
                        "warm_call_median_ms",
                    )
                }
            ),
            flush=True,
        )
        del model
    reference = common_fields[8, 8]
    report["comparison_reference"] = "order 8 / 8 subdivisions, not an exact solution"
    for row in report["cases"]:
        values = common_fields[row["order"], row["span_subdivisions"]]
        row["common_grid_relative_rms_difference"] = float(
            np.linalg.norm(values - reference) / np.linalg.norm(reference)
        )
    write_tables(report)
    return report


def plot(report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scienceplots  # noqa: F401
    from matplotlib.ticker import NullFormatter

    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.prop_cycle": plt.cycler(color=plt.colormaps["Set1"].colors),
        }
    )
    rows = report["cases"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    for order in (2, 4, 6, 8):
        group = sorted(
            [r for r in rows if r["order"] == order],
            key=lambda r: r["span_subdivisions"],
        )
        label = f"Ordnung {order}"
        axes[0, 0].plot(
            [r["span_subdivisions"] for r in group],
            [r["peak_surface_MPa"] for r in group],
            "o-",
            label=label,
        )
        axes[1, 0].plot(
            [r["dofs"] for r in group],
            [r["preparation_median_s"] for r in group],
            "o-",
            label=label,
        )
        axes[1, 1].errorbar(
            [r["dofs"] for r in group],
            [r["warm_call_median_ms"] for r in group],
            yerr=np.array(
                [
                    [r["warm_call_median_ms"] - r["warm_call_p10_ms"] for r in group],
                    [r["warm_call_p90_ms"] - r["warm_call_median_ms"] for r in group],
                ]
            ),
            fmt="o-",
            capsize=3,
            label=label,
        )
    for subdivisions in (4, 8):
        group = sorted(
            [r for r in rows if r["span_subdivisions"] == subdivisions],
            key=lambda r: r["order"],
        )
        axes[0, 1].plot(
            [r["order"] for r in group],
            [r["peak_surface_MPa"] for r in group],
            "o-",
            label=f"{subdivisions} Unterteilungen",
        )
    axes[0, 0].set(
        xscale="log",
        xlabel="Unterteilungen je radialem Intervall",
        ylabel="Maximale von-Mises-Spannung [MPa]",
    )
    axes[0, 0].set_xticks([1, 2, 4, 8], labels=["1", "2", "4", "8"])
    axes[0, 0].xaxis.set_minor_formatter(NullFormatter())
    intervals = report["input_sections"] - 1
    top = axes[0, 0].secondary_xaxis(
        "top", functions=(lambda s: intervals * s + 1, lambda n: (n - 1) / intervals)
    )
    top.set_xlabel("Anzahl struktureller Querschnittsebenen")
    top.set_xticks(
        [intervals * s + 1 for s in (1, 2, 4, 8)],
        labels=[str(intervals * s + 1) for s in (1, 2, 4, 8)],
    )
    top.minorticks_off()
    axes[0, 1].set(xlabel="Polynomordnung", ylabel="Maximale von-Mises-Spannung [MPa]")
    axes[0, 1].set_xticks([2, 4, 6, 8])
    axes[1, 0].set(
        xscale="log",
        yscale="log",
        xlabel="Anzahl Freiheitsgrade",
        ylabel="Vorbereitungszeit [s]",
    )
    axes[1, 1].set(
        xscale="log",
        yscale="log",
        xlabel="Anzahl Freiheitsgrade",
        ylabel="Berechnungszeit bei Wiederverwendung [ms]",
    )
    for axis in axes.flat:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=12)
    output = HERE / "plots"
    output.mkdir(exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(
            output / f"analytical_refinement.{suffix}", dpi=300, bbox_inches="tight"
        )
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for order, subdivisions in ((4, 2), (4, 4), (6, 8), (8, 8)):
        with np.load(HERE / "samples" / f"p{order}_s{subdivisions}.npz") as sample:
            axis.plot(
                sample["r"] / report["tip_radius_m"],
                sample["common_vm_MPa"].max(axis=1),
                label=f"Ordnung {order}, {subdivisions} Unterteilungen",
            )
    axis.set(
        xlabel="Radialposition $r/R$ [-]", ylabel="Maximale von-Mises-Spannung [MPa]"
    )
    axis.grid(alpha=0.2)
    axis.legend(fontsize=12)
    for suffix in ("png", "pdf"):
        fig.savefig(
            output / f"radial_stress_refinement.{suffix}", dpi=300, bbox_inches="tight"
        )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--cold-repeats", type=int, default=3)
    parser.add_argument("--warm-repeats", type=int, default=11)
    args = parser.parse_args()
    if args.cold_repeats < 1 or args.warm_repeats < 1:
        parser.error("Repeat counts must be positive.")
    report = (
        json.loads((HERE / "results.json").read_text())
        if args.plot_only
        else run(args.cold_repeats, args.warm_repeats)
    )
    write_summary(report)
    plot(report)


if __name__ == "__main__":
    main()
