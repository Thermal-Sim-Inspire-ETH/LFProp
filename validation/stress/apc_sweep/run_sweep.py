"""Reproduce the APC FEM/enriched peak-stress and peak-location comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
from cycler import cycler
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from LFProp import Propeller
from LFProp.Analyze import BEMT, BladeStressCalculator
from LFProp.Analyze._aerodynamic_cache import BEMTAerodynamicCache
from LFProp.Analyze._structural_pressure import surface_pressure_batch

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CATALOG = ROOT / "standalone/lfprop-lite/src/lfprop_lite/data/apc"
BLADES = (
    "8x4E",
    "8x6E",
    "9x45E",
    "9x6E",
    "10x5E",
    "10x6E",
    "10x7E",
    "10x8E",
    "11x7E",
    "12x6E",
    "12x8E",
)
RPMS = (3000, 4000, 5000, 6000, 7000)
DENSITY, MODULUS, POISSON = 1700.0, 21.37e9, 0.35
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "p", "*")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(blade, rpms, directory, mesh_scale, subdivisions):
    directory.mkdir(parents=True, exist_ok=True)
    settings = dict(
        blade=blade,
        rpms=list(rpms),
        v_inf_m_s=0.0,
        density_kg_m3=DENSITY,
        youngs_modulus_Pa=MODULUS,
        poisson_ratio=POISSON,
        mesh_scale=mesh_scale,
        radial_stride=1,
        profile_stride=2,
        enriched_order=4,
        enriched_span_subdivisions=subdivisions,
        geometry_sha256=sha256(CATALOG / f"{blade}.npz"),
        solid_worker_sha256=sha256(ROOT / "src/LFProp/Analyze/_solid_worker.py"),
        batch_worker_sha256=sha256(HERE / "solve_batch.py"),
        enriched_source_sha256=sha256(ROOT / "src/LFProp/Analyze/enriched.py"),
    )
    metadata_path = directory / "preparation.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata["settings"] == settings:
            print(f"REUSE {blade}", flush=True)
            return metadata
        raise ValueError(
            f"Settings changed for {directory}; use a new output directory"
        )

    started = time.perf_counter()
    with np.load(CATALOG / f"{blade}.npz", allow_pickle=False) as data:
        propeller = Propeller({key: data[key].copy() for key in data.files})
    calculator = BladeStressCalculator(propeller)
    bemt = BEMT(
        propeller,
        rpms,
        v_inf=0.0,
        calculate_boundary_layer=False,
        aerodynamic_cache=BEMTAerodynamicCache(inference_device="cpu"),
    )
    bemt_seconds = time.perf_counter() - started
    started = time.perf_counter()
    pressures, pressure_x, confidence = surface_pressure_batch(
        calculator, [(bemt, float(rpm), 0.0) for rpm in rpms]
    )
    pressure_seconds = time.perf_counter() - started
    sections = calculator._section_geometry()
    geometry = calculator.geometry
    np.savez_compressed(
        directory / "solid_inputs.npz",
        r=geometry["r"],
        airfoils=geometry["airfoils"],
        pressure=pressures[0],
        pressure_x=pressure_x,
        confidence=confidence[0],
        profiles=np.asarray(sections.profiles),
        centroids=sections.centroids,
        **{key: geometry[key] for key in ("chord", "twist", "sweep", "rake")},
    )
    np.savez_compressed(
        directory / "batch_loads.npz",
        rpms=np.asarray(rpms, dtype=float),
        pressure=pressures,
        confidence=confidence,
    )
    config = dict(
        density=DENSITY,
        youngs_modulus=MODULUS,
        poisson_ratio=POISSON,
        rpm=float(rpms[0]),
        mesh_scale=mesh_scale,
        radial_stride=1,
        profile_stride=2,
        load="combined",
        mesh_file=None,
    )
    (directory / "solid_config.json").write_text(json.dumps(config, indent=2) + "\n")
    started = time.perf_counter()
    model = calculator.prepare_enriched_stress(
        MODULUS,
        POISSON,
        pressure_x=pressure_x,
        order=4,
        span_subdivisions=subdivisions,
        recovery_device="cpu",
        solve_device="cpu",
    )
    enriched_preparation_seconds = time.perf_counter() - started
    # Solve separately to measure actual per-case evaluation times.
    results, records = [], []
    for i, rpm in enumerate(rpms):
        started = time.perf_counter()
        result = model.solve(DENSITY, rpm, pressures[i], recover_displacement=False)
        seconds = time.perf_counter() - started
        peak = int(np.argmax(result.von_mises_stress))
        results.append(result)
        records.append(
            dict(
                rpm=float(rpm),
                peak_surface_MPa=float(result.von_mises_stress[peak] / 1e6),
                peak_point_m=result.points[peak].tolist(),
                case_seconds=seconds,
                relative_residual=result.metrics["relative_residual"],
                pressure_force_N=result.metrics["pressure_force_N"],
                body_force_N=result.metrics["body_force_N"],
                minimum_pressure_confidence=float(np.nanmin(confidence[i])),
                thrust_N=float(bemt.performance_for(float(rpm), 0.0).thrust),
            )
        )
    np.savez_compressed(
        directory / "enriched_results.npz",
        points=results[0].points,
        von_mises_stress=np.stack([r.von_mises_stress for r in results]),
        generalized_displacement=np.stack(
            [r.generalized_displacement for r in results]
        ),
        rpms=np.asarray(rpms, dtype=float),
    )
    metadata = dict(
        settings=settings,
        bemt_seconds=bemt_seconds,
        pressure_seconds=pressure_seconds,
        enriched_preparation_seconds=enriched_preparation_seconds,
        tip_radius_m=float(geometry["tip_radius"]),
        clamp_radius_m=float(geometry["r"][0]),
        geometry_catalog=json.loads((CATALOG / "catalog.json").read_text())[blade],
        cases=records,
    )
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        f"PREPARED {blade}: BEMT {bemt_seconds:.2f}s, pressure {pressure_seconds:.2f}s, "
        f"enriched preparation {enriched_preparation_seconds:.2f}s",
        flush=True,
    )
    return metadata


def run_fem(directory, image):
    if (directory / "batch_metrics.json").exists():
        print(f"REUSE FEM {directory.name}", flush=True)
        return
    command = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "XDG_CACHE_HOME=/tmp/lfprop-cache",
        "-e",
        "OMP_NUM_THREADS=4",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-v",
        f"{directory}:/work",
        "-v",
        f"{ROOT / 'src/LFProp/Analyze/_solid_worker.py'}:/solver.py:ro",
        "-v",
        f"{HERE / 'solve_batch.py'}:/batch.py:ro",
        "-w",
        "/work",
        image,
        "python3",
        "/batch.py",
    ]
    started = time.perf_counter()
    with (directory / "solver.log").open("w") as log:
        subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800
        )
    path = directory / "batch_metrics.json"
    metrics = json.loads(path.read_text())
    metrics["wall_seconds_including_container"] = time.perf_counter() - started
    path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(
        f"FEM DONE {directory.name}: {metrics['cells']:,} cells, "
        f"{metrics['wall_seconds_including_container']:.1f}s for {len(metrics['cases'])} cases",
        flush=True,
    )


def collect(output, blades, rpms):
    rows, timings = [], []
    for blade in blades:
        directory = output / "cases" / blade
        preparation = json.loads((directory / "preparation.json").read_text())
        fem = json.loads((directory / "batch_metrics.json").read_text())
        assert len(preparation["cases"]) == len(fem["cases"]) == len(rpms)
        for enriched, solid in zip(preparation["cases"], fem["cases"], strict=True):
            assert enriched["rpm"] == solid["rpm"]
            epoint, fpoint = (
                np.array(enriched["peak_point_m"]),
                np.array(solid["peak_point_m"]),
            )
            distance = float(np.linalg.norm(epoint - fpoint) * 1000)
            row = dict(
                blade=blade,
                rpm=solid["rpm"],
                v_inf_m_s=0.0,
                fem_max_stress_MPa=solid["peak_surface_MPa"],
                enriched_max_stress_MPa=enriched["peak_surface_MPa"],
                relative_stress_error_percent=100
                * (enriched["peak_surface_MPa"] / solid["peak_surface_MPa"] - 1),
                peak_location_distance_mm=distance,
                peak_location_distance_percent_R=distance
                / (preparation["tip_radius_m"] * 1000)
                * 100,
                radial_peak_distance_mm=float(abs(epoint[1] - fpoint[1]) * 1000),
                fem_cells=fem["cells"],
                fem_displacement_dofs=fem["displacement_dofs"],
                fem_residual=solid["relative_residual"],
                enriched_residual=enriched["relative_residual"],
                fem_case_seconds=solid["case_seconds"],
                enriched_case_seconds=enriched["case_seconds"],
                minimum_pressure_confidence=enriched["minimum_pressure_confidence"],
                peak_converged=False,
            )
            for label, point in (("fem", fpoint), ("enriched", epoint)):
                for axis, value in zip("xyz", point, strict=True):
                    row[f"{label}_peak_{axis}_mm"] = float(value * 1000)
            rows.append(row)
        timings.append(
            dict(
                blade=blade,
                cells=fem["cells"],
                dofs=fem["displacement_dofs"],
                fem_setup_seconds=fem["setup_seconds"],
                fem_wall_seconds=fem["wall_seconds_including_container"],
                fem_median_case_seconds=float(
                    np.median([c["case_seconds"] for c in fem["cases"]])
                ),
                enriched_preparation_seconds=preparation[
                    "enriched_preparation_seconds"
                ],
                bemt_seconds=preparation["bemt_seconds"],
                pressure_seconds=preparation["pressure_seconds"],
                rhs_relative_error_vs_production=fem[
                    "rhs_relative_error_vs_production"
                ],
                tensor_load_linearity_error=fem["tensor_load_linearity_error"],
            )
        )
    data = pd.DataFrame(rows)
    if data.duplicated(["blade", "rpm"]).any() or len(data) != len(blades) * len(rpms):
        raise ValueError("Incomplete or duplicated sweep")
    data.to_csv(output / "results.csv", index=False)
    pd.DataFrame(timings).to_csv(output / "timings.csv", index=False)
    return data


def plot(data, output):
    plots = output / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    colors = plt.get_cmap("Set1").colors
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 12,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "legend.title_fontsize": 12,
            "text.usetex": False,
            "axes.prop_cycle": cycler(color=colors),
        }
    )
    rpms = sorted(data.rpm.unique())
    blades = [name for name in BLADES if name in set(data.blade)]
    color_by_rpm = {rpm: colors[i % len(colors)] for i, rpm in enumerate(rpms)}
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    fig.subplots_adjust(left=0.11, right=0.70, bottom=0.13, top=0.97)
    upper = (
        max(data.fem_max_stress_MPa.max(), data.enriched_max_stress_MPa.max()) * 1.07
    )
    ax.plot([0, upper], [0, upper], "--", color="0.35", linewidth=1, zorder=0)
    for blade, marker in zip(blades, MARKERS, strict=False):
        subset = data[data.blade == blade]
        ax.scatter(
            subset.fem_max_stress_MPa,
            subset.enriched_max_stress_MPa,
            c=[color_by_rpm[rpm] for rpm in subset.rpm],
            marker=marker,
            s=42,
            edgecolors="0.18",
            linewidths=0.4,
            zorder=3,
        )
    ax.set(
        xlim=(0, upper),
        ylim=(0, upper),
        xlabel="FEM peak von Mises stress [MPa]",
        ylabel="Enriched peak von Mises stress [MPa]",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.text(0.04, 0.95, f"{len(data)} cases", transform=ax.transAxes, va="top")
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=marker,
            color="0.25",
            markersize=6,
            label=name.replace("x", " × ").replace("45E", "4.5E"),
        )
        for name, marker in zip(blades, MARKERS, strict=False)
    ]
    fig.legend(
        handles=handles,
        title="APC blade",
        loc="upper left",
        bbox_to_anchor=(0.72, 0.98),
        frameon=False,
        borderaxespad=0,
    )
    rpm_handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            color=color_by_rpm[rpm],
            markersize=6,
            label=f"{rpm:,.0f}",
        )
        for rpm in rpms
    ]
    fig.legend(
        handles=rpm_handles,
        title="RPM",
        loc="upper left",
        bbox_to_anchor=(0.72, 0.43),
        frameon=False,
        borderaxespad=0,
    )
    fig.legend(
        handles=[Line2D([], [], linestyle="--", color="0.35", label="Equal peaks")],
        loc="lower left",
        bbox_to_anchor=(0.72, 0.06),
        frameon=False,
        borderaxespad=0,
    )
    for extension in ("png", "pdf"):
        fig.savefig(
            plots / f"peak_stress_scatter.{extension}", dpi=300, bbox_inches="tight"
        )
    plt.close(fig)

    distance = data.peak_location_distance_mm.to_numpy()
    median = float(np.median(distance))
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    bins = np.linspace(0, max(np.ceil(distance.max() * 1.05), 1.0), 13)
    counts, _, _ = ax.hist(
        distance, bins=bins, color=colors[1], edgecolor="white", linewidth=0.7
    )
    assert counts.sum() == len(data)
    ax.axvline(
        median,
        color="0.2",
        linestyle="--",
        linewidth=1.2,
        label=f"Median: {median:.2f} mm",
    )
    ax.set(
        xlabel="3D peak-location distance [mm]",
        ylabel="Number of cases",
        xlim=(0, bins[-1]),
    )
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False, loc="upper right", title=f"{len(data)} cases")
    for extension in ("png", "pdf"):
        fig.savefig(
            plots / f"peak_location_distance_histogram.{extension}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)

    error = data.enriched_max_stress_MPa - data.fem_max_stress_MPa
    summary = dict(
        case_count=len(data),
        blade_count=len(blades),
        rpms=[float(r) for r in rpms],
        mean_absolute_stress_error_percent=float(
            data.relative_stress_error_percent.abs().mean()
        ),
        mean_signed_stress_error_percent=float(
            data.relative_stress_error_percent.mean()
        ),
        stress_RMSE_MPa=float(np.sqrt(np.mean(error**2))),
        maximum_absolute_stress_error_percent=float(
            data.relative_stress_error_percent.abs().max()
        ),
        median_peak_location_distance_mm=median,
        p95_peak_location_distance_mm=float(np.percentile(distance, 95)),
        maximum_peak_location_distance_mm=float(distance.max()),
        peak_distance_definition="3D Euclidean distance on the undeformed blade between independently sampled surface von Mises maxima",
        peak_converged=False,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--blades", nargs="+", choices=BLADES, default=list(BLADES))
    parser.add_argument("--rpms", nargs="+", type=int, default=list(RPMS))
    parser.add_argument("--mesh-scale", type=float, default=1.0)
    parser.add_argument("--span-subdivisions", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--docker-image", default="dolfinx/dolfinx:stable")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        plot(pd.read_csv(output / "results.csv"), output)
        return
    started = time.perf_counter()
    image_id = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", args.docker_image],
        text=True,
    ).strip()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pending = []
        for blade in args.blades:
            directory = output / "cases" / blade
            prepare(
                blade, args.rpms, directory, args.mesh_scale, args.span_subdivisions
            )
            pending.append(pool.submit(run_fem, directory, args.docker_image))
        for future in as_completed(pending):
            future.result()
    data = collect(output, args.blades, args.rpms)
    plot(data, output)
    provenance = dict(
        image=args.docker_image,
        image_id=image_id,
        elapsed_seconds=time.perf_counter() - started,
        jobs=args.jobs,
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        script_sha256=sha256(Path(__file__)),
        batch_worker_sha256=sha256(HERE / "solve_batch.py"),
        solid_worker_sha256=sha256(ROOT / "src/LFProp/Analyze/_solid_worker.py"),
        numpy_version=np.__version__,
        matplotlib_version=matplotlib.__version__,
        plot_style="science, no-latex; 12 pt; Set1; English; no titles",
    )
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
