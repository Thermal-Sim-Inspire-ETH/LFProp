"""Write per-series metrics, overview plots, and a browsable comparison report."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
from bemt_uiuc_latest import OUTPUT, summarize
from cycler import cycler


def main():
    metadata = json.loads((OUTPUT / "metadata.json").read_text())
    metadata["package_versions"] = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "scipy", "torch", "aerosandbox", "neuralfoil")
    }
    (OUTPUT / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (OUTPUT / "source_sha256.json").write_text(
        json.dumps(
            {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted((OUTPUT / "raw").glob("*.txt"))
            },
            indent=2,
        )
    )
    frame = pd.read_csv(OUTPUT / "comparison.csv")
    series = []
    for filename, group in frame.groupby("file"):
        metrics = summarize(group)
        metrics["file"] = filename
        metrics["rpm_min"] = group.rpm.min()
        metrics["rpm_max"] = group.rpm.max()
        metrics["J_min"] = group.J.min()
        metrics["J_max"] = group.J.max()
        series.append(metrics)
    pd.concat(series, ignore_index=True).to_csv(
        OUTPUT / "series_metrics.csv", index=False
    )
    metrics = pd.read_csv(OUTPUT / "metrics.csv")
    aggregate_frame = frame.copy()
    aggregate_frame["propeller"] = "All APC"
    aggregate = summarize(aggregate_frame)
    aggregate.to_csv(OUTPUT / "aggregate_metrics.csv", index=False)
    family_frame = frame.copy()
    family_frame["propeller"] = (
        family_frame.key.str.split("_")
        .str[0]
        .map({"apce": "Thin Electric", "apcsf": "Slow Flyer", "apcsp": "Sport"})
    )
    summarize(family_frame).to_csv(OUTPUT / "family_metrics.csv", index=False)
    frame.loc[frame.error.fillna("").ne("")].to_csv(
        OUTPUT / "failed_points.csv", index=False
    )
    with (
        plt.style.context(["science", "no-latex"]),
        plt.rc_context(
            {
                "font.size": 12,
                "axes.prop_cycle": cycler(color=plt.get_cmap("Set1").colors),
            }
        ),
    ):
        for kind, german in [("dynamic", "Windkanal"), ("static", "Statisch")]:
            selected = (
                metrics[metrics.kind == kind]
                .pivot(index="propeller", columns="coefficient", values="mape")
                .sort_values("CT")
            )
            fig, axes = plt.subplots(1, 2, figsize=(12, 16), sharey=True)
            y = np.arange(len(selected))
            for ax, coefficient in zip(axes, ["CT", "CQ"], strict=True):
                ax.barh(
                    y,
                    selected[coefficient],
                    color=plt.get_cmap("Set1")(0 if coefficient == "CT" else 1),
                )
                ax.set_yticks(y, selected.index)
                ax.set_xlabel(f"Mittlerer absoluter Fehler $C_{coefficient[1]}$ [%]")
                ax.text(0.98, 0.01, german, ha="right", transform=ax.transAxes)
                ax.grid(axis="x", alpha=0.3)
            fig.tight_layout()
            for ext in ["png", "pdf"]:
                fig.savefig(
                    OUTPUT / "plots" / f"{kind}_errors.{ext}",
                    dpi=300,
                    bbox_inches="tight",
                )
            plt.close(fig)
    lines = [
        "# APC BEMT versus UIUC, Volume 1",
        "",
        f"Current production BEMT evaluated at {len(frame):,} measured conditions for {frame.propeller.nunique()} APC propellers in {frame.file.nunique()} files. Static and wind-tunnel runs are kept separate. No parameters were fitted.",
        "",
        "[UIUC source index](https://m-selig.ae.illinois.edu/props/volume-1/propDB-volume-1.html). Inputs are cached in `raw/`; exact file mappings are in `manifest.json`.",
        "",
        "Each blade uses its matching current-schema PropGen reconstruction from `/home/dpusino/PropGen/Data/APC Dicts`. These models are not metrology of the tested specimens. Geometry hashes are recorded in `geometry_sha256.json`. Sport, Slow Flyer and Thin Electric are distinct matches. Carbon Fiber and Free Flight have no matched local geometry and are excluded (5 propellers).",
        "",
        "The 9×4.5E 6017 RPM link (`apce_9x4.5_jb0999_6017.txt`) returns HTTP 404 and is excluded. The other 446 files are included.",
        "",
        "`CT = T / (rho n² D⁴)`, `CQ = Q / (rho n² D⁵) = CP / (2π)`, with n in revolutions per second. Each dynamic file uses its listed test RPM; static points use their individual measured RPM.",
        "",
        "The solver uses default wake swirl, confidence-based root handling, Prandtl losses, and NeuralFoil xxxlarge with n_crit=9 and natural transition. Optional section corrections remain at defaults (off). Geometry-scoped aerodynamic caching is enabled. Boundary-layer calculations are disabled; integrated thrust/torque use the same aerodynamic coefficients. Environment: rho=1.225 kg/m³, mu=1.81e-5 Pa s, speed of sound=343 m/s. Test-specific atmospheric properties and specimen uncertainty are not available in the plain-text files.",
        "",
        "MAE, RMSE, and signed bias cover all successful points, including negative thrust. MAPE and percentage bias use only CT_UIUC > 0.01 and CQ_UIUC > 0.001 to avoid division by near-zero loads. Positive bias means overprediction. Failures are counted and listed in `failed_points.csv`. Aggregates below weight each measurement point equally; the per-propeller table prevents large files from hiding individual failures.",
        "",
        "## Overall errors",
        "",
        "| Conditions | Coefficient | Valid points | RMSE | Bias | MAPE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in aggregate.itertuples():
        lines.append(
            f"| {row.kind} | {row.coefficient} | {row.valid}/{row.points} | {row.rmse:.5f} | {row.bias:+.5f} | {row.mape:.1f}% |"
        )
    lines += [
        "",
        "![BEMT und UIUC: Schub- und Drehmomentbeiwerte aller Propeller.](plots/all_props_parity.png)",
        "",
        "[All 58 propeller comparison pages (PDF)](plots/all_props_comparison.pdf).",
        "",
        "## Per-propeller comparisons",
        "",
        "German figure labels follow repository plotting preferences. Each figure compares CT and CQ: the upper row shows wind-tunnel advance-ratio curves (color identifies the exact RPM/file; lines are BEMT, circles UIUC); the lower row shows the static RPM sweep.",
        "",
        "| Propeller | Wind-tunnel CT MAPE | Wind-tunnel CQ MAPE | Static CT MAPE | Static CQ MAPE | Figure |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name in sorted(frame.propeller.unique()):
        selected = metrics[metrics.propeller == name].set_index(["kind", "coefficient"])
        values = [
            selected.loc[(k, c), "mape"]
            for k in ["dynamic", "static"]
            for c in ["CT", "CQ"]
        ]
        lines.append(
            "| "
            + name
            + " | "
            + " | ".join(f"{v:.1f}%" for v in values)
            + f" | [PNG](plots/{name}_comparison.png), [PDF](plots/{name}_comparison.pdf) |"
        )
    lines += [
        "",
        "Full numerical results: `comparison.csv`; per-propeller metrics: `metrics.csv`; per-file/RPM metrics: `series_metrics.csv`; solver and source metadata: `metadata.json`.",
        "",
        "Reproduce with `MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python validation/bemt_uiuc_latest.py`, then `.venv/bin/python validation/summarize_uiuc_latest.py`. Existing per-propeller result files are reused; remove those files to recompute after a solver/geometry change.",
    ]
    (OUTPUT / "README.md").write_text("\n".join(lines) + "\n")
    print(aggregate.to_string(index=False))
    print("Failures:", len(frame[frame.error.fillna("").ne("")]))


if __name__ == "__main__":
    main()
