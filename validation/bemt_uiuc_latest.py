"""Compare production BEMT CT/CQ to cached UIUC APC measurements.

Download inputs listed in uiuc_latest/manifest.json first, then run this script.
Uses local PropGen geometry files recorded in the manifest, with no fitting.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/lfprop-mpl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
from cycler import cycler
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "validation/uiuc_latest"


def run_prop(case, destination_dir=None):
    from LFProp import Propeller
    from LFProp.Analyze import BEMT, BEMTAerodynamicCache, Environment, Simulation
    from LFProp.geometry import load_propeller_geometry

    destination = (
        OUTPUT / "results" if destination_dir is None else Path(destination_dir)
    ) / f"{case['key']}.csv"
    if destination.exists():
        return case["key"], len(pd.read_csv(destination)), "cached"
    prop = Propeller(
        load_propeller_geometry(case["geometry"]),
        Environment(),
        Simulation(revolutions=1, timesteps_per_revolution=12, device="cpu"),
    )
    cache = BEMTAerodynamicCache()
    rows = []
    unavailable = json.loads((OUTPUT / "unavailable_sources.json").read_text())
    for filename in case["files"]:
        if filename in unavailable:
            continue
        data = np.loadtxt(OUTPUT / "raw" / filename, skiprows=1, ndmin=2)
        static = "_static_" in filename
        for point, values in enumerate(data):
            if static:
                rpm, ct, cp = values[:3]
                j = 0.0
            else:
                j, ct, cp = values[:3]
                rpm = float(Path(filename).stem.split("_")[-1])
            row = dict(
                propeller=case["name"],
                key=case["key"],
                kind="static" if static else "dynamic",
                file=filename,
                point=point,
                rpm=rpm,
                J=j,
                CT_uiuc=ct,
                CQ_uiuc=cp / (2 * np.pi),
                CT_bemt=np.nan,
                CQ_bemt=np.nan,
                error="",
            )
            try:
                performance = BEMT(
                    prop,
                    rpm=float(rpm),
                    J=float(j),
                    calculate_boundary_layer=False,
                    aerodynamic_cache=cache,
                ).performance_for()
                row.update(
                    CT_bemt=performance.thrust_coefficient,
                    CQ_bemt=performance.torque_coefficient,
                )
                if not np.isfinite([row["CT_bemt"], row["CQ_bemt"]]).all():
                    row["error"] = "nonfinite performance"
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
        print(f"Finished {filename}: {len(rows)} points", flush=True)
    pd.DataFrame(rows).to_csv(destination, index=False)
    return case["key"], len(rows), sum(bool(row["error"]) for row in rows)


def summarize(frame):
    metrics = []
    for (name, kind), group in frame.groupby(["propeller", "kind"]):
        for coefficient in ("CT", "CQ"):
            valid = np.isfinite(group[f"{coefficient}_bemt"]) & group.error.fillna(
                ""
            ).eq("")
            subset = group[valid]
            err = subset[f"{coefficient}_bemt"] - subset[f"{coefficient}_uiuc"]
            mask = (subset.CT_uiuc > 0.01) & (subset.CQ_uiuc > 0.001)
            relative = err[mask] / subset.loc[mask, f"{coefficient}_uiuc"] * 100
            metrics.append(
                dict(
                    propeller=name,
                    kind=kind,
                    coefficient=coefficient,
                    points=len(group),
                    valid=int(valid.sum()),
                    percentage_points=int(mask.sum()),
                    rmse=np.sqrt(np.mean(err**2)),
                    mae=np.mean(abs(err)),
                    bias=np.mean(err),
                    mape=float(abs(relative).mean()),
                    bias_pct=float(relative.mean()),
                )
            )
    return pd.DataFrame(metrics)


def plot(frame):
    folder = OUTPUT / "plots"
    folder.mkdir(exist_ok=True)
    with (
        PdfPages(folder / "all_props_comparison.pdf") as pdf,
        plt.style.context(["science", "no-latex"]),
        plt.rc_context(
            {
                "font.size": 12,
                "axes.prop_cycle": cycler(color=plt.get_cmap("Set1").colors),
            }
        ),
    ):
        for name, group in frame.groupby("propeller"):
            fig, axes = plt.subplots(2, 2, figsize=(13, 9))
            for col, coefficient in enumerate(("CT", "CQ")):
                ax = axes[0, col]
                dynamic = group[group.kind == "dynamic"]
                for index, (filename, series) in enumerate(dynamic.groupby("file")):
                    color = plt.get_cmap("Set1")(index % 9)
                    rpm = series.rpm.iloc[0]
                    ax.plot(
                        series.J,
                        series[f"{coefficient}_uiuc"],
                        "o",
                        color=color,
                        fillstyle="none",
                        markersize=3,
                    )
                    ax.plot(
                        series.J,
                        series[f"{coefficient}_bemt"],
                        "-",
                        color=color,
                        label=f"{rpm:.0f}",
                    )
                ax.set_xlabel(r"Fortschrittsgrad $J$ [–]")
                ax.legend(
                    title=r"Drehzahl [min$^{-1}$]",
                    ncol=4,
                    fontsize=12,
                    loc="lower left",
                    bbox_to_anchor=(0, 1.02),
                    borderaxespad=0,
                )
                ax.text(
                    0.03,
                    0.03,
                    f"APC {name}\nLinien: BEMT; Kreise: UIUC",
                    transform=ax.transAxes,
                )
                ax = axes[1, col]
                static = group[group.kind == "static"].sort_values("rpm")
                ax.plot(
                    static.rpm,
                    static[f"{coefficient}_uiuc"],
                    "o",
                    fillstyle="none",
                    label="UIUC-Messung",
                )
                ax.plot(
                    static.rpm, static[f"{coefficient}_bemt"], "-", label="LFProp BEMT"
                )
                ax.set_xlabel(r"Drehzahl [min$^{-1}$]")
                ax.legend()
                for axis in axes[:, col]:
                    axis.set_ylabel(
                        r"Schubbeiwert $C_T$ [–]"
                        if coefficient == "CT"
                        else r"Drehmomentbeiwert $C_Q$ [–]"
                    )
                    axis.axhline(0, color="0.6", linewidth=0.5)
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            for ext in ("png", "pdf"):
                fig.savefig(
                    folder / f"{name}_comparison.{ext}", dpi=300, bbox_inches="tight"
                )
            plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        for ax, coefficient in zip(axes, ("CT", "CQ"), strict=True):
            for kind, label in [("dynamic", "Windkanal"), ("static", "Statisch")]:
                data = frame[frame.kind == kind]
                ax.scatter(
                    data[f"{coefficient}_uiuc"],
                    data[f"{coefficient}_bemt"],
                    s=4,
                    alpha=0.35,
                    label=label,
                )
            limits = ax.get_xlim()
            ax.plot(limits, limits, "k--", linewidth=1)
            ax.set_xlabel(f"UIUC $C_{coefficient[1]}$ [–]")
            ax.set_ylabel(f"BEMT $C_{coefficient[1]}$ [–]")
            ax.legend()
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(
                folder / f"all_props_parity.{ext}", dpi=300, bbox_inches="tight"
            )
        plt.close(fig)


def main():
    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    (OUTPUT / "results").mkdir(exist_ok=True)
    matched = [case for case in manifest if case["geometry"]]
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(run_prop, case) for case in matched]
        for future in as_completed(futures):
            print(future.result(), flush=True)
    frame = pd.concat(
        [pd.read_csv(OUTPUT / "results" / f"{case['key']}.csv") for case in matched],
        ignore_index=True,
    )
    frame.to_csv(OUTPUT / "comparison.csv", index=False)
    summarize(frame).to_csv(OUTPUT / "metrics.csv", index=False)
    fingerprints = {
        case["name"]: hashlib.sha256(Path(case["geometry"]).read_bytes()).hexdigest()
        for case in matched
    }
    (OUTPUT / "geometry_sha256.json").write_text(json.dumps(fingerprints, indent=2))
    plot(frame)
    print(f"Complete: {len(frame)} points, {len(matched)} propellers", flush=True)


if __name__ == "__main__":
    main()
