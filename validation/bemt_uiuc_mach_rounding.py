"""Isolate historical integer Mach polar bins on the full cached UIUC sweep."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from unittest.mock import patch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/lfprop-mpl")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
from bemt_uiuc_latest import OUTPUT as BASELINE
from bemt_uiuc_latest import run_prop, summarize
from cycler import cycler

OUTPUT = BASELINE.parent / "uiuc_mach_rounding"


def rounded_case(case):
    from LFProp.Analyze.section import SectionForces

    original = SectionForces._coefficient_table_key

    def integer_key(self, reynolds_number, mach_number, model_size=None):
        reynolds, _, model = original(self, reynolds_number, mach_number, model_size)
        return reynolds, round(mach_number, 0), model

    with patch.object(SectionForces, "_coefficient_table_key", integer_key):
        return run_prop(case, OUTPUT / "results")


def aggregate(frame, family=False):
    data = frame.copy()
    data["propeller"] = data.key.str.split("_").str[0] if family else "All APC"
    return summarize(data)


def report(current, rounded):
    keys = ["key", "file", "point"]
    paired = current.merge(
        rounded, on=keys, suffixes=("_current", "_integer"), validate="one_to_one"
    )
    assert len(paired) == len(current) == 7183
    for col in ["rpm", "J", "CT_uiuc", "CQ_uiuc"]:
        np.testing.assert_array_equal(
            paired[col + "_current"], paired[col + "_integer"]
        )
    paired.to_csv(OUTPUT / "paired_points.csv", index=False)
    metric_keys = ["propeller", "kind", "coefficient"]
    tables = {}
    for name, a, b in [
        ("aggregate", aggregate(current), aggregate(rounded)),
        ("family", aggregate(current, True), aggregate(rounded, True)),
        ("propeller", summarize(current), summarize(rounded)),
    ]:
        table = a.merge(
            b, on=metric_keys, suffixes=("_current", "_integer"), validate="one_to_one"
        )
        for metric in ["rmse", "mae", "mape", "bias"]:
            table[metric + "_change"] = (
                table[metric + "_integer"] - table[metric + "_current"]
            )
        table.to_csv(OUTPUT / f"{name}_metrics.csv", index=False)
        tables[name] = table
    series = []
    for filename, a in current.groupby("file"):
        b = rounded[rounded.file == filename]
        table = summarize(a).merge(
            summarize(b), on=metric_keys, suffixes=("_current", "_integer")
        )
        table["file"] = filename
        series.append(table)
    pd.concat(series, ignore_index=True).to_csv(
        OUTPUT / "series_metrics.csv", index=False
    )
    plots = OUTPUT / "plots"
    plots.mkdir(exist_ok=True)
    with (
        plt.style.context(["science", "no-latex"]),
        plt.rc_context(
            {
                "font.size": 12,
                "axes.prop_cycle": cycler(color=plt.get_cmap("Set1").colors),
            }
        ),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for axis, kind, label in zip(
            axes, ["dynamic", "static"], ["Windkanal", "Statisch"], strict=True
        ):
            rows = (
                tables["aggregate"]
                .set_index(["kind", "coefficient"])
                .loc[kind]
                .loc[["CT", "CQ"]]
            )
            x = np.arange(2)
            axis.bar(
                x - 0.18, rows.mape_current, width=0.36, label="Ma auf 0,01 gerundet"
            )
            axis.bar(
                x + 0.18, rows.mape_integer, width=0.36, label="Ma ganzzahlig gerundet"
            )
            axis.set_xticks(x, [r"$C_T$", r"$C_Q$"])
            axis.set_ylabel("Mittlerer absoluter Fehler [%]")
            axis.text(0.98, 0.97, label, ha="right", va="top", transform=axis.transAxes)
            axis.legend(loc="upper left", bbox_to_anchor=(0, 1.3), fontsize=12)
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(
                plots / f"mach_rounding_errors.{ext}", dpi=300, bbox_inches="tight"
            )
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for index, rpm in enumerate([4007, 6015]):
            a = current[
                (current.key == "apce_10x7")
                & (current.rpm == rpm)
                & (current.kind == "dynamic")
            ].sort_values("J")
            b = rounded[
                (rounded.key == "apce_10x7")
                & (rounded.rpm == rpm)
                & (rounded.kind == "dynamic")
            ].sort_values("J")
            for col, c in enumerate(["CT", "CQ"]):
                axis = axes[index, col]
                axis.plot(
                    a.J, a[c + "_uiuc"], "o", fillstyle="none", label="UIUC-Messung"
                )
                axis.plot(a.J, a[c + "_bemt"], "-", label="Ma auf 0,01 gerundet")
                axis.plot(b.J, b[c + "_bemt"], "--", label="Ma ganzzahlig gerundet")
                axis.set_xlabel(r"Fortschrittsgrad $J$ [–]")
                axis.set_ylabel(
                    r"Schubbeiwert $C_T$ [–]"
                    if c == "CT"
                    else r"Drehmomentbeiwert $C_Q$ [–]"
                )
                axis.text(
                    0.03,
                    0.03,
                    f"APC 10×7E, {rpm} min$^{{-1}}$",
                    transform=axis.transAxes,
                )
                if index == 0:
                    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.01), fontsize=12)
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(
                plots / f"10x7e_mach_rounding.{ext}", dpi=300, bbox_inches="tight"
            )
        plt.close(fig)
    lines = [
        "# Integer Mach rounding ablation",
        "",
        "Only the polar-table Mach bin changes: current `round(Ma, 2)` versus historical `round(Ma, 0)`. Reynolds bins, geometry, operating conditions, root handling, correction settings and all other solver code are identical. This is an isolated ablation on the current solver, not a checkout of the old solver.",
        "",
        "Baseline: ../uiuc_latest/. All 7,183 measurement points for 58 APC propellers are paired by source file and point index. Percentage metrics retain the baseline filter CT_UIUC > 0.01 and CQ_UIUC > 0.001. MAE and RMSE use all successful points.",
        "",
        "| Conditions | Coefficient | MAPE current | MAPE integer | RMSE current | RMSE integer |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in tables["aggregate"].itertuples():
        lines.append(
            f"| {row.kind} | {row.coefficient} | {row.mape_current:.3f}% | {row.mape_integer:.3f}% | {row.rmse_current:.6f} | {row.rmse_integer:.6f} |"
        )
    lines += [
        "",
        "![Fehlervergleich bei unterschiedlicher Mach-Rundung.](plots/mach_rounding_errors.png)",
        "",
        "![APC 10×7E: Schub- und Drehmomentbeiwerte bei unterschiedlicher Mach-Rundung.](plots/10x7e_mach_rounding.png)",
        "",
        "Negative *_change values in the metric CSV files mean a lower error for integer rounding (for MAE, RMSE and MAPE). Bias is signed model minus measurement. Geometry reconstruction and atmosphere limitations are identical to the baseline report.",
        "",
        "History: commit f709e79 changed the polar-table Mach bin from zero to two decimal places. The ablation patches `_coefficient_table_key` in worker processes only; production source is unchanged.",
        "",
        "Reproduce: `MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python validation/bemt_uiuc_mach_rounding.py`. Per-propeller rounded results are cached in `results/`.",
    ]
    (OUTPUT / "README.md").write_text("\n".join(lines) + "\n")
    print(tables["aggregate"].to_string(index=False), flush=True)
    print("Failures integer:", rounded.error.notna().sum(), flush=True)


def main():
    (OUTPUT / "results").mkdir(parents=True, exist_ok=True)
    cases = [
        c for c in json.loads((BASELINE / "manifest.json").read_text()) if c["geometry"]
    ]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for future in as_completed([pool.submit(rounded_case, c) for c in cases]):
            print(future.result(), flush=True)
    rounded = pd.concat(
        [pd.read_csv(OUTPUT / "results" / f"{c['key']}.csv") for c in cases],
        ignore_index=True,
    )
    rounded.to_csv(OUTPUT / "comparison.csv", index=False)
    report(pd.read_csv(BASELINE / "comparison.csv"), rounded)


if __name__ == "__main__":
    main()
