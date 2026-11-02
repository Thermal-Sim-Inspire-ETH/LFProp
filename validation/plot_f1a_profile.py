"""Render measured timing summaries; no model evaluations are repeated."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401


def median(rows, key):
    return statistics.median(row[key] for row in rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    data = json.loads((args.directory / "timings.json").read_text())
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {"font.size": 12, "axes.prop_cycle": plt.cycler(color=plt.cm.Set1.colors)}
    )
    acoustic = data["acoustics"]
    labels = {
        "compact": "Kompakt",
        "compact_matched_chunk": "Kompakt\n(gleiche Bündelgröße)",
        "panel_8": "8 Paneele",
        "panel_16": "16 Paneele",
        "panel_32": "32 Paneele",
    }
    names = [name for name in labels if name in acoustic]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    x = np.arange(len(names))
    setup = np.array([median(acoustic[name], "setup_s") for name in names])
    run = np.array([median(acoustic[name], "run_s") for name in names])
    axes[0].bar(x, run, label="Akustische Berechnung")
    axes[0].bar(x, setup, bottom=run, label="Modellaufbau")
    axes[0].set_xticks(x, [labels[name] for name in names], rotation=20, ha="right")
    axes[0].set_ylabel("Zeit je Betriebspunkt [s]")
    axes[0].legend()
    full_names = list(data["full"])
    categories = [
        (["BEMT search", "BEMT final"], "BEMT inkl. Drehzahlsuche"),
        (["F1A setup", "F1A run"], "F1A"),
        (["BPM setup", "BPM run"], "BPM"),
        (["Stress"], "Spannungsberechnung"),
        (["Geometry", "Other"], "Geometrie und Rest"),
    ]
    bottom = np.zeros(len(full_names))
    for keys, label in categories:
        values = np.array(
            [
                statistics.median(
                    sum(r["stages_s"].get(k, 0) for k in keys)
                    for r in data["full"][name]
                )
                for name in full_names
            ]
        )
        axes[1].bar(np.arange(len(full_names)), values, bottom=bottom, label=label)
        bottom += values
    axes[1].set_xticks(
        np.arange(len(full_names)), [labels[name] for name in full_names]
    )
    axes[1].set_ylabel("Zeit je vollständiger Probe [s]")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    for suffix in ("png", "pdf"):
        fig.savefig(args.directory / f"timing_comparison.{suffix}", dpi=220)
    plt.close(fig)
    lines = [
        "Fixed operating point (median seconds):",
        "",
        "| Model | BEMT | Setup | Acoustic run | Setup + run | Sources/blade |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, rows in acoustic.items():
        values = [
            median(rows, k) for k in ("bemt_s", "setup_s", "run_s", "acoustic_total_s")
        ]
        lines.append(
            f"| {name} | "
            + " | ".join(f"{v:.4f}" for v in values)
            + f" | {rows[0]['sources_per_blade']} |"
        )
    lines.extend(
        [
            "",
            "Full single-candidate evaluation (median seconds):",
            "",
            "| Stage | " + " | ".join(full_names) + " |",
            "|---|" + "---:|" * len(full_names),
        ]
    )
    stage_names = list(data["full"][full_names[0]][0]["stages_s"])
    for stage in stage_names:
        values = [
            statistics.median(row["stages_s"][stage] for row in data["full"][name])
            for name in full_names
        ]
        lines.append(f"| {stage} | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    lines.append(
        "| **Wall total** | "
        + " | ".join(
            f"**{median(data['full'][name], 'wall_s'):.4f}**" for name in full_names
        )
        + " |"
    )
    lines.extend(["", "Full wall-time trial ranges:"])
    for name in full_names:
        values = [row["wall_s"] for row in data["full"][name]]
        lines.append(
            f"- {name}: {min(values):.3f}–{max(values):.3f} s ({len(values)} trials)."
        )
    factor = median(data["full"]["panel_32"], "wall_s") / median(
        data["full"]["compact"], "wall_s"
    )
    lines.extend(["", f"Full sample slowdown: {factor:.2f}×."])
    (args.directory / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
