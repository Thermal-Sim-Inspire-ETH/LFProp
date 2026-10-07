"""Validate static LFProp BEMT predictions against RCbenchmark CSV exports.

Each measurement file is reduced to its median RPM, thrust, and torque. Repeated
runs at the same target RPM are then represented by the mean and sample standard
deviation of those medians. The BEMT calculation uses the resulting measured
RPM, rather than the nominal RPM encoded in the filename.
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401 - registers Matplotlib styles
from cycler import cycler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from LFProp import Propeller
from LFProp.Analyze import BEMT, Environment, Simulation
from LFProp.geometry import load_propeller_geometry

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MEASUREMENT_DIR = Path(
    r"C:\Users\PusinoDavide\OneDrive - inspire AG\Desktop\RCBenchmark\with tube"
)
DEFAULT_GEOMETRY_DIR = Path(r"C:\Users\PusinoDavide\PropGen\Data\APC Dicts")
DEFAULT_OUTPUT_STEM = REPO_ROOT / "Figures" / "rcbenchmark_bemt_static_validation"
DEFAULT_PROPELLERS = ("8x6E", "10x7E", "11x8E")
TEMPERATURE_C = 29.45
PRESSURE_PA = 101_100.0
GAS_CONSTANT_AIR = 287.058
AIR_DENSITY = PRESSURE_PA / (GAS_CONSTANT_AIR * (TEMPERATURE_C + 273.15))
UIUC_SOURCE = "https://m-selig.ae.illinois.edu/props/volume-1/propDB-volume-1.html"
UIUC_DATA = {
    "8x6E": np.asarray(
        [
            (2534, 0.1083, 0.0745),
            (2791, 0.1071, 0.0722),
            (3050, 0.1098, 0.0734),
            (3317, 0.1100, 0.0737),
            (3631, 0.1108, 0.0740),
            (3914, 0.1104, 0.0732),
            (4188, 0.1112, 0.0734),
            (4463, 0.1124, 0.0738),
            (4754, 0.1128, 0.0742),
            (5042, 0.1132, 0.0748),
            (5305, 0.1139, 0.0753),
            (5586, 0.1142, 0.0758),
            (5882, 0.1147, 0.0759),
            (6151, 0.1157, 0.0763),
            (6417, 0.1163, 0.0763),
            (6700, 0.1181, 0.0760),
        ]
    ),
    "10x7E": np.asarray(
        [
            (1975, 0.0981, 0.0547),
            (2292, 0.1001, 0.0543),
            (2632, 0.1015, 0.0539),
            (2908, 0.1021, 0.0538),
            (3211, 0.1033, 0.0540),
            (3504, 0.1038, 0.0538),
            (3815, 0.1043, 0.0537),
            (4144, 0.1051, 0.0536),
            (4409, 0.1050, 0.0533),
            (4711, 0.1062, 0.0531),
            (5011, 0.1071, 0.0529),
            (5325, 0.1077, 0.0526),
            (5624, 0.1118, 0.0507),
            (5938, 0.1126, 0.0510),
            (6231, 0.1133, 0.0511),
            (6542, 0.1139, 0.0512),
        ]
    ),
    "11x8E": np.asarray(
        [
            (1655, 0.0951, 0.0524),
            (2019, 0.0977, 0.0523),
            (2320, 0.0987, 0.0519),
            (2616, 0.0994, 0.0513),
            (2916, 0.1011, 0.0520),
            (3209, 0.1018, 0.0520),
            (3512, 0.1023, 0.0526),
            (3805, 0.1025, 0.0522),
            (4119, 0.1030, 0.0520),
            (4406, 0.1039, 0.0522),
            (4722, 0.1046, 0.0522),
            (5001, 0.1058, 0.0522),
            (5302, 0.1082, 0.0516),
            (5598, 0.1089, 0.0514),
            (5905, 0.1114, 0.0505),
            (6213, 0.1136, 0.0503),
        ]
    ),
}
FILENAME_PATTERN = re.compile(
    r"^(?P<propeller>[^_]+)_tube_RPM_(?P<rpm>\d+)_.*\.csv$", re.IGNORECASE
)
MEASURED_COLUMNS = {
    "rpm": "Motor Electrical Speed (RPM)",
    "thrust": "Thrust (N)",
    "torque": "Torque (N·m)",
}


@dataclass(frozen=True)
class Measurement:
    propeller: str
    target_rpm: int
    measured_rpm: float
    thrust: float
    thrust_std: float
    torque: float
    torque_std: float
    runs: int


def _finite_median(frame: pd.DataFrame, column: str) -> float:
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError(f"Spalte {column!r} enthält keine endlichen Werte")
    return float(np.median(values))


def load_measurements(
    directory: Path, requested_propellers: tuple[str, ...]
) -> tuple[list[Measurement], list[str]]:
    """Load and aggregate repeated measurement exports."""
    requested = {name.casefold(): name for name in requested_propellers}
    grouped: dict[tuple[str, int], list[tuple[float, float, float]]] = {}
    for path in sorted(directory.glob("*.csv")):
        match = FILENAME_PATTERN.match(path.name)
        if match is None:
            continue
        key = match.group("propeller").casefold()
        if key not in requested:
            continue
        frame = pd.read_csv(path)
        missing = set(MEASURED_COLUMNS.values()) - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: fehlende Spalten {sorted(missing)}")
        values = tuple(
            _finite_median(frame, MEASURED_COLUMNS[field])
            for field in ("rpm", "thrust", "torque")
        )
        group_key = (requested[key], int(match.group("rpm")))
        grouped.setdefault(group_key, []).append(values)

    measurements: list[Measurement] = []
    for (propeller, target_rpm), runs in sorted(grouped.items()):
        values = np.asarray(runs, dtype=float)
        spread = np.std(values, axis=0, ddof=1) if len(runs) > 1 else np.zeros(3)
        mean = np.mean(values, axis=0)
        measurements.append(
            Measurement(
                propeller=propeller,
                target_rpm=target_rpm,
                measured_rpm=float(mean[0]),
                thrust=float(mean[1]),
                thrust_std=float(spread[1]),
                torque=float(mean[2]),
                torque_std=float(spread[2]),
                runs=len(runs),
            )
        )
    present = {measurement.propeller.casefold() for measurement in measurements}
    missing = [name for name in requested_propellers if name.casefold() not in present]
    return measurements, missing


def make_propeller(path: Path) -> Propeller:
    geometry = load_propeller_geometry(path)
    return Propeller(
        geometry,
        Environment(rho=AIR_DENSITY),
        Simulation(revolutions=1, timesteps_per_revolution=12, device="cpu"),
    )


def run_validation(
    measurements: list[Measurement], geometry_dir: Path
) -> list[dict[str, object]]:
    """Run one vectorized static BEMT analysis per available propeller."""
    rows: list[dict[str, object]] = []
    propellers = sorted({measurement.propeller for measurement in measurements})
    for propeller_name in propellers:
        selected = [m for m in measurements if m.propeller == propeller_name]
        geometry_path = geometry_dir / f"{propeller_name}.pkl"
        if not geometry_path.is_file():
            raise FileNotFoundError(f"Geometrie nicht gefunden: {geometry_path}")
        propeller = make_propeller(geometry_path)
        diameter = 2.0 * float(propeller.geometry["tip_radius"])
        rpm_values = np.asarray([m.measured_rpm for m in selected])
        print(f"{propeller_name}: BEMT für {len(rpm_values)} Drehzahlen")
        bemt = BEMT(propeller, rpm=rpm_values, v_inf=0.0, fast_root=True)
        for measurement in selected:
            prediction = bemt.performance_for(measurement.measured_rpm, 0.0)
            n_rps = measurement.measured_rpm / 60.0
            thrust_scale = AIR_DENSITY * n_rps**2 * diameter**4
            power_scale = AIR_DENSITY * n_rps**3 * diameter**5
            measured_ct = measurement.thrust / thrust_scale
            measured_cp = 2.0 * np.pi * n_rps * measurement.torque / power_scale
            rows.append(
                {
                    **measurement.__dict__,
                    "bemt_thrust": prediction.thrust,
                    "bemt_torque": prediction.torque,
                    "measured_ct": measured_ct,
                    "measured_ct_std": measurement.thrust_std / thrust_scale,
                    "measured_cp": measured_cp,
                    "measured_cp_std": (
                        2.0 * np.pi * n_rps * measurement.torque_std / power_scale
                    ),
                    "bemt_ct": prediction.thrust_coefficient,
                    "bemt_cp": 2.0 * np.pi * prediction.torque_coefficient,
                    "thrust_error": prediction.thrust - measurement.thrust,
                    "torque_error": prediction.torque - measurement.torque,
                    "thrust_error_percent": 100.0
                    * (prediction.thrust / measurement.thrust - 1.0),
                    "torque_error_percent": 100.0
                    * (prediction.torque / measurement.torque - 1.0),
                }
            )
    return rows


def write_rows(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_metrics(rows: list[dict[str, object]], path: Path) -> None:
    metrics: list[dict[str, object]] = []
    for propeller in sorted({str(row["propeller"]) for row in rows}):
        selected = [row for row in rows if row["propeller"] == propeller]
        measured_rpm = np.asarray([float(row["measured_rpm"]) for row in selected])
        uiuc = UIUC_DATA[propeller]
        for coefficient in ("ct", "cp"):
            measured = np.asarray(
                [float(row[f"measured_{coefficient}"]) for row in selected]
            )
            bemt = np.asarray([float(row[f"bemt_{coefficient}"]) for row in selected])
            comparisons = [("BEMT - eigene Messung", bemt, measured)]

            overlap = (uiuc[:, 0] >= measured_rpm.min()) & (
                uiuc[:, 0] <= measured_rpm.max()
            )
            uiuc_rpm = uiuc[overlap, 0]
            uiuc_values = uiuc[overlap, 1 if coefficient == "ct" else 2]
            comparisons.extend(
                [
                    (
                        "BEMT - UIUC",
                        np.interp(uiuc_rpm, measured_rpm, bemt),
                        uiuc_values,
                    ),
                    (
                        "Eigene Messung - UIUC",
                        np.interp(uiuc_rpm, measured_rpm, measured),
                        uiuc_values,
                    ),
                ]
            )
            for comparison, predicted, reference in comparisons:
                errors = predicted - reference
                metrics.append(
                    {
                        "propeller": propeller,
                        "coefficient": coefficient.upper(),
                        "comparison": comparison,
                        "points": len(errors),
                        "bias": float(np.mean(errors)),
                        "mae": float(np.mean(np.abs(errors))),
                        "rmse": float(np.sqrt(np.mean(errors**2))),
                        "mape_percent": float(
                            100.0 * np.mean(np.abs(errors / reference))
                        ),
                    }
                )
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)


def plot_results(
    rows: list[dict[str, object]], requested_propellers: tuple[str, ...], path: Path
) -> None:
    with plt.style.context(["science", "no-latex"]):
        plt.rcParams.update(
            {
                "font.size": 12,
                "axes.prop_cycle": cycler(color=plt.get_cmap("Set1").colors),
            }
        )
        figure, axes = plt.subplots(
            2,
            len(requested_propellers),
            figsize=(4.2 * len(requested_propellers), 6.4),
            sharex="col",
            constrained_layout=True,
            squeeze=False,
        )
        for column, propeller in enumerate(requested_propellers):
            selected = [row for row in rows if row["propeller"] == propeller]
            for axis, coefficient, label in (
                (axes[0, column], "ct", r"Schubbeiwert $C_T$"),
                (axes[1, column], "cp", r"Leistungsbeiwert $C_P$"),
            ):
                if not selected:
                    axis.text(
                        0.5,
                        0.5,
                        "Keine Messdaten gefunden",
                        ha="center",
                        va="center",
                        transform=axis.transAxes,
                    )
                else:
                    rpm = np.asarray([float(row["measured_rpm"]) for row in selected])
                    measured = np.asarray(
                        [float(row[f"measured_{coefficient}"]) for row in selected]
                    )
                    spread = np.asarray(
                        [float(row[f"measured_{coefficient}_std"]) for row in selected]
                    )
                    predicted = np.asarray(
                        [float(row[f"bemt_{coefficient}"]) for row in selected]
                    )
                    axis.errorbar(
                        rpm,
                        measured,
                        yerr=spread,
                        fmt="o",
                        capsize=3,
                        label="Eigene Messung",
                    )
                    axis.plot(rpm, predicted, "s-", label="LFProp BEMT")
                    uiuc = UIUC_DATA[propeller]
                    axis.plot(
                        uiuc[:, 0],
                        uiuc[:, 1 if coefficient == "ct" else 2],
                        "^--",
                        markerfacecolor="none",
                        label="UIUC",
                    )
                axis.set_ylabel(label)
                axis.grid(True, alpha=0.25)
            axes[0, column].text(
                0.04,
                0.94,
                propeller,
                ha="left",
                va="top",
                transform=axes[0, column].transAxes,
            )
            axes[1, column].set_xlabel("Drehzahl [min$^{-1}$]")
        for column, propeller in enumerate(requested_propellers):
            if any(row["propeller"] == propeller for row in rows):
                axes[0, column].legend(loc="best")
                break
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path.with_suffix(".pdf"))
        figure.savefig(path.with_suffix(".png"), dpi=300)
        plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurement-dir", type=Path, default=DEFAULT_MEASUREMENT_DIR)
    parser.add_argument("--geometry-dir", type=Path, default=DEFAULT_GEOMETRY_DIR)
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_OUTPUT_STEM)
    parser.add_argument("--propellers", nargs="+", default=DEFAULT_PROPELLERS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        f"Luftdichte: {AIR_DENSITY:.5f} kg/m³ "
        f"({TEMPERATURE_C:.2f} °C, {PRESSURE_PA / 100:.1f} hPa)"
    )
    requested = tuple(args.propellers)
    measurements, missing = load_measurements(args.measurement_dir, requested)
    if not measurements:
        raise FileNotFoundError("Keine passenden RCbenchmark-Messdateien gefunden")
    if missing:
        print("Keine Messdateien gefunden für: " + ", ".join(missing))
    rows = run_validation(measurements, args.geometry_dir)
    write_rows(rows, args.output_stem.with_suffix(".csv"))
    write_metrics(
        rows, args.output_stem.with_name(args.output_stem.name + "_metrics.csv")
    )
    plot_results(rows, requested, args.output_stem)


if __name__ == "__main__":
    main()
