"""Repeat the fixed-section noise-closure comparison with direct XFOIL data."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from compare_sections import (
    BEMT,
    Environment,
    NeuralFoilConfig,
    Propeller,
    Simulation,
    a_weighting_db,
    chase_howe_wall_pressure_psd,
    load_propeller_geometry,
    tensor,
    tno_blake,
    transfer,
)


def polar_rows(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                values = [float(v) for v in line.split()]
            except ValueError:
                continue
            if len(values) >= 7:
                rows.append(values[:7])
    return rows


def run_section(job, output, binary, preload):
    station, coordinates, state = job
    work = (output / f"section{station:02d}").resolve()
    work.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        work / "foil.dat", coordinates, header=f"APC10x7E_section{station}", comments=""
    )
    alpha = float(state.angle_of_attack_deg)
    reynolds = float(state.reynolds_number)
    mach = float(state.mach_number)
    # Warm-start viscous continuation, but record only the exact target in
    # polar.txt. DUMP files alone do not prove a converged target solution.
    warm = "".join(f"ALFA {a:.5f}\n" for a in np.arange(0, alpha, 0.5))
    commands = (
        "PLOP\nG\n\nLOAD foil.dat\nPANE\nOPER\n"
        f"VISC {reynolds:.9g}\nMACH {mach:.9g}\nITER 400\n"
        "VPAR\nN 9\nXTR .05 .05\nVACC 0\n\n"
        f"{warm}PACC\npolar.txt\n\nALFA {alpha:.6f}\n"
        "DUMP dump.txt\nCPWR cp.txt\n\nQUIT\n"
    )
    (work / "commands.txt").write_text(commands)
    for name in ["polar.txt", "dump.txt", "cp.txt"]:
        (work / name).unlink(missing_ok=True)
    env = dict(os.environ)
    if preload:
        env["LD_PRELOAD"] = str(preload)
    try:
        result = subprocess.run(
            [str(binary)],
            input=commands,
            text=True,
            cwd=work,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=55,
        )
        log, status = result.stdout, result.returncode
    except subprocess.TimeoutExpired as error:
        log = error.stdout or b""
        if isinstance(log, bytes):
            log = log.decode(errors="replace")
        status = "timeout"
    (work / "run.log").write_text(log)
    rows = polar_rows(work / "polar.txt")
    converged = any(abs(r[0] - alpha) < 0.001 for r in rows)
    metadata = dict(
        station=station,
        alpha_deg=alpha,
        reynolds=reynolds,
        mach=mach,
        exit_status=status,
        target_converged=converged,
        polar_rows=rows,
    )
    (work / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)
    return metadata


def extract_surface(work, face, chord, speed, env):
    """Interpolate DUMP at x/c=0.984375; exclude all wake rows."""
    cp = np.loadtxt(work / "cp.txt", comments="#")
    dump = np.loadtxt(work / "dump.txt", comments="#", usecols=range(8))[: len(cp)]
    np.testing.assert_allclose(cp[:, 0], dump[:, 1], atol=1e-5)
    leading = int(np.argmin(dump[:, 1]))
    ids = (
        np.arange(0, leading + 1)
        if face == "upper"
        else np.arange(leading + 1, len(dump))
    )
    order = np.argsort(dump[ids, 1])
    side, pressure = dump[ids[order]], cp[ids[order], 1]
    x = side[:, 1]
    xt = 0.984375
    ue_ratio, ds_c, theta_c, cf_inf, shape = [
        float(np.interp(xt, x, side[:, k])) for k in [3, 4, 5, 6, 7]
    ]
    qinf = 0.5 * env.rho * speed**2
    window = (x >= 0.859375) & (x <= 0.984375)
    if window.sum() < 3:
        raise ValueError("Insufficient near-TE pressure samples")
    fit = np.polyfit(x[window] - xt, pressure[window], 2)
    dpdx = float(qinf * fit[1] / chord)
    ue = abs(ue_ratio) * speed
    tau = qinf * cf_inf  # XFOIL Cf uses Qinf, not Ue, per bundled documentation.
    return dict(
        ue_m_s=ue,
        ds_m=ds_c * chord,
        theta_m=theta_c * chord,
        tau_pa=tau,
        cf_freestream=cf_inf,
        cf_edge=cf_inf / ue_ratio**2,
        shape_factor=shape,
        dpdx_pa_m=dpdx,
        beta=(ds_c * chord * dpdx / tau if tau != 0 else np.nan),
        pressure_fit_samples=int(window.sum()),
        x_over_c=xt,
    )


def compare(output, runs, state, prop):
    import matplotlib.pyplot as plt

    env = prop.environment
    frequency = np.geomspace(100, 10000, 401)
    omega = 2 * np.pi * frequency
    aw = 10 ** (a_weighting_db(tensor(frequency)).numpy() / 10)
    previous = pd.read_csv(Path(__file__).parent / "results/summary.csv")
    spectra, rows, checks = [], [], []
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.prop_cycle": plt.cycler(color=plt.get_cmap("Set1").colors),
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    handles = {}
    for meta, ax in zip(runs, axes.flat, strict=True):
        station = meta["station"]
        local = state.iloc[station]
        chord = float(local.chord)
        width = float(local.dr)
        r_R = float(local.r / float(prop.section_radius.max()))
        base = dict(
            station=station,
            r_over_R=r_R,
            alpha_deg=meta["alpha_deg"],
            reynolds=meta["reynolds"],
            mach=meta["mach"],
            chord_m=chord,
            width_m=width,
        )
        ax.text(
            0.03, 0.97, f"r/R = {r_R:.2f}, Unterseite", transform=ax.transAxes, va="top"
        )
        ax.set_xlabel("Frequenz [Hz]")
        ax.set_ylabel("Schalldruckpegel [dB/Hz]")
        ax.grid(alpha=0.2)
        if not meta["target_converged"]:
            rows.append(
                {
                    **base,
                    "face": "both",
                    "model": "all",
                    "status": "XFOIL_target_not_converged",
                }
            )
            continue
        for face in ["upper", "lower"]:
            inputs = extract_surface(
                output / f"section{station:02d}",
                face,
                chord,
                float(local.relative_velocity),
                env,
            )
            common = {**base, **inputs, "face": face}
            valid = (
                inputs["tau_pa"] > 0
                and inputs["cf_edge"] > 1e-4
                and 1 < inputs["shape_factor"] <= 2.6
                and inputs["ds_m"] > 0
                and inputs["theta_m"] > 0
                and 0 < inputs["ue_m_s"] < env.a_inf
            )
            if not valid:
                rows.append(
                    {**common, "model": "all", "status": "XFOIL_face_not_attached_TBL"}
                )
                continue
            ue, ds, theta, tau, dpdx = [
                inputs[k] for k in ["ue_m_s", "ds_m", "theta_m", "tau_pa", "dpdx_pa_m"]
            ]
            closures = {
                "Chase–Howe": (
                    chase_howe_wall_pressure_psd(
                        tensor(omega),
                        tensor(ds),
                        tensor(tau),
                        tensor(ue),
                        validate=True,
                    ).numpy(),
                    {},
                )
            }
            for profile in ["gradient", "edge"]:
                label = (
                    "TNO–Blake (Druckgradient)"
                    if profile == "gradient"
                    else "TNO–Blake (Randanpassung)"
                )
                try:
                    phi, diagnostic = tno_blake(
                        omega, ds, theta, tau, ue, dpdx, env, profile=profile
                    )
                    closures[label] = (phi, diagnostic)
                    fine, _ = tno_blake(
                        omega,
                        ds,
                        theta,
                        tau,
                        ue,
                        dpdx,
                        env,
                        profile=profile,
                        nodes=2048,
                    )
                    checks.append(
                        dict(
                            station=station,
                            face=face,
                            profile=profile,
                            max_grid_difference_db=float(
                                np.max(abs(10 * np.log10(fine / phi)))
                            ),
                        )
                    )
                except ValueError as error:
                    rows.append({**common, "model": label, "status": str(error)})
            for label, (phi, diagnostic) in closures.items():
                psd = transfer(omega, phi, ue, chord, width, env)
                if not np.all(np.isfinite(psd)) or np.any(psd <= 0):
                    raise ValueError("Non-positive or non-finite acoustic PSD")
                level = float(
                    10 * np.log10(np.trapezoid(psd * aw, frequency) / env.p_ref**2)
                )
                prior = previous[
                    (previous.station == station)
                    & (previous.face == face)
                    & (previous.model == label)
                    & (previous.status == "ok")
                ]
                nf_level = float(prior.oaspl_dba.iloc[0]) if len(prior) else np.nan
                rows.append(
                    {
                        **common,
                        **diagnostic,
                        "model": label,
                        "status": "ok",
                        "oaspl_dba": level,
                        "neuralfoil_oaspl_dba": nf_level,
                        "xfoil_minus_neuralfoil_db": level - nf_level,
                    }
                )
                spectra.extend(
                    dict(
                        station=station,
                        face=face,
                        model=label,
                        frequency_hz=float(f),
                        phi_native=float(p),
                        farfield_pa2_hz=float(v),
                    )
                    for f, p, v in zip(frequency, phi, psd, strict=True)
                )
                # All accepted faces in this static case are lower faces.
                (line,) = ax.semilogx(
                    frequency,
                    10 * np.log10(psd / env.p_ref**2),
                    linestyle="--" if "Randanpassung" in label else "-",
                    label=label,
                )
                handles.setdefault(label, line)
        if not any(
            r.get("station") == station
            and r.get("model") == "TNO–Blake (Druckgradient)"
            and r.get("status") == "ok"
            for r in rows
        ):
            ax.text(
                0.03,
                0.84,
                "Druckgradient: Profil unzulässig",
                transform=ax.transAxes,
                fontsize=12,
                va="top",
            )
    fig.legend(
        list(handles.values()),
        list(handles),
        loc="outside lower center",
        ncol=2,
        fontsize=12,
    )
    fig.savefig(output / "section_spectra.png", dpi=180)
    fig.savefig(output / "section_spectra.pdf")
    plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(spectra).to_csv(output / "spectra.csv", index=False)
    (output / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(
        table[
            [
                "station",
                "face",
                "model",
                "status",
                "oaspl_dba",
                "xfoil_minus_neuralfoil_db",
            ]
        ].to_string(index=False)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("validation/tno_blake/xfoil_results")
    )
    parser.add_argument(
        "--reuse", action="store_true", help="Read existing converged-case files"
    )
    parser.add_argument(
        "--xfoil", type=Path, default=Path("/tmp/lfprop-xfoil/usr/bin/xfoil")
    )
    parser.add_argument(
        "--preload", type=Path, default=Path("/tmp/lfprop_xfoil_fpe.so")
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    prop = Propeller(
        load_propeller_geometry("Data/10x7E.pkl"),
        Environment(),
        Simulation(revolutions=1, timesteps_per_revolution=12, device="cpu"),
    )
    bemt = BEMT(
        prop,
        rpm=7000,
        v_inf=0,
        neuralfoil_config=NeuralFoilConfig(
            model_size="small", n_crit=9, xtr_upper=0.05, xtr_lower=0.05
        ),
    )
    state = bemt.solution_for(7000, 0)
    jobs = [(i, prop.geometry["airfoils"][i], state.iloc[i]) for i in [15, 26, 34, 40]]
    if args.reuse:
        results = []
        for i, _, _ in jobs:
            work = args.output / f"section{i:02d}"
            metadata = json.loads((work / "metadata.json").read_text())
            rows = polar_rows(work / "polar.txt")
            metadata.update(
                polar_rows=rows,
                target_converged=any(
                    abs(r[0] - metadata["alpha_deg"]) < 0.001 for r in rows
                ),
            )
            (work / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            results.append(metadata)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            results = list(
                executor.map(
                    lambda job: run_section(job, args.output, args.xfoil, args.preload),
                    jobs,
                )
            )
    (args.output / "runs.json").write_text(json.dumps(results, indent=2) + "\n")
    compare(args.output, results, state, prop)


if __name__ == "__main__":
    main()
