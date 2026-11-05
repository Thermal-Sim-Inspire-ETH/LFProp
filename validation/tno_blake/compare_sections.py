"""Exploratory TNO--Blake vs Chase--Howe comparison on actual blade sections.

Both closures feed LFProp's existing stationary Roger--Moreau strip transfer.
This is a section comparison, not a complete rotating-rotor noise prediction.
See README.md for normalization, profile assumptions, and validity limits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
import torch
from scipy.optimize import brentq
from scipy.special import gamma

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from LFProp import Propeller
from LFProp.Analyze import BEMT, Amiet, Environment, NeuralFoilConfig, Simulation
from LFProp.Analyze._structural_pressure import surface_pressure
from LFProp.Analyze.acoustic_metrics import a_weighting_db
from LFProp.Analyze.aeroacoustics._roger_moreau import (
    chase_howe_wall_pressure_psd,
    corrected_strip_pressure_psd,
    roger_moreau_l_te,
    spanwise_pressure_spectrum,
)
from LFProp.geometry import load_propeller_geometry


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64)


def tno_blake(
    omega,
    ds,
    theta,
    tau,
    ue,
    dpdx,
    env,
    *,
    nodes=1024,
    convection_ratio=0.8,
    profile="gradient",
):
    """Appendix A, eqs. 14--20, with explicit profile regularization.

    omega: rad/s; return native single-point Phi_pp, Pa² s/rad.
    dpdx is dimensional Pa/m, so ds*dpdx/tau is dimensionless.
    """
    kappa, intercept = 0.38, 5.0
    delta = theta * (3.15 + 1.75 / (ds / theta + 1)) + ds
    utau = np.sqrt(tau / env.rho)
    nu = env.mu / env.rho
    # Match the viscous and log laws continuously; the manuscript's switch
    # at y+=5 makes U discontinuous. Its printed branch inequality is a typo.
    crossover = brentq(lambda z: np.log(z) / kappa + intercept - z, 6, 30)
    y = delta * np.geomspace(1e-7, 1, nodes)
    yp = y * utau / nu
    inner = np.where(yp <= crossover, yp, np.log(yp) / kappa + intercept)
    inner_deriv = np.where(yp <= crossover, utau / nu, 1 / (kappa * y))
    beta = ds * dpdx / tau
    if profile == "gradient":
        if beta + 0.5 <= 0:
            raise ValueError("Pressure-gradient wake expression outside real domain")
        wake = 0.8 * (beta + 0.5) ** 0.75
    else:
        # Alternative closure enforcing U(delta)=Ue; a sensitivity check,
        # not the pressure-gradient wake prescription in the paper.
        wake = kappa / 2 * (ue / utau - inner[-1])
    velocity = utau * (inner + 2 * wake / kappa * np.sin(np.pi * y / (2 * delta)) ** 2)
    shear = utau * (
        inner_deriv + wake * np.pi / (kappa * delta) * np.sin(np.pi * y / delta)
    )
    if np.any(velocity <= 0) or np.any(shear <= 0):
        raise ValueError("Non-positive reconstructed velocity or shear")
    # The empirical turbulence profile is defined only for 0<=U/Ue<=1.
    # Edge-match sensitivity satisfies that bound; gradient profiles may not.
    ratio = velocity / ue
    if np.max(ratio) > 1.001:
        raise ValueError(f"Reconstructed profile overshoots Ue: {ratio[-1]:.3f}")
    ux_rms = velocity * (0.2909 - 0.2598 * ratio) * (-np.expm1(-64 * (1 - ratio)))
    uy2 = 0.5 * ux_rms**2
    length_y = (
        0.085
        * delta
        * np.tanh(kappa / 0.085 * y / delta)
        / np.sqrt(1 + 5 * (y / delta) ** 6)
        / kappa
    )
    ke = np.sqrt(np.pi) / (2 * length_y) * gamma(5 / 6) / gamma(1 / 3)
    uc = convection_ratio * velocity
    kx = np.asarray(omega)[:, None] / uc[None, :]
    spectrum = (
        4
        / (9 * np.pi)
        * 0.75
        / ke**2
        * (kx / ke) ** 2
        / (1 + (kx / ke) ** 2) ** (7 / 3)
    )
    integrand = length_y * shear**2 * uy2 / uc * spectrum * np.exp(-2 * kx * y)
    integral = np.trapezoid(integrand, y, axis=-1)
    correlation = 1.6 * convection_ratio * ue / np.asarray(omega)
    phi = 4 * np.pi * env.rho**2 / correlation * integral
    diagnostics = dict(
        delta_m=delta,
        beta=beta,
        wake=wake,
        reconstructed_edge_ratio=float(ratio[-1]),
        reconstructed_ds_ratio=float(np.trapezoid(1 - ratio, y) / ds),
    )
    return phi, diagnostics


def transfer(omega, phi, ue, chord, width, env):
    """One stationary strip face; observer 1 m normal to trailing edge."""
    w = tensor(omega)
    uc = tensor(0.8 * ue)
    mach = ue / env.a_inf
    beta2 = 1 - mach**2
    half = chord / 2
    response = roger_moreau_l_te(
        w / uc * half,
        w * half / ue,
        w / env.a_inf * half / beta2,
        tensor(mach),
        torch.zeros_like(w),
        validate=True,
    )
    sqq = spanwise_pressure_spectrum(tensor(phi), w, uc, validate=True)
    native = corrected_strip_pressure_psd(
        w,
        tensor(chord),
        tensor(1.0),
        tensor(env.a_inf),
        tensor(beta2),
        tensor(width),
        abs(response) ** 2,
        sqq,
        validate=True,
    )
    return (8 * np.pi * native).numpy()  # physical one-sided Pa²/Hz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("Data/10x7E.pkl"))
    parser.add_argument("--rpm", type=float, default=7000)
    parser.add_argument("--v-inf", type=float, default=0)
    parser.add_argument(
        "--output", type=Path, default=Path("validation/tno_blake/results")
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    env = Environment()
    prop = Propeller(
        load_propeller_geometry(args.geometry),
        env,
        Simulation(revolutions=1, timesteps_per_revolution=12, device="cpu"),
    )
    bemt = BEMT(
        prop,
        rpm=args.rpm,
        v_inf=args.v_inf,
        neuralfoil_config=NeuralFoilConfig(
            model_size="small", n_crit=9, xtr_upper=0.05, xtr_lower=0.05
        ),
    )
    amiet = Amiet(prop, bemt)
    pressure, xp, _ = surface_pressure(
        SimpleNamespace(geometry=prop.geometry, propeller=prop),
        bemt,
        args.rpm,
        args.v_inf,
    )
    radii = amiet.section_radius.numpy()
    radius = float(prop.section_radius.max())
    selected = list(
        dict.fromkeys(
            int(np.argmin(abs(radii / radius - target)))
            for target in [0.35, 0.6, 0.8, 0.95]
        )
    )
    frequency = np.geomspace(100, 10000, 401)
    omega = 2 * np.pi * frequency
    aw = 10 ** (a_weighting_db(tensor(frequency)).numpy() / 10)
    rows, spectra, checks = [], [], []
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.prop_cycle": plt.cycler(color=plt.get_cmap("Set1").colors),
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for j, ax in zip(selected, axes.flat, strict=True):
        station = int(amiet.section_indices[j])
        for side, name in enumerate(["upper", "lower"]):
            base = dict(
                station=station,
                face=name,
                r_over_R=float(radii[j] / radius),
                valid_amiet=bool(amiet.surface_valid_mask[j, side]),
                alpha_deg=float(
                    bemt.solution_for(args.rpm, args.v_inf)
                    .iloc[station]
                    .angle_of_attack_deg
                ),
            )
            if not base["valid_amiet"]:
                rows.append(
                    {
                        **base,
                        "model": "all",
                        "status": "excluded_by_existing_Amiet_mask",
                    }
                )
                continue
            ue = float(amiet.chordwise_velocity[j, side])
            ds = float(amiet.displacement_thickness[j, side])
            theta = float(amiet.momentum_thickness[j, side])
            tau = float(amiet.wall_shear_stress_pa[j, side])
            chord = float(amiet.section_chord[j])
            width = float(amiet.section_width[j])
            fit = np.polyfit(xp[-5:] - xp[-1], pressure[station, side, -5:], 2)
            dpdx = float(fit[1] / chord)
            common = dict(
                ue_m_s=ue,
                ds_m=ds,
                theta_m=theta,
                tau_pa=tau,
                dpdx_pa_m=dpdx,
                chord_m=chord,
                width_m=width,
                beta=ds * dpdx / tau,
            )
            ch = chase_howe_wall_pressure_psd(
                tensor(omega), tensor(ds), tensor(tau), tensor(ue), validate=True
            ).numpy()
            closures = {"Chase–Howe": (ch, {})}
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
                    sensitivity, _ = tno_blake(
                        omega,
                        ds,
                        theta,
                        tau,
                        ue,
                        dpdx,
                        env,
                        profile=profile,
                        convection_ratio=0.6,
                    )
                    checks.append(
                        {
                            **base,
                            "profile": profile,
                            "max_grid_difference_db": float(
                                np.max(abs(10 * np.log10(fine / phi)))
                            ),
                            "convection_06_vs_08_oaspl_db": float(
                                10
                                * np.log10(
                                    np.trapezoid(
                                        transfer(
                                            omega, sensitivity, ue, chord, width, env
                                        )
                                        * aw,
                                        frequency,
                                    )
                                    / np.trapezoid(
                                        transfer(omega, phi, ue, chord, width, env)
                                        * aw,
                                        frequency,
                                    )
                                )
                            ),
                        }
                    )
                except ValueError as error:
                    rows.append(
                        {**base, **common, "model": label, "status": str(error)}
                    )
            for label, (phi, diagnostic) in closures.items():
                psd = transfer(omega, phi, ue, chord, width, env)
                if not np.all(np.isfinite(psd)) or np.any(psd <= 0):
                    raise ValueError("Invalid acoustic spectrum")
                level = float(
                    10 * np.log10(np.trapezoid(psd * aw, frequency) / env.p_ref**2)
                )
                rows.append(
                    {
                        **base,
                        **common,
                        **diagnostic,
                        "model": label,
                        "status": "ok",
                        "oaspl_dba": level,
                    }
                )
                spectra.extend(
                    {
                        **base,
                        "model": label,
                        "frequency_hz": float(f),
                        "phi_native": float(p),
                        "farfield_pa2_hz": float(s),
                    }
                    for f, p, s in zip(frequency, phi, psd, strict=True)
                )
                ax.semilogx(
                    frequency,
                    10 * np.log10(psd / env.p_ref**2),
                    linestyle="--" if "Randanpassung" in label else "-",
                    label=label,
                )
        ax.text(
            0.03,
            0.97,
            f"r/R = {radii[j] / radius:.2f}, Unterseite",
            transform=ax.transAxes,
            va="top",
        )
        ax.set_xlabel("Frequenz [Hz]")
        ax.set_ylabel("Schalldruckpegel [dB/Hz]")
        ax.grid(alpha=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=12)
    fig.savefig(args.output / "section_spectra.png", dpi=180)
    fig.savefig(args.output / "section_spectra.pdf")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(args.output / "summary.csv", index=False)
    pd.DataFrame(spectra).to_csv(args.output / "spectra.csv", index=False)
    metadata = dict(
        geometry=str(args.geometry),
        rpm=args.rpm,
        v_inf=args.v_inf,
        frequency_range_hz=[100, 10000],
        observer="stationary, 1 m normal to strip TE",
        total_blade_faces=int(amiet.surface_valid_mask.numel()),
        valid_blade_faces=int(amiet.surface_valid_mask.sum()),
        checks=checks,
    )
    (args.output / "checks.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        pd.DataFrame(rows)[
            ["station", "face", "r_over_R", "model", "status", "oaspl_dba"]
        ].to_string(index=False)
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
