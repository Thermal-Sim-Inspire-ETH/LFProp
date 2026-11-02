"""Export LFProp operating point and NeuralFoil surface pressures for independent FEM."""

import sys
from pathlib import Path

import neuralfoil as nf
import numpy as np

from LFProp import Propeller
from LFProp.Analyze import BEMT, BladeStressCalculator, Environment, Simulation
from LFProp.geometry import load_propeller_geometry

root = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
g = load_propeller_geometry(root / "Data/10x7E.pkl")
p = Propeller(
    g,
    Environment(),
    Simulation(revolutions=1, timesteps_per_revolution=100, device="cpu"),
)
b = BEMT(p, rpm=7000.0, v_inf=0.0)
s = b.solution_for(7000.0, 0.0)
calc = BladeStressCalculator(p)
beam = calc.compute_full_stress(1700.0, b)
cp = np.zeros((len(g["r"]), 2, 32))
confidence = np.ones(len(g["r"]))
for i in range(len(cp)):
    if not p.aerodynamic_section_mask[i]:
        continue
    state = s.iloc[i]
    # Use the exact same section query and configuration as LFProp.
    import aerosandbox as asb

    a = asb.Airfoil(coordinates=g["airfoils"][i])
    aout = a.get_aero_from_neuralfoil(
        alpha=float(state.angle_of_attack_deg),
        Re=float(state.reynolds_number),
        mach=float(state.mach_number),
        model_size="xxxlarge",
    )
    confidence[i] = float(np.asarray(aout["analysis_confidence"]).item())
    q = 0.5 * p.environment.rho * float(state.relative_velocity) ** 2
    for j, side in enumerate(("upper", "lower")):
        cp[i, j] = q * (
            1
            - np.array(
                [
                    float(np.asarray(aout[f"{side}_bl_ue/vinf_{k}"]).item())
                    for k in range(32)
                ]
            )
            ** 2
        )
np.savez_compressed(
    out / "loads.npz",
    r=g["r"],
    chord=g["chord"],
    twist=g["twist"],
    sweep=g["sweep"],
    rake=g["rake"],
    airfoils=g["airfoils"],
    pressure=cp,
    x_nf=nf.bl_x_points,
    beam_vm=beam.von_mises_stress,
    beam_normal=beam.normal_stress,
    beam_torsion=beam.torsional_shear_stress,
    beam_force=beam.internal_force,
    beam_moment=beam.internal_moment,
    centroids=beam.section_centroids,
    profiles=np.array(calc._section_geometry().profiles),
    tip_radius=g["tip_radius"],
    confidence=confidence,
    beam_cf=beam.centrifugal_stress,
    bemt_thrust=s["section_thrust"].sum() / p.n_blades,
    bemt_torque=s["section_torque"].sum() / p.n_blades,
)
print(
    "Beam peak MPa:",
    beam.von_mises_stress.max() / 1e6,
    "normal:",
    abs(beam.normal_stress).max() / 1e6,
    "torsion:",
    beam.torsional_shear_stress.max() / 1e6,
    "CF:",
    beam.centrifugal_stress.max() / 1e6,
    flush=True,
)
print(
    "Per blade thrust:",
    s["section_thrust"].sum() / p.n_blades,
    "torque:",
    s["section_torque"].sum() / p.n_blades,
    flush=True,
)
