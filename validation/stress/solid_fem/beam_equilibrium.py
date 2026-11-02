"""Check stress recovery against signed force and bending-moment definitions."""

import json
import sys
from pathlib import Path

import numpy as np

from LFProp import Propeller
from LFProp.Analyze import BladeStressCalculator, Environment, Simulation
from LFProp.geometry import load_propeller_geometry

root = Path(sys.argv[1])
repo = Path(sys.argv[2])
d = np.load(root / "loads.npz")
p = Propeller(
    load_propeller_geometry(repo / "Data/10x7E.pkl"),
    Environment(),
    Simulation(revolutions=1, timesteps_per_revolution=100, device="cpu"),
)
c = BladeStressCalculator(p)
s = c._section_geometry()
recovered = []
for i, profile in enumerate(s.profiles):
    xx = profile[:, 0] - s.centroids[i, 0]
    zz = profile[:, 2] - s.centroids[i, 2]
    coefficients = np.linalg.lstsq(
        np.column_stack((np.ones(len(xx)), xx, zz)), d["beam_normal"][i], rcond=None
    )[0]
    constant, a, b = coefficients
    recovered.append([-a * s.i_xz[i] - b * s.i_xx[i], a * s.i_zz[i] + b * s.i_xz[i]])
recovered = np.array(recovered)
expected = d["beam_moment"][:, [0, 2]]
error = np.linalg.norm(recovered - expected) / np.linalg.norm(expected)
opposite = np.linalg.norm(recovered + expected) / np.linalg.norm(expected)
axial = d["beam_force"][:, 1] / s.areas
corrected_normal = 2 * axial[:, None] - d["beam_normal"]
corrected_vm = np.sqrt(corrected_normal**2 + 3 * d["beam_torsion"] ** 2)
result = {
    "definition": "For traction sigma dot e_y on a +y cut: Mx=-integral(z*sigma_yy)dA and Mz=integral(x*sigma_yy)dA.",
    "relative_moment_error": float(error),
    "relative_error_against_negative_moment": float(opposite),
    "opposite_bending_sign_detected": bool(opposite < 1e-8),
    "sign_corrected_beam_peak_MPa": float(corrected_vm.max() / 1e6),
    "production_code_modified": False,
}
(root / "beam_equilibrium.json").write_text(json.dumps(result, indent=2))
np.savez_compressed(
    root / "sign_corrected_beam.npz", vm=corrected_vm, normal=corrected_normal
)
print(json.dumps(result, indent=2))
