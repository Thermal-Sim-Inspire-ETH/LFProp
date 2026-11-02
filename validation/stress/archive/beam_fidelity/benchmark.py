"""Paired same-process timings; aerodynamic solution is already available."""

import importlib.util
import json
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from LFProp import Propeller
from LFProp.Analyze import BladeStressCalculator
from LFProp.geometry import load_propeller_geometry

OUT = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location(
    "LFProp.Analyze._old_stress", OUT / "baseline/stress.py"
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
# Isolate only the centrifugal correction, retaining old bending and strip logic.
source = (OUT / "baseline/stress.py").read_text()
current = (REPO_ROOT / "src/LFProp/Analyze/stress.py").read_text()
a = source.index("    def _centrifugal_segment_loads(")
end = source.index("    def _aerodynamic_loads(", a)
c = current.index("    def _centrifugal_segment_loads(")
ce = current.index("    def _aerodynamic_loads(", c)
source = source[:a] + current[c:ce] + source[end:]
source = source.replace(
    "centrifugal_positions, centrifugal_forces = self._centrifugal_segment_loads(",
    "centrifugal_positions, centrifugal_forces, couples = self._centrifugal_segment_resultants(",
)
needle = "        centrifugal_stress = self.compute_centrifugal_stress("
source = source.replace(
    needle,
    "        internal_moment[:-1] += np.cumsum(couples[::-1], axis=0)[::-1]\n\n"
    + needle,
)
cfmodule = types.ModuleType("LFProp.Analyze._centrifugal_only")
cfmodule.__package__ = "LFProp.Analyze"
sys.modules[cfmodule.__name__] = cfmodule
exec(compile(source, "centrifugal_only", "exec"), cfmodule.__dict__)
p = Propeller(load_propeller_geometry(REPO_ROOT / "Data/10x7E.pkl"))
frame = pd.read_csv(OUT / "operating_point.csv")
b = SimpleNamespace(
    resolve_operating_point=lambda rpm, v: (7000.0, 0.0),
    solution_for=lambda rpm, v: frame,
)
old = module.BladeStressCalculator(p)
new = BladeStressCalculator(p)
cf = cfmodule.BladeStressCalculator(p)
sections = new._section_geometry()
omega = 7000 * 2 * np.pi / 60
functions = dict(
    old_centrifugal_kernel=lambda: old._centrifugal_segment_loads(
        sections, 1700.0, omega
    ),
    exact_centrifugal_kernel=lambda: new._centrifugal_segment_resultants(
        sections, 1700.0, omega
    ),
    old_full_stress=lambda: old.compute_full_stress(1700.0, b),
    centrifugal_only_full_stress=lambda: cf.compute_full_stress(1700.0, b),
    corrected_full_stress=lambda: new.compute_full_stress(1700.0, b),
)
for fn in functions.values():
    for _ in range(4):
        fn()
samples = {key: [] for key in functions}
rng = np.random.default_rng(123)
for _ in range(60):
    for name in rng.permutation(list(functions)):
        fn = functions[name]
        count = 8 if "full" in name else 80
        start = time.perf_counter_ns()
        for _ in range(count):
            fn()
        samples[name].append((time.perf_counter_ns() - start) / count / 1e6)
results = {
    key: dict(
        median_ms=float(np.median(v)),
        p10_ms=float(np.percentile(v, 10)),
        p90_ms=float(np.percentile(v, 90)),
        batch_count=len(v),
    )
    for key, v in samples.items()
}
a = old.compute_full_stress(1700, b)
z = new.compute_full_stress(1700, b)
olddata = np.load(REPO_ROOT / "validation/stress/solid_fem/loads.npz")
np.testing.assert_allclose(
    a.von_mises_stress, olddata["beam_vm"], rtol=1e-11, atol=1e-6
)
ref = np.load(OUT / "diagnostic_corrected_beam.npz")
np.testing.assert_allclose(z.internal_force, ref["force"], rtol=1e-10, atol=1e-10)
np.testing.assert_allclose(z.internal_moment, ref["moment"], rtol=1e-10, atol=5e-7)
results["case"] = dict(
    propeller="APC 10x7E",
    rpm=7000,
    stations=len(p.geometry["r"]),
    profile_points=len(p.geometry["airfoils"][0]),
    timing_scope="structure only; frozen aerodynamic DataFrame; uncached geometry each full call",
    old_peak_MPa=float(a.von_mises_stress.max() / 1e6),
    corrected_peak_MPa=float(z.von_mises_stress.max() / 1e6),
    old_critical_torque_Nm=float(a.internal_moment[10, 1]),
    corrected_critical_torque_Nm=float(z.internal_moment[10, 1]),
)
np.savez_compressed(
    OUT / "corrected_beam.npz",
    normal=z.normal_stress,
    vm=z.von_mises_stress,
    force=z.internal_force,
    moment=z.internal_moment,
)
(OUT / "benchmark.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
