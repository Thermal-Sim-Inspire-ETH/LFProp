"""Optional quadratic solid elasticity for blade stress beyond beam theory.

The numerical backend runs in an explicitly selected local DOLFINx Docker
image. Ordinary LFProp imports and beam calculations do not require Docker.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .aerodynamics import BEMT
    from .stress import BladeStressCalculator


@dataclass(frozen=True, slots=True)
class SolidBladeStressResult:
    """Unaveraged skin samples of the full 3D linear-elastic stress tensor.

    Units: m, Pa, N and N m. Structural axes are tangential x, radial y,
    propeller-axis z. Section resultants integrate *applied* outboard loads;
    they are not equilibrium-certified integrals of the computed stress.
    """

    points: np.ndarray
    stress_tensor: np.ndarray
    von_mises_stress: np.ndarray
    displacement: np.ndarray
    area_weights: np.ndarray
    internal_force: np.ndarray
    internal_moment: np.ndarray
    pressure_force: np.ndarray
    body_force: np.ndarray
    metrics: dict


def solve_solid_stress(
    calculator: BladeStressCalculator,
    material_density: float,
    bemt: BEMT,
    youngs_modulus: float,
    poisson_ratio: float,
    output_directory: str | Path,
    *,
    rpm: float | None = None,
    v_inf: float | None = None,
    pressure: np.ndarray | None = None,
    pressure_x: np.ndarray | None = None,
    mesh_scale: float = 0.7,
    radial_stride: int = 1,
    profile_stride: int = 2,
    mesh_file: str | Path | None = None,
    docker_image: str = "dolfinx/dolfinx:stable",
    timeout: float = 1800.0,
    load: str = "combined",
) -> SolidBladeStressResult:
    """Solve one clamped blade using P2 tetrahedral isotropic elasticity.

    Pressure defaults to Cp=1-(Ue/Uinf)^2 from the same operating point and
    NeuralFoil configuration as BEMT. It acts normally on the skin; viscous
    wall shear is omitted. Therefore its resultants need not equal BEMT's
    integrated CL/CD/CM loads. Pass pressure [station, upper/lower, x] in Pa
    and pressure_x to reuse an explicitly frozen aerodynamic baseline.

    Small strain/displacement, frozen pressure and centrifugal force on the
    undeformed geometry are assumed. Root is the innermost radial plane.
    No universal peak convergence is implied. The mesh defaults retain all
    radial stations; refine mesh_scale/profile_stride for a convergence study.
    An optional existing XDMF tetrahedral mesh (Grid name 'mesh', adjacent HDF5
    data) bypasses CAD generation; the caller must ensure matching geometry.
    The local Docker image is never pulled and the container has no network.
    """
    if not np.isfinite(material_density) or material_density <= 0:
        raise ValueError("Material density must be finite and positive.")
    if not np.isfinite(youngs_modulus) or youngs_modulus <= 0:
        raise ValueError("Young's modulus must be finite and positive.")
    if not np.isfinite(poisson_ratio) or not -1 < poisson_ratio < 0.5:
        raise ValueError("Poisson ratio must lie strictly between -1 and 0.5.")
    if not np.isfinite(mesh_scale) or mesh_scale <= 0:
        raise ValueError("Mesh scale must be finite and positive.")
    for stride in (radial_stride, profile_stride):
        if not isinstance(stride, int) or isinstance(stride, bool) or stride < 1:
            raise ValueError("Geometry strides must be positive integers.")
    if load not in {"combined", "centrifugal", "pressure"}:
        raise ValueError("Load must be combined, centrifugal, or pressure.")
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be finite and positive.")
    if bool(getattr(bemt, "collective_deg", 0.0)):
        raise ValueError("Solid stress currently requires zero collective pitch.")
    if shutil.which("docker") is None:
        raise RuntimeError("Solid stress requires Docker and a local DOLFINx image.")
    operating_rpm, operating_speed = bemt.resolve_operating_point(rpm, v_inf)
    if not np.isfinite(operating_rpm):
        raise ValueError("RPM must be finite.")
    from ._structural_pressure import surface_pressure

    geom = calculator.geometry
    r = np.asarray(geom["r"], dtype=float)
    af = np.asarray(geom["airfoils"], dtype=float)
    pressure, pressure_x, confidence = surface_pressure(
        calculator, bemt, operating_rpm, operating_speed, pressure, pressure_x, load
    )
    out = Path(output_directory).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    sections = calculator._section_geometry()
    np.savez_compressed(
        out / "solid_inputs.npz",
        r=r,
        airfoils=af,
        pressure=pressure,
        pressure_x=pressure_x,
        confidence=confidence,
        profiles=np.asarray(sections.profiles),
        centroids=sections.centroids,
        **{key: geom[key] for key in ("chord", "twist", "sweep", "rake")},
    )
    config = dict(
        density=float(material_density),
        youngs_modulus=float(youngs_modulus),
        poisson_ratio=float(poisson_ratio),
        rpm=float(operating_rpm),
        mesh_scale=float(mesh_scale),
        radial_stride=radial_stride,
        profile_stride=profile_stride,
        load=load,
        mesh_file=None,
    )
    mounts = []
    if mesh_file is not None:
        mesh_path = Path(mesh_file).expanduser().resolve(strict=True)
        config["mesh_file"] = "/mesh/" + mesh_path.name
        mounts = ["-v", f"{mesh_path.parent}:/mesh:ro"]
    (out / "solid_config.json").write_text(json.dumps(config, indent=2))
    worker = Path(__file__).with_name("_solid_worker.py")
    command = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "XDG_CACHE_HOME=/tmp/lfprop-cache",
        "-e",
        "OMP_NUM_THREADS=4",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-v",
        f"{out}:/work",
        "-v",
        f"{worker}:/solver.py:ro",
        *mounts,
        "-w",
        "/work",
        docker_image,
        "python3",
        "/solver.py",
    ]
    start = time.perf_counter()
    with (out / "solid_solver.log").open("w") as log:
        try:
            subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=timeout,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(
                f"Solid solve failed; see {out / 'solid_solver.log'}"
            ) from exc
    metrics = json.loads((out / "solid_metrics.json").read_text())
    metrics["wall_seconds_including_container"] = time.perf_counter() - start
    metrics["docker_image"] = docker_image
    (out / "solid_metrics.json").write_text(json.dumps(metrics, indent=2))
    with np.load(out / "solid_result.npz") as archive:
        arrays = {name: archive[name] for name in archive.files}
    return SolidBladeStressResult(metrics=metrics, **arrays)
