"""Independent 3-D tetrahedral stress check for APC 10x7E in hover.

Run from the repository root with ``.venv/bin/python validation/stress/archive/linear_tetra/solve.py``.
The solid is isotropic and linearly elastic; centrifugal acceleration and
NeuralFoil-derived pressure act on a single blade clamped at its innermost
section. The pressure uses Cp = 1 - (Ue/Uinf)**2 at NeuralFoil's 32 stations.
"""

import argparse
from pathlib import Path

import aerosandbox as asb
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from LFProp import Propeller
from LFProp.Analyze import BEMT, BladeStressCalculator, Environment, Simulation
from LFProp.geometry import load_propeller_geometry

ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()
)
RPM = 7000.0
DENSITY = 1700.0
YOUNGS_MODULUS = 21.37e9  # 3.1 MSI, as in the deformation example
POISSON_RATIO = 0.35


def pressure_table(propeller, solution, indices, boundary_indices):
    """Return surface gauge pressure at sampled radial/airfoil nodes."""
    geometry = propeller.geometry
    pressure = np.zeros((len(indices), len(boundary_indices)))
    for row, station in enumerate(indices):
        if not propeller.aerodynamic_section_mask[station]:
            continue
        state = solution.iloc[station]
        output = asb.Airfoil(
            coordinates=geometry["airfoils"][station]
        ).get_aero_from_neuralfoil(
            alpha=float(state.angle_of_attack_deg),
            Re=float(state.reynolds_number),
            mach=float(state.mach_number),
            model_size="xxxlarge",
        )
        q = 0.5 * propeller.environment.rho * float(state.relative_velocity) ** 2
        x_stations = (np.arange(32) + 0.5) / 32.0
        for col, boundary in enumerate(boundary_indices):
            side = "upper" if boundary <= 100 else "lower"
            values = np.array(
                [
                    float(np.asarray(output[f"{side}_bl_ue/vinf_{j}"]).item())
                    for j in range(32)
                ]
            )
            cp = 1.0 - values**2
            x = geometry["airfoils"][station][boundary, 0]
            pressure[row, col] = q * np.interp(x, x_stations, cp)
    return pressure


def mesh(geometry, radial_indices, boundary_indices):
    """Structured section fan, split into positive-volume linear tetrahedra."""
    stations = []
    for i in radial_indices:
        chord = geometry["chord"][i]
        twist = np.deg2rad(geometry["twist"][i])
        airfoil = geometry["airfoils"][i][boundary_indices]
        x = -geometry["sweep"][i] + chord * (
            np.cos(twist) * airfoil[:, 0] + np.sin(twist) * airfoil[:, 1]
        )
        z = geometry["rake"][i] + chord * (
            -np.sin(twist) * airfoil[:, 0] + np.cos(twist) * airfoil[:, 1]
        )
        boundary = np.column_stack((x, np.full_like(x, geometry["r"][i]), z))
        center = boundary.mean(axis=0)
        stations.append(
            np.vstack((center, center + 0.5 * (boundary - center), boundary))
        )
    n = len(boundary_indices)
    nodes = np.vstack(stations)
    tris = []
    for j in range(n):
        k = (j + 1) % n
        tris.extend(
            (
                (0, 1 + j, 1 + k),
                (1 + j, 1 + n + j, 1 + n + k),
                (1 + j, 1 + n + k, 1 + k),
            )
        )
    stride = 1 + 2 * n
    tets = []
    for s in range(len(radial_indices) - 1):
        for a, b, c in tris:
            lo = np.array((a, b, c)) + s * stride
            hi = lo + stride
            tets.extend(
                (
                    (lo[0], lo[1], lo[2], hi[2]),
                    (lo[0], lo[1], hi[1], hi[2]),
                    (lo[0], hi[0], hi[1], hi[2]),
                )
            )
    tets = np.asarray(tets)
    jac = nodes[tets[:, 1:]] - nodes[tets[:, :1]]
    negative = np.linalg.det(jac) < 0
    tets[negative, 1], tets[negative, 2] = (
        tets[negative, 2].copy(),
        tets[negative, 1].copy(),
    )
    return nodes, tets


def solve(nodes, tets, pressure, geometry, radial_indices, boundary_indices):
    """Assemble and solve small-strain isotropic elasticity with P1 tets."""
    lam = (
        YOUNGS_MODULUS * POISSON_RATIO / ((1 + POISSON_RATIO) * (1 - 2 * POISSON_RATIO))
    )
    mu = YOUNGS_MODULUS / (2 * (1 + POISSON_RATIO))
    constitutive = np.diag([lam + 2 * mu] * 3 + [mu] * 3)
    constitutive[:3, :3] += lam * (np.ones((3, 3)) - np.eye(3))
    ndof = 3 * len(nodes)
    force = np.zeros((len(nodes), 3))
    rows, cols, data = [], [], []
    omega2 = (2 * np.pi * RPM / 60) ** 2
    for tet in tets:
        xyz = nodes[tet]
        jac = (xyz[1:] - xyz[0]).T
        volume = abs(np.linalg.det(jac)) / 6
        grad = np.vstack((-np.ones(3) @ np.linalg.inv(jac), np.linalg.inv(jac)))
        b = np.zeros((6, 12))
        for a in range(4):
            gx, gy, gz = grad[a]
            b[0, 3 * a] = gx
            b[1, 3 * a + 1] = gy
            b[2, 3 * a + 2] = gz
            b[3, 3 * a : 3 * a + 2] = gy, gx
            b[4, 3 * a + 1 : 3 * a + 3] = gz, gy
            b[5, (3 * a, 3 * a + 2)] = gz, gx
        ke = volume * b.T @ constitutive @ b
        dofs = (3 * tet[:, None] + np.arange(3)).ravel()
        rows.extend(np.repeat(dofs, 12))
        cols.extend(np.tile(dofs, 12))
        data.extend(ke.ravel())
        force[tet, :2] += DENSITY * omega2 * volume * xyz[:, :2].mean(axis=0) / 4
    n = len(boundary_indices)
    stride = 1 + 2 * n
    for s in range(len(radial_indices) - 1):
        for j in range(n):
            k = (j + 1) % n
            a = s * stride + 1 + n + j
            b = s * stride + 1 + n + k
            c = (s + 1) * stride + 1 + n + j
            d = (s + 1) * stride + 1 + n + k
            for tri, p in (
                ((a, b, d), (pressure[s, j] + pressure[s, k] + pressure[s + 1, k]) / 3),
                (
                    (a, d, c),
                    (pressure[s, j] + pressure[s + 1, j] + pressure[s + 1, k]) / 3,
                ),
            ):
                x = nodes[list(tri)]
                area_vec = np.cross(x[1] - x[0], x[2] - x[0]) / 2
                # The cross product points inward for the section's TE-upper-LE-lower order.
                force[list(tri)] += p * area_vec / 3
    stiffness = sparse.coo_matrix((data, (rows, cols)), shape=(ndof, ndof)).tocsr()
    free = np.arange(3 * stride, ndof)
    displacement = np.zeros(ndof)
    displacement[free] = spsolve(stiffness[free][:, free], force.ravel()[free])
    nodal_stress = np.zeros((len(nodes), 6))
    weights = np.zeros(len(nodes))
    for tet in tets:
        xyz = nodes[tet]
        jac = (xyz[1:] - xyz[0]).T
        inv = np.linalg.inv(jac)
        grad = np.vstack((-np.ones(3) @ inv, inv))
        b = np.zeros((6, 12))
        for a in range(4):
            gx, gy, gz = grad[a]
            b[0, 3 * a] = gx
            b[1, 3 * a + 1] = gy
            b[2, 3 * a + 2] = gz
            b[3, 3 * a : 3 * a + 2] = gy, gx
            b[4, 3 * a + 1 : 3 * a + 3] = gz, gy
            b[5, (3 * a, 3 * a + 2)] = gz, gx
        stress = constitutive @ (
            b @ displacement[(3 * tet[:, None] + np.arange(3)).ravel()]
        )
        volume = abs(np.linalg.det(jac)) / 6
        nodal_stress[tet] += volume * stress
        weights[tet] += volume
    nodal_stress /= weights[:, None]
    sx, sy, sz, txy, tyz, txz = nodal_stress.T
    vm = np.sqrt(
        ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) / 2
        + 3 * (txy * txy + tyz * tyz + txz * txz)
    )
    return (
        vm.reshape(len(radial_indices), stride)[:, 1 + n :],
        displacement.reshape(-1, 3),
        force.sum(axis=0),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radial-step", type=int, default=2)
    parser.add_argument("--boundary-step", type=int, default=4)
    args = parser.parse_args()
    geometry = load_propeller_geometry(ROOT / "Data/10x7E.pkl")
    propeller = Propeller(
        geometry,
        Environment(),
        Simulation(revolutions=1, timesteps_per_revolution=100, device="cpu"),
    )
    bemt = BEMT(propeller, rpm=RPM, v_inf=0.0)
    beam = BladeStressCalculator(propeller).compute_full_stress(DENSITY, bemt)
    solution = bemt.solution_for(RPM, 0.0)
    radial = np.unique(np.r_[np.arange(0, 51, args.radial_step), 50])
    boundary = np.arange(0, 200, args.boundary_step)
    pressure = pressure_table(propeller, solution, radial, boundary)
    nodes, tets = mesh(geometry, radial, boundary)
    vm, displacement, total_force = solve(
        nodes, tets, pressure, geometry, radial, boundary
    )
    beam_vm = beam.von_mises_stress[np.ix_(radial, boundary)]
    output = (
        ROOT
        / f"validation/stress/archive/linear_tetra/stress_fem_apc_r{args.radial_step}_b{args.boundary_step}.npz"
    )
    np.savez_compressed(
        output,
        radial_indices=radial,
        boundary_indices=boundary,
        radius=geometry["r"][radial],
        fem_vm_pa=vm,
        beam_vm_pa=beam_vm,
        pressure_pa=pressure,
        nodes=nodes,
        tets=tets,
        displacement_m=displacement,
        total_applied_force_n=total_force,
    )
    print(f"FEM: {len(nodes)} nodes, {len(tets)} tetrahedra")
    print(
        f"FEM peak {vm.max() / 1e6:.3f} MPa at r/R={geometry['r'][radial[np.unravel_index(vm.argmax(), vm.shape)[0]]] / geometry['tip_radius']:.3f}"
    )
    print(
        f"Beam peak {beam_vm.max() / 1e6:.3f} MPa at r/R={geometry['r'][radial[np.unravel_index(beam_vm.argmax(), beam_vm.shape)[0]]] / geometry['tip_radius']:.3f}"
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
