"""DOLFINx P1/P2 isotropic elasticity; one blade, centrifugal and NeuralFoil pressure.

Run in dolfinx/dolfinx:stable with this directory mounted at /work.
Pressure is evaluated in the local untwisted section and interpolated radially.
"""

import argparse
import json
import time
from pathlib import Path

import gmsh
import numpy as np
import ufl
from dolfinx import fem, geometry, io, mesh
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.io import gmsh as gmshio
from mpi4py import MPI
from petsc4py import PETSc

parser = argparse.ArgumentParser()
parser.add_argument("--scale", type=float, default=1.0)
parser.add_argument("--degree", type=int, default=2)
parser.add_argument(
    "--load", choices=["combined", "centrifugal", "pressure"], default="combined"
)
args = parser.parse_args()
start = time.time()
root = Path(__file__).resolve().parent
data = np.load(root / "loads.npz")
name = f"nonlinear_p{args.degree}_s{args.scale:g}_{args.load}"
out = root / name
out.mkdir(exist_ok=True)
comm = MPI.COMM_WORLD
# Same loft geometry for every mesh; vary volume/surface element sizes.
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.open(str(root / "blade.geo"))
gmsh.option.setNumber("Mesh.MeshSizeFactor", args.scale)
gmsh.model.mesh.generate(3)
# Tag all surfaces so gmshio imports facets; root identified geometrically below.
surfaces = [tag for dim, tag in gmsh.model.getEntities(2)]
gmsh.model.addPhysicalGroup(2, surfaces, 2)
md = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=3)
msh = md.mesh
gmsh.finalize()
V = fem.functionspace(msh, ("Lagrange", args.degree, (3,)))
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
x = ufl.SpatialCoordinate(msh)
n = ufl.FacetNormal(msh)
E = 21.37e9
nu = 0.35
rho = 1700.0
omega = 7000 * 2 * np.pi / 60
mu = E / (2 * (1 + nu))
lam = E * nu / ((1 + nu) * (1 - 2 * nu))


def sigma(w):
    e = ufl.sym(ufl.grad(w))
    return 2 * mu * e + lam * ufl.tr(e) * ufl.Identity(3)


fdim = 2
msh.topology.create_connectivity(fdim, 3)
root_facets = mesh.locate_entities_boundary(
    msh, fdim, lambda x: np.isclose(x[1], data["r"][0], atol=1e-10)
)
root_dofs = fem.locate_dofs_topological(V, fdim, root_facets)
bc = fem.dirichletbc(np.zeros(3, dtype=PETSc.ScalarType), root_dofs, V)
# Continuous pressure trace, assigned using upper/lower local airfoil position.
Q = fem.functionspace(msh, ("Lagrange", 1))
pressure = fem.Function(Q)
r = data["r"]
pres = data["pressure"]
af = data["airfoils"]


def pressure_at(points):
    radial = points[1]
    theta = np.deg2rad(np.interp(radial, r, data["twist"]))
    chord = np.interp(radial, r, data["chord"])
    xx = points[0] + np.interp(radial, r, data["sweep"])
    zz = points[2] - np.interp(radial, r, data["rake"])
    xc = (np.cos(theta) * xx - np.sin(theta) * zz) / chord
    zc = (np.sin(theta) * xx + np.cos(theta) * zz) / chord
    hi = np.clip(np.searchsorted(r, radial, side="right"), 1, len(r) - 1)
    lo = hi - 1
    frac = (radial - r[lo]) / (r[hi] - r[lo])
    result = np.zeros(len(radial))
    # Local camber identifies the side without relying on global axis normals.
    for i in np.unique(lo):
        sel = np.where(lo == i)[0]
        camber = []
        for station in (i, i + 1):
            upper = np.interp(
                xc[sel], af[station, :101, 0][::-1], af[station, :101, 1][::-1]
            )
            lower = np.interp(xc[sel], af[station, 100:, 0], af[station, 100:, 1])
            camber.append((upper + lower) / 2)
        middle = (1 - frac[sel]) * camber[0] + frac[sel] * camber[1]
        side = np.where(zc[sel] >= middle, 0, 1)
        for side_id in (0, 1):
            ids = sel[side == side_id]
            result[ids] = (1 - frac[ids]) * np.interp(
                xc[ids], data["x_nf"], pres[i, side_id]
            ) + frac[ids] * np.interp(xc[ids], data["x_nf"], pres[i + 1, side_id])
    return result


pressure.interpolate(pressure_at)
# Remove pressure on both end caps; root is clamped and tip is free.
end_facets = mesh.locate_entities_boundary(
    msh,
    fdim,
    lambda x: np.isclose(x[1], r[0], atol=1e-10) | np.isclose(x[1], r[-1], atol=1e-10),
)
ext = mesh.exterior_facet_indices(msh.topology)
skin = np.setdiff1d(ext, end_facets)
facet_ids = np.sort(np.r_[skin, end_facets]).astype(np.int32)
vals = np.where(np.isin(facet_ids, skin), 1, 2).astype(np.int32)
tags = mesh.meshtags(msh, fdim, facet_ids, vals)
ds = ufl.Measure(
    "ds", domain=msh, subdomain_data=tags, metadata={"quadrature_degree": 4}
)
dx = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 4})
f = ufl.as_vector((rho * omega**2 * x[0], rho * omega**2 * x[1], 0.0))
body_factor = 0.0 if args.load == "pressure" else 1.0
pressure_factor = 0.0 if args.load == "centrifugal" else 1.0
traction = -pressure * n
L = body_factor * ufl.inner(f, v) * dx + pressure_factor * ufl.inner(traction, v) * ds(
    1
)
a = ufl.inner(sigma(u), ufl.sym(ufl.grad(v))) * dx
print(
    name,
    "cells",
    msh.topology.index_map(3).size_global,
    "dofs",
    V.dofmap.index_map.size_global * 3,
    "assembling",
    flush=True,
)
uh = fem.Function(V)
F = ufl.variable(ufl.Identity(3) + ufl.grad(uh))
J = ufl.det(F)
psi = mu / 2 * (ufl.tr(F.T * F) - 3) - mu * ufl.ln(J) + lam / 2 * ufl.ln(J) ** 2
P = ufl.diff(psi, F)
load_factor = fem.Constant(msh, PETSc.ScalarType(0.0))
follower_body = ufl.as_vector(
    (rho * omega**2 * (x[0] + uh[0]), rho * omega**2 * (x[1] + uh[1]), 0.0)
)
follower_traction = -pressure * J * ufl.inv(F).T * n
residual_form = ufl.inner(P, ufl.grad(v)) * dx - load_factor * (
    body_factor * ufl.inner(follower_body, v) * dx
    + pressure_factor * ufl.inner(follower_traction, v) * ds(1)
)
problem = NonlinearProblem(
    residual_form,
    uh,
    petsc_options_prefix="nonlinear_",
    bcs=[bc],
    petsc_options={
        "snes_type": "newtonls",
        "snes_linesearch_type": "basic",
        "snes_rtol": 1e-7,
        "snes_atol": 1e-6,
        "snes_max_it": 40,
        "snes_monitor": None,
        "snes_converged_reason": None,
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "mat_mumps_icntl_14": 100,
        "snes_error_if_not_converged": True,
    },
)
for step in (0.001, 0.005, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
    load_factor.value = step
    problem.solve()
    print(
        "Load fraction",
        step,
        "Newton iterations",
        problem.solver.getIterationNumber(),
        "residual",
        problem.solver.getFunctionNorm(),
        flush=True,
    )
reason = problem.solver.getConvergedReason()
assert reason > 0
residual = problem.solver.getFunctionNorm()


def sigma(w):
    FF = ufl.Identity(3) + ufl.grad(w)
    JJ = ufl.det(FF)
    return (
        mu * (FF * FF.T - ufl.Identity(3)) + lam * ufl.ln(JJ) * ufl.Identity(3)
    ) / JJ


S = fem.functionspace(msh, ("DG", max(args.degree - 1, 0), (3, 3)))
stress = fem.Function(S)
stress.interpolate(fem.Expression(sigma(uh), S.element.interpolation_points))
# Evaluate unaveraged element stresses on skin facets, at three interior quadrature points.
f2c = msh.topology.connectivity(2, 3)
f2v = msh.topology.connectivity(2, 0)
if f2v is None:
    msh.topology.create_connectivity(2, 0)
    f2v = msh.topology.connectivity(2, 0)
vg = mesh.entities_to_geometry(msh, 2, skin, False)
vertices = msh.geometry.x[vg]
pts = []
cells = []
for weights in ((2 / 3, 1 / 6, 1 / 6), (1 / 6, 2 / 3, 1 / 6), (1 / 6, 1 / 6, 2 / 3)):
    pts.append(np.einsum("j,ijk->ik", weights, vertices))
    cells.append(np.array([f2c.links(int(i))[0] for i in skin], dtype=np.int32))
points = np.vstack(pts)
cell_ids = np.concatenate(cells)
sig = stress.eval(points, cell_ids).reshape(-1, 3, 3)
dev = sig - np.trace(sig, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
vm = np.sqrt(1.5 * np.sum(dev * dev, axis=(1, 2)))
disp = uh.eval(points, cell_ids)
area = (
    np.linalg.norm(
        np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]),
        axis=1,
    )
    / 2
)
weights = np.tile(area / 3, 3)
force = np.array([fem.assemble_scalar(fem.form(traction[j] * ds(1))) for j in range(3)])
body_force = np.array([fem.assemble_scalar(fem.form(f[j] * dx)) for j in range(3)])
# Probe LFProp's exact surface grid, slightly inset toward section centroid to avoid rounding/outside errors.
profiles = data["profiles"]
centers = data["centroids"]
probes = (profiles * 0.999 + centers[:, None, :] * 0.001).reshape(-1, 3)
tree = geometry.bb_tree(msh, 3)
candidates = geometry.compute_collisions_points(tree, probes)
coll = geometry.compute_colliding_cells(msh, candidates, probes)
valid = np.array([i for i in range(len(probes)) if len(coll.links(i))])
pcells = np.array([coll.links(int(i))[0] for i in valid], dtype=np.int32)
probe_sig = np.full((len(probes), 3, 3), np.nan)
probe_sig[valid] = stress.eval(probes[valid], pcells).reshape(-1, 3, 3)
pd = probe_sig - np.trace(probe_sig, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
probe_vm = np.sqrt(1.5 * np.sum(pd * pd, axis=(1, 2))).reshape(profiles.shape[:2])
# Retain force quadrature for pressure-matched beam-resultant recovery.
cell_centers = mesh.compute_midpoints(
    msh, 3, np.arange(msh.topology.index_map(3).size_local, dtype=np.int32)
)
cv = mesh.entities_to_geometry(
    msh, 3, np.arange(len(cell_centers), dtype=np.int32), False
)
tetxyz = msh.geometry.x[cv]
volumes = np.abs(np.linalg.det(tetxyz[:, 1:] - tetxyz[:, :1])) / 6
body_samples = []
body_vectors = []
for aidx in range(4):
    bary = np.full(4, 0.1381966011250105)
    bary[aidx] = 0.5854101966249685
    pos = np.einsum("j,ijk->ik", bary, tetxyz)
    bf = rho * omega**2 * pos
    bf[:, 2] = 0
    body_samples.append(pos)
    body_vectors.append(bf * volumes[:, None] / 4)
# Geometric facet normal oriented away from the adjoining tetrahedron.
av = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]) / 2
adj = np.array([f2c.links(int(i))[0] for i in skin])
inward = np.einsum("ij,ij->i", av, vertices.mean(axis=1) - cell_centers[adj]) < 0
av[inward] *= -1
pq = pressure.eval(points, cell_ids).reshape(-1)
pressure_vectors = -pq[:, None] * np.tile(av / 3, (3, 1))
np.savez_compressed(
    out / "solution.npz",
    pressure_vectors=pressure_vectors,
    body_points=np.vstack(body_samples),
    body_vectors=np.vstack(body_vectors),
    points=points,
    vm=vm,
    stress=sig,
    displacement=disp,
    area_weights=weights,
    probe_vm=probe_vm,
    force=force,
    body_force=body_force,
)
with io.XDMFFile(comm, str(out / "stress.xdmf"), "w") as xf:
    xf.write_mesh(msh)
    vm0 = fem.Function(fem.functionspace(msh, ("DG", 0)))
    expr = sigma(uh)
    devexpr = ufl.dev(expr)
    vm0.interpolate(
        fem.Expression(
            ufl.sqrt(1.5 * ufl.inner(devexpr, devexpr)),
            vm0.function_space.element.interpolation_points,
        )
    )
    vm0.name = "von_Mises_Pa"
    xf.write_function(vm0)
metrics = {
    "name": name,
    "cells": msh.topology.index_map(3).size_global,
    "dofs": V.dofmap.index_map.size_global * 3,
    "peak_surface_MPa": float(vm.max() / 1e6),
    "peak_r_R": float(points[vm.argmax(), 1] / data["tip_radius"]),
    "max_sample_displacement_mm": float(np.linalg.norm(disp, axis=1).max() * 1000),
    "pressure_force_N": force.tolist(),
    "body_force_N": body_force.tolist(),
    "absolute_nonlinear_force_residual": residual,
    "solver_reason": int(reason),
    "seconds": time.time() - start,
    "probe_valid_fraction": len(valid) / len(probes),
}
(out / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics), flush=True)
