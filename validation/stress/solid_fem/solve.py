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
from dolfinx.fem.petsc import LinearProblem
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
name = f"p{args.degree}_s{args.scale:g}_{args.load}"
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
ds = ufl.Measure("ds", domain=msh, subdomain_data=tags)
dx = ufl.Measure("dx", domain=msh)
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
problem = LinearProblem(
    a,
    L,
    petsc_options_prefix="elastic_",
    bcs=[bc],
    petsc_options={
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "mat_mumps_icntl_14": 100,
    },
)
uh = problem.solve()
reason = problem.solver.getConvergedReason()
assert reason > 0, reason
# Relative residual of the actual constrained linear system.
res = problem.b.copy()
problem.A.mult(uh.x.petsc_vec, res)
res.axpy(-1, problem.b)
residual = res.norm() / problem.b.norm()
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
# Independent cut-plane force/moment equilibrium from the computed stress tensor.
cut_force = []
cut_moment = []
cut_area = []
for station in (5, 10, 15, 20, 30, 40):
    yy = float(r[station]) + 1e-9
    crossed = np.flatnonzero(
        (tetxyz[:, :, 1].min(axis=1) < yy) & (tetxyz[:, :, 1].max(axis=1) > yy)
    )
    qp = []
    qc = []
    qw = []
    for ci in crossed:
        vv = tetxyz[ci]
        polygon = []
        for aa, bb in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
            if (vv[aa, 1] - yy) * (vv[bb, 1] - yy) < 0:
                tt = (yy - vv[aa, 1]) / (vv[bb, 1] - vv[aa, 1])
                polygon.append(vv[aa] + tt * (vv[bb] - vv[aa]))
        poly = np.asarray(polygon)
        cc = poly.mean(axis=0)
        angle = np.arctan2(poly[:, 2] - cc[2], poly[:, 0] - cc[0])
        poly = poly[np.argsort(angle)]
        for jj in range(1, len(poly) - 1):
            tri = poly[[0, jj, jj + 1]]
            ar = np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])) / 2
            for bary in (
                (2 / 3, 1 / 6, 1 / 6),
                (1 / 6, 2 / 3, 1 / 6),
                (1 / 6, 1 / 6, 2 / 3),
            ):
                qp.append(np.asarray(bary) @ tri)
                qc.append(ci)
                qw.append(ar / 3)
    qp = np.asarray(qp)
    qw = np.asarray(qw)
    sigq = stress.eval(qp, np.asarray(qc, dtype=np.int32)).reshape(-1, 3, 3)
    df = sigq[:, :, 1] * qw[:, None]
    cut_force.append(df.sum(axis=0))
    cut_moment.append(np.cross(qp - data["centroids"][station], df).sum(axis=0))
    cut_area.append(qw.sum())
np.savez_compressed(
    out / "cuts.npz",
    stations=[5, 10, 15, 20, 30, 40],
    force=cut_force,
    moment=cut_moment,
    area=cut_area,
)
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
    "relative_residual": residual,
    "solver_reason": int(reason),
    "seconds": time.time() - start,
    "probe_valid_fraction": len(valid) / len(probes),
}
(out / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics), flush=True)
