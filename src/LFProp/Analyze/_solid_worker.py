"""Isolated DOLFINx P2 worker invoked by LFProp.Analyze.solid.

Only this process imports DOLFINx/PETSc/Gmsh. Inputs and outputs use /work.
"""

import json
import time
from pathlib import Path

import gmsh
import numpy as np
import ufl
from dolfinx import fem, io, mesh
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import gmsh as gmshio
from mpi4py import MPI
from petsc4py import PETSc

start = time.time()
root = Path("/work")
config = json.loads((root / "solid_config.json").read_text())
data = np.load(root / "solid_inputs.npz")
out = root
comm = MPI.COMM_WORLD
# Same loft geometry for every mesh; vary volume/surface element sizes.
if config["mesh_file"] is not None:
    with io.XDMFFile(comm, config["mesh_file"], "r") as xf:
        msh = xf.read_mesh(name="mesh")
else:
    profiles = data["profiles"]
    stations = np.unique(
        np.r_[np.arange(0, len(profiles), config["radial_stride"]), len(profiles) - 1]
    )
    lines = [
        'SetFactory("OpenCASCADE");',
        "Geometry.OCCThruSectionsDegree = 3;",
        "Mesh.MeshSizeMin = 0.00015;",
        "Mesh.MeshSizeMax = 0.0025;",
        "Mesh.MeshSizeFromCurvature = 12;",
        "Mesh.Algorithm3D = 10;",
    ]
    point_tag = 1
    loops = []
    for k, station in enumerate(stations):
        le = int(np.argmin(data["airfoils"][station, :, 0]))
        stride = config["profile_stride"]
        selected = np.unique(
            np.r_[
                np.arange(0, le, stride),
                le,
                np.arange(le + stride, profiles.shape[1] - 1, stride),
                profiles.shape[1] - 1,
            ]
        )
        profile = profiles[station, selected].copy()
        profile[-1] = profile[0]
        tags = []
        for pt in profile:
            lines.append(
                f"Point({point_tag}) = {{{pt[0]:.16g},{pt[1]:.16g},{pt[2]:.16g},0.001}};"
            )
            tags.append(point_tag)
            point_tag += 1
        le_index = int(np.flatnonzero(selected == le)[0])
        curve = 10001 + 10 * k
        loop = 20001 + k
        lines.extend(
            [
                f"Spline({curve}) = {{{','.join(map(str, tags[: le_index + 1]))}}};",
                f"Spline({curve + 1}) = {{{','.join(map(str, tags[le_index:]))}}};",
                f"Curve Loop({loop}) = {{{curve},{curve + 1}}};",
            ]
        )
        loops.append(loop)
    lines.append(f"Ruled ThruSections(1) = {{{','.join(map(str, loops))}}};")
    lines.append('Physical Volume("blade") = {1};')
    (root / "solid_blade.geo").write_text("\n".join(lines) + "\n")
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.open(str(root / "solid_blade.geo"))
    gmsh.option.setNumber("Mesh.MeshSizeFactor", config["mesh_scale"])
    gmsh.model.mesh.generate(3)
    gmsh.model.addPhysicalGroup(2, [tag for _, tag in gmsh.model.getEntities(2)], 2)
    msh = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=3).mesh
    gmsh.finalize()
V = fem.functionspace(msh, ("Lagrange", 2, (3,)))
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
x = ufl.SpatialCoordinate(msh)
n = ufl.FacetNormal(msh)
E = config["youngs_modulus"]
nu = config["poisson_ratio"]
rho = config["density"]
omega = config["rpm"] * 2 * np.pi / 60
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
                xc[sel],
                af[station, : int(np.argmin(af[station, :, 0])) + 1, 0][::-1],
                af[station, : int(np.argmin(af[station, :, 0])) + 1, 1][::-1],
            )
            lower = np.interp(
                xc[sel],
                af[station, int(np.argmin(af[station, :, 0])) :, 0],
                af[station, int(np.argmin(af[station, :, 0])) :, 1],
            )
            camber.append((upper + lower) / 2)
        middle = (1 - frac[sel]) * camber[0] + frac[sel] * camber[1]
        side = np.where(zc[sel] >= middle, 0, 1)
        for side_id in (0, 1):
            ids = sel[side == side_id]
            result[ids] = (1 - frac[ids]) * np.interp(
                xc[ids], data["pressure_x"], pres[i, side_id]
            ) + frac[ids] * np.interp(xc[ids], data["pressure_x"], pres[i + 1, side_id])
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
body_factor = 0.0 if config["load"] == "pressure" else 1.0
pressure_factor = 0.0 if config["load"] == "centrifugal" else 1.0
traction = -pressure * n
L = body_factor * ufl.inner(f, v) * dx + pressure_factor * ufl.inner(traction, v) * ds(
    1
)
a = ufl.inner(sigma(u), ufl.sym(ufl.grad(v))) * dx
print(
    "solid",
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
S = fem.functionspace(msh, ("DG", max(2 - 1, 0), (3, 3)))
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
# Applied section resultants from the actual solver quadrature.
F = np.zeros((len(r), 3))
M = np.zeros_like(F)
body_points = np.vstack(body_samples)
body_vectors = np.vstack(body_vectors)
for i, rr in enumerate(r):
    for pos, vec, factor in [
        (points, pressure_vectors, pressure_factor),
        (body_points, body_vectors, body_factor),
    ]:
        sel = pos[:, 1] > rr
        F[i] += factor * vec[sel].sum(axis=0)
        M[i] += factor * np.cross(pos[sel] - data["centroids"][i], vec[sel]).sum(axis=0)
np.savez_compressed(
    out / "solid_result.npz",
    points=points,
    stress_tensor=sig,
    von_mises_stress=vm,
    displacement=disp,
    area_weights=weights,
    internal_force=F,
    internal_moment=M,
    pressure_force=pressure_factor * force,
    body_force=body_factor * body_force,
)
np.savez_compressed(
    out / "solid_load_quadrature.npz",
    pressure_points=points,
    pressure_vectors=pressure_factor * pressure_vectors,
    body_points=body_points,
    body_vectors=body_factor * body_vectors,
)
with io.XDMFFile(comm, str(out / "solid_mesh.xdmf"), "w") as xf:
    xf.write_mesh(msh)
peak = int(np.argmax(vm))
metrics = dict(
    cells=msh.topology.index_map(3).size_global,
    displacement_dofs=V.dofmap.index_map.size_global * 3,
    peak_surface_MPa=float(vm[peak] / 1e6),
    peak_surface_r_m=float(points[peak, 1]),
    peak_surface_normal_MPa=float(abs(sig[:, 1, 1]).max() / 1e6),
    max_sample_displacement_mm=float(np.linalg.norm(disp, axis=1).max() * 1000),
    relative_residual=float(residual),
    solver_reason=int(reason),
    pressure_force_N=(pressure_factor * force).tolist(),
    body_force_N=(body_factor * body_force).tolist(),
    solver_seconds=time.time() - start,
    peak_converged=False,
    minimum_pressure_confidence=(
        float(np.nanmin(data["confidence"]))
        if np.isfinite(data["confidence"]).any()
        else None
    ),
    geometry_source="provided mesh" if config["mesh_file"] else "ruled CAD loft",
)
if not np.isfinite(vm).all() or residual > 1e-5:
    raise RuntimeError(f"Unacceptable linear solve: residual={residual}")
(out / "solid_metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2), flush=True)
