"""Quadratic manufactured displacement verifies elasticity, body force and traction."""

import json
from pathlib import Path

import numpy as np
import ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI

m = mesh.create_unit_cube(MPI.COMM_WORLD, 3, 3, 3)
V = fem.functionspace(m, ("Lagrange", 2, (3,)))
x = ufl.SpatialCoordinate(m)
n = ufl.FacetNormal(m)
E = 21.37e9
nu = 0.35
mu = E / (2 * (1 + nu))
lam = E * nu / ((1 + nu) * (1 - 2 * nu))


def sigma(u):
    return 2 * mu * ufl.sym(ufl.grad(u)) + lam * ufl.div(u) * ufl.Identity(3)


exact = ufl.as_vector((1e-4 * x[0] ** 2, -2e-4 * x[1] ** 2, 3e-4 * x[2] ** 2))
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
u0 = fem.Function(V)
u0.interpolate(fem.Expression(exact, V.element.interpolation_points))
fac = mesh.locate_entities_boundary(m, 2, lambda x: np.isclose(x[1], 0))
bc = fem.dirichletbc(u0, fem.locate_dofs_topological(V, 2, fac))
a = ufl.inner(sigma(u), ufl.sym(ufl.grad(v))) * ufl.dx
L = (
    ufl.inner(-ufl.div(sigma(exact)), v) * ufl.dx
    + ufl.inner(ufl.dot(sigma(exact), n), v) * ufl.ds
)
p = LinearProblem(
    a,
    L,
    bcs=[bc],
    petsc_options_prefix="test_",
    petsc_options={
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
    },
)
sol = p.solve()
error = np.sqrt(
    fem.assemble_scalar(fem.form(ufl.inner(sol - exact, sol - exact) * ufl.dx))
    / fem.assemble_scalar(fem.form(ufl.inner(exact, exact) * ufl.dx))
)
assert error < 1e-9, error
result = {"relative_L2_displacement_error": float(error), "passed": True}
open(Path(__file__).resolve().parent / "patch_test.json", "w").write(
    json.dumps(result, indent=2)
)
print(result)
