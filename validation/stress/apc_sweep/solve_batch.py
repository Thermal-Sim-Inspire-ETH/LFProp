"""Run inside DOLFINx: reuse the production solid mesh and factorization.

The first case is solved by the unmodified production worker. Its live FEM
objects are retained with runpy, then only the pressure, centrifugal load and
right-hand side change. This script intentionally belongs to validation;
ordinary LFProp imports never require DOLFINx.
"""

import json
import runpy
import time
from pathlib import Path

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem.petsc import apply_lifting, assemble_vector, assign
from petsc4py import PETSc


def main():
    started = time.perf_counter()
    root = Path("/work")
    loads = np.load(root / "batch_loads.npz")
    rpms = loads["rpms"]
    pressures = loads["pressure"]
    config = json.loads((root / "solid_config.json").read_text())
    inputs = np.load(root / "solid_inputs.npz")
    np.testing.assert_array_equal(inputs["pressure"], pressures[0])
    assert config["rpm"] == rpms[0]

    # Keep exactly the production geometry, boundary conditions, P2 elements,
    # MUMPS factorization, and unaveraged surface quadrature samples.
    state = runpy.run_path("/solver.py")
    setup_seconds = time.perf_counter() - started
    problem = state["problem"]
    uh = state["uh"]
    pressure = state["pressure"]
    msh = state["msh"]
    points = state["points"]
    cell_ids = state["cell_ids"]
    stress = state["stress"]
    original_tensor = state["sig"].copy()
    original_rhs = problem.b.array_r.copy()
    omega_squared = fem.Constant(msh, PETSc.ScalarType(1.0))
    load_scale = fem.Constant(msh, PETSc.ScalarType(1.0))
    x = state["x"]
    f = config["density"] * omega_squared * ufl.as_vector((x[0], x[1], 0.0))
    traction = -pressure * state["n"]
    linear_form = fem.form(
        load_scale
        * (
            ufl.inner(f, state["v"]) * state["dx"]
            + ufl.inner(traction, state["v"]) * state["ds"](1)
        )
    )
    stress_expression = fem.Expression(
        state["sigma"](uh), state["S"].element.interpolation_points
    )
    pressure_forms = [fem.form(traction[j] * state["ds"](1)) for j in range(3)]
    body_forms = [fem.form(f[j] * state["dx"]) for j in range(3)]

    def assemble_rhs(case, scale=1.0):
        state["pres"][:] = pressures[case]
        pressure.interpolate(state["pressure_at"])
        omega_squared.value = PETSc.ScalarType((rpms[case] * 2 * np.pi / 60) ** 2)
        load_scale.value = PETSc.ScalarType(scale)
        with problem.b.localForm() as local:
            local.set(0.0)
        assemble_vector(problem.b, linear_form)
        apply_lifting(problem.b, [problem.a], bcs=[[state["bc"]]])
        problem.b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        state["bc"].set(problem.b.array_w)

    def solve_rhs():
        problem.solver.solve(problem.b, problem.x)
        reason = problem.solver.getConvergedReason()
        if reason <= 0:
            raise RuntimeError(f"FEM solver did not converge: {reason}")
        problem.x.ghostUpdate(
            addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD
        )
        assign(problem.x, uh)
        residual_vector = problem.b.copy()
        problem.A.mult(problem.x, residual_vector)
        residual_vector.axpy(-1, problem.b)
        residual = residual_vector.norm() / problem.b.norm()
        residual_vector.destroy()
        if not np.isfinite(residual) or residual > 1e-5:
            raise RuntimeError(f"FEM relative residual {residual}")
        stress.interpolate(stress_expression)
        tensor = stress.eval(points, cell_ids).reshape(-1, 3, 3)
        if not np.isfinite(tensor).all():
            raise RuntimeError("Nonfinite FEM stress")
        return tensor, float(residual)

    # Check the independent RHS assembly against the production solve.
    assemble_rhs(0)
    rhs_error = float(
        np.linalg.norm(problem.b.array_r - original_rhs) / np.linalg.norm(original_rhs)
    )
    if rhs_error > 1e-12:
        raise RuntimeError(f"Batch/production RHS mismatch {rhs_error}")
    # A doubled-load solve also checks that factorization reuse updates the
    # full tensor, rather than scaling a saved scalar von Mises maximum.
    assemble_rhs(0, scale=2.0)
    doubled_tensor, _ = solve_rhs()
    linearity_error = float(
        np.max(np.abs(doubled_tensor - 2 * original_tensor))
        / np.max(np.abs(2 * original_tensor))
    )
    if linearity_error > 1e-7:
        raise RuntimeError(f"FEM load-linearity mismatch {linearity_error}")

    records = []
    for case, rpm in enumerate(rpms):
        case_started = time.perf_counter()
        assemble_rhs(case)
        tensor, residual = solve_rhs()
        if case == 0:
            np.testing.assert_allclose(tensor, original_tensor, rtol=1e-7, atol=0.1)
        deviator = (
            tensor - np.trace(tensor, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
        )
        vm = np.sqrt(1.5 * np.sum(deviator**2, axis=(1, 2)))
        displacement = uh.eval(points, cell_ids)
        peak = int(np.argmax(vm))
        record = dict(
            rpm=float(rpm),
            peak_surface_MPa=float(vm[peak] / 1e6),
            peak_point_m=points[peak].tolist(),
            relative_residual=residual,
            pressure_force_N=[float(fem.assemble_scalar(f)) for f in pressure_forms],
            body_force_N=[float(fem.assemble_scalar(f)) for f in body_forms],
            max_sample_displacement_mm=float(
                np.linalg.norm(displacement, axis=1).max() * 1000
            ),
            case_seconds=time.perf_counter() - case_started,
            peak_converged=False,
        )
        records.append(record)
        np.savez_compressed(
            root / f"case_{case:03d}.npz",
            stress_tensor=tensor,
            von_mises_stress=vm,
            displacement=displacement,
        )
        print("batch", json.dumps(record), flush=True)

    summary = dict(
        cells=state["metrics"]["cells"],
        displacement_dofs=state["metrics"]["displacement_dofs"],
        setup_seconds=setup_seconds,
        total_seconds=time.perf_counter() - started,
        mesh_count=1,
        stiffness_factorizations=1,
        rhs_relative_error_vs_production=rhs_error,
        tensor_load_linearity_error=linearity_error,
        production_source="src/LFProp/Analyze/_solid_worker.py",
        cases=records,
    )
    (root / "batch_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
