"""Checks for XFOIL parsing and dimensional boundary-layer conversion."""

import numpy as np
import pytest
from compare_xfoil import Environment, extract_surface, polar_rows


def test_polar_accepts_nine_column_xfoil_output(tmp_path):
    path = tmp_path / "polar.txt"
    path.write_text(
        "alpha CL CD CDp CM Top_Xtr Bot_Xtr Top_Itr Bot_Itr\n"
        "10.007 1.2883 .04127 .01297 -.0667 .05 .05 69.5251 94.0059\n"
    )
    assert polar_rows(path) == [[10.007, 1.2883, 0.04127, 0.01297, -0.0667, 0.05, 0.05]]


def test_surface_units_freestream_shear_and_wake_exclusion(tmp_path):
    env = Environment()
    x = np.array([1, 0.98, 0.94, 0.90, 0.86, 0, 0.86, 0.90, 0.94, 0.98, 1])
    cp = np.column_stack([x, 0.3 * x])
    np.savetxt(tmp_path / "cp.txt", cp)
    dump = np.zeros((len(x) + 2, 8))
    dump[: len(x), 1] = x
    dump[: len(x), 3] = np.where(np.arange(len(x)) <= 5, 1.2, -1.2)
    dump[: len(x), 4:] = [0.01, 0.005, 0.004, 2]
    # Deliberately extreme wake data must not contaminate either surface.
    dump[len(x) :, 1:] = [1.01, 0, 9, 9, 9, 9, 9]
    np.savetxt(tmp_path / "dump.txt", dump)
    for face in ["upper", "lower"]:
        state = extract_surface(tmp_path, face, 0.02, 40, env)
        assert state["ue_m_s"] == pytest.approx(48)
        assert state["ds_m"] == pytest.approx(0.0002)
        assert state["theta_m"] == pytest.approx(0.0001)
        assert state["tau_pa"] == pytest.approx(0.5 * env.rho * 40**2 * 0.004)
        assert state["cf_edge"] == pytest.approx(0.004 / 1.2**2)
        assert state["dpdx_pa_m"] == pytest.approx(0.5 * env.rho * 40**2 * 0.3 / 0.02)
