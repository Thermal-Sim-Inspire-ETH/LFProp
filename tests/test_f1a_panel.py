"""Conservation, independent thickness-potential and execution checks."""

from pathlib import Path

import numpy as np
import pytest
import torch

from LFProp import Propeller
from LFProp.Analyze import BEMT, F1A, F1APanel, Kinematics, Simulation
from LFProp.Analyze.aeroacoustics.batch import run_f1a_batch
from LFProp.geometry import load_propeller_geometry


@pytest.fixture(
    scope="module",
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def case(request):
    torch.set_num_threads(1)
    propeller = Propeller(
        load_propeller_geometry(Path(__file__).resolve().parents[1] / "Data/APC Dicts/10x7E.pkl"),
        simulation=Simulation(1, 48, request.param),
    )
    return propeller, BEMT(propeller, rpm=7000, v_inf=0)


def test_uniform_pressure_has_no_resultant(case):
    propeller, bemt = case
    model = F1APanel(
        propeller,
        bemt,
        panels_per_side=16,
        pressure=np.full((propeller.n_sections, 2, 2), 1000.0),
        pressure_x=[0.0, 1.0],
    )
    for station in np.unique(model.panel_station_indices):
        ids = model.panel_station_indices == station
        torch.testing.assert_close(
            model.loads[ids].sum(0), torch.zeros_like(model.loads[0]), atol=1e-7, rtol=0
        )
    assert torch.isfinite(model.panel_normals).all()


def test_pressure_load_sign_and_magnitude_match_compact_convention(case):
    propeller, bemt = case
    compact = F1A(propeller, bemt)
    panel = F1APanel(propeller, bemt, panels_per_side=32)
    integrated = (compact.loads * compact.section_width[:, None]).sum(0)
    # Bernoulli pressure excludes viscous drag and differs from integrated NF CL.
    np.testing.assert_allclose(
        panel.loads.sum(0)[[0, 2]].cpu(), integrated[[0, 2]].cpu(), rtol=0.15
    )


def test_surface_thickness_matches_differentiated_monopole_potential(case):
    propeller, bemt = case
    model = F1APanel(propeller, bemt, panels_per_side=4)
    observer = torch.tensor([[0.8, 0.3, 0.6]], device=model.device)
    actual, _ = model._calculate_source_pressures(observer)
    # Independent analytic first derivative of Q/[r(1-Mr)] in observer time.
    # Use float64 and central differences of the rigidly rotated geometry.
    t, b = 7, 0
    y = model.kinematics.section_position_global_frame[t, b].double().cpu()
    n = model.global_normals[t, b].double().cpu()
    omega = float(model.kinematics.omega)
    w = torch.tensor([omega, 0.0, 0.0], dtype=torch.float64)
    vn = torch.sum(torch.linalg.cross(w.expand_as(y), y) * n, dim=-1)
    c = float(model.a_inf)
    h = 2e-6

    def potential(dt):
        angle = torch.tensor(omega * dt, dtype=torch.float64)
        rot = Kinematics.global_to_rotating_frame_rotation_matrix(angle).transpose(-2, -1)
        pos = y @ rot.T
        vel = torch.linalg.cross(w.expand_as(pos), pos)
        distance = observer[0].double().cpu() - pos
        r = torch.linalg.vector_norm(distance, dim=-1)
        d = 1 - torch.sum(vel * distance / r[:, None], dim=-1) / c
        return vn / (r * d), d

    plus, _ = potential(h)
    minus, _ = potential(-h)
    _, doppler = potential(0)
    expected = (
        (plus - minus)
        / (2 * h)
        / doppler
        * float(model.rho)
        * model.panel_areas.double().cpu()
        / (4 * np.pi)
    )
    torch.testing.assert_close(
        actual[0, t, b].double().cpu(), expected, rtol=0.003, atol=2e-5
    )


def test_observer_and_candidate_batching(case):
    propeller, bemt = case
    model = F1APanel(propeller, bemt, panels_per_side=4)
    observers = [[1.0, 0.2, 0.3], [0.3, 0.5, 1.0]]
    model.run(observers, propeller.simulation.duration)
    expected = model.p_tot.clone()
    levels = model.ospl.clone()
    model.run(observers, propeller.simulation.duration, observer_batch_size=1)
    torch.testing.assert_close(model.p_tot, expected)
    ospl, _ = run_f1a_batch([model], observers, observer_batch_size=1)
    torch.testing.assert_close(ospl[0], levels)


def test_invalid_inputs(case):
    propeller, bemt = case
    with pytest.raises(ValueError, match="integer"):
        F1APanel(propeller, bemt, panels_per_side=1)
    with pytest.raises(ValueError, match="both"):
        F1APanel(propeller, bemt, pressure_x=[0.0, 1.0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cpu_gpu_waveform_agreement():
    geometry = load_propeller_geometry(
        Path(__file__).resolve().parents[1] / "Data/APC Dicts/10x7E.pkl"
    )
    results = {}
    for device in ("cpu", "cuda"):
        propeller = Propeller(geometry, simulation=Simulation(1, 72, device))
        bemt = BEMT(propeller, rpm=7000, v_inf=0)
        models = (F1A(propeller, bemt), F1APanel(propeller, bemt, panels_per_side=32))
        results[device] = []
        for model in models:
            model.run(
                [[0.8, 0.3, 0.6], [-0.4, 0.8, 0.5]],
                propeller.simulation.duration,
                observer_batch_size=1,
            )
            assert model.p_tot.device.type == device
            assert model.global_loads.device.type == device
            results[device].append((model.p_tot.cpu(), model.ospl.cpu()))
    for cpu, gpu in zip(results["cpu"], results["cuda"], strict=True):
        torch.testing.assert_close(cpu[0], gpu[0], rtol=0.001, atol=2e-5)
        torch.testing.assert_close(cpu[1], gpu[1], rtol=0, atol=0.03)
