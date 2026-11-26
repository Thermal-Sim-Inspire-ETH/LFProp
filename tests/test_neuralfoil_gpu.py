"""Compare CUDA float32 inference with the NeuralFoil float64 reference."""

import aerosandbox as asb
import neuralfoil as nf
import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits

from LFProp import Propeller
from LFProp.Analyze import BEMT, BEMTAerodynamicCache, NeuralFoilConfig
from LFProp.Analyze import _neuralfoil_torch as backend
from LFProp.Analyze._aerodynamic_cache import SectionAerodynamicCache
from LFProp.Analyze._neuralfoil_torch import (
    get_aero_from_kulfan_parameters,
    resolve_inference_device,
)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@pytest.mark.parametrize("model", ["small", "xxxlarge"])
def test_torch_raw_predictions_match_all_neuralfoil_fields(device, model):
    foil = asb.Airfoil("naca4412").to_kulfan_airfoil()
    kwargs = dict(
        kulfan_parameters=foil.kulfan_parameters,
        alpha=np.linspace(-175, 175, 121),
        Re=np.geomspace(5e4, 1e6, 121),
        n_crit=6.3,
        xtr_upper=0.6,
        xtr_lower=0.8,
        model_size=model,
    )
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with threadpool_limits(1, user_api="blas"):
            expected = nf.get_aero_from_kulfan_parameters(**kwargs)
            actual = get_aero_from_kulfan_parameters(**kwargs, device=device)
        assert expected.keys() == actual.keys()
        for name in expected:
            scale = max(float(np.max(np.abs(expected[name]))), 1e-12)
            np.testing.assert_allclose(
                actual[name],
                expected[name],
                rtol=(3e-3 if model == "small" else 1e-4)
                if device.startswith("cuda")
                else 1e-9,
                atol=2e-5 * scale if device.startswith("cuda") else 1e-10,
                err_msg=name,
            )
    finally:
        torch.set_num_threads(previous)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_bemt_matches_cpu_across_conditions_and_boundary_layers():
    propeller = Propeller.from_file("Data/APC Dicts/10x7E.pkl")
    kwargs = dict(
        rpm=7000.0,
        J=[0.0, 0.3, 0.6],
        neuralfoil_config=NeuralFoilConfig(model_size="small"),
    )
    with threadpool_limits(1, user_api="blas"):
        expected = BEMT(
            propeller, aerodynamic_cache=BEMTAerodynamicCache("cpu"), **kwargs
        )
        actual = BEMT(
            propeller, aerodynamic_cache=BEMTAerodynamicCache("cuda:0"), **kwargs
        )
    np.testing.assert_allclose(
        actual.solution_data,
        expected.solution_data,
        rtol=5e-4,
        atol=1e-5,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        actual.performance, expected.performance, rtol=1e-4, atol=1e-7, equal_nan=True
    )
    for rpm, speed in actual.operating_points:
        row = actual.solution_for(rpm, speed).iloc[5]
        assert actual.boundary_layer_output(rpm, speed, 5, row) is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_batch_retains_distinct_geometry_and_normalization_corrections():
    cpu, gpu = [], []
    for i, name in enumerate(("naca0012", "naca2412", "naca4412")):
        angle = 0.1 * i
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        coordinates = asb.Airfoil(name).coordinates @ rotation.T * (1 + 0.2 * i) + [
            0.1 * i,
            -0.03 * i,
        ]
        cpu.append(SectionAerodynamicCache(coordinates))
        gpu.append(SectionAerodynamicCache(coordinates, "cuda:0"))
    args = dict(
        alpha=np.array([-4.0, 7.0, 25.0]),
        Re=np.array([8e4, 2e5, 4e5]),
        mach=np.array([0.1, 0.4, 0.8]),
        model_size="small",
        n_crit=6.0,
        xtr_upper=0.7,
        xtr_lower=0.9,
    )
    with threadpool_limits(1, user_api="blas"):
        expected = SectionAerodynamicCache.query_batch(cpu, **args)
        actual = SectionAerodynamicCache.query_batch(gpu, **args)
    assert expected.keys() == actual.keys()
    for name in expected:
        np.testing.assert_allclose(
            actual[name],
            expected[name],
            rtol=1e-4,
            atol=2e-5 * max(float(np.max(np.abs(expected[name]))), 1e-12),
            err_msg=name,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_network_uses_float32_and_returns_float64():
    network = backend._Network("small", "cuda:0")
    assert all(w.dtype == b.dtype == torch.float32 for w, b in network.layers)
    assert network(np.zeros((1, 25))).dtype == np.float64


def test_device_validation_does_not_silently_ignore_invalid_requests(monkeypatch):
    assert resolve_inference_device("cpu") == "cpu"
    with pytest.raises(ValueError, match="neuralfoil_device"):
        resolve_inference_device("gpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        resolve_inference_device("cuda")


def test_auto_device_selects_supported_cuda_and_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_inference_device("auto") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(backend, "version", lambda package: "0.3.2")
    monkeypatch.setattr(backend.asb, "__version__", "4.2.9")
    assert resolve_inference_device("auto") == "cuda:2"
    assert resolve_inference_device("cpu") == "cpu"
    assert resolve_inference_device("cuda:2") == "cuda:2"
    monkeypatch.setattr(backend.asb, "__version__", "future")
    assert resolve_inference_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="AeroSandbox 4.2.9"):
        resolve_inference_device("cuda:2")
    monkeypatch.setattr(backend.asb, "__version__", "4.2.9")
    monkeypatch.setattr(backend, "version", lambda package: "future")
    assert resolve_inference_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="NeuralFoil 0.3.2"):
        resolve_inference_device("cuda:2")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_default_bemt_cache_uses_current_cuda_device():
    assert (
        BEMTAerodynamicCache().inference_device == f"cuda:{torch.cuda.current_device()}"
    )


def test_network_disables_autograd_even_when_caller_enables_it(monkeypatch):
    calls = []
    original = torch.addmm

    def checked(*args, **kwargs):
        calls.append((torch.is_inference_mode_enabled(), torch.is_grad_enabled()))
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "addmm", checked)
    foil = asb.Airfoil("naca2412").to_kulfan_airfoil()
    with torch.enable_grad(), threadpool_limits(1, user_api="blas"):
        get_aero_from_kulfan_parameters(
            kulfan_parameters=foil.kulfan_parameters,
            alpha=5.0,
            Re=1e5,
            model_size="small",
            device="cpu",
        )
    assert calls and all(inference and not gradients for inference, gradients in calls)
