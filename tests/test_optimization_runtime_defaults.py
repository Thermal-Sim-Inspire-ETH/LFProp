"""Exercise omitted and explicit runtime settings through the config builder."""

import tomllib
from pathlib import Path

import pytest
import torch

from LFProp.Optimize.common.launcher import _build_configured_problem
from LFProp.Optimize.common.problem import ProblemOutputs


def _config():
    with Path("optimization_ffd_config.toml").open("rb") as handle:
        config = tomllib.load(handle)
    config["simulation"]["device"] = "cpu"
    return config


@pytest.mark.parametrize("threads", [None, 3])
def test_cpu_builder_applies_defaults_and_accepts_thread_override(monkeypatch, threads):
    config = _config()
    config["problem"].pop("n_downward_hemisphere_observers")
    config["simulation"].pop("observer_batch_size")
    config["simulation"].pop("torch_threads")
    if threads is not None:
        config["simulation"]["torch_threads"] = threads
    calls = []
    monkeypatch.setattr("torch.set_num_threads", calls.append)
    monkeypatch.setattr(ProblemOutputs, "_calibrate_reference_blade", lambda self: None)
    problem = _build_configured_problem(config, Path.cwd())
    assert calls == [8 if threads is None else threads]
    assert problem.r_observers.shape == (8, 3)
    assert problem.observer_batch_size == 16
    assert (problem.r_observers[:, 2] == 0).all()
    assert (problem.r_observers[:, 0] < 0).all()


@pytest.mark.parametrize("threads", [0, -2, True, 1.5, "8"])
def test_invalid_thread_settings_fail_before_loading_the_problem(threads):
    config = _config()
    config["simulation"]["torch_threads"] = threads
    with pytest.raises(ValueError, match="torch_threads must be a positive integer"):
        _build_configured_problem(config, Path.cwd())


@pytest.mark.parametrize("setting", [None, "cpu", "auto"])
def test_builder_forwards_default_and_explicit_neuralfoil_device(monkeypatch, setting):
    config = _config()
    config["simulation"].pop("neuralfoil_device", None)
    if setting is not None:
        config["simulation"]["neuralfoil_device"] = setting
    seen = []
    monkeypatch.setattr(
        "LFProp.Optimize.common.launcher.resolve_inference_device",
        lambda device: seen.append(device) or "cpu",
    )
    monkeypatch.setattr(ProblemOutputs, "_calibrate_reference_blade", lambda self: None)
    problem = _build_configured_problem(config, Path.cwd())
    assert seen == [setting or "auto"]
    assert problem.neuralfoil_device == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_builder_defaults_to_cuda_and_accepts_cpu_override(monkeypatch):
    config = _config()
    config["simulation"].pop("neuralfoil_device", None)
    monkeypatch.setattr(ProblemOutputs, "_calibrate_reference_blade", lambda self: None)
    default = _build_configured_problem(config, Path.cwd())
    assert default.neuralfoil_device == f"cuda:{torch.cuda.current_device()}"
    config["simulation"]["neuralfoil_device"] = "cpu"
    overridden = _build_configured_problem(config, Path.cwd())
    assert overridden.neuralfoil_device == "cpu"
