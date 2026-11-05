"""Configure BLAS before starting work, without changing PyTorch's pool."""

import tomllib
from pathlib import Path

import pytest
from threadpoolctl import threadpool_info, threadpool_limits

from LFProp.Optimize.common import launcher
from LFProp.Optimize.common.problem import ProblemOutputs


def _config():
    with Path("optimization_ffd_config.toml").open("rb") as handle:
        config = tomllib.load(handle)
    config["simulation"]["device"] = "cpu"
    config["simulation"].pop("blas_threads", None)
    return config


def _blas_thread_counts():
    return [
        pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == "blas"
    ]


@pytest.mark.parametrize("threads", [None, 3])
def test_builder_limits_blas_before_calibration_and_keeps_setting(monkeypatch, threads):
    config = _config()
    expected = 1 if threads is None else threads
    if threads is not None:
        config["simulation"]["blas_threads"] = threads
    calibration_counts = []
    torch_threads = []
    monkeypatch.setattr("torch.set_num_threads", torch_threads.append)
    monkeypatch.setattr(
        ProblemOutputs,
        "_calibrate_reference_blade",
        lambda self: calibration_counts.append(_blas_thread_counts()),
    )
    # Restores the test process's original limits after exercising the setter.
    with threadpool_limits(limits=5, user_api="blas"):
        problem = launcher._build_configured_problem(config, Path.cwd())
        assert calibration_counts and calibration_counts[0]
        assert all(count == expected for count in calibration_counts[0])
        assert all(count == expected for count in _blas_thread_counts())
        assert torch_threads == [8]
        assert problem.simulation.device.type == "cpu"


def test_cuda_builder_limits_cpu_blas_before_gan_loading(monkeypatch):
    config = _config()
    config["problem"]["parametrization"] = "parametric"
    events = []

    def check_pools(*args, **kwargs):
        counts = _blas_thread_counts()
        assert counts and all(count == 1 for count in counts)
        events.append(counts)

    monkeypatch.setattr(launcher, "_configured_device", lambda setting: "cuda")
    monkeypatch.setattr(launcher, "_build_airfoil_generator", check_pools)
    monkeypatch.setattr(launcher, "_build_problem", check_pools)
    monkeypatch.setattr(
        "torch.set_num_threads",
        lambda count: pytest.fail("CUDA configuration changed PyTorch CPU threads"),
    )
    with threadpool_limits(limits=5, user_api="blas"):
        launcher._build_configured_problem(config, Path.cwd())
        assert len(events) == 2


@pytest.mark.parametrize("threads", [None, 0, -2, True, 1.5, "4"])
def test_invalid_blas_setting_fails_before_changing_pools_or_loading(
    monkeypatch, threads
):
    config = _config()
    config["simulation"]["blas_threads"] = threads

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid configuration started loading or changed thread pools")

    monkeypatch.setattr(launcher, "threadpool_limits", unexpected)
    monkeypatch.setattr("torch.set_num_threads", unexpected)
    monkeypatch.setattr(launcher, "_build_airfoil_generator", unexpected)
    monkeypatch.setattr(launcher, "_build_problem", unexpected)
    with pytest.raises(ValueError, match="blas_threads must be a positive integer"):
        launcher._build_configured_problem(config, Path.cwd())
