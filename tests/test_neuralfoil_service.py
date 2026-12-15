"""Shared inference preserves predictions and propagates service failures."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from LFProp.Analyze._neuralfoil_service import (
    NeuralFoilService,
    connect_worker,
    remote_inference,
)
from LFProp.Analyze._neuralfoil_torch import _network


def _query(seed):
    inputs = np.random.default_rng(seed).normal(size=(seed + 3, 25))
    return remote_inference("small", "cpu", inputs)


def _bad_query():
    return remote_inference("missing-model", "cpu", np.zeros((1, 25)))


def test_shared_inference_routes_different_sized_requests_and_errors():
    with NeuralFoilService() as service:
        with ProcessPoolExecutor(
            max_workers=3,
            mp_context=mp.get_context("spawn"),
            initializer=connect_worker,
            initargs=(service.address, service.authkey),
        ) as pool:
            results = list(pool.map(_query, range(6)))
            for seed, actual in enumerate(results):
                inputs = np.random.default_rng(seed).normal(size=(seed + 3, 25))
                np.testing.assert_allclose(
                    actual, _network("small", "cpu")(inputs), rtol=1e-11, atol=1e-10
                )
            with pytest.raises(RuntimeError, match="Invalid NeuralFoil model_size"):
                pool.submit(_bad_query).result(timeout=30)
            # A failed request must not poison the service.
            np.testing.assert_allclose(
                pool.submit(_query, 0).result(timeout=30), results[0]
            )
    assert not service.runner.is_alive()
    assert not service.acceptor.is_alive()


def _solve_bemt():
    import torch

    from LFProp import Propeller
    from LFProp.Analyze import BEMT, BEMTAerodynamicCache

    result = BEMT(
        Propeller.from_file("Data/APC Dicts/10x7E.pkl"),
        rpm=7000,
        J=[0, 0.3, 0.6],
        aerodynamic_cache=BEMTAerodynamicCache("cuda:0"),
    )
    return np.asarray(result.performance), torch.cuda.is_initialized()


def test_shared_cuda_bemt_matches_local_without_worker_cuda_context():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    expected, _ = _solve_bemt()
    with NeuralFoilService() as service:
        with ProcessPoolExecutor(
            max_workers=2,
            mp_context=mp.get_context("spawn"),
            initializer=connect_worker,
            initargs=(service.address, service.authkey),
        ) as pool:
            futures = [pool.submit(_solve_bemt) for _ in range(2)]
            for future in futures:
                actual, initialized = future.result(timeout=60)
                assert not initialized
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-7)
