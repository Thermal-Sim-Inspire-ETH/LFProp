"""Optional GPU factorization preserves float64 solve and CPU default behavior."""

import numpy as np
import pytest
import torch
from scipy import sparse

from LFProp.Analyze._stress_solve import CudaDenseFactor, resolve_solve_device


def test_solve_backend_defaults_to_cpu_and_rejects_invalid_names():
    assert resolve_solve_device("auto") == "cpu"
    assert resolve_solve_device("CPU") == "cpu"
    with pytest.raises(ValueError, match="solve_device"):
        resolve_solve_device("typo")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("vector", [False, True])
def test_cuda_factor_matches_float64_reference(vector):
    rng = np.random.default_rng(123)
    a = rng.normal(size=(96, 96))
    matrix = a @ a.T + np.eye(96) * 2
    rhs = rng.normal(size=96 if vector else (96, 3))
    factor = CudaDenseFactor(sparse.csc_matrix(matrix), "cuda")
    actual = factor.solve(rhs)
    expected = np.linalg.solve(matrix, rhs)
    assert actual.dtype == np.float64
    assert factor.factor.dtype == torch.float64
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11)
    again = factor.solve(rhs)
    np.testing.assert_array_equal(actual, again)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_indefinite_factor_uses_lu_fallback():
    matrix = np.array([[1.0, 2.0], [2.0, 1.0]])
    rhs = np.array([3.0, 5.0])
    factor = CudaDenseFactor(sparse.csc_matrix(matrix), "cuda")
    assert factor._pivots is not None
    np.testing.assert_allclose(
        factor.solve(rhs), np.linalg.solve(matrix, rhs), rtol=1e-12
    )
