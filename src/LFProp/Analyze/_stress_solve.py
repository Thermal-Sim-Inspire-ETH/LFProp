"""Optional float64 CUDA factorization/solve; CPU banded solves remain default."""

import numpy as np

from ._stress_recovery import _CUDA_LOCK, resolve_recovery_device


def resolve_solve_device(device):
    name = str(device).lower()
    if name in {"auto", "cpu"}:
        return "cpu"
    if name != "cuda" and not name.startswith("cuda:"):
        raise ValueError("solve_device must be auto, cpu, cuda or cuda:<index>.")
    return resolve_recovery_device(name)


class CudaDenseFactor:
    """Reusable CUDA Cholesky factor with pivoted LU fallback, both float64.

    Assembly stays sparse on CPU. Dense CUDA storage deliberately exposes its
    quadratic memory cost; this is an explicit backend, not an auto selection.
    Each solve includes host/device RHS and solution transfers.
    """

    def __init__(self, matrix, device):
        import torch

        self.device = resolve_solve_device(device)
        if self.device == "cpu":
            raise ValueError("CudaDenseFactor requires a CUDA solve device.")
        self._torch = torch
        with _CUDA_LOCK, torch.inference_mode(), torch.cuda.device(self.device):
            values = torch.as_tensor(
                matrix.toarray(order="C"), dtype=torch.float64, device=self.device
            )
            factor, info = torch.linalg.cholesky_ex(values)
            self._pivots = None
            if int(info.item()) != 0:
                factor, self._pivots = torch.linalg.lu_factor(values)
            self.factor = factor
            if not bool(torch.isfinite(factor).all().item()):
                raise RuntimeError(
                    "CUDA stress factorization produced nonfinite values."
                )

    def solve(self, rhs):
        torch = self._torch
        rhs = np.asarray(rhs, dtype=np.float64)
        vector = rhs.ndim == 1
        if vector:
            rhs = rhs[:, None]
        with _CUDA_LOCK, torch.inference_mode(), torch.cuda.device(self.device):
            values = torch.as_tensor(rhs, dtype=torch.float64, device=self.device)
            if self._pivots is None:
                result = torch.cholesky_solve(values, self.factor)
            else:
                result = torch.linalg.lu_solve(self.factor, self._pivots, values)
            output = result.cpu().numpy().copy()
        return output[:, 0] if vector else output
