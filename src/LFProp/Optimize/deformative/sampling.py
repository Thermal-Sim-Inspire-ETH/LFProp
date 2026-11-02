"""Include the undeformed reference in each initial population."""

from copy import copy
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling


class ReferenceSeededSampling(Sampling):
    """Delegate population sampling and replace its first design with a reference."""

    def __init__(
        self,
        sampling: Sampling,
        reference: ArrayLike,
        *,
        shape_dim: int = 0,
        max_displacement: float | None = None,
    ) -> None:
        super().__init__()
        self.sampling = sampling
        self.reference = np.asarray(reference, dtype=float)
        self.shape_dim = shape_dim
        self.max_displacement = max_displacement

    def _do(
        self,
        problem: Problem,
        n_samples: int,
        **kwargs: Any,
    ) -> NDArray[np.float64]:
        sampling_problem = problem
        if self.max_displacement is not None:
            sampling_problem = copy(problem)
            sampling_problem.xl = np.array(problem.xl, copy=True)
            sampling_problem.xu = np.array(problem.xu, copy=True)
            sampling_problem.xl[: self.shape_dim] = -self.max_displacement
            sampling_problem.xu[: self.shape_dim] = self.max_displacement
        values = self.sampling.do(sampling_problem, n_samples, **kwargs).get("X")
        values[0] = self.reference
        return values
