"""Bound offspring FFD motion relative to the first selected mating parent."""

from math import ceil

import numpy as np
from pymoo.core.mating import Mating


class ParentRelativeMating(Mating):
    """Apply the componentwise step bound after crossover and mutation.

    Coordinates remain total displacements from the original lattice. All
    offspring of a mating use its first selected parent as their step anchor.
    Non-FFD variables keep the standard crossover and mutation behaviour.
    """

    def __init__(self, *args, shape_dim, max_displacement, **kwargs):
        super().__init__(*args, **kwargs)
        self.shape_dim = shape_dim
        self.max_displacement = max_displacement

    def _do(
        self, problem, pop, n_offsprings, parents=None, random_state=None, **kwargs
    ):
        n_matings = ceil(n_offsprings / self.crossover.n_offsprings)
        if parents is None:
            parents = self.selection(
                problem,
                pop,
                n_matings,
                n_parents=self.crossover.n_parents,
                random_state=random_state,
                **kwargs,
            )
        elif isinstance(parents, np.ndarray) and np.issubdtype(
            parents.dtype, np.integer
        ):
            parents = pop[parents]
        anchors = np.array([mating[0].X[: self.shape_dim] for mating in parents])
        off = super()._do(
            problem,
            pop,
            n_offsprings,
            parents=parents,
            random_state=random_state,
            **kwargs,
        )
        # Pymoo flattens crossover output in offspring-major order.
        anchors = np.tile(anchors, (self.crossover.n_offsprings, 1))
        values = off.get("X").copy()
        values[:, : self.shape_dim] = np.clip(
            values[:, : self.shape_dim],
            anchors - self.max_displacement,
            anchors + self.max_displacement,
        )
        off.set("X", values)
        off.set("ffd_parent_displacement", anchors.copy())
        return off
