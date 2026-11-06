"""Root-constrained curve fitting shared with PropGen's V9D codec."""

import numpy as np


def _fit_root_constrained_curve(values, basis, root):
    """Fit a clamped rational curve with its first control fixed exactly."""
    residual = values - basis[None, :, :1] * root[:, None]
    tail = np.einsum(
        "ks,nsc->nkc", np.linalg.pinv(basis[:, 1:]), residual, optimize=True
    )
    return np.concatenate((root[:, None], tail), axis=1).astype(np.float32)
