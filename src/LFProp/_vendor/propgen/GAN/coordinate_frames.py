"""Coordinate-frame contracts shared by all three-dimensional GANs.

LFProp uses a right-handed ``(axial, radial, motion)`` frame.  APC source
geometry is stored as ``(motion, radial, axial)``; preserving handedness while
reordering those axes requires negating the motion coordinate.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

COORDINATE_FRAME = "lfprop_x_axial_y_radial_z_motion"
COORDINATE_HANDEDNESS = "right_handed"
CHECKPOINT_HANDEDNESS_KEY = "coordinate_handedness"

_PHYSICAL_VECTOR_KEYS = frozenset(
    {
        "camber",
        "controls",  # Physical XYZ controls for the Bezier-surface models.
        "leading_edge",
        "lower",
        "surface_normal",
        "surfaces",
        "upper",
        "vertices",
    }
)


def apc_to_lfprop(values: np.ndarray) -> np.ndarray:
    """Map APC ``(motion, radial, axial)`` vectors to right-handed LFProp."""
    source = np.asarray(values)
    if source.shape[-1] != 3:
        raise ValueError("APC coordinates must have a final dimension of three.")
    result = source[..., (2, 1, 0)].copy()
    result[..., 2] *= -1.0
    return result


def reflect_legacy_lfprop(values: np.ndarray) -> np.ndarray:
    """Repair the historical left-handed LFProp representation by flipping Z."""
    result = np.asarray(values).copy()
    if result.shape[-1] != 3:
        raise ValueError("LFProp vectors must have a final dimension of three.")
    result[..., 2] *= -1.0
    return result


def canonicalize_root_frame(
    camber: np.ndarray,
    chordwise_grid: np.ndarray,
    *,
    chord_fraction: float = 0.5,
) -> np.ndarray:
    """Remove rigid translation and Y-axis rotation from blade camber lines.

    The selected point on the innermost camber line becomes the origin and the
    root chord from leading to trailing edge points along positive X.
    """
    values = np.asarray(camber)
    grid = np.asarray(chordwise_grid, dtype=np.float64)
    if values.ndim != 4 or values.shape[-1] != 3:
        raise ValueError("camber must have shape (samples, sections, points, 3).")
    if grid.ndim != 1 or len(grid) != values.shape[2]:
        raise ValueError("chordwise_grid must match the camber point dimension.")
    if not grid[0] <= chord_fraction <= grid[-1]:
        raise ValueError("chord_fraction must lie inside chordwise_grid.")

    right = int(np.searchsorted(grid, chord_fraction, side="right"))
    right = min(max(right, 1), len(grid) - 1)
    left = right - 1
    fraction = float(
        (chord_fraction - grid[left]) / max(grid[right] - grid[left], 1.0e-12)
    )
    root = np.asarray(values[:, 0], dtype=np.float64)
    anchor = (1.0 - fraction) * root[:, left] + fraction * root[:, right]
    result = np.asarray(values, dtype=np.float64).copy()
    result -= anchor[:, None, None]

    root_chord = result[:, 0, -1][:, (0, 2)] - result[:, 0, 0][:, (0, 2)]
    angle = np.arctan2(-root_chord[:, 1], root_chord[:, 0])
    cosine = np.cos(angle)[:, None, None]
    sine = np.sin(angle)[:, None, None]
    x = result[..., 0].copy()
    z = result[..., 2].copy()
    result[..., 0] = cosine * x - sine * z
    result[..., 2] = sine * x + cosine * z
    return result.astype(values.dtype, copy=False)


def checkpoint_uses_legacy_frame(checkpoint: Mapping[str, object]) -> bool:
    """Return whether a checkpoint predates the explicit handedness marker."""
    return checkpoint.get(CHECKPOINT_HANDEDNESS_KEY) != COORDINATE_HANDEDNESS


def checkpoint_frame_metadata(*, legacy_internal_frame: bool = False) -> dict[str, str]:
    """Metadata written by every 3-D checkpoint family."""
    return {
        CHECKPOINT_HANDEDNESS_KEY: (
            "legacy_mirrored" if legacy_internal_frame else COORDINATE_HANDEDNESS
        ),
        "coordinate_frame": COORDINATE_FRAME,
    }


def geometry_for_internal_frame(values: np.ndarray, model: object) -> np.ndarray:
    """Adapt right-handed training geometry when resuming a legacy checkpoint."""
    if getattr(model, "_legacy_mirrored_coordinates", False):
        return reflect_legacy_lfprop(values)
    return values


def sample_in_right_handed_frame(
    sample: dict[str, np.ndarray], model: object
) -> dict[str, np.ndarray]:
    """Expose physical vectors from legacy models in the canonical frame."""
    if not getattr(model, "_legacy_mirrored_coordinates", False):
        return sample
    corrected = dict(sample)
    for key in _PHYSICAL_VECTOR_KEYS.intersection(corrected):
        value = corrected[key]
        if isinstance(value, np.ndarray) and value.ndim > 0 and value.shape[-1] == 3:
            corrected[key] = reflect_legacy_lfprop(value)
    if "camber" in corrected and "half_thickness" in corrected:
        camber = corrected["camber"]
        chord = camber[..., -1, :] - camber[..., 0, :]
        chord_xz = chord[..., (0, 2)]
        chord_xz /= np.maximum(
            np.linalg.norm(chord_xz, axis=-1, keepdims=True), 1.0e-12
        )
        normal = np.zeros_like(camber)
        normal[..., 0] = -chord_xz[..., 1, None]
        normal[..., 2] = chord_xz[..., 0, None]
        thickness = corrected["half_thickness"]
        corrected["surface_normal"] = normal
        corrected["upper"] = camber + thickness[..., None] * normal
        corrected["lower"] = camber - thickness[..., None] * normal
    return corrected
