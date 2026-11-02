"""Bidirectional, constrained camber/thickness GAN for complete propellers.

V5 uses one representation for data projection, generation, discrimination, and
export.  Every blade is described by smooth spanwise distributions of leading
edge, chord, twist, regularized cubic B-spline camber controls, and log-CST
thickness controls.  A dedicated terminal residual represents the singular
tip-closing station without forcing the smooth span basis to distort the
penultimate blade sections.
"""

from __future__ import annotations

import copy
import csv
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from LFProp._vendor.propgen.GAN.coordinate_frames import (
    checkpoint_frame_metadata,
    sample_in_right_handed_frame,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessData import (
    structured_offset_mesh,
)
from LFProp._vendor.propgen.GAN.splines import bspline_basis as _bspline_basis


def _extend_loss_log_columns(path: Path, fields: list[str]) -> None:
    """Preserve old loss rows when resuming with additional metric columns."""
    if not path.exists() or path.stat().st_size == 0:
        return
    temporary = None
    try:
        with path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames == fields:
                return
            if not set(reader.fieldnames or ()).issubset(fields):
                raise ValueError(f"Incompatible loss log columns in {path}.")
            with tempfile.NamedTemporaryFile(
                mode="w",
                newline="",
                encoding="utf-8",
                dir=path.parent,
                prefix=".losses-",
                delete=False,
            ) as target:
                temporary = Path(target.name)
                writer = csv.DictWriter(target, fieldnames=fields)
                writer.writeheader()
                writer.writerows(reader)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _cst_class(chordwise_grid: np.ndarray) -> np.ndarray:
    """Return a unit-maximum round-LE, closed-TE CST class function."""
    x = np.asarray(chordwise_grid, dtype=np.float64)
    normalizer = 2.0 / (3.0 * math.sqrt(3.0))
    return (np.sqrt(np.maximum(x, 0.0)) * (1.0 - x) / normalizer).astype(np.float32)


def _second_difference_matrix(size: int) -> np.ndarray:
    """Return the coefficient-space second-difference operator."""
    result = np.zeros((max(size - 2, 0), size), dtype=np.float64)
    for index in range(size - 2):
        result[index, index : index + 3] = (1.0, -2.0, 1.0)
    return result


def _smoothing_inverse(
    basis: np.ndarray,
    smoothing: float,
    *,
    full_control_count: int | None = None,
    control_slice: slice | None = None,
) -> np.ndarray:
    """Return a second-difference-regularized B-spline inverse.

    The optional slice handles camber, whose clamped endpoint controls are fixed
    to zero and omitted from the fitted basis.
    """
    values = np.asarray(basis, dtype=np.float64)
    if smoothing < 0.0:
        raise ValueError("chord_smoothing must be non-negative.")
    if full_control_count is None:
        full_control_count = values.shape[1]
    penalty = _second_difference_matrix(full_control_count)
    if control_slice is not None:
        penalty = penalty[:, control_slice]
    lhs = values.T @ values + float(smoothing) * (penalty.T @ penalty)
    return np.linalg.solve(lhs, values.T).astype(np.float32)


def _linear_resampling_matrix(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return a matrix that linearly resamples source-grid values to target."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    right = np.searchsorted(source, target, side="right")
    right = np.clip(right, 1, len(source) - 1)
    left = right - 1
    fraction = (target - source[left]) / (source[right] - source[left])
    result = np.zeros((len(target), len(source)), dtype=np.float64)
    rows = np.arange(len(target))
    result[rows, left] = 1.0 - fraction
    result[rows, right] = fraction
    return result.astype(np.float32)


def _surface_curvature_variation_numpy(
    normalized_camber: np.ndarray,
    normalized_thickness: np.ndarray,
    chordwise_grid: np.ndarray,
) -> float:
    """Measure upper/lower curvature variation on a uniform interior grid."""
    uniform = np.linspace(0.02, 0.98, len(chordwise_grid), dtype=np.float32)
    resampling = _linear_resampling_matrix(chordwise_grid, uniform)
    profiles = np.concatenate(
        (
            normalized_camber + normalized_thickness,
            normalized_camber - normalized_thickness,
        ),
        axis=1,
    )
    profiles = np.einsum("...p,up->...u", profiles, resampling, optimize=True)
    spacing = float(uniform[1] - uniform[0])
    slope = (profiles[..., 2:] - profiles[..., :-2]) / (2.0 * spacing)
    second = (
        profiles[..., 2:] - 2.0 * profiles[..., 1:-1] + profiles[..., :-2]
    ) / spacing**2
    curvature = second / np.power(1.0 + np.square(slope), 1.5)
    variation = np.diff(curvature, axis=-1) / spacing
    return float(np.mean(np.square(variation)))


def _tip_aware_span_basis(radial_grid: np.ndarray, n_controls: int) -> np.ndarray:
    """Return a smooth interior B-spline basis plus one terminal-tip residual.

    The final two stations share the terminal value of the smooth basis.  The
    extra last column is nonzero only at the final station, so the abrupt APC
    tip closure cannot pull the smooth fit away from the penultimate section.
    """
    radial = np.asarray(radial_grid, dtype=np.float64).reshape(-1)
    if len(radial) < 4:
        raise ValueError("V5 needs at least four span stations.")
    if not 4 <= n_controls <= len(radial) - 1:
        raise ValueError("span_controls must lie between 4 and n_sections - 1.")
    interior_tip = radial[-2]
    span = interior_tip - radial[0]
    if span <= 0.0:
        raise ValueError("The penultimate radius must exceed the root radius.")
    parameters = np.clip((radial - radial[0]) / span, 0.0, 1.0)
    smooth = _bspline_basis(parameters, n_controls)
    tip = np.zeros((len(radial), 1), dtype=np.float32)
    tip[-1, 0] = 1.0
    return np.concatenate((smooth, tip), axis=1)


def _tip_aware_sampling_span_basis(
    radial_grid: np.ndarray, n_controls: int, smooth_tip: float
) -> np.ndarray:
    """Evaluate trained span controls on an arbitrary sampling grid."""
    radial = np.asarray(radial_grid, dtype=np.float64).reshape(-1)
    if len(radial) < 3:
        raise ValueError("Sampling needs at least three spanwise points.")
    span = float(smooth_tip) - radial[0]
    if span <= 0.0:
        raise ValueError("The trained smooth-tip radius must exceed the root radius.")
    parameters = np.clip((radial - radial[0]) / span, 0.0, 1.0)
    smooth = _bspline_basis(parameters, n_controls)
    tip = np.zeros((len(radial), 1), dtype=np.float32)
    tip[-1, 0] = 1.0
    return np.concatenate((smooth, tip), axis=1)


def _resample_blades(
    camber: np.ndarray,
    half_thickness: np.ndarray,
    radial_grid: np.ndarray | None,
    target_radial_grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Similarity-normalize blades on a shared uniform computational span."""
    camber = np.asarray(camber, dtype=np.float32)
    thickness = np.asarray(half_thickness, dtype=np.float32)
    if camber.ndim != 4 or camber.shape[-1] != 3:
        raise ValueError("camber must have shape (samples, sections, points, 3).")
    if thickness.shape != camber.shape[:-1]:
        raise ValueError("half_thickness shape does not match camber.")
    samples, sections, points, _ = camber.shape
    if radial_grid is None:
        radii = camber[..., 1].mean(axis=2)
    else:
        radii = np.asarray(radial_grid, dtype=np.float32)
        if radii.ndim == 1:
            radii = np.broadcast_to(radii[None], (samples, sections))
    if radii.shape != (samples, sections):
        raise ValueError(
            "radial_grid must have shape (sections,) or (samples, sections)."
        )
    root = radii[:, 0]
    span = radii[:, -1] - root
    if not np.isfinite(radii).all() or np.any(span <= 1.0e-7):
        raise ValueError("Every blade must have a finite, increasing radial span.")
    source = (radii - root[:, None]) / span[:, None]
    target = (
        np.linspace(0.0, 1.0, sections, dtype=np.float32)
        if target_radial_grid is None
        else np.asarray(target_radial_grid, dtype=np.float32)
    )
    if (
        target.shape != (sections,)
        or target[0] != 0.0
        or target[-1] != 1.0
        or np.any(np.diff(target) <= 0.0)
    ):
        raise ValueError("target_radial_grid must increase strictly from 0 to 1.")
    result = np.empty_like(camber)
    result_thickness = np.empty_like(thickness)
    for sample in range(samples):
        if np.any(np.diff(source[sample]) <= 0.0):
            raise ValueError("Each blade radial grid must be strictly increasing.")
        for point in range(points):
            for coordinate in (0, 2):
                result[sample, :, point, coordinate] = np.interp(
                    target, source[sample], camber[sample, :, point, coordinate]
                )
            result_thickness[sample, :, point] = np.interp(
                target, source[sample], thickness[sample, :, point]
            )
    result[..., (0, 2)] /= span[:, None, None, None]
    result_thickness /= span[:, None, None]
    result[..., 1] = target[None, :, None]
    return result, result_thickness, target


def _extract_controls(
    camber: np.ndarray,
    thickness: np.ndarray,
    span_basis: np.ndarray,
    chord_basis: np.ndarray,
    chordwise_grid: np.ndarray,
    thickness_floor: float,
    chord_smoothing: float,
) -> np.ndarray:
    """Project normalized physical blades to the V5 factorized controls."""
    span_inverse = np.linalg.pinv(span_basis).astype(np.float32)
    chord_inverse = _smoothing_inverse(chord_basis, chord_smoothing)
    interior_chord_inverse = _smoothing_inverse(
        chord_basis[:, 1:-1],
        chord_smoothing,
        full_control_count=chord_basis.shape[1],
        control_slice=slice(1, -1),
    )
    leading = camber[:, :, 0]
    chord_vector = camber[:, :, -1] - leading
    chord = np.linalg.norm(chord_vector[..., (0, 2)], axis=-1).clip(1.0e-7)
    twist = np.unwrap(np.arctan2(-chord_vector[..., 2], chord_vector[..., 0]), axis=1)
    normal = np.stack((np.sin(twist), np.zeros_like(twist), np.cos(twist)), axis=-1)
    normalized_camber = (
        np.sum((camber - leading[:, :, None]) * normal[:, :, None], axis=-1)
        / chord[:, :, None]
    )
    # Camber is measured relative to the LE-TE chord, so its endpoints are zero.
    normalized_camber[..., (0, -1)] = 0.0

    class_function = _cst_class(chordwise_grid)
    scaled_thickness = thickness / chord[:, :, None]
    log_thickness_shape = np.log(
        np.maximum(
            scaled_thickness / np.maximum(class_function, thickness_floor)[None, None],
            thickness_floor,
        )
    )
    log_thickness_shape[..., 0] = log_thickness_shape[..., 1]
    log_thickness_shape[..., -1] = log_thickness_shape[..., -2]

    leading_controls = np.einsum(
        "ks,nsc->nkc",
        span_inverse,
        leading[..., (0, 2)],
        optimize=True,
    )
    camber_controls = np.einsum(
        "ks,nsp,cp->nkc",
        span_inverse,
        normalized_camber,
        interior_chord_inverse,
        optimize=True,
    )
    thickness_controls = np.einsum(
        "ks,nsp,cp->nkc",
        span_inverse,
        log_thickness_shape,
        chord_inverse,
        optimize=True,
    )
    log_chord_controls = np.einsum(
        "ks,ns->nk", span_inverse, np.log(chord), optimize=True
    )
    twist_controls = np.einsum("ks,ns->nk", span_inverse, twist, optimize=True)
    return np.concatenate(
        (
            leading_controls.reshape(len(camber), -1),
            camber_controls.reshape(len(camber), -1),
            thickness_controls.reshape(len(camber), -1),
            log_chord_controls,
            twist_controls,
        ),
        axis=1,
    ).astype(np.float32)


def _unpack_numpy_controls(
    controls: np.ndarray, span_count: int, chord_controls: int
) -> tuple[np.ndarray, ...]:
    offset = 0

    def take(width: int) -> np.ndarray:
        nonlocal offset
        result = controls[:, offset : offset + width]
        offset += width
        return result

    leading = take(2 * span_count).reshape(-1, span_count, 2)
    camber = take(span_count * (chord_controls - 2)).reshape(
        -1, span_count, chord_controls - 2
    )
    thickness = take(span_count * chord_controls).reshape(
        -1, span_count, chord_controls
    )
    log_chord = take(span_count)
    twist = take(span_count)
    if offset != controls.shape[1]:
        raise ValueError("Control vector has an unexpected length.")
    return leading, camber, thickness, log_chord, twist


def _decode_numpy_controls(
    controls: np.ndarray,
    span_basis: np.ndarray,
    chord_basis: np.ndarray,
    radial_grid: np.ndarray,
    chordwise_grid: np.ndarray,
) -> dict[str, np.ndarray]:
    """Decode physical (not standardized) controls with the V5 geometry path."""
    span_count = span_basis.shape[1]
    chord_count = chord_basis.shape[1]
    leading_c, camber_c, thickness_c, log_chord_c, twist_c = _unpack_numpy_controls(
        controls, span_count, chord_count
    )
    leading_xz = np.einsum("sk,nkc->nsc", span_basis, leading_c, optimize=True)
    leading = np.stack(
        (
            leading_xz[..., 0],
            np.broadcast_to(radial_grid[None], leading_xz.shape[:2]),
            leading_xz[..., 1],
        ),
        axis=-1,
    )
    camber_interior = np.einsum(
        "sk,nkc,pc->nsp",
        span_basis,
        camber_c,
        chord_basis[:, 1:-1],
        optimize=True,
    )
    log_thickness_shape = np.einsum(
        "sk,nkc,pc->nsp",
        span_basis,
        thickness_c,
        chord_basis,
        optimize=True,
    )
    log_chord = np.einsum("sk,nk->ns", span_basis, log_chord_c, optimize=True)
    twist = np.einsum("sk,nk->ns", span_basis, twist_c, optimize=True)
    chord = np.exp(np.clip(log_chord, -20.0, 5.0))
    direction = np.stack((np.cos(twist), np.zeros_like(twist), -np.sin(twist)), axis=-1)
    normal = np.stack((np.sin(twist), np.zeros_like(twist), np.cos(twist)), axis=-1)
    camber = leading[:, :, None] + chord[:, :, None, None] * (
        chordwise_grid[None, None, :, None] * direction[:, :, None]
        + camber_interior[:, :, :, None] * normal[:, :, None]
    )
    half_thickness = (
        chord[:, :, None]
        * _cst_class(chordwise_grid)[None, None]
        * np.exp(np.clip(log_thickness_shape, -20.0, 8.0))
    )
    half_thickness[..., (0, -1)] = 0.0
    raw_fields = np.stack(
        (
            camber[..., 0],
            camber[..., 1],
            camber[..., 2],
            log_thickness_shape,
        ),
        axis=1,
    )
    return {
        "camber": camber.astype(np.float32),
        "half_thickness": half_thickness.astype(np.float32),
        "surface_normal": np.broadcast_to(normal[:, :, None], camber.shape).astype(
            np.float32
        ),
        "leading_edge": leading.astype(np.float32),
        "chord": chord.astype(np.float32),
        "twist": twist.astype(np.float32),
        "normalized_camber": camber_interior.astype(np.float32),
        "log_thickness_shape": log_thickness_shape.astype(np.float32),
        "raw_fields": raw_fields.astype(np.float32),
    }


@dataclass(frozen=True)
class PropellerCamberThicknessV5Codec:
    """Dataset projection and normalization for the constrained V5 decoder."""

    control_mean: np.ndarray
    control_std: np.ndarray
    field_mean: np.ndarray
    field_std: np.ndarray
    radial_grid: np.ndarray
    chordwise_grid: np.ndarray
    span_basis: np.ndarray
    chord_basis: np.ndarray
    control_limit: float
    span_regularizer_scale: float
    chord_regularizer_scale: float
    distribution_span_indices: np.ndarray
    distribution_chord_indices: np.ndarray
    distribution_mean: np.ndarray
    distribution_std: np.ndarray
    thickness_floor: float = 1.0e-7
    chord_smoothing: float = 1.0
    representation_version: int = 2

    @property
    def n_sections(self) -> int:
        return len(self.radial_grid)

    @property
    def span_controls(self) -> int:
        return self.span_basis.shape[1] - 1

    @property
    def span_basis_count(self) -> int:
        return self.span_basis.shape[1]

    @property
    def chord_controls(self) -> int:
        return self.chord_basis.shape[1]

    @property
    def control_dim(self) -> int:
        return int(self.control_mean.size)

    def sampling_radial_grid(self, n_sections: int) -> np.ndarray:
        return np.linspace(0.0, 1.0, n_sections, dtype=np.float32)

    def sampling_span_basis(self, radial_grid: np.ndarray) -> np.ndarray:
        return _tip_aware_sampling_span_basis(
            radial_grid,
            self.span_controls,
            self.radial_grid[-2],
        )

    def decode_physical_controls(
        self,
        controls: np.ndarray,
        span_basis: np.ndarray,
        chord_basis: np.ndarray,
        radial_grid: np.ndarray,
        chordwise_grid: np.ndarray,
    ) -> dict[str, np.ndarray]:
        return _decode_numpy_controls(
            controls,
            span_basis,
            chord_basis,
            radial_grid,
            chordwise_grid,
        )

    @classmethod
    def fit(
        cls,
        camber: np.ndarray,
        half_thickness: np.ndarray,
        radial_grid: np.ndarray,
        chordwise_grid: np.ndarray,
        *,
        span_controls: int = 12,
        chord_controls: int = 16,
        distribution_span_stations: int = 12,
        distribution_chord_stations: int = 16,
        thickness_floor: float = 1.0e-7,
        chord_smoothing: float = 1.0,
    ) -> PropellerCamberThicknessV5Codec:
        camber, thickness, radial = _resample_blades(
            camber, half_thickness, radial_grid
        )
        chordwise = np.asarray(chordwise_grid, dtype=np.float32)
        if len(chordwise) != camber.shape[2]:
            raise ValueError("chordwise_grid length does not match camber.")
        span_basis = _tip_aware_span_basis(radial, span_controls)
        chord_basis = _bspline_basis(chordwise, chord_controls)
        controls = _extract_controls(
            camber,
            thickness,
            span_basis,
            chord_basis,
            chordwise,
            thickness_floor,
            chord_smoothing,
        )
        control_mean = controls.mean(axis=0, keepdims=True)
        control_std = np.maximum(controls.std(axis=0, keepdims=True), 1.0e-5)
        normalized_controls = (controls - control_mean) / control_std
        control_limit = max(4.0, 1.05 * float(np.max(np.abs(normalized_controls))))
        projected = _decode_numpy_controls(
            controls, span_basis, chord_basis, radial, chordwise
        )
        raw_fields = projected["raw_fields"]
        field_mean = raw_fields.mean(axis=(0, 2, 3), keepdims=True)
        field_std = np.maximum(raw_fields.std(axis=(0, 2, 3), keepdims=True), 1.0e-6)
        fields = (raw_fields - field_mean) / field_std
        span_energy = float(np.mean(np.diff(fields, n=3, axis=2) ** 2))
        normalized_thickness = (
            projected["half_thickness"] / projected["chord"][..., None]
        )
        chord_energy = _surface_curvature_variation_numpy(
            projected["normalized_camber"],
            normalized_thickness,
            chordwise,
        )

        span_indices = np.unique(
            np.rint(
                np.linspace(
                    0,
                    len(radial) - 1,
                    min(distribution_span_stations, len(radial)),
                )
            ).astype(np.int64)
        )
        chord_indices = np.unique(
            np.rint(
                np.linspace(
                    0,
                    len(chordwise) - 1,
                    min(distribution_chord_stations, len(chordwise)),
                )
            ).astype(np.int64)
        )
        coarse = fields[:, :, span_indices][:, :, :, chord_indices].reshape(
            len(fields), -1
        )
        distribution_mean = coarse.mean(axis=0)
        distribution_std = np.maximum(coarse.std(axis=0), 1.0e-5)
        return cls(
            control_mean.astype(np.float32),
            control_std.astype(np.float32),
            field_mean.astype(np.float32),
            field_std.astype(np.float32),
            radial.astype(np.float32),
            chordwise,
            span_basis.astype(np.float32),
            chord_basis.astype(np.float32),
            control_limit,
            max(span_energy, 1.0e-12),
            max(chord_energy, 1.0e-12),
            span_indices,
            chord_indices,
            distribution_mean.astype(np.float32),
            distribution_std.astype(np.float32),
            float(thickness_floor),
            float(chord_smoothing),
            2,
        )

    def physical_controls(self, normalized_controls: np.ndarray) -> np.ndarray:
        values = np.asarray(normalized_controls, dtype=np.float32)
        if values.ndim == 1:
            values = values[None]
        if values.ndim != 2 or values.shape[1] != self.control_dim:
            raise ValueError(f"Expected controls shape (samples, {self.control_dim}).")
        return values * self.control_std + self.control_mean

    def encode_controls(
        self, camber: np.ndarray, half_thickness: np.ndarray
    ) -> np.ndarray:
        camber, thickness, radial = _resample_blades(camber, half_thickness, None)
        if len(radial) != self.n_sections:
            raise ValueError("Blade section count does not match the V5 codec.")
        controls = _extract_controls(
            camber,
            thickness,
            self.span_basis,
            self.chord_basis,
            self.chordwise_grid,
            self.thickness_floor,
            self.chord_smoothing,
        )
        return ((controls - self.control_mean) / self.control_std).astype(np.float32)

    def fields_from_controls(self, normalized_controls: np.ndarray) -> np.ndarray:
        decoded = _decode_numpy_controls(
            self.physical_controls(normalized_controls),
            self.span_basis,
            self.chord_basis,
            self.radial_grid,
            self.chordwise_grid,
        )
        return ((decoded["raw_fields"] - self.field_mean) / self.field_std).astype(
            np.float32
        )

    def encode(self, camber: np.ndarray, half_thickness: np.ndarray) -> np.ndarray:
        """Project real geometry through exactly the same path used by fakes."""
        return self.fields_from_controls(self.encode_controls(camber, half_thickness))

    def decode_controls(self, normalized_controls: np.ndarray) -> dict[str, np.ndarray]:
        result = _decode_numpy_controls(
            self.physical_controls(normalized_controls),
            self.span_basis,
            self.chord_basis,
            self.radial_grid,
            self.chordwise_grid,
        )
        result["fields"] = (
            (result.pop("raw_fields") - self.field_mean) / self.field_std
        ).astype(np.float32)
        result["upper"] = (
            result["camber"]
            + result["half_thickness"][..., None] * result["surface_normal"]
        )
        result["lower"] = (
            result["camber"]
            - result["half_thickness"][..., None] * result["surface_normal"]
        )
        return result

    def decode(self, fields: np.ndarray) -> dict[str, np.ndarray]:
        """Decode standardized projected fields used by the critic/evaluator."""
        values = np.asarray(fields, dtype=np.float32)
        if values.ndim == 3:
            values = values[None]
        expected = (4, self.n_sections, len(self.chordwise_grid))
        if values.ndim != 4 or tuple(values.shape[1:]) != expected:
            raise ValueError(f"Expected fields shape (samples, {expected}).")
        raw = values * self.field_std + self.field_mean
        camber = raw[:, :3].transpose(0, 2, 3, 1)
        direction = camber[:, :, -1, (0, 2)] - camber[:, :, 0, (0, 2)]
        chord = np.linalg.norm(direction, axis=-1).clip(1.0e-7)
        normal = np.zeros_like(camber)
        unit = direction / chord[..., None]
        normal[..., 0] = -unit[..., 1, None]
        normal[..., 2] = unit[..., 0, None]
        half_thickness = (
            chord[:, :, None]
            * _cst_class(self.chordwise_grid)[None, None]
            * np.exp(np.clip(raw[:, 3], -20.0, 8.0))
        )
        half_thickness[..., (0, -1)] = 0.0
        return {
            "camber": camber.astype(np.float32),
            "half_thickness": half_thickness.astype(np.float32),
            "surface_normal": normal.astype(np.float32),
            "upper": (camber + half_thickness[..., None] * normal).astype(np.float32),
            "lower": (camber - half_thickness[..., None] * normal).astype(np.float32),
            "fields": values,
        }

    def state_dict(self) -> dict[str, object]:
        return {
            name: torch.as_tensor(getattr(self, name))
            for name in (
                "control_mean",
                "control_std",
                "field_mean",
                "field_std",
                "radial_grid",
                "chordwise_grid",
                "span_basis",
                "chord_basis",
                "control_limit",
                "span_regularizer_scale",
                "chord_regularizer_scale",
                "distribution_span_indices",
                "distribution_chord_indices",
                "distribution_mean",
                "distribution_std",
                "thickness_floor",
                "chord_smoothing",
                "representation_version",
            )
        }

    @classmethod
    def from_state_dict(
        cls, state: dict[str, object]
    ) -> PropellerCamberThicknessV5Codec:
        def array(name: str, dtype=np.float32) -> np.ndarray:
            return torch.as_tensor(state[name]).cpu().numpy().astype(dtype)

        return cls(
            control_mean=array("control_mean"),
            control_std=array("control_std"),
            field_mean=array("field_mean"),
            field_std=array("field_std"),
            radial_grid=array("radial_grid"),
            chordwise_grid=array("chordwise_grid"),
            span_basis=array("span_basis"),
            chord_basis=array("chord_basis"),
            control_limit=float(state["control_limit"]),
            span_regularizer_scale=float(state["span_regularizer_scale"]),
            chord_regularizer_scale=float(state["chord_regularizer_scale"]),
            distribution_span_indices=array("distribution_span_indices", np.int64),
            distribution_chord_indices=array("distribution_chord_indices", np.int64),
            distribution_mean=array("distribution_mean"),
            distribution_std=array("distribution_std"),
            thickness_floor=float(state["thickness_floor"]),
            chord_smoothing=float(state.get("chord_smoothing", 0.0)),
            representation_version=int(state.get("representation_version", 1)),
        )


class V5GeometryDecoder(nn.Module):
    """Differentiably decode standardized V5 controls into physical geometry."""

    def __init__(self, codec: PropellerCamberThicknessV5Codec):
        super().__init__()
        self.span_count = codec.span_basis_count
        self.chord_count = codec.chord_controls
        for name in (
            "control_mean",
            "control_std",
            "field_mean",
            "field_std",
            "radial_grid",
            "chordwise_grid",
            "span_basis",
            "chord_basis",
        ):
            self.register_buffer(name, torch.as_tensor(getattr(codec, name)))
        self.register_buffer(
            "class_function", torch.as_tensor(_cst_class(codec.chordwise_grid))
        )

    def _unpack(self, controls: torch.Tensor) -> tuple[torch.Tensor, ...]:
        offset = 0

        def take(width: int) -> torch.Tensor:
            nonlocal offset
            result = controls[:, offset : offset + width]
            offset += width
            return result

        leading = take(2 * self.span_count).view(-1, self.span_count, 2)
        camber = take(self.span_count * (self.chord_count - 2)).view(
            -1, self.span_count, self.chord_count - 2
        )
        thickness = take(self.span_count * self.chord_count).view(
            -1, self.span_count, self.chord_count
        )
        log_chord = take(self.span_count)
        twist = take(self.span_count)
        if offset != controls.shape[1]:
            raise ValueError("Control vector has an unexpected length.")
        return leading, camber, thickness, log_chord, twist

    def forward(self, normalized_controls: torch.Tensor) -> dict[str, torch.Tensor]:
        controls = normalized_controls * self.control_std + self.control_mean
        leading_c, camber_c, thickness_c, log_chord_c, twist_c = self._unpack(controls)
        leading_xz = torch.einsum("sk,nkc->nsc", self.span_basis, leading_c)
        leading = torch.stack(
            (
                leading_xz[..., 0],
                self.radial_grid[None].expand(len(controls), -1),
                leading_xz[..., 1],
            ),
            dim=-1,
        )
        normalized_camber = torch.einsum(
            "sk,nkc,pc->nsp",
            self.span_basis,
            camber_c,
            self.chord_basis[:, 1:-1],
        )
        log_thickness_shape = torch.einsum(
            "sk,nkc,pc->nsp",
            self.span_basis,
            thickness_c,
            self.chord_basis,
        )
        log_chord = torch.einsum("sk,nk->ns", self.span_basis, log_chord_c)
        twist = torch.einsum("sk,nk->ns", self.span_basis, twist_c)
        chord = torch.exp(log_chord.clamp(-20.0, 5.0))
        direction = torch.stack(
            (torch.cos(twist), torch.zeros_like(twist), -torch.sin(twist)), dim=-1
        )
        normal = torch.stack(
            (torch.sin(twist), torch.zeros_like(twist), torch.cos(twist)), dim=-1
        )
        camber = leading[:, :, None] + chord[:, :, None, None] * (
            self.chordwise_grid[None, None, :, None] * direction[:, :, None]
            + normalized_camber[:, :, :, None] * normal[:, :, None]
        )
        half_thickness = (
            chord[:, :, None]
            * self.class_function[None, None]
            * torch.exp(log_thickness_shape.clamp(-20.0, 8.0))
        )
        raw_fields = torch.stack(
            (
                camber[..., 0],
                camber[..., 1],
                camber[..., 2],
                log_thickness_shape,
            ),
            dim=1,
        )
        fields = (raw_fields - self.field_mean) / self.field_std
        return {
            "controls": normalized_controls,
            "fields": fields,
            "camber": camber,
            "half_thickness": half_thickness,
            "surface_normal": normal[:, :, None].expand_as(camber),
            "leading_edge": leading,
            "chord": chord,
            "twist": twist,
            "normalized_camber": normalized_camber,
            "log_thickness_shape": log_thickness_shape,
        }


class V5ControlDecoder(nn.Module):
    def __init__(self, latent_dim: int, control_dim: int, control_limit: float):
        super().__init__()
        self.latent_dim = latent_dim
        self.control_limit = float(control_limit)
        self.network = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.LayerNorm(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.LayerNorm(1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, control_dim),
        )
        nn.init.normal_(self.network[-1].weight, mean=0.0, std=0.002)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 2 or latent.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latent shape (batch, {self.latent_dim}), got {latent.shape}."
            )
        return self.control_limit * torch.tanh(
            self.network(latent) / self.control_limit
        )


class V5FieldEncoder(nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(4, 64, 5, stride=2, padding=2),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 5, stride=2, padding=2),
            nn.GroupNorm(8, 128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.GroupNorm(16, 256),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(256 * 2 * 4, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, latent_dim),
        )

    def forward(self, fields: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(fields))


class V5JointCritic(nn.Module):
    """Derivative-aware joint field/latent critic with minibatch deviation."""

    def __init__(self, latent_dim: int):
        super().__init__()
        self.field_features = nn.Sequential(
            nn.Conv2d(20, 64, 5, padding=2),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 5, stride=2, padding=2),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
        )
        self.latent_features = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 256),
            nn.LeakyReLU(0.2),
        )
        self.score = nn.Sequential(
            nn.Linear(256 * 2 * 4 + 256 + 1, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
        )

    @staticmethod
    def geometry_channels(fields: torch.Tensor) -> torch.Tensor:
        span_first = F.pad(fields[:, :, 1:] - fields[:, :, :-1], (0, 0, 1, 0))
        chord_first = F.pad(fields[:, :, :, 1:] - fields[:, :, :, :-1], (1, 0, 0, 0))
        span_second = F.pad(
            fields[:, :, 2:] - 2.0 * fields[:, :, 1:-1] + fields[:, :, :-2],
            (0, 0, 1, 1),
        )
        chord_second = F.pad(
            fields[:, :, :, 2:] - 2.0 * fields[:, :, :, 1:-1] + fields[:, :, :, :-2],
            (1, 1, 0, 0),
        )
        return torch.cat(
            (
                fields,
                4.0 * span_first,
                4.0 * chord_first,
                16.0 * span_second,
                16.0 * chord_second,
            ),
            dim=1,
        )

    def forward(self, fields: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        geometry = self.geometry_channels(fields)
        features = self.field_features(geometry)
        latent_features = self.latent_features(latent)
        centered = geometry - geometry.mean(dim=0, keepdim=True)
        minibatch_std = (
            (centered.square().mean(dim=0) + 1.0e-8)
            .sqrt()
            .mean()
            .reshape(1, 1)
            .expand(len(fields), 1)
        )
        return self.score(torch.cat((features, latent_features, minibatch_std), dim=1))


class PropellerCamberThicknessGANV5:
    """Bidirectional WGAN-GP over constrained, projected propeller geometry."""

    model_type = "ctb_v5"
    version = 5

    generator_metric_fields = (
        "encoder_decoder",
        "adversarial",
        "reconstruction",
        "control_reconstruction",
        "field_reconstruction",
        "latent_cycle",
        "distribution",
        "span_smoothness_normalized",
        "chord_smoothness_normalized",
    )

    def __init__(
        self,
        codec: PropellerCamberThicknessV5Codec,
        *,
        latent_dim: int = 32,
        device: str | torch.device = "cpu",
        learning_rate: float = 1.0e-4,
        gradient_penalty_weight: float = 10.0,
        reconstruction_weight: float = 25.0,
        field_reconstruction_weight: float = 1.0,
        latent_cycle_weight: float = 1.0,
        distribution_weight: float = 0.25,
        distribution_projections: int = 64,
        critic_steps: int = 2,
        ema_decay: float = 0.999,
    ):
        self.codec = codec
        self.latent_dim = int(latent_dim)
        self.device = torch.device(device)
        self.learning_rate = float(learning_rate)
        self.gradient_penalty_weight = float(gradient_penalty_weight)
        self.reconstruction_weight = float(reconstruction_weight)
        self.field_reconstruction_weight = float(field_reconstruction_weight)
        self.latent_cycle_weight = float(latent_cycle_weight)
        self.distribution_weight = float(distribution_weight)
        self.distribution_projection_count = int(distribution_projections)
        self.critic_steps = int(critic_steps)
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError("ema_decay must lie in [0, 1).")
        self.ema_decay = float(ema_decay)

        self.geometry = V5GeometryDecoder(codec).to(self.device)
        self.encoder = V5FieldEncoder(self.latent_dim).to(self.device)
        self.decoder = V5ControlDecoder(
            self.latent_dim, codec.control_dim, codec.control_limit
        ).to(self.device)
        self.decoder_ema = copy.deepcopy(self.decoder).to(self.device).eval()
        self.decoder_ema.requires_grad_(False)
        self.critic = V5JointCritic(self.latent_dim).to(self.device)
        self.encoder_decoder_optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=self.learning_rate,
            betas=(0.0, 0.9),
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=self.learning_rate, betas=(0.0, 0.9)
        )

        self._distribution_span_indices = torch.as_tensor(
            codec.distribution_span_indices, dtype=torch.long, device=self.device
        )
        self._distribution_chord_indices = torch.as_tensor(
            codec.distribution_chord_indices,
            dtype=torch.long,
            device=self.device,
        )
        self._distribution_mean = torch.as_tensor(
            codec.distribution_mean, dtype=torch.float32, device=self.device
        )
        self._distribution_std = torch.as_tensor(
            codec.distribution_std, dtype=torch.float32, device=self.device
        )
        curvature_grid = np.linspace(
            0.02, 0.98, len(codec.chordwise_grid), dtype=np.float32
        )
        self._curvature_resampling = torch.as_tensor(
            _linear_resampling_matrix(codec.chordwise_grid, curvature_grid),
            dtype=torch.float32,
            device=self.device,
        )
        self._curvature_spacing = float(curvature_grid[1] - curvature_grid[0])
        projection_generator = torch.Generator(device="cpu").manual_seed(20_261_013)
        projections = torch.randn(
            len(codec.distribution_mean),
            self.distribution_projection_count,
            generator=projection_generator,
        )
        projections /= projections.norm(dim=0, keepdim=True).clamp_min(1.0e-8)
        self._distribution_projections = projections.to(self.device)

    def sample_latent(self, count: int) -> torch.Tensor:
        return torch.randn(count, self.latent_dim, device=self.device)

    def generated_fields(
        self, latent: torch.Tensor, *, use_ema: bool = False
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        decoder = self.decoder_ema if use_ema else self.decoder
        decoded = self.geometry(decoder(latent))
        return decoded["fields"], decoded

    @torch.no_grad()
    def _update_ema(self) -> None:
        for averaged, current in zip(
            self.decoder_ema.parameters(), self.decoder.parameters(), strict=True
        ):
            averaged.mul_(self.ema_decay).add_(current, alpha=1.0 - self.ema_decay)
        for averaged, current in zip(
            self.decoder_ema.buffers(), self.decoder.buffers(), strict=True
        ):
            averaged.copy_(current)

    def _gradient_penalty(
        self,
        real_fields: torch.Tensor,
        real_latent: torch.Tensor,
        fake_fields: torch.Tensor,
        fake_latent: torch.Tensor,
    ) -> torch.Tensor:
        alpha_fields = torch.rand(len(real_fields), 1, 1, 1, device=self.device)
        alpha_latent = alpha_fields[:, :, 0, 0]
        mixed_fields = (
            alpha_fields * real_fields + (1.0 - alpha_fields) * fake_fields
        ).requires_grad_(True)
        mixed_latent = (
            alpha_latent * real_latent + (1.0 - alpha_latent) * fake_latent
        ).requires_grad_(True)
        score = self.critic(mixed_fields, mixed_latent)
        field_gradient, latent_gradient = torch.autograd.grad(
            score,
            (mixed_fields, mixed_latent),
            torch.ones_like(score),
            create_graph=True,
            retain_graph=True,
        )
        gradient = torch.cat(
            (field_gradient.flatten(1), latent_gradient.flatten(1)), dim=1
        )
        return (gradient.norm(2, dim=1) - 1.0).square().mean()

    def train_critic_step(self, real_controls: torch.Tensor) -> dict[str, float]:
        real_controls = real_controls.to(self.device)
        self.critic_optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            real_fields = self.geometry(real_controls)["fields"]
            encoded = self.encoder(real_fields)
            prior = self.sample_latent(len(real_controls))
            fake_fields, _ = self.generated_fields(prior)
        real_score = self.critic(real_fields, encoded)
        fake_score = self.critic(fake_fields, prior)
        wasserstein = fake_score.mean() - real_score.mean()
        gradient_penalty = self._gradient_penalty(
            real_fields, encoded, fake_fields, prior
        )
        loss = wasserstein + self.gradient_penalty_weight * gradient_penalty
        loss.backward()
        self.critic_optimizer.step()
        return {
            "critic": float(loss.detach()),
            "wasserstein": float(wasserstein.detach()),
            "gradient_penalty": float(gradient_penalty.detach()),
        }

    def _coarse_features(self, fields: torch.Tensor) -> torch.Tensor:
        values = fields.index_select(2, self._distribution_span_indices)
        values = values.index_select(3, self._distribution_chord_indices)
        values = values.flatten(1)
        return (values - self._distribution_mean) / self._distribution_std

    def _distribution_loss(
        self, real_fields: torch.Tensor, fake_fields: torch.Tensor
    ) -> torch.Tensor:
        real = self._coarse_features(real_fields).detach()
        fake = self._coarse_features(fake_fields)
        real = (real @ self._distribution_projections).sort(dim=0).values
        fake = (fake @ self._distribution_projections).sort(dim=0).values
        return F.smooth_l1_loss(fake, real, beta=0.1)

    def fit(
        self,
        controls: np.ndarray | torch.Tensor,
        *,
        train_steps: int,
        batch_size: int = 64,
        critic_steps: int | None = None,
        checkpoint_dir: str | Path | None = None,
        save_interval: int = 0,
        start_step: int = 0,
        render_samples: int = 0,
        log_interval: int = 100,
    ) -> list[dict[str, float]]:
        values = torch.as_tensor(controls, dtype=torch.float32)
        if values.ndim != 2 or values.shape[1] != self.codec.control_dim:
            raise ValueError(
                f"Expected controls shape (samples, {self.codec.control_dim})."
            )
        if not 0 <= start_step <= train_steps:
            raise ValueError("start_step must lie between zero and train_steps.")
        critic_steps = self.critic_steps if critic_steps is None else critic_steps
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(values),
            batch_size=batch_size,
            shuffle=True,
            drop_last=len(values) >= batch_size,
        )
        iterator = iter(loader)
        directory = Path(checkpoint_dir) if checkpoint_dir is not None else None
        stream = None
        writer = None
        fields = [
            "step",
            "critic",
            "wasserstein",
            "gradient_penalty",
            *self.generator_metric_fields,
        ]
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
            loss_path = directory / "losses.csv"
            _extend_loss_log_columns(loss_path, fields)
            write_header = not loss_path.exists() or loss_path.stat().st_size == 0
            stream = loss_path.open("a", newline="", encoding="utf-8", buffering=1)
            writer = csv.DictWriter(stream, fieldnames=fields)
            if write_header:
                writer.writeheader()
        history: list[dict[str, float]] = []
        try:
            for step in range(start_step, train_steps):
                critic_metrics: dict[str, float] = {}
                for _ in range(critic_steps):
                    try:
                        real = next(iterator)[0]
                    except StopIteration:
                        iterator = iter(loader)
                        real = next(iterator)[0]
                    critic_metrics = self.train_critic_step(real)
                generator_metrics = self.train_encoder_decoder_step(real)
                completed = step + 1
                metrics = {
                    "step": float(completed),
                    **critic_metrics,
                    **generator_metrics,
                }
                history.append(metrics)
                if writer is not None:
                    writer.writerow(metrics)
                if completed == start_step + 1 or completed % log_interval == 0:
                    print(
                        f"Step {completed}/{train_steps}: "
                        f"D={metrics['critic']:.4f} "
                        f"EG={metrics['encoder_decoder']:.4f} "
                        f"Recon={metrics['reconstruction']:.4f} "
                        f"Cycle={metrics['latent_cycle']:.4f} "
                        f"Dist={metrics['distribution']:.4f} "
                        f"{self._progress_smoothness(metrics)}",
                        flush=True,
                    )
                if (
                    directory is not None
                    and save_interval > 0
                    and completed % save_interval == 0
                ):
                    if stream is not None:
                        stream.flush()
                    self.save_checkpoint(
                        directory / f"checkpoint_{completed}.pth", step=completed
                    )
                    if render_samples:
                        self.save_sample_artifacts(directory, completed, render_samples)
            if directory is not None and train_steps > start_step:
                final_path = directory / f"checkpoint_{train_steps}.pth"
                if not final_path.exists():
                    self.save_checkpoint(final_path, step=train_steps)
                    if render_samples:
                        self.save_sample_artifacts(
                            directory, train_steps, render_samples
                        )
        finally:
            if stream is not None:
                stream.close()
        return history

    @torch.no_grad()
    def sample(
        self,
        count: int,
        *,
        seed: int | None = None,
        r_root: float | np.ndarray = 0.0,
        r_tip: float | np.ndarray = 1.0,
        spanwise_points: int | None = None,
        chordwise_points: int | None = None,
    ) -> dict[str, np.ndarray]:
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        latent = torch.randn(
            count,
            self.latent_dim,
            device=self.device,
            generator=generator,
        )
        normalized_controls = self.decoder_ema(latent)
        custom_resolution = spanwise_points is not None or chordwise_points is not None
        if custom_resolution:
            sections = (
                self.codec.n_sections if spanwise_points is None else spanwise_points
            )
            points = (
                len(self.codec.chordwise_grid)
                if chordwise_points is None
                else chordwise_points
            )
            if sections < 3:
                raise ValueError("spanwise_points must be at least 3.")
            if points < 2:
                raise ValueError("chordwise_points must be at least 2.")
            radial_grid = self.codec.sampling_radial_grid(sections)
            theta = np.linspace(0.0, np.pi, points, dtype=np.float32)
            chordwise_grid = (0.5 * (1.0 - np.cos(theta))).astype(np.float32)
            decoded = self.codec.decode_physical_controls(
                self.codec.physical_controls(normalized_controls.cpu().numpy()),
                self.codec.sampling_span_basis(radial_grid),
                _bspline_basis(chordwise_grid, self.codec.chord_controls),
                radial_grid,
                chordwise_grid,
            )
            decoded.pop("raw_fields")
            decoded["controls"] = normalized_controls.cpu().numpy()
        else:
            decoded = self.geometry(normalized_controls)
        root = torch.as_tensor(r_root, device=self.device, dtype=latent.dtype)
        tip = torch.as_tensor(r_tip, device=self.device, dtype=latent.dtype)
        if root.ndim == 0:
            root = root.expand(count)
        if tip.ndim == 0:
            tip = tip.expand(count)
        if root.shape != (count,) or tip.shape != (count,):
            raise ValueError("r_root and r_tip must be scalar or one value per sample.")
        span = tip - root
        if torch.any(span <= 0.0):
            raise ValueError("r_tip must be greater than r_root.")
        if custom_resolution:
            root_values = root.cpu().numpy()
            span_values = span.cpu().numpy()
            camber = decoded["camber"].copy()
            leading = decoded["leading_edge"].copy()
            camber[..., (0, 2)] *= span_values[:, None, None, None]
            camber[..., 1] = (
                root_values[:, None, None] + span_values[:, None, None] * camber[..., 1]
            )
            leading[..., (0, 2)] *= span_values[:, None, None]
            leading[..., 1] = (
                root_values[:, None] + span_values[:, None] * leading[..., 1]
            )
            thickness = decoded["half_thickness"] * span_values[:, None, None]
            normal = decoded["surface_normal"]
            chord = decoded["chord"] * span_values[:, None]
        else:
            camber = decoded["camber"].clone()
            leading = decoded["leading_edge"].clone()
            camber[..., (0, 2)] *= span[:, None, None, None]
            camber[..., 1] = root[:, None, None] + span[:, None, None] * camber[..., 1]
            leading[..., (0, 2)] *= span[:, None, None]
            leading[..., 1] = root[:, None] + span[:, None] * leading[..., 1]
            thickness = decoded["half_thickness"] * span[:, None, None]
            normal = decoded["surface_normal"]
            chord = decoded["chord"] * span[:, None]
        result = {
            **decoded,
            "camber": camber,
            "leading_edge": leading,
            "half_thickness": thickness,
            "chord": chord,
            "upper": camber + thickness[..., None] * normal,
            "lower": camber - thickness[..., None] * normal,
            "latent": latent,
            "r_root": root,
            "r_tip": tip,
        }
        output = {
            key: value.cpu().numpy() if torch.is_tensor(value) else value
            for key, value in result.items()
        }
        return sample_in_right_handed_frame(output, self)

    def save_sample_artifacts(
        self,
        directory: str | Path,
        step: int,
        count: int,
        *,
        seed: int | None = None,
        spanwise_points: int | None = None,
        chordwise_points: int | None = None,
    ) -> None:
        from LFProp._vendor.propgen.GAN.sample_artifacts import save_checkpoint_samples

        def sample_at_resolution(
            sample_count: int, *, seed: int | None = None
        ) -> dict[str, np.ndarray]:
            return self.sample(
                sample_count,
                seed=seed,
                spanwise_points=spanwise_points,
                chordwise_points=chordwise_points,
            )

        save_checkpoint_samples(
            directory,
            step,
            count,
            sample=sample_at_resolution,
            seed=seed,
            merge_digits=12 if getattr(self.codec, "close_tip", False) else None,
            view_elevation=65.0
            if getattr(self.codec, "preserves_root_twist", False)
            else 12.0,
            mesh_for_sample=lambda output, index: structured_offset_mesh(
                output["camber"][index],
                output["half_thickness"][index],
                output["surface_normal"][index],
            ),
        )

    def save_checkpoint(self, path: str | Path, *, step: int) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_type": self.model_type,
                "version": self.version,
                "step": step,
                "codec": self.codec.state_dict(),
                "config": self._checkpoint_config(),
                "encoder": self.encoder.state_dict(),
                "decoder": self.decoder.state_dict(),
                "decoder_ema": self.decoder_ema.state_dict(),
                "critic": self.critic.state_dict(),
                "encoder_decoder_optimizer": self.encoder_decoder_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
                **checkpoint_frame_metadata(
                    legacy_internal_frame=getattr(
                        self, "_legacy_mirrored_coordinates", False
                    )
                ),
            },
            path,
        )

    def _checkpoint_config(self) -> dict[str, object]:
        return {
            "latent_dim": self.latent_dim,
            "learning_rate": self.learning_rate,
            "gradient_penalty_weight": self.gradient_penalty_weight,
            "reconstruction_weight": self.reconstruction_weight,
            "field_reconstruction_weight": self.field_reconstruction_weight,
            "latent_cycle_weight": self.latent_cycle_weight,
            "distribution_weight": self.distribution_weight,
            "distribution_projections": self.distribution_projection_count,
            "critic_steps": self.critic_steps,
            "ema_decay": self.ema_decay,
        }
