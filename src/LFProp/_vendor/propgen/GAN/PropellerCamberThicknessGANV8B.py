"""Root-frame-invariant V8 camber/thickness GAN.

V8b removes rigid translation and rotation about the radial Y axis from the
generated control vector.  The camber-line point at ``x/c = 0.5`` on the
innermost section is identically ``(X, Y, Z) = (0, 0, 0)``, and its chord
points in the positive X direction (zero root twist).
"""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import torch

from LFProp._vendor.propgen.GAN.coordinate_frames import (
    canonicalize_root_frame,
)
from LFProp._vendor.propgen.GAN.edge_oscillation import fit_edge_oscillation_reference
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV5 import (
    _bspline_basis,
    _resample_blades,
    _surface_curvature_variation_numpy,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV6 import (
    _surface_derivative_energies_numpy,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV7 import (
    V7GeometryDecoder,
    _decode_v7_numpy_controls,
    _extract_v7_controls,
    _unpack_v7_controls,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV8 import (
    PropellerCamberThicknessV8Codec,
    _tip_feature_values_numpy,
)


def _half_chord_camber_basis(chord_controls: int) -> np.ndarray:
    """Return the interior camber basis evaluated at ``x/c = 0.5``."""
    return _bspline_basis(np.asarray([0.5]), chord_controls)[0, 1:-1]


def _rotate_xz(values: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotate batches of X/Z pairs by ``angle`` without changing handedness."""
    cosine = np.cos(angle)
    sine = np.sin(angle)
    while cosine.ndim < values[..., 0].ndim:
        cosine = cosine[..., None]
        sine = sine[..., None]
    return np.stack(
        (
            cosine * values[..., 0] - sine * values[..., 1],
            sine * values[..., 0] + cosine * values[..., 1],
        ),
        axis=-1,
    )


def _extract_anchored_geometry_controls(
    codec: PropellerCamberThicknessV8Codec,
    camber: np.ndarray,
    half_thickness: np.ndarray,
) -> np.ndarray:
    camber, thickness, _ = _resample_blades(
        camber,
        half_thickness,
        None,
        target_radial_grid=codec.radial_grid,
    )
    camber = canonicalize_root_frame(camber, codec.chordwise_grid)
    full = _extract_v7_controls(
        camber,
        thickness,
        codec.span_basis,
        codec.chord_basis,
        codec.chordwise_grid,
        codec.thickness_floor,
        codec.chord_smoothing,
    )
    return _anchor_full_controls(full, codec.span_basis_count, codec.chord_controls)


def _anchor_full_controls(
    controls: np.ndarray,
    span_count: int,
    chord_count: int,
    edge_count: int | None = None,
) -> np.ndarray:
    """Convert controls to a translation- and root-twist-free representation."""
    leading, trailing, camber, thickness = _unpack_v7_controls(
        controls, span_count, chord_count, edge_count
    )
    center = 0.5 * (leading + trailing)
    chord_vector = trailing - leading
    root_angle = np.arctan2(-chord_vector[:, 0, 1], chord_vector[:, 0, 0])
    center = _rotate_xz(center, root_angle)
    chord_vector = _rotate_xz(chord_vector, root_angle)
    half_camber = np.einsum(
        "nc,c->n", camber[:, 0], _half_chord_camber_basis(chord_count)
    )
    rotated_chord = np.stack((-chord_vector[:, 0, 1], chord_vector[:, 0, 0]), axis=-1)
    anchor = center[:, 0] + half_camber[:, None] * rotated_chord
    center = center - anchor[:, None]
    return np.concatenate(
        (
            center[:, 1:].reshape(len(controls), -1),
            np.log(np.maximum(chord_vector[:, :1, 0], 1.0e-7)),
            chord_vector[:, 1:].reshape(len(controls), -1),
            camber.reshape(len(controls), -1),
            thickness.reshape(len(controls), -1),
        ),
        axis=1,
    ).astype(np.float32)


def _unpack_anchored_controls(
    controls: np.ndarray,
    span_count: int,
    chord_count: int,
    edge_count: int | None = None,
) -> tuple[np.ndarray, ...]:
    """Restore controls while enforcing the canonical root position and twist."""
    offset = 0

    def take(width: int) -> np.ndarray:
        nonlocal offset
        result = controls[:, offset : offset + width]
        offset += width
        return result

    edge_count = span_count if edge_count is None else edge_count
    center_tail = take(2 * (edge_count - 1)).reshape(-1, edge_count - 1, 2)
    root_chord = np.exp(np.clip(take(1), -20.0, 8.0))
    root_vector = np.concatenate((root_chord, np.zeros_like(root_chord)), axis=1)
    chord_tail = take(2 * (edge_count - 1)).reshape(-1, edge_count - 1, 2)
    chord_vector = np.concatenate((root_vector[:, None], chord_tail), axis=1)
    camber = take(span_count * (chord_count - 2)).reshape(
        -1, span_count, chord_count - 2
    )
    thickness = take(span_count * chord_count).reshape(-1, span_count, chord_count)
    if offset != controls.shape[1]:
        raise ValueError("Anchored control vector has an unexpected length.")
    half_camber = np.einsum(
        "nc,c->n", camber[:, 0], _half_chord_camber_basis(chord_count)
    )
    root_center = np.stack(
        (half_camber * root_vector[:, 1], -half_camber * root_vector[:, 0]),
        axis=-1,
    )
    center = np.concatenate((root_center[:, None], center_tail), axis=1)
    leading = center - 0.5 * chord_vector
    trailing = center + 0.5 * chord_vector
    return leading, trailing, camber, thickness


def _decode_anchored_numpy_controls(
    controls: np.ndarray,
    span_basis: np.ndarray,
    chord_basis: np.ndarray,
    radial_grid: np.ndarray,
    chordwise_grid: np.ndarray,
    edge_span_basis: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    edge_count = None if edge_span_basis is None else edge_span_basis.shape[1]
    leading, trailing, camber, thickness = _unpack_anchored_controls(
        controls, span_basis.shape[1], chord_basis.shape[1], edge_count
    )
    full = np.concatenate(
        (
            leading.reshape(len(controls), -1),
            trailing.reshape(len(controls), -1),
            camber.reshape(len(controls), -1),
            thickness.reshape(len(controls), -1),
        ),
        axis=1,
    )
    return _decode_v7_numpy_controls(
        full, span_basis, chord_basis, radial_grid, chordwise_grid, edge_span_basis
    )


class AnchoredGeometryDecoder(V7GeometryDecoder):
    """Differentiable decoder with root translation and twist omitted."""

    def __init__(self, codec):
        super().__init__(codec)
        self.register_buffer(
            "half_chord_camber_basis",
            torch.as_tensor(_half_chord_camber_basis(codec.chord_controls)),
        )

    def _unpack(self, controls: torch.Tensor) -> tuple[torch.Tensor, ...]:
        offset = 0

        def take(width: int) -> torch.Tensor:
            nonlocal offset
            result = controls[:, offset : offset + width]
            offset += width
            return result

        edge_count = getattr(self, "edge_count", self.span_count)
        center_tail = take(2 * (edge_count - 1)).view(-1, edge_count - 1, 2)
        root_chord = torch.exp(take(1).clamp(-20.0, 8.0))
        root_vector = torch.cat((root_chord, torch.zeros_like(root_chord)), dim=1)
        chord_tail = take(2 * (edge_count - 1)).view(-1, edge_count - 1, 2)
        chord_vector = torch.cat((root_vector[:, None], chord_tail), dim=1)
        camber = take(self.span_count * (self.chord_count - 2)).view(
            -1, self.span_count, self.chord_count - 2
        )
        thickness = take(self.span_count * self.chord_count).view(
            -1, self.span_count, self.chord_count
        )
        if offset != controls.shape[1]:
            raise ValueError("Anchored control vector has an unexpected length.")
        half_camber = torch.einsum(
            "nc,c->n", camber[:, 0], self.half_chord_camber_basis
        )
        root_center = torch.stack(
            (
                half_camber * root_vector[:, 1],
                -half_camber * root_vector[:, 0],
            ),
            dim=-1,
        )
        center = torch.cat((root_center[:, None], center_tail), dim=1)
        leading = center - 0.5 * chord_vector
        trailing = center + 0.5 * chord_vector
        return leading, trailing, camber, thickness


def _refit_anchored_values(
    base: PropellerCamberThicknessV8Codec,
    controls: np.ndarray,
    version: int,
    *,
    decode_physical_controls=None,
) -> dict[str, object]:
    """Recompute all normalization and loss statistics in anchored geometry."""
    control_mean = controls.mean(axis=0, keepdims=True)
    control_std = np.maximum(controls.std(axis=0, keepdims=True), 1.0e-5)
    normalized = (controls - control_mean) / control_std
    decode = decode_physical_controls or _decode_anchored_numpy_controls
    projected = decode(
        controls,
        base.span_basis,
        base.chord_basis,
        base.radial_grid,
        base.chordwise_grid,
    )
    raw_fields = projected["raw_fields"]
    field_mean = raw_fields.mean(axis=(0, 2, 3), keepdims=True)
    field_std = np.maximum(raw_fields.std(axis=(0, 2, 3), keepdims=True), 1.0e-6)
    encoded = (raw_fields - field_mean) / field_std
    coarse = encoded[:, :, base.distribution_span_indices][
        :, :, :, base.distribution_chord_indices
    ].reshape(len(encoded), -1)
    normalized_thickness = projected["half_thickness"] / np.maximum(
        projected["chord"][..., None], 1.0e-7
    )
    upper = (
        projected["camber"]
        + projected["half_thickness"][..., None] * projected["surface_normal"]
    )
    lower = (
        projected["camber"]
        - projected["half_thickness"][..., None] * projected["surface_normal"]
    )
    parameter = np.linspace(0.0, 1.0, len(base.radial_grid), dtype=np.float32)
    surface_scales = _surface_derivative_energies_numpy(
        upper, lower, parameter, base.chordwise_grid, exclude_tip=False
    )
    decoded_for_tip = dict(projected)
    decoded_for_tip["fields"] = encoded.astype(np.float32)
    tip_features = _tip_feature_values_numpy(
        decoded_for_tip,
        base.tip_distribution_indices,
        base.distribution_chord_indices,
        base.radial_grid,
    )
    edge_reference = fit_edge_oscillation_reference(
        projected["leading_edge"],
        projected["trailing_edge"],
        base.radial_grid,
        start_fraction=base.edge_start_fraction,
        end_fraction=base.edge_end_fraction,
        evaluation_points=base.edge_evaluation_points,
        trend_controls=base.edge_trend_controls,
        threshold_quantile=base.edge_threshold_quantile,
    )
    values = {
        item.name: getattr(base, item.name)
        for item in fields(PropellerCamberThicknessV8Codec)
    }
    values.update(
        control_mean=control_mean.astype(np.float32),
        control_std=control_std.astype(np.float32),
        control_limit=max(4.0, 1.05 * float(np.max(np.abs(normalized)))),
        field_mean=field_mean.astype(np.float32),
        field_std=field_std.astype(np.float32),
        span_regularizer_scale=max(
            float(np.mean(np.diff(encoded, n=3, axis=2) ** 2)), 1.0e-12
        ),
        chord_regularizer_scale=max(
            _surface_curvature_variation_numpy(
                projected["normalized_camber"],
                normalized_thickness,
                base.chordwise_grid,
            ),
            1.0e-12,
        ),
        distribution_mean=coarse.mean(axis=0).astype(np.float32),
        distribution_std=np.maximum(coarse.std(axis=0), 1.0e-5).astype(np.float32),
        surface_rrr_scale=surface_scales[0],
        surface_rrx_scale=surface_scales[1],
        surface_rxx_scale=surface_scales[2],
        surface_xxx_scale=surface_scales[3],
        representation_version=version,
        tip_distribution_mean=tip_features.mean(axis=0).astype(np.float32),
        tip_distribution_std=np.maximum(tip_features.std(axis=0), 1.0e-5).astype(
            np.float32
        ),
        edge_center_scale=float(edge_reference["center_scale"]),
        edge_chord_scale=float(edge_reference["chord_scale"]),
        edge_oscillation_threshold=float(edge_reference["threshold"]),
    )
    return values
