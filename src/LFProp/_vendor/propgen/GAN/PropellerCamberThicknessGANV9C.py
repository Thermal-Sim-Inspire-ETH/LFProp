"""V9c: translation-anchored NURBS blades with learned absolute root twist.

The root chord is stored as two X/Z components, adding one degree of freedom
relative to V9b. No Y-axis rotation is removed from training geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import torch

from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV5 import _resample_blades
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV7 import (
    V7GeometryDecoder,
    _decode_v7_numpy_controls,
    _extract_v7_controls,
    _unpack_v7_controls,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV8B import (
    _half_chord_camber_basis,
    _refit_anchored_values,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV9 import (
    PropellerCamberThicknessV9Codec,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV9B import (
    PropellerCamberThicknessGANV9B,
    PropellerCamberThicknessV9BCodec,
)


def _extract_position_anchored_controls(codec, camber, half_thickness):
    camber, thickness, _ = _resample_blades(
        camber,
        half_thickness,
        None,
        target_radial_grid=codec.radial_grid,
    )
    # Translation is removed below after fitting. Preserve all chord orientations.
    full = _extract_v7_controls(
        camber,
        thickness,
        codec.span_basis,
        codec.chord_basis,
        codec.chordwise_grid,
        codec.thickness_floor,
        codec.chord_smoothing,
    )
    leading, trailing, section_camber, section_thickness = _unpack_v7_controls(
        full,
        codec.span_basis_count,
        codec.chord_controls,
    )
    # Preserve the observed root chord exactly; unconstrained spline fitting
    # otherwise shifts root pitch when a blade has a rapid inboard twist rise.
    free_inverse = np.linalg.pinv(codec.span_basis[:, 1:])
    for controls, target in (
        (leading, camber[:, :, 0][..., (0, 2)]),
        (trailing, camber[:, :, -1][..., (0, 2)]),
    ):
        controls[:, 0] = target[:, 0]
        residual = target - codec.span_basis[None, :, :1] * target[:, :1]
        controls[:, 1:] = np.einsum("ks,nsc->nkc", free_inverse, residual)
    center = 0.5 * (leading + trailing)
    chord = trailing - leading
    half_camber = np.einsum(
        "nc,c->n",
        section_camber[:, 0],
        _half_chord_camber_basis(codec.chord_controls),
    )
    normal = np.stack((-chord[:, 0, 1], chord[:, 0, 0]), axis=-1)
    anchor = center[:, 0] + half_camber[:, None] * normal
    center = center - anchor[:, None]
    return np.concatenate(
        (
            center[:, 1:].reshape(len(full), -1),
            chord[:, :1].reshape(len(full), -1),
            chord[:, 1:].reshape(len(full), -1),
            section_camber.reshape(len(full), -1),
            section_thickness.reshape(len(full), -1),
        ),
        axis=1,
    ).astype(np.float32)


def _unpack_position_anchored_controls(
    controls: np.ndarray,
    span_count: int,
    chord_count: int,
    edge_count: int | None = None,
) -> tuple[np.ndarray, ...]:
    """Restore controls with a fixed root position and a free root chord vector."""
    offset = 0

    def take(width: int) -> np.ndarray:
        nonlocal offset
        result = controls[:, offset : offset + width]
        offset += width
        return result

    edge_count = span_count if edge_count is None else edge_count
    center_tail = take(2 * (edge_count - 1)).reshape(-1, edge_count - 1, 2)
    root_vector = take(2)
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


def _decode_position_anchored_controls(
    controls: np.ndarray,
    span_basis: np.ndarray,
    chord_basis: np.ndarray,
    radial_grid: np.ndarray,
    chordwise_grid: np.ndarray,
    edge_span_basis: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    edge_count = None if edge_span_basis is None else edge_span_basis.shape[1]
    leading, trailing, camber, thickness = _unpack_position_anchored_controls(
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


class PositionAnchoredGeometryDecoder(V7GeometryDecoder):
    """Differentiable decoder with root translation omitted and root twist learned."""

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
        root_vector = take(2)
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


@dataclass(frozen=True)
class PropellerCamberThicknessV9CCodec(PropellerCamberThicknessV9BCodec):
    """Fixed root position; absolute chord orientation retained at every station."""

    root_anchor_version: int = 4
    preserves_root_twist = True

    @classmethod
    def fit(cls, *args, **kwargs):
        base = PropellerCamberThicknessV9Codec.fit(*args, **kwargs)
        camber = args[0] if args else kwargs["camber"]
        thickness = args[1] if len(args) > 1 else kwargs["half_thickness"]
        controls = _extract_position_anchored_controls(base, camber, thickness)
        values = _refit_anchored_values(
            base,
            controls,
            94,
            decode_physical_controls=_decode_position_anchored_controls,
        )
        for item in fields(PropellerCamberThicknessV9Codec):
            values.setdefault(item.name, getattr(base, item.name))
        return cls(**values, root_anchor_chord_fraction=0.5, root_anchor_version=4)

    def sampling_radial_grid(self, n_sections: int) -> np.ndarray:
        """Evaluate generated blades at uniformly spaced radial stations."""
        return np.linspace(0.0, 1.0, n_sections, dtype=np.float32)

    def encode_controls(self, camber, half_thickness):
        controls = _extract_position_anchored_controls(self, camber, half_thickness)
        return ((controls - self.control_mean) / self.control_std).astype(np.float32)

    def decode_physical_controls(
        self, controls, span_basis, chord_basis, radial_grid, chordwise_grid
    ):
        return _decode_position_anchored_controls(
            controls,
            span_basis,
            chord_basis,
            radial_grid,
            chordwise_grid,
        )

    @classmethod
    def from_state_dict(cls, state):
        if (
            int(state.get("root_anchor_version", 0)) != 4
            or int(state.get("representation_version", 0)) != 94
        ):
            raise ValueError(
                "Checkpoint is not a V9c position-anchored representation; retraining is required."
            )
        base = PropellerCamberThicknessV9Codec.from_state_dict(state)
        return cls(
            **{
                item.name: getattr(base, item.name)
                for item in fields(PropellerCamberThicknessV9Codec)
            },
            root_anchor_chord_fraction=float(state["root_anchor_chord_fraction"]),
            root_anchor_version=4,
        )


class PropellerCamberThicknessGANV9C(PropellerCamberThicknessGANV9B):
    """V9b objectives with a learned root orientation and fixed root position."""

    model_type = "ctb_v9c"
    version = 94
    codec_class = PropellerCamberThicknessV9CCodec

    def __init__(self, codec, **kwargs):
        super().__init__(codec, **kwargs)
        self.geometry = PositionAnchoredGeometryDecoder(codec).to(self.device)

    def sample(
        self,
        count,
        *,
        seed=None,
        r_root=0.0,
        r_tip=1.0,
        spanwise_points=None,
        chordwise_points=None,
    ):
        """Generate 100 uniformly spaced sections unless a count is supplied."""
        return super().sample(
            count,
            seed=seed,
            r_root=r_root,
            r_tip=r_tip,
            spanwise_points=100 if spanwise_points is None else spanwise_points,
            chordwise_points=chordwise_points,
        )

    @staticmethod
    def _root_relative_cosine(chord):
        root = chord[:, :1]
        denominator = (
            torch.linalg.vector_norm(chord, dim=-1)
            * torch.linalg.vector_norm(root, dim=-1)
        ).clamp_min(1e-12)
        return (chord * root).sum(dim=-1) / denominator

    @staticmethod
    def chord_orientation_penalty(chord):
        # A fixed +X penalty would incorrectly punish ordinary APC pitch angles
        # in the axial-X frame. Penalize reversal relative to the learned root.
        cosine = PropellerCamberThicknessGANV9C._root_relative_cosine(chord)
        return torch.relu(-cosine).square().amax(dim=1).mean()

    def _additional_generator_loss(self, generated_fields, reconstructed_fields):
        loss, metrics = super()._additional_generator_loss(
            generated_fields, reconstructed_fields
        )
        raw = generated_fields * self.geometry.field_std + self.geometry.field_mean
        camber = raw[:, :3].permute(0, 2, 3, 1)
        chord = camber[:, :, -1] - camber[:, :, 0]
        metrics["chord_reversal_rate"] = float(
            (self._root_relative_cosine(chord) < 0).any(dim=1).float().mean().detach()
        )
        return loss, metrics
