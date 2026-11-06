"""V9d: V9c rational splines with a softplus forward chord component.

Only translation is removed. In the right-handed LFProp frame d = TE - LE
has free axial component d_x and d_z = -(softplus(b) + FORWARD_FLOOR).
The nonlinearity follows spanwise evaluation, including at sampling resolution.
"""

from dataclasses import dataclass, fields

import numpy as np
import torch
from torch.nn import functional as F

from LFProp._vendor.propgen.GAN.curve_fitting import _fit_root_constrained_curve
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV5 import _resample_blades
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV7 import (
    V7GeometryDecoder,
    _decode_section_fields_numpy,
    _extract_v7_controls,
    _unpack_v7_controls,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV8 import (
    PropellerCamberThicknessGANV8,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV8B import (
    _half_chord_camber_basis,
    _refit_anchored_values,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV9 import (
    PropellerCamberThicknessV9Codec,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV9C import (
    PropellerCamberThicknessGANV9C,
    PropellerCamberThicknessV9CCodec,
)

FORWARD_FLOOR = 1e-7


def _unpack(controls, span_count, chord_count):
    """V9c-sized layout, with (d_x, latent_forward) replacing chord vectors."""
    offset = 2 * (span_count - 1)
    center = controls[:, :offset].reshape(-1, span_count - 1, 2)
    chord = controls[:, offset : offset + 2 * span_count].reshape(-1, span_count, 2)
    offset += 2 * span_count
    width = span_count * (chord_count - 2)
    camber = controls[:, offset : offset + width].reshape(
        -1, span_count, chord_count - 2
    )
    offset += width
    thickness = controls[:, offset:].reshape(-1, span_count, chord_count)
    return center, chord, camber, thickness


@dataclass(frozen=True)
class PropellerCamberThicknessV9DCodec(PropellerCamberThicknessV9CCodec):
    """V9c center/camber/thickness basis with a forward latent component."""

    root_anchor_version: int = 6

    def _extract_controls(self, camber, half_thickness):
        camber, thickness, _ = _resample_blades(
            camber, half_thickness, None, target_radial_grid=self.radial_grid
        )
        vector = camber[:, :, -1][..., (0, 2)] - camber[:, :, 0][..., (0, 2)]
        forward = -vector[..., 1] - FORWARD_FLOOR
        if not np.isfinite(camber).all() or np.any(forward <= 0):
            raise ValueError(
                "V9d requires finite unrotated LFProp chords pointing forward "
                "(-Z), with forward component greater than FORWARD_FLOOR."
            )
        full = _extract_v7_controls(
            camber,
            thickness,
            self.span_basis,
            self.chord_basis,
            self.chordwise_grid,
            self.thickness_floor,
            self.chord_smoothing,
        )
        _, _, camber_c, thickness_c = _unpack_v7_controls(
            full, self.span_basis_count, self.chord_controls
        )
        # Stable inverse softplus; never clip a backwards reference into the domain.
        latent_forward = forward + np.log(-np.expm1(-forward))
        target = np.stack((vector[..., 0], latent_forward), axis=-1)
        chord_c = _fit_root_constrained_curve(target, self.span_basis, target[:, 0])
        half_camber = camber_c[:, 0] @ _half_chord_camber_basis(self.chord_controls)
        root_normal = np.stack((-vector[:, 0, 1], vector[:, 0, 0]), axis=-1)
        root_center = -half_camber[:, None] * root_normal
        center = 0.5 * (camber[:, :, 0][..., (0, 2)] + camber[:, :, -1][..., (0, 2)])
        anchor = center[:, 0] - root_center
        center -= anchor[:, None]
        center_c = _fit_root_constrained_curve(center, self.span_basis, root_center)
        return np.concatenate(
            (
                center_c[:, 1:].reshape(len(camber), -1),
                chord_c.reshape(len(camber), -1),
                camber_c.reshape(len(camber), -1),
                thickness_c.reshape(len(camber), -1),
            ),
            axis=1,
        ).astype(np.float32)

    @classmethod
    def fit(cls, *args, **kwargs):
        base = PropellerCamberThicknessV9Codec.fit(*args, **kwargs)
        values = {item.name: getattr(base, item.name) for item in fields(base)}
        provisional = cls(**values)
        camber = args[0] if args else kwargs["camber"]
        thickness = args[1] if len(args) > 1 else kwargs["half_thickness"]
        controls = provisional._extract_controls(camber, thickness)
        values.update(
            _refit_anchored_values(
                provisional,
                controls,
                95,
                decode_physical_controls=provisional.decode_physical_controls,
            )
        )
        return cls(**values)

    def encode_controls(self, camber, half_thickness):
        return (
            (self._extract_controls(camber, half_thickness) - self.control_mean)
            / self.control_std
        ).astype(np.float32)

    def decode_physical_controls(
        self, controls, span_basis, chord_basis, radial_grid, chordwise_grid
    ):
        center_c, chord_c, camber_c, thickness_c = _unpack(
            controls, span_basis.shape[1], chord_basis.shape[1]
        )
        latent = np.einsum("sk,nkc->nsc", span_basis, chord_c)
        vector = np.stack(
            (latent[..., 0], -(np.logaddexp(0.0, latent[..., 1]) + FORWARD_FLOOR)),
            axis=-1,
        )
        root_vector = np.stack(
            (chord_c[:, 0, 0], -(np.logaddexp(0.0, chord_c[:, 0, 1]) + FORWARD_FLOOR)),
            axis=-1,
        )
        half_camber = camber_c[:, 0] @ _half_chord_camber_basis(chord_basis.shape[1])
        root_normal = np.stack((-root_vector[:, 1], root_vector[:, 0]), axis=-1)
        center = -half_camber[:, None, None] * root_normal[:, None]
        center = center + np.einsum("sk,nkc->nsc", span_basis[:, 1:], center_c)
        return _decode_section_fields_numpy(
            center - vector / 2,
            center + vector / 2,
            camber_c,
            thickness_c,
            span_basis,
            chord_basis,
            radial_grid,
            chordwise_grid,
        )

    @classmethod
    def from_state_dict(cls, state):
        if (
            int(state.get("representation_version", 0)) != 95
            or int(state.get("root_anchor_version", 0)) != 6
        ):
            raise ValueError("Checkpoint is not a V9d softplus-forward representation.")
        base = PropellerCamberThicknessV9Codec.from_state_dict(state)
        return cls(
            **{item.name: getattr(base, item.name) for item in fields(base)},
            root_anchor_chord_fraction=float(state["root_anchor_chord_fraction"]),
        )


class V9DGeometryDecoder(V7GeometryDecoder):
    """Apply softplus to the evaluated forward latent field, not its controls."""

    def __init__(self, codec):
        super().__init__(codec)
        self.register_buffer(
            "half_camber_basis",
            torch.as_tensor(_half_chord_camber_basis(codec.chord_controls)),
        )

    def _evaluate_edges(self, controls):
        center_c, chord_c, camber_c, thickness_c = _unpack(
            controls, self.span_count, self.chord_count
        )
        latent = torch.einsum("sk,nkc->nsc", self.span_basis, chord_c)
        vector = torch.stack(
            (latent[..., 0], -(F.softplus(latent[..., 1]) + FORWARD_FLOOR)), dim=-1
        )
        root_vector = torch.stack(
            (chord_c[:, 0, 0], -(F.softplus(chord_c[:, 0, 1]) + FORWARD_FLOOR)), dim=-1
        )
        half_camber = camber_c[:, 0] @ self.half_camber_basis
        root_normal = torch.stack((-root_vector[:, 1], root_vector[:, 0]), dim=-1)
        center = -half_camber[:, None, None] * root_normal[:, None]
        center = center + torch.einsum("sk,nkc->nsc", self.span_basis[:, 1:], center_c)
        return center - vector / 2, center + vector / 2, camber_c, thickness_c


class PropellerCamberThicknessGANV9D(PropellerCamberThicknessGANV9C):
    model_type = "ctb_v9d"
    version = 95
    codec_class = PropellerCamberThicknessV9DCodec
    generator_metric_fields = PropellerCamberThicknessGANV8.generator_metric_fields

    def __init__(self, codec, *, chord_orientation_weight=0.0, **kwargs):
        if chord_orientation_weight != 0:
            raise ValueError(
                "V9d enforces forward chords by construction; orientation weight must be 0."
            )
        super().__init__(codec, chord_orientation_weight=0.0, **kwargs)
        self.geometry = V9DGeometryDecoder(codec).to(self.device)

    def _additional_generator_loss(self, generated_fields, reconstructed_fields):
        return PropellerCamberThicknessGANV8._additional_generator_loss(
            self, generated_fields, reconstructed_fields
        )

    def sample(self, count, **kwargs):
        result = super().sample(count, **kwargs)
        result["trailing_edge"] = result["camber"][:, :, -1].copy()
        return result
