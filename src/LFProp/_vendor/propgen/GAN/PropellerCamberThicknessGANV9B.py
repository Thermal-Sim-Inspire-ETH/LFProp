"""Root-frame-invariant V9 NURBS camber/thickness GAN."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch

from LFProp._vendor.propgen.GAN.coordinate_frames import checkpoint_uses_legacy_frame
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV8 import (
    PropellerCamberThicknessGANV8,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV8B import (
    AnchoredGeometryDecoder,
    _decode_anchored_numpy_controls,
    _extract_anchored_geometry_controls,
    _refit_anchored_values,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV9 import (
    PropellerCamberThicknessV9Codec,
)


@dataclass(frozen=True)
class PropellerCamberThicknessV9BCodec(PropellerCamberThicknessV9Codec):
    """V9 NURBS codec with a fixed root position and zero root twist."""

    root_anchor_chord_fraction: float = 0.5
    root_anchor_version: int = 3

    @classmethod
    def fit(cls, *args, **kwargs) -> PropellerCamberThicknessV9BCodec:
        base = PropellerCamberThicknessV9Codec.fit(*args, **kwargs)
        camber = args[0] if args else kwargs["camber"]
        half_thickness = args[1] if len(args) > 1 else kwargs["half_thickness"]
        anchored = _extract_anchored_geometry_controls(base, camber, half_thickness)
        values = _refit_anchored_values(base, anchored, 93)
        for item in fields(PropellerCamberThicknessV9Codec):
            if item.name not in values:
                values[item.name] = getattr(base, item.name)
        return cls(
            **values,
            root_anchor_chord_fraction=0.5,
            root_anchor_version=3,
        )

    def encode_controls(
        self, camber: np.ndarray, half_thickness: np.ndarray
    ) -> np.ndarray:
        anchored = _extract_anchored_geometry_controls(self, camber, half_thickness)
        return ((anchored - self.control_mean) / self.control_std).astype(np.float32)

    def decode_physical_controls(
        self,
        controls: np.ndarray,
        span_basis: np.ndarray,
        chord_basis: np.ndarray,
        radial_grid: np.ndarray,
        chordwise_grid: np.ndarray,
    ) -> dict[str, np.ndarray]:
        return _decode_anchored_numpy_controls(
            controls, span_basis, chord_basis, radial_grid, chordwise_grid
        )

    def state_dict(self) -> dict[str, object]:
        state = super().state_dict()
        state["root_anchor_chord_fraction"] = torch.as_tensor(
            self.root_anchor_chord_fraction
        )
        state["root_anchor_version"] = torch.as_tensor(self.root_anchor_version)
        return state

    @classmethod
    def from_state_dict(
        cls, state: dict[str, object]
    ) -> PropellerCamberThicknessV9BCodec:
        anchor_version = int(state.get("root_anchor_version", 0))
        if anchor_version != 3:
            raise ValueError(
                "Checkpoint uses an obsolete V9b root frame; translation and "
                "root-twist invariance require retraining."
            )
        base = PropellerCamberThicknessV9Codec.from_state_dict(state)
        values = {
            item.name: getattr(base, item.name)
            for item in fields(PropellerCamberThicknessV9Codec)
        }
        return cls(
            **values,
            root_anchor_chord_fraction=float(state["root_anchor_chord_fraction"]),
            root_anchor_version=anchor_version,
        )


class PropellerCamberThicknessGANV9B(PropellerCamberThicknessGANV8):
    """V9 objective invariant to translation and rotation about the Y axis."""

    model_type = "ctb_v9b"
    version = 93
    codec_class = PropellerCamberThicknessV9BCodec
    generator_metric_fields = (
        *PropellerCamberThicknessGANV8.generator_metric_fields,
        "chord_orientation",
        "chord_reversal_rate",
    )

    def __init__(
        self,
        codec: PropellerCamberThicknessV9BCodec,
        *,
        chord_orientation_weight: float = 1000.0,
        **kwargs,
    ):
        if not np.isfinite(chord_orientation_weight) or chord_orientation_weight < 0:
            raise ValueError(
                "chord_orientation_weight must be finite and non-negative."
            )
        super().__init__(codec, **kwargs)
        self.chord_orientation_weight = float(chord_orientation_weight)
        self.geometry = AnchoredGeometryDecoder(codec).to(self.device)

    @staticmethod
    def chord_orientation_penalty(chord: torch.Tensor) -> torch.Tensor:
        """Worst squared negative +X cosine per blade, including the terminal tip.

        No penalty at angles <= 90 degrees. Taking the worst span station avoids
        diluting a narrow tip reversal across all the inboard stations.
        A zero-length chord contributes zero, allowing point closure.
        """
        cosine = chord[..., 0] / torch.linalg.vector_norm(chord, dim=-1).clamp_min(
            1e-12
        )
        return torch.relu(-cosine).square().amax(dim=1).mean()

    def _additional_generator_loss(self, generated_fields, reconstructed_fields):
        loss, metrics = super()._additional_generator_loss(
            generated_fields, reconstructed_fields
        )

        def chords(fields):
            raw = fields * self.geometry.field_std + self.geometry.field_mean
            camber = raw[:, :3].permute(0, 2, 3, 1)
            return camber[:, :, -1] - camber[:, :, 0]

        generated = chords(generated_fields)
        reconstructed = chords(reconstructed_fields)
        orientation = 0.5 * (
            self.chord_orientation_penalty(generated)
            + self.chord_orientation_penalty(reconstructed)
        )
        metrics["chord_orientation"] = float(orientation.detach())
        metrics["chord_reversal_rate"] = float(
            (generated[..., 0] < 0).any(dim=1).float().mean().detach()
        )
        return loss + self.chord_orientation_weight * orientation, metrics

    def _checkpoint_config(self):
        config = super()._checkpoint_config()
        config["chord_orientation_weight"] = self.chord_orientation_weight
        return config

    @classmethod
    def load_checkpoint(cls, path: str | Path, *, device="cpu"):
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        if checkpoint.get("model_type") != cls.model_type:
            raise ValueError(f"Checkpoint is not a {cls.__name__} checkpoint.")
        names = (
            "latent_dim",
            "learning_rate",
            "gradient_penalty_weight",
            "reconstruction_weight",
            "field_reconstruction_weight",
            "latent_cycle_weight",
            "distribution_weight",
            "surface_smoothness_weight",
            "distribution_projections",
            "critic_steps",
            "ema_decay",
            "tip_distribution_share",
            "edge_smoothness_weight",
            "chord_orientation_weight",
        )
        config = checkpoint["config"]
        model = cls(
            cls.codec_class.from_state_dict(checkpoint["codec"]),
            device=device,
            **{
                name: config.get(name, 0.0)
                if name in {"edge_smoothness_weight", "chord_orientation_weight"}
                else config[name]
                for name in names
            },
        )
        for name in (
            "encoder",
            "decoder",
            "decoder_ema",
            "critic",
            "encoder_decoder_optimizer",
            "critic_optimizer",
        ):
            getattr(model, name).load_state_dict(checkpoint[name])
        model._legacy_mirrored_coordinates = checkpoint_uses_legacy_frame(checkpoint)
        return model, int(checkpoint.get("step", 0))
