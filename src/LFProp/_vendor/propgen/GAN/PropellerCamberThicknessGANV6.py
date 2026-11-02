"""V6 constrained propeller GAN with unified 3D surface fairness.

V6 retains V5's regularized cubic B-spline/CST representation and replaces the
independent span and section penalties with a thin-plate-like third-derivative
energy evaluated on the decoded upper and lower surfaces.  Pure span, mixed,
and pure chord components are normalized independently against projected real
training geometry before they are combined.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np
import torch
import torch.nn.functional as F

from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV5 import (
    PropellerCamberThicknessGANV5,
    PropellerCamberThicknessV5Codec,
    _linear_resampling_matrix,
)


def _surface_fairness_grid(
    chordwise_grid: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return an LE-inclusive grid that is regular at the CST round nose.

    V5 used uniform ``x/c`` stations starting at 0.02.  Directly extending
    that grid to zero is ill-conditioned because CST thickness contains
    ``sqrt(x)``.  Differentiating instead with respect to the cosine angle
    ``u``, where ``x = (1 - cos(pi*u))/2``, makes the round leading edge
    regular: ``sqrt(x)`` is linear in ``u`` near zero.

    The trailing-edge cutoff is retained because its intentional zero-
    thickness closure is a separate geometric singularity.
    """
    point_count = len(chordwise_grid)
    trailing_cutoff = 0.98
    u_max = math.acos(1.0 - 2.0 * trailing_cutoff) / math.pi
    parameter = np.linspace(0.0, u_max, point_count, dtype=np.float32)
    chordwise = 0.5 * (1.0 - np.cos(np.pi * parameter))
    return chordwise.astype(np.float32), float(parameter[1] - parameter[0])


def _surface_derivative_energies_numpy(
    upper: np.ndarray,
    lower: np.ndarray,
    radial_grid: np.ndarray,
    chordwise_grid: np.ndarray,
    *,
    exclude_tip: bool = True,
) -> tuple[float, float, float, float]:
    """Return surface energies on an LE-inclusive cosine-angle grid."""
    fairness_grid, chord_spacing = _surface_fairness_grid(chordwise_grid)
    resampling = _linear_resampling_matrix(chordwise_grid, fairness_grid)
    surfaces = np.stack((upper, lower), axis=1)
    if exclude_tip:
        surfaces = surfaces[:, :, :-1]
    surfaces = np.einsum("nabpc,up->nabuc", surfaces, resampling, optimize=True)
    radial_spacing = float(np.mean(np.diff(radial_grid[:-1])))

    rrr = np.diff(surfaces, n=3, axis=2) / radial_spacing**3
    rrx = np.diff(np.diff(surfaces, n=2, axis=2), axis=3)
    rrx /= radial_spacing**2 * chord_spacing
    rxx = np.diff(np.diff(surfaces, axis=2), n=2, axis=3)
    rxx /= radial_spacing * chord_spacing**2
    xxx = np.diff(surfaces, n=3, axis=3) / chord_spacing**3

    def energy(values: np.ndarray) -> float:
        return max(float(np.mean(np.sum(np.square(values), axis=-1))), 1.0e-12)

    return energy(rrr), energy(rrx), energy(rxx), energy(xxx)


@dataclass(frozen=True)
class PropellerCamberThicknessV6Codec(PropellerCamberThicknessV5Codec):
    """V5 geometry codec plus real-data scales for unified surface fairness."""

    surface_rrr_scale: float = 1.0
    surface_rrx_scale: float = 1.0
    surface_rxx_scale: float = 1.0
    surface_xxx_scale: float = 1.0
    surface_parameterization_version: int = 2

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
    ) -> PropellerCamberThicknessV6Codec:
        base = PropellerCamberThicknessV5Codec.fit(
            camber,
            half_thickness,
            radial_grid,
            chordwise_grid,
            span_controls=span_controls,
            chord_controls=chord_controls,
            distribution_span_stations=distribution_span_stations,
            distribution_chord_stations=distribution_chord_stations,
            thickness_floor=thickness_floor,
            chord_smoothing=chord_smoothing,
        )
        controls = base.encode_controls(camber, half_thickness)
        decoded = base.decode_controls(controls)
        scales = _surface_derivative_energies_numpy(
            decoded["upper"],
            decoded["lower"],
            base.radial_grid,
            base.chordwise_grid,
        )
        values = {
            field.name: getattr(base, field.name)
            for field in fields(PropellerCamberThicknessV5Codec)
        }
        values["representation_version"] = 4
        return cls(
            **values,
            **dict(
                zip(
                    (
                        "surface_rrr_scale",
                        "surface_rrx_scale",
                        "surface_rxx_scale",
                        "surface_xxx_scale",
                    ),
                    scales,
                    strict=True,
                )
            ),
        )

    def state_dict(self) -> dict[str, object]:
        state = super().state_dict()
        for name in (
            "surface_rrr_scale",
            "surface_rrx_scale",
            "surface_rxx_scale",
            "surface_xxx_scale",
            "surface_parameterization_version",
        ):
            state[name] = torch.as_tensor(getattr(self, name))
        return state

    @classmethod
    def from_state_dict(
        cls, state: dict[str, object]
    ) -> PropellerCamberThicknessV6Codec:
        base = PropellerCamberThicknessV5Codec.from_state_dict(state)
        values = {
            field.name: getattr(base, field.name)
            for field in fields(PropellerCamberThicknessV5Codec)
        }
        scales = {
            name: float(state[name])
            for name in (
                "surface_rrr_scale",
                "surface_rrx_scale",
                "surface_rxx_scale",
                "surface_xxx_scale",
            )
        }
        return cls(
            **values,
            **scales,
            surface_parameterization_version=int(
                state.get("surface_parameterization_version", 1)
            ),
        )


class PropellerCamberThicknessGANV6(PropellerCamberThicknessGANV5):
    """Bidirectional constrained GAN with unified decoded-surface fairness."""

    model_type = "ctb_v6"
    version = 6
    generator_metric_fields = (
        "encoder_decoder",
        "adversarial",
        "reconstruction",
        "control_reconstruction",
        "field_reconstruction",
        "latent_cycle",
        "distribution",
        "surface_smoothness_normalized",
        "surface_rrr_normalized",
        "surface_rrx_normalized",
        "surface_rxx_normalized",
        "surface_xxx_normalized",
    )

    def __init__(
        self,
        codec: PropellerCamberThicknessV6Codec,
        *,
        surface_smoothness_weight: float = 0.1,
        **kwargs,
    ):
        super().__init__(
            codec,
            **kwargs,
        )
        self.surface_smoothness_weight = float(surface_smoothness_weight)
        self._surface_scales = torch.as_tensor(
            (
                codec.surface_rrr_scale,
                codec.surface_rrx_scale,
                codec.surface_rxx_scale,
                codec.surface_xxx_scale,
            ),
            dtype=torch.float32,
            device=self.device,
        )
        self._surface_radial_spacing = float(np.mean(np.diff(codec.radial_grid[:-1])))
        self._exclude_tip_from_fairness = True
        if codec.surface_parameterization_version >= 2:
            fairness_grid, fairness_spacing = _surface_fairness_grid(
                codec.chordwise_grid
            )
            self._curvature_resampling = torch.as_tensor(
                _linear_resampling_matrix(codec.chordwise_grid, fairness_grid),
                dtype=torch.float32,
                device=self.device,
            )
            self._curvature_spacing = fairness_spacing

    def normalized_surface_fairness(
        self, fields: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return combined and directional normalized 3D fairness energies."""
        raw = fields * self.geometry.field_std + self.geometry.field_mean
        camber = raw[:, :3].permute(0, 2, 3, 1)
        chord_vector = camber[:, :, -1] - camber[:, :, 0]
        chord = torch.linalg.vector_norm(chord_vector[..., (0, 2)], dim=-1)
        chord = chord.clamp_min(1.0e-7)
        normal = torch.zeros_like(camber)
        normal[..., 0] = -chord_vector[..., 2, None] / chord[..., None]
        normal[..., 2] = chord_vector[..., 0, None] / chord[..., None]
        thickness = (
            chord[:, :, None]
            * self.geometry.class_function[None, None]
            * torch.exp(raw[:, 3].clamp(-20.0, 8.0))
        )
        surfaces = torch.stack(
            (
                camber + thickness[..., None] * normal,
                camber - thickness[..., None] * normal,
            ),
            dim=1,
        )
        if self._exclude_tip_from_fairness:
            surfaces = surfaces[:, :, :-1]
        surfaces = torch.einsum("nabpc,up->nabuc", surfaces, self._curvature_resampling)
        dr = self._surface_radial_spacing
        dx = self._curvature_spacing
        derivatives = (
            torch.diff(surfaces, n=3, dim=2) / dr**3,
            torch.diff(torch.diff(surfaces, n=2, dim=2), dim=3) / (dr**2 * dx),
            torch.diff(torch.diff(surfaces, dim=2), n=2, dim=3) / (dr * dx**2),
            torch.diff(surfaces, n=3, dim=3) / dx**3,
        )
        normalized = tuple(
            derivative.square().sum(dim=-1).mean() / scale
            for derivative, scale in zip(derivatives, self._surface_scales, strict=True)
        )
        rrr, rrx, rxx, xxx = normalized
        combined = (rrr + 3.0 * rrx + 3.0 * rxx + xxx) / 8.0
        return combined, rrr, rrx, rxx, xxx

    def _additional_generator_loss(
        self, generated_fields: torch.Tensor, reconstructed_fields: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Return an optional subclass-specific differentiable loss and metrics."""
        del reconstructed_fields
        return generated_fields.new_zeros(()), {}

    def train_encoder_decoder_step(
        self, real_controls: torch.Tensor
    ) -> dict[str, float]:
        real_controls = real_controls.to(self.device)
        self.encoder_decoder_optimizer.zero_grad(set_to_none=True)
        for parameter in self.critic.parameters():
            parameter.requires_grad_(False)

        real_decoded = self.geometry(real_controls)
        real_fields = real_decoded["fields"]
        encoded = self.encoder(real_fields)
        reconstructed_controls = self.decoder(encoded)
        reconstructed = self.geometry(reconstructed_controls)
        prior = self.sample_latent(len(real_controls))
        fake_fields, _generated = self.generated_fields(prior)
        cycled = self.encoder(fake_fields)

        real_score = self.critic(real_fields, encoded)
        fake_score = self.critic(fake_fields, prior)
        adversarial = real_score.mean() - fake_score.mean()
        control_reconstruction = F.smooth_l1_loss(
            reconstructed_controls, real_controls, beta=0.25
        )
        field_reconstruction = F.smooth_l1_loss(
            reconstructed["fields"], real_fields, beta=0.1
        )
        reconstruction = (
            control_reconstruction
            + self.field_reconstruction_weight * field_reconstruction
        )
        latent_cycle = F.smooth_l1_loss(cycled, prior, beta=0.25)
        distribution = self._distribution_loss(real_fields, fake_fields)
        generated_fairness = self.normalized_surface_fairness(fake_fields)
        reconstructed_fairness = self.normalized_surface_fairness(
            reconstructed["fields"]
        )
        fairness = tuple(
            0.5 * (generated + reconstructed)
            for generated, reconstructed in zip(
                generated_fairness, reconstructed_fairness, strict=True
            )
        )
        surface, rrr, rrx, rxx, xxx = fairness
        additional_loss, additional_metrics = self._additional_generator_loss(
            fake_fields, reconstructed["fields"]
        )
        loss = (
            adversarial
            + self.reconstruction_weight * reconstruction
            + self.latent_cycle_weight * latent_cycle
            + self.distribution_weight * distribution
            + self.surface_smoothness_weight * surface
            + additional_loss
        )
        loss.backward()
        self.encoder_decoder_optimizer.step()
        self._update_ema()
        for parameter in self.critic.parameters():
            parameter.requires_grad_(True)
        metrics = {
            "encoder_decoder": float(loss.detach()),
            "adversarial": float(adversarial.detach()),
            "reconstruction": float(reconstruction.detach()),
            "control_reconstruction": float(control_reconstruction.detach()),
            "field_reconstruction": float(field_reconstruction.detach()),
            "latent_cycle": float(latent_cycle.detach()),
            "distribution": float(distribution.detach()),
            "surface_smoothness_normalized": float(surface.detach()),
            "surface_rrr_normalized": float(rrr.detach()),
            "surface_rrx_normalized": float(rrx.detach()),
            "surface_rxx_normalized": float(rxx.detach()),
            "surface_xxx_normalized": float(xxx.detach()),
        }
        metrics.update(additional_metrics)
        return metrics

    def _progress_smoothness(self, metrics: dict[str, float]) -> str:
        return (
            f"Surface={metrics['surface_smoothness_normalized']:.3f} "
            f"RRR={metrics['surface_rrr_normalized']:.3f} "
            f"RRX={metrics['surface_rrx_normalized']:.3f} "
            f"RXX={metrics['surface_rxx_normalized']:.3f} "
            f"XXX={metrics['surface_xxx_normalized']:.3f}"
        )

    def _checkpoint_config(self) -> dict[str, object]:
        config = super()._checkpoint_config()
        config["surface_smoothness_weight"] = self.surface_smoothness_weight
        return config
