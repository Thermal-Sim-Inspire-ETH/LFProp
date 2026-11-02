"""V8 camber/thickness GAN with an undiluted outer-tip distribution loss."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace

import numpy as np
import torch
import torch.nn.functional as F

from LFProp._vendor.propgen.GAN.edge_oscillation import (
    EDGE_END_FRACTION,
    EDGE_EVALUATION_POINTS,
    EDGE_START_FRACTION,
    EDGE_THRESHOLD_QUANTILE,
    EDGE_TREND_CONTROLS,
    edge_oscillation_operators,
    fit_edge_oscillation_reference,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV7 import (
    PropellerCamberThicknessGANV7,
    PropellerCamberThicknessV7Codec,
)


def _tip_span_indices(radial_grid: np.ndarray, fraction: float) -> np.ndarray:
    """Return every consecutive station in the outer ``fraction`` of span."""
    radial = np.asarray(radial_grid, dtype=np.float64)
    if radial.ndim != 1 or len(radial) < 2 or np.any(np.diff(radial) <= 0.0):
        raise ValueError("radial_grid must be a strictly increasing 1-D array.")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("tip_span_fraction must lie in (0, 1].")
    cutoff = radial[-1] - fraction * (radial[-1] - radial[0])
    indices = np.flatnonzero(radial >= cutoff).astype(np.int64)
    if len(indices) < 2:
        raise ValueError(
            "The requested outer-tip fraction contains fewer than two stations; "
            "increase the spanwise dataset resolution or tip concentration."
        )
    return indices


def _tip_feature_values_numpy(
    decoded: dict[str, np.ndarray],
    tip_indices: np.ndarray,
    chord_indices: np.ndarray,
    radial_grid: np.ndarray,
) -> np.ndarray:
    """Build dense surface and planform descriptors for the physical tip region."""
    encoded = np.asarray(decoded["fields"], dtype=np.float32)
    tip_surface = np.take(encoded[:, (0, 2, 3)], tip_indices, axis=2)
    tip_surface = np.take(tip_surface, chord_indices, axis=3).reshape(len(encoded), -1)

    camber = np.asarray(decoded["camber"], dtype=np.float32)
    leading = np.take(camber[:, :, 0][:, :, (0, 2)], tip_indices, axis=1)
    trailing = np.take(camber[:, :, -1][:, :, (0, 2)], tip_indices, axis=1)
    chord = np.take(np.asarray(decoded["chord"]), tip_indices, axis=1)
    log_chord = np.log(np.maximum(chord, 1.0e-7))
    log_taper = np.diff(log_chord, axis=1)

    tip_radial = np.asarray(radial_grid, dtype=np.float32)[tip_indices]
    radial_spacing = np.diff(tip_radial)[None, :, None]
    leading_slope = np.diff(leading, axis=1) / radial_spacing
    trailing_slope = np.diff(trailing, axis=1) / radial_spacing
    return np.concatenate(
        (
            tip_surface,
            log_chord,
            log_taper,
            leading_slope.reshape(len(encoded), -1),
            trailing_slope.reshape(len(encoded), -1),
        ),
        axis=1,
    ).astype(np.float32)


@dataclass(frozen=True)
class PropellerCamberThicknessV8Codec(PropellerCamberThicknessV7Codec):
    """V7 geometry plus standardized dense features for the outer blade tip."""

    tip_span_fraction: float = 0.05
    tip_distribution_indices: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64)
    )
    tip_distribution_mean: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float32)
    )
    tip_distribution_std: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float32)
    )
    tip_distribution_version: int = 1
    edge_center_scale: float = 1.0
    edge_chord_scale: float = 1.0
    edge_oscillation_threshold: float = float("inf")
    edge_start_fraction: float = EDGE_START_FRACTION
    edge_end_fraction: float = EDGE_END_FRACTION
    edge_evaluation_points: int = EDGE_EVALUATION_POINTS
    edge_trend_controls: int = EDGE_TREND_CONTROLS
    edge_threshold_quantile: float = EDGE_THRESHOLD_QUANTILE
    edge_oscillation_version: int = 1

    @classmethod
    def fit(
        cls,
        camber: np.ndarray,
        half_thickness: np.ndarray,
        radial_grid: np.ndarray,
        chordwise_grid: np.ndarray,
        *,
        span_controls: int = 24,
        chord_controls: int = 16,
        distribution_span_stations: int = 20,
        distribution_chord_stations: int = 16,
        thickness_floor: float = 1.0e-7,
        chord_smoothing: float = 1.0,
        tip_concentration: float = 2.5,
        tip_span_fraction: float = 0.05,
    ) -> PropellerCamberThicknessV8Codec:
        base = PropellerCamberThicknessV7Codec.fit(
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
            tip_concentration=tip_concentration,
        )
        controls = base.encode_controls(camber, half_thickness)
        decoded = base.decode_controls(controls)
        tip_indices = _tip_span_indices(base.radial_grid, tip_span_fraction)
        tip_features = _tip_feature_values_numpy(
            decoded,
            tip_indices,
            base.distribution_chord_indices,
            base.radial_grid,
        )
        tip_mean = tip_features.mean(axis=0)
        tip_std = np.maximum(tip_features.std(axis=0), 1.0e-5)
        edge_reference = fit_edge_oscillation_reference(
            decoded["leading_edge"],
            decoded["trailing_edge"],
            base.radial_grid,
        )
        values = {
            item.name: getattr(base, item.name)
            for item in fields(PropellerCamberThicknessV7Codec)
        }
        values["representation_version"] = 7
        return cls(
            **values,
            tip_span_fraction=float(tip_span_fraction),
            tip_distribution_indices=tip_indices,
            tip_distribution_mean=tip_mean.astype(np.float32),
            tip_distribution_std=tip_std.astype(np.float32),
            tip_distribution_version=1,
            edge_center_scale=float(edge_reference["center_scale"]),
            edge_chord_scale=float(edge_reference["chord_scale"]),
            edge_oscillation_threshold=float(edge_reference["threshold"]),
        )

    def state_dict(self) -> dict[str, object]:
        state = super().state_dict()
        for name in (
            "tip_span_fraction",
            "tip_distribution_indices",
            "tip_distribution_mean",
            "tip_distribution_std",
            "tip_distribution_version",
            "edge_center_scale",
            "edge_chord_scale",
            "edge_oscillation_threshold",
            "edge_start_fraction",
            "edge_end_fraction",
            "edge_evaluation_points",
            "edge_trend_controls",
            "edge_threshold_quantile",
            "edge_oscillation_version",
        ):
            state[name] = torch.as_tensor(getattr(self, name))
        return state

    @classmethod
    def from_state_dict(
        cls, state: dict[str, object]
    ) -> PropellerCamberThicknessV8Codec:
        base = PropellerCamberThicknessV7Codec.from_state_dict(state)
        values = {
            item.name: getattr(base, item.name)
            for item in fields(PropellerCamberThicknessV7Codec)
        }
        return cls(
            **values,
            tip_span_fraction=float(state["tip_span_fraction"]),
            tip_distribution_indices=torch.as_tensor(state["tip_distribution_indices"])
            .cpu()
            .numpy()
            .astype(np.int64),
            tip_distribution_mean=torch.as_tensor(state["tip_distribution_mean"])
            .cpu()
            .numpy()
            .astype(np.float32),
            tip_distribution_std=torch.as_tensor(state["tip_distribution_std"])
            .cpu()
            .numpy()
            .astype(np.float32),
            tip_distribution_version=int(state["tip_distribution_version"]),
            edge_center_scale=float(state.get("edge_center_scale", 1.0)),
            edge_chord_scale=float(state.get("edge_chord_scale", 1.0)),
            edge_oscillation_threshold=float(
                state.get("edge_oscillation_threshold", float("inf"))
            ),
            edge_start_fraction=float(
                state.get("edge_start_fraction", EDGE_START_FRACTION)
            ),
            edge_end_fraction=float(state.get("edge_end_fraction", EDGE_END_FRACTION)),
            edge_evaluation_points=int(
                state.get("edge_evaluation_points", EDGE_EVALUATION_POINTS)
            ),
            edge_trend_controls=int(
                state.get("edge_trend_controls", EDGE_TREND_CONTROLS)
            ),
            edge_threshold_quantile=float(
                state.get("edge_threshold_quantile", EDGE_THRESHOLD_QUANTILE)
            ),
            edge_oscillation_version=int(state.get("edge_oscillation_version", 0)),
        )


class PropellerCamberThicknessGANV8(PropellerCamberThicknessGANV7):
    """V7 geometry with equal global and dense outer-5%-tip distribution loss."""

    model_type = "ctb_v8"
    version = 8
    generator_metric_fields = (
        "encoder_decoder",
        "adversarial",
        "reconstruction",
        "control_reconstruction",
        "field_reconstruction",
        "latent_cycle",
        "distribution",
        "global_distribution",
        "tip_distribution",
        "tip_surface_distribution",
        "tip_chord_distribution",
        "tip_taper_distribution",
        "tip_slope_distribution",
        "surface_smoothness_normalized",
        "surface_rrr_normalized",
        "surface_rrx_normalized",
        "surface_rxx_normalized",
        "surface_xxx_normalized",
        "edge_smoothness_normalized",
        "edge_center_normalized",
        "edge_chord_normalized",
        "edge_oscillation_rate",
    )

    def __init__(
        self,
        codec: PropellerCamberThicknessV8Codec,
        *,
        tip_distribution_share: float = 0.5,
        edge_smoothness_weight: float = 0.1,
        **kwargs,
    ):
        if not 0.0 <= tip_distribution_share <= 1.0:
            raise ValueError("tip_distribution_share must lie in [0, 1].")
        if edge_smoothness_weight < 0.0:
            raise ValueError("edge_smoothness_weight must be non-negative.")
        super().__init__(codec, **kwargs)
        self.tip_distribution_share = float(tip_distribution_share)
        self.edge_smoothness_weight = float(edge_smoothness_weight)
        edge_resampling, edge_highpass = edge_oscillation_operators(
            codec.radial_grid,
            start_fraction=codec.edge_start_fraction,
            end_fraction=codec.edge_end_fraction,
            evaluation_points=codec.edge_evaluation_points,
            trend_controls=codec.edge_trend_controls,
        )
        self._edge_resampling = torch.as_tensor(
            edge_resampling, dtype=torch.float32, device=self.device
        )
        self._edge_highpass = torch.as_tensor(
            edge_highpass, dtype=torch.float32, device=self.device
        )
        self._edge_scales = torch.as_tensor(
            (codec.edge_center_scale, codec.edge_chord_scale),
            dtype=torch.float32,
            device=self.device,
        )
        self._edge_oscillation_threshold = float(codec.edge_oscillation_threshold)
        self._tip_distribution_indices = torch.as_tensor(
            codec.tip_distribution_indices, dtype=torch.long, device=self.device
        )
        self._tip_field_channels = torch.as_tensor(
            (0, 2, 3), dtype=torch.long, device=self.device
        )
        self._tip_distribution_mean = torch.as_tensor(
            codec.tip_distribution_mean, dtype=torch.float32, device=self.device
        )
        self._tip_distribution_std = torch.as_tensor(
            codec.tip_distribution_std, dtype=torch.float32, device=self.device
        )
        tip_radial = np.asarray(codec.radial_grid)[codec.tip_distribution_indices]
        self._tip_radial_spacing = torch.as_tensor(
            np.diff(tip_radial), dtype=torch.float32, device=self.device
        )
        tip_station_count = len(codec.tip_distribution_indices)
        tip_chord_count = len(codec.distribution_chord_indices)
        self._tip_surface_feature_count = 3 * tip_station_count * tip_chord_count
        self._tip_chord_feature_count = tip_station_count
        self._tip_taper_feature_count = tip_station_count - 1
        projection_generator = torch.Generator(device="cpu").manual_seed(20_261_014)
        projections = torch.randn(
            self._tip_surface_feature_count,
            self.distribution_projection_count,
            generator=projection_generator,
        )
        projections /= projections.norm(dim=0, keepdim=True).clamp_min(1.0e-8)
        self._tip_distribution_projections = projections.to(self.device)
        self._last_global_distribution = torch.tensor(float("nan"))
        self._last_tip_distribution = torch.tensor(float("nan"))
        self._last_tip_components = (torch.tensor(float("nan")),) * 4

    def normalized_edge_fairness(
        self, fields: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return normalized center/chord high-frequency edge energies."""
        raw = fields * self.geometry.field_std + self.geometry.field_mean
        camber = raw[:, :3].permute(0, 2, 3, 1)
        leading = camber[:, :, 0][..., (0, 2)]
        trailing = camber[:, :, -1][..., (0, 2)]
        center = 0.5 * (leading + trailing)
        chord_vector = trailing - leading

        def normalized_energy(
            values: torch.Tensor, scale: torch.Tensor
        ) -> torch.Tensor:
            uniform = torch.einsum("us,nsc->nuc", self._edge_resampling, values)
            residual = torch.einsum("vu,nuc->nvc", self._edge_highpass, uniform)
            return residual.square().sum(dim=-1).mean(dim=-1) / scale

        center_normalized = normalized_energy(center, self._edge_scales[0])
        chord_normalized = normalized_energy(chord_vector, self._edge_scales[1])
        score = torch.sqrt(torch.maximum(center_normalized, chord_normalized))
        base = 0.5 * (center_normalized + chord_normalized)
        threshold = self._edge_oscillation_threshold
        hinge = torch.zeros_like(score)
        if np.isfinite(threshold):
            hinge = torch.relu(score - threshold).square()
        combined = (base + hinge).mean()
        rate = (
            (score > threshold).float().mean()
            if np.isfinite(threshold)
            else score.new_zeros(())
        )
        return combined, center_normalized.mean(), chord_normalized.mean(), rate

    def calibrate_edge_oscillation(
        self, normalized_controls: np.ndarray, *, chunk_size: int = 256
    ) -> None:
        """Calibrate an old checkpoint against its projected training controls."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        leading: list[np.ndarray] = []
        trailing: list[np.ndarray] = []
        for start in range(0, len(normalized_controls), chunk_size):
            decoded = self.codec.decode_controls(
                normalized_controls[start : start + chunk_size]
            )
            leading.append(decoded["leading_edge"])
            trailing.append(decoded["trailing_edge"])
        reference = fit_edge_oscillation_reference(
            np.concatenate(leading),
            np.concatenate(trailing),
            self.codec.radial_grid,
            start_fraction=self.codec.edge_start_fraction,
            end_fraction=self.codec.edge_end_fraction,
            evaluation_points=self.codec.edge_evaluation_points,
            trend_controls=self.codec.edge_trend_controls,
            threshold_quantile=self.codec.edge_threshold_quantile,
        )
        self.codec = replace(
            self.codec,
            edge_center_scale=float(reference["center_scale"]),
            edge_chord_scale=float(reference["chord_scale"]),
            edge_oscillation_threshold=float(reference["threshold"]),
            edge_oscillation_version=1,
        )
        self._edge_scales = torch.as_tensor(
            (self.codec.edge_center_scale, self.codec.edge_chord_scale),
            dtype=torch.float32,
            device=self.device,
        )
        self._edge_oscillation_threshold = self.codec.edge_oscillation_threshold

    def _additional_generator_loss(
        self, generated_fields: torch.Tensor, reconstructed_fields: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        generated = self.normalized_edge_fairness(generated_fields)
        reconstructed = self.normalized_edge_fairness(reconstructed_fields)
        combined = 0.5 * (generated[0] + reconstructed[0])
        metrics = {
            "edge_smoothness_normalized": float(combined.detach()),
            "edge_center_normalized": float(
                (0.5 * (generated[1] + reconstructed[1])).detach()
            ),
            "edge_chord_normalized": float(
                (0.5 * (generated[2] + reconstructed[2])).detach()
            ),
            "edge_oscillation_rate": float(generated[3].detach()),
        }
        return self.edge_smoothness_weight * combined, metrics

    def _tip_features(self, fields: torch.Tensor) -> torch.Tensor:
        tip_surface = fields.index_select(1, self._tip_field_channels)
        tip_surface = tip_surface.index_select(2, self._tip_distribution_indices)
        tip_surface = tip_surface.index_select(3, self._distribution_chord_indices)
        tip_surface = tip_surface.flatten(1)

        raw = fields * self.geometry.field_std + self.geometry.field_mean
        camber = raw[:, :3].permute(0, 2, 3, 1)
        leading = camber[:, :, 0].index_select(1, self._tip_distribution_indices)
        trailing = camber[:, :, -1].index_select(1, self._tip_distribution_indices)
        leading = leading[..., (0, 2)]
        trailing = trailing[..., (0, 2)]
        chord = torch.linalg.vector_norm(trailing - leading, dim=-1).clamp_min(1.0e-7)
        log_chord = torch.log(chord)
        log_taper = torch.diff(log_chord, dim=1)
        spacing = self._tip_radial_spacing[None, :, None]
        leading_slope = torch.diff(leading, dim=1) / spacing
        trailing_slope = torch.diff(trailing, dim=1) / spacing
        values = torch.cat(
            (
                tip_surface,
                log_chord,
                log_taper,
                leading_slope.flatten(1),
                trailing_slope.flatten(1),
            ),
            dim=1,
        )
        return (values - self._tip_distribution_mean) / self._tip_distribution_std

    def _distribution_loss(
        self, real_fields: torch.Tensor, fake_fields: torch.Tensor
    ) -> torch.Tensor:
        global_loss = super()._distribution_loss(real_fields, fake_fields)
        real_tip = self._tip_features(real_fields).detach()
        fake_tip = self._tip_features(fake_fields)

        surface_end = self._tip_surface_feature_count
        chord_end = surface_end + self._tip_chord_feature_count
        taper_end = chord_end + self._tip_taper_feature_count
        real_surface, fake_surface = (
            real_tip[:, :surface_end],
            fake_tip[:, :surface_end],
        )
        real_projection = (
            (real_surface @ self._tip_distribution_projections).sort(dim=0).values
        )
        fake_projection = (
            (fake_surface @ self._tip_distribution_projections).sort(dim=0).values
        )
        surface_loss = F.smooth_l1_loss(fake_projection, real_projection, beta=0.1)

        def sorted_feature_loss(start: int, end: int | None) -> torch.Tensor:
            real_values = real_tip[:, start:end].sort(dim=0).values
            fake_values = fake_tip[:, start:end].sort(dim=0).values
            return F.smooth_l1_loss(fake_values, real_values, beta=0.1)

        chord_loss = sorted_feature_loss(surface_end, chord_end)
        taper_loss = sorted_feature_loss(chord_end, taper_end)
        slope_loss = sorted_feature_loss(taper_end, None)
        tip_loss = 0.25 * (surface_loss + chord_loss + taper_loss + slope_loss)
        self._last_global_distribution = global_loss.detach()
        self._last_tip_distribution = tip_loss.detach()
        self._last_tip_components = tuple(
            component.detach()
            for component in (surface_loss, chord_loss, taper_loss, slope_loss)
        )
        return (
            1.0 - self.tip_distribution_share
        ) * global_loss + self.tip_distribution_share * tip_loss

    def train_encoder_decoder_step(
        self, real_controls: torch.Tensor
    ) -> dict[str, float]:
        metrics = super().train_encoder_decoder_step(real_controls)
        metrics["global_distribution"] = float(self._last_global_distribution)
        metrics["tip_distribution"] = float(self._last_tip_distribution)
        (
            tip_surface,
            tip_chord,
            tip_taper,
            tip_slope,
        ) = self._last_tip_components
        metrics["tip_surface_distribution"] = float(tip_surface)
        metrics["tip_chord_distribution"] = float(tip_chord)
        metrics["tip_taper_distribution"] = float(tip_taper)
        metrics["tip_slope_distribution"] = float(tip_slope)
        return metrics

    def _checkpoint_config(self) -> dict[str, object]:
        config = super()._checkpoint_config()
        config["tip_distribution_share"] = self.tip_distribution_share
        config["edge_smoothness_weight"] = self.edge_smoothness_weight
        return config
