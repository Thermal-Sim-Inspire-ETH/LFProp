"""V9 camber/thickness GAN with a fitted rational spanwise basis.

V9 keeps the V8 objective and constrained CST section construction.  It
replaces the polynomial spanwise B-spline basis by a NURBS basis whose positive
weights are fitted once to the training set and shared by the leading edge,
trailing edge, camber, and thickness fields.  Sharing the weights avoids the
scale ambiguity and large increase in generated variables that per-blade
weights would introduce.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np
import torch

from LFProp._vendor.propgen.GAN.edge_oscillation import fit_edge_oscillation_reference
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessData import (
    tip_clustered_spacing,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV5 import (
    _bspline_basis,
    _resample_blades,
    _surface_curvature_variation_numpy,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV6 import (
    _surface_derivative_energies_numpy,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV7 import (
    _decode_v7_numpy_controls,
    _extract_v7_controls,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV8 import (
    PropellerCamberThicknessV8Codec,
    _tip_feature_values_numpy,
    _tip_span_indices,
)


def _rational_basis(basis: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Convert a B-spline design matrix to its positive rational basis."""
    values = np.asarray(basis, dtype=np.float64)
    positive = np.asarray(weights, dtype=np.float64).reshape(-1)
    if values.ndim != 2 or values.shape[1] != len(positive):
        raise ValueError("The rational weights must match the basis columns.")
    if not np.all(np.isfinite(positive)) or np.any(positive <= 0.0):
        raise ValueError("NURBS weights must be finite and strictly positive.")
    numerator = values * positive[None]
    denominator = numerator.sum(axis=1, keepdims=True)
    if np.any(denominator <= 0.0):
        raise ValueError("The rational basis has a non-positive denominator.")
    return (numerator / denominator).astype(np.float32)


def _span_fit_features(
    camber: np.ndarray, half_thickness: np.ndarray, feature_stations: int = 8
) -> np.ndarray:
    """Return balanced planform and section curves used to fit NURBS weights."""
    leading = camber[:, :, 0]
    trailing = camber[:, :, -1]
    chord_vector = trailing - leading
    chord = np.linalg.norm(chord_vector[..., (0, 2)], axis=-1).clip(1.0e-7)
    normal_x = -chord_vector[..., 2] / chord
    normal_z = chord_vector[..., 0] / chord
    relative = camber - leading[:, :, None]
    normalized_camber = (
        relative[..., 0] * normal_x[:, :, None]
        + relative[..., 2] * normal_z[:, :, None]
    ) / chord[:, :, None]
    normalized_thickness = half_thickness / chord[:, :, None]
    section_indices = np.unique(
        np.rint(
            np.linspace(
                1, camber.shape[2] - 2, min(feature_stations, camber.shape[2] - 2)
            )
        ).astype(np.int64)
    )
    features = np.concatenate(
        (
            leading[..., (0, 2)],
            trailing[..., (0, 2)],
            normalized_camber[:, :, section_indices],
            np.log(np.maximum(normalized_thickness[:, :, section_indices], 1.0e-7)),
        ),
        axis=2,
    ).astype(np.float32)
    mean = features.mean(axis=(0, 1), keepdims=True)
    scale = np.maximum(features.std(axis=(0, 1), keepdims=True), 1.0e-5)
    return (features - mean) / scale


def _fit_rational_weights(
    basis: np.ndarray,
    features: np.ndarray,
    *,
    weight_log_limit: float,
    iterations: int,
    sample_limit: int,
    constrain_root: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Fit one bounded, scale-normalized NURBS weight vector to a dataset."""
    if weight_log_limit < 0.0:
        raise ValueError("rational_weight_log_limit must be non-negative.")
    if iterations < 0:
        raise ValueError("rational_fit_iterations must be non-negative.")
    if sample_limit < 1:
        raise ValueError("rational_fit_samples must be positive.")
    if len(features) > sample_limit:
        indices = np.linspace(0, len(features) - 1, sample_limit).astype(np.int64)
        features = features[indices]

    design = torch.as_tensor(basis, dtype=torch.float64)
    # Arrange all standardized feature curves as columns of one regression.
    targets = torch.as_tensor(features, dtype=torch.float64).permute(1, 0, 2)
    targets = targets.reshape(len(basis), -1)

    def projection_error(rational: torch.Tensor) -> torch.Tensor:
        if constrain_root:
            residual = targets - rational[:, :1] @ targets[:1]
            tail = torch.linalg.pinv(rational[:, 1:]) @ residual
            prediction = rational[:, :1] @ targets[:1] + rational[:, 1:] @ tail
        else:
            coefficients = torch.linalg.pinv(rational) @ targets
            prediction = rational @ coefficients
        return (prediction - targets).square().mean()

    with torch.no_grad():
        initial_error = float(projection_error(design))
    if iterations == 0 or weight_log_limit == 0.0:
        return np.ones(design.shape[1], dtype=np.float32), initial_error, initial_error

    raw = torch.zeros(design.shape[1], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam((raw,), lr=0.05)
    best_error = initial_error
    best_weights = torch.ones(design.shape[1], dtype=torch.float64)

    def bounded_log_weights() -> torch.Tensor:
        centered = torch.tanh(raw)
        centered = centered - centered.mean()
        scale = centered.abs().max().clamp_min(1.0)
        return weight_log_limit * centered / scale

    for _ in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        log_weights = bounded_log_weights()
        weights = torch.exp(log_weights)
        numerator = design * weights[None]
        rational = numerator / numerator.sum(dim=1, keepdim=True)
        error = projection_error(rational)
        smoothness = torch.diff(log_weights, n=2).square().mean()
        magnitude = log_weights.square().mean()
        loss = error + 1.0e-4 * magnitude + 1.0e-4 * smoothness
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            candidate_log_weights = bounded_log_weights()
            candidate_weights = torch.exp(candidate_log_weights)
            candidate_numerator = design * candidate_weights[None]
            candidate_basis = candidate_numerator / candidate_numerator.sum(
                dim=1, keepdim=True
            )
            candidate_error = float(projection_error(candidate_basis))
            if candidate_error < best_error:
                best_error = candidate_error
                best_weights = candidate_weights.clone()

    return (
        best_weights.cpu().numpy().astype(np.float32),
        initial_error,
        best_error,
    )


@dataclass(frozen=True)
class PropellerCamberThicknessV9Codec(PropellerCamberThicknessV8Codec):
    """V8 geometry represented by a dataset-fitted spanwise NURBS basis."""

    rational_span_weights: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float32)
    )
    rational_weight_log_limit: float = 0.35
    rational_fit_error_before: float = 0.0
    rational_fit_error_after: float = 0.0
    rational_basis_version: int = 1

    def sampling_span_basis(self, radial_grid: np.ndarray) -> np.ndarray:
        radial = np.asarray(radial_grid, dtype=np.float64)
        concentration = float(self.tip_concentration)
        if concentration == 0.0:
            parameter = radial
        else:
            parameter = (
                1.0 - np.log1p((1.0 - radial) * np.expm1(concentration)) / concentration
            )
        polynomial = _bspline_basis(np.clip(parameter, 0.0, 1.0), self.span_controls)
        return _rational_basis(polynomial, self.rational_span_weights)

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
        rational_weight_log_limit: float = 0.35,
        rational_fit_iterations: int = 150,
        rational_fit_samples: int = 512,
    ) -> PropellerCamberThicknessV9Codec:
        if rational_fit_samples < 1:
            raise ValueError("rational_fit_samples must be positive.")
        camber = np.asarray(camber, dtype=np.float32)
        half_thickness = np.asarray(half_thickness, dtype=np.float32)
        target_radial = tip_clustered_spacing(
            camber.shape[1], concentration=tip_concentration, dtype=np.float32
        )
        fit_indices = np.linspace(
            0, len(camber) - 1, min(len(camber), rational_fit_samples)
        ).astype(np.int64)
        fit_radial = np.asarray(radial_grid)
        if fit_radial.ndim == 2:
            fit_radial = fit_radial[fit_indices]
        fit_camber, fit_thickness, _ = _resample_blades(
            camber[fit_indices],
            half_thickness[fit_indices],
            fit_radial,
            target_radial_grid=target_radial,
        )
        parameter = np.linspace(0.0, 1.0, len(target_radial), dtype=np.float32)
        polynomial_basis = _bspline_basis(parameter, span_controls)
        weights, error_before, error_after = _fit_rational_weights(
            polynomial_basis,
            _span_fit_features(fit_camber, fit_thickness),
            weight_log_limit=rational_weight_log_limit,
            iterations=rational_fit_iterations,
            sample_limit=rational_fit_samples,
        )
        del fit_camber, fit_thickness

        camber, thickness, radial = _resample_blades(
            camber,
            half_thickness,
            radial_grid,
            target_radial_grid=target_radial,
        )
        chordwise = np.asarray(chordwise_grid, dtype=np.float32)
        span_basis = _rational_basis(polynomial_basis, weights)
        chord_basis = _bspline_basis(chordwise, chord_controls)
        controls = _extract_v7_controls(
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
        projected = _decode_v7_numpy_controls(
            controls, span_basis, chord_basis, radial, chordwise
        )
        raw_fields = projected["raw_fields"]
        field_mean = raw_fields.mean(axis=(0, 2, 3), keepdims=True)
        field_std = np.maximum(raw_fields.std(axis=(0, 2, 3), keepdims=True), 1.0e-6)
        encoded_fields = (raw_fields - field_mean) / field_std
        span_energy = float(np.mean(np.diff(encoded_fields, n=3, axis=2) ** 2))
        normalized_thickness = (
            projected["half_thickness"] / projected["chord"][..., None]
        )
        chord_energy = _surface_curvature_variation_numpy(
            projected["normalized_camber"], normalized_thickness, chordwise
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
        coarse = encoded_fields[:, :, span_indices][:, :, :, chord_indices].reshape(
            len(encoded_fields), -1
        )
        distribution_mean = coarse.mean(axis=0)
        distribution_std = np.maximum(coarse.std(axis=0), 1.0e-5)
        upper = (
            projected["camber"]
            + projected["half_thickness"][..., None] * projected["surface_normal"]
        )
        lower = (
            projected["camber"]
            - projected["half_thickness"][..., None] * projected["surface_normal"]
        )
        scales = _surface_derivative_energies_numpy(
            upper, lower, parameter, chordwise, exclude_tip=False
        )
        decoded_for_tip = dict(projected)
        decoded_for_tip["fields"] = encoded_fields.astype(np.float32)
        tip_indices = _tip_span_indices(radial, tip_span_fraction)
        tip_features = _tip_feature_values_numpy(
            decoded_for_tip, tip_indices, chord_indices, radial
        )
        edge_reference = fit_edge_oscillation_reference(
            projected["leading_edge"], projected["trailing_edge"], radial
        )

        return cls(
            control_mean=control_mean.astype(np.float32),
            control_std=control_std.astype(np.float32),
            field_mean=field_mean.astype(np.float32),
            field_std=field_std.astype(np.float32),
            radial_grid=radial.astype(np.float32),
            chordwise_grid=chordwise,
            span_basis=span_basis,
            chord_basis=chord_basis.astype(np.float32),
            control_limit=control_limit,
            span_regularizer_scale=max(span_energy, 1.0e-12),
            chord_regularizer_scale=max(chord_energy, 1.0e-12),
            distribution_span_indices=span_indices,
            distribution_chord_indices=chord_indices,
            distribution_mean=distribution_mean.astype(np.float32),
            distribution_std=distribution_std.astype(np.float32),
            thickness_floor=float(thickness_floor),
            chord_smoothing=float(chord_smoothing),
            surface_rrr_scale=scales[0],
            surface_rrx_scale=scales[1],
            surface_rxx_scale=scales[2],
            surface_xxx_scale=scales[3],
            surface_parameterization_version=2,
            representation_version=9,
            tip_concentration=float(tip_concentration),
            span_parameterization_version=2,
            tip_span_fraction=float(tip_span_fraction),
            tip_distribution_indices=tip_indices,
            tip_distribution_mean=tip_features.mean(axis=0).astype(np.float32),
            tip_distribution_std=np.maximum(tip_features.std(axis=0), 1.0e-5).astype(
                np.float32
            ),
            tip_distribution_version=1,
            edge_center_scale=float(edge_reference["center_scale"]),
            edge_chord_scale=float(edge_reference["chord_scale"]),
            edge_oscillation_threshold=float(edge_reference["threshold"]),
            rational_span_weights=weights,
            rational_weight_log_limit=float(rational_weight_log_limit),
            rational_fit_error_before=error_before,
            rational_fit_error_after=error_after,
            rational_basis_version=1,
        )

    def state_dict(self) -> dict[str, object]:
        state = super().state_dict()
        for name in (
            "rational_span_weights",
            "rational_weight_log_limit",
            "rational_fit_error_before",
            "rational_fit_error_after",
            "rational_basis_version",
        ):
            state[name] = torch.as_tensor(getattr(self, name))
        return state

    @classmethod
    def from_state_dict(
        cls, state: dict[str, object]
    ) -> PropellerCamberThicknessV9Codec:
        base = PropellerCamberThicknessV8Codec.from_state_dict(state)
        values = {
            item.name: getattr(base, item.name)
            for item in fields(PropellerCamberThicknessV8Codec)
        }
        return cls(
            **values,
            rational_span_weights=torch.as_tensor(state["rational_span_weights"])
            .cpu()
            .numpy()
            .astype(np.float32),
            rational_weight_log_limit=float(state["rational_weight_log_limit"]),
            rational_fit_error_before=float(state["rational_fit_error_before"]),
            rational_fit_error_after=float(state["rational_fit_error_after"]),
            rational_basis_version=int(state.get("rational_basis_version", 1)),
        )
