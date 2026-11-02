"""V7 camber/thickness GAN with a resolved, smooth APC tip parameterization."""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import torch
import torch.nn as nn

from LFProp._vendor.propgen.GAN.PropellerCamberThicknessData import (
    tip_clustered_spacing,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV5 import (
    _bspline_basis,
    _cst_class,
    _resample_blades,
    _smoothing_inverse,
    _surface_curvature_variation_numpy,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV6 import (
    PropellerCamberThicknessGANV6,
    PropellerCamberThicknessV6Codec,
    _surface_derivative_energies_numpy,
)


def _unpack_v7_controls(
    controls: np.ndarray,
    span_count: int,
    chord_controls: int,
    edge_count: int | None = None,
) -> tuple[np.ndarray, ...]:
    offset = 0

    def take(width: int) -> np.ndarray:
        nonlocal offset
        result = controls[:, offset : offset + width]
        offset += width
        return result

    edge_count = span_count if edge_count is None else edge_count
    leading = take(2 * edge_count).reshape(-1, edge_count, 2)
    trailing = take(2 * edge_count).reshape(-1, edge_count, 2)
    camber = take(span_count * (chord_controls - 2)).reshape(
        -1, span_count, chord_controls - 2
    )
    thickness = take(span_count * chord_controls).reshape(
        -1, span_count, chord_controls
    )
    if offset != controls.shape[1]:
        raise ValueError("Control vector has an unexpected length.")
    return leading, trailing, camber, thickness


def _extract_v7_controls(
    camber: np.ndarray,
    thickness: np.ndarray,
    span_basis: np.ndarray,
    chord_basis: np.ndarray,
    chordwise_grid: np.ndarray,
    thickness_floor: float,
    chord_smoothing: float,
    edge_span_basis: np.ndarray | None = None,
) -> np.ndarray:
    """Fit LE and TE directly so both planform boundaries remain smooth."""
    span_inverse = np.linalg.pinv(span_basis).astype(np.float32)
    edge_inverse = (
        span_inverse
        if edge_span_basis is None
        else np.linalg.pinv(edge_span_basis).astype(np.float32)
    )
    chord_inverse = _smoothing_inverse(chord_basis, chord_smoothing)
    interior_chord_inverse = _smoothing_inverse(
        chord_basis[:, 1:-1],
        chord_smoothing,
        full_control_count=chord_basis.shape[1],
        control_slice=slice(1, -1),
    )
    leading = camber[:, :, 0]
    trailing = camber[:, :, -1]
    chord_vector = trailing - leading
    chord = np.linalg.norm(chord_vector[..., (0, 2)], axis=-1).clip(1.0e-7)
    direction_xz = chord_vector[..., (0, 2)] / chord[..., None]
    normal = np.stack(
        (-direction_xz[..., 1], np.zeros_like(chord), direction_xz[..., 0]),
        axis=-1,
    )
    normalized_camber = (
        np.sum((camber - leading[:, :, None]) * normal[:, :, None], axis=-1)
        / chord[:, :, None]
    )
    normalized_camber[..., (0, -1)] = 0.0
    class_function = _cst_class(chordwise_grid)
    log_thickness_shape = np.log(
        np.maximum(
            thickness
            / chord[:, :, None]
            / np.maximum(class_function, thickness_floor)[None, None],
            thickness_floor,
        )
    )
    log_thickness_shape[..., 0] = log_thickness_shape[..., 1]
    log_thickness_shape[..., -1] = log_thickness_shape[..., -2]

    leading_controls = np.einsum(
        "ks,nsc->nkc", edge_inverse, leading[..., (0, 2)], optimize=True
    )
    trailing_controls = np.einsum(
        "ks,nsc->nkc", edge_inverse, trailing[..., (0, 2)], optimize=True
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
    return np.concatenate(
        (
            leading_controls.reshape(len(camber), -1),
            trailing_controls.reshape(len(camber), -1),
            camber_controls.reshape(len(camber), -1),
            thickness_controls.reshape(len(camber), -1),
        ),
        axis=1,
    ).astype(np.float32)


def _decode_v7_numpy_controls(
    controls: np.ndarray,
    span_basis: np.ndarray,
    chord_basis: np.ndarray,
    radial_grid: np.ndarray,
    chordwise_grid: np.ndarray,
    edge_span_basis: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    edge_basis = span_basis if edge_span_basis is None else edge_span_basis
    span_count = span_basis.shape[1]
    chord_count = chord_basis.shape[1]
    leading_c, trailing_c, camber_c, thickness_c = _unpack_v7_controls(
        controls, span_count, chord_count, edge_basis.shape[1]
    )
    leading_xz = np.einsum("sk,nkc->nsc", edge_basis, leading_c, optimize=True)
    trailing_xz = np.einsum("sk,nkc->nsc", edge_basis, trailing_c, optimize=True)
    return _decode_section_fields_numpy(
        leading_xz,
        trailing_xz,
        camber_c,
        thickness_c,
        span_basis,
        chord_basis,
        radial_grid,
        chordwise_grid,
    )


def _decode_section_fields_numpy(
    leading_xz,
    trailing_xz,
    camber_c,
    thickness_c,
    span_basis,
    chord_basis,
    radial_grid,
    chordwise_grid,
):
    """Construct sections from evaluated edges and camber/thickness controls."""
    radial = np.broadcast_to(radial_grid[None], leading_xz.shape[:2])
    leading = np.stack((leading_xz[..., 0], radial, leading_xz[..., 1]), axis=-1)
    trailing = np.stack((trailing_xz[..., 0], radial, trailing_xz[..., 1]), axis=-1)
    chord_vector = trailing - leading
    chord = np.linalg.norm(chord_vector[..., (0, 2)], axis=-1).clip(1.0e-7)
    direction = chord_vector / chord[..., None]
    normal = np.stack(
        (-direction[..., 2], np.zeros_like(chord), direction[..., 0]), axis=-1
    )
    normalized_camber = np.einsum(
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
    camber = leading[:, :, None] + chord[:, :, None, None] * (
        chordwise_grid[None, None, :, None] * direction[:, :, None]
        + normalized_camber[..., None] * normal[:, :, None]
    )
    half_thickness = (
        chord[:, :, None]
        * _cst_class(chordwise_grid)[None, None]
        * np.exp(np.clip(log_thickness_shape, -20.0, 8.0))
    )
    half_thickness[..., (0, -1)] = 0.0
    raw_fields = np.stack(
        (camber[..., 0], camber[..., 1], camber[..., 2], log_thickness_shape),
        axis=1,
    )
    twist = np.unwrap(np.arctan2(-direction[..., 2], direction[..., 0]), axis=1)
    return {
        "camber": camber.astype(np.float32),
        "half_thickness": half_thickness.astype(np.float32),
        "surface_normal": np.broadcast_to(normal[:, :, None], camber.shape).astype(
            np.float32
        ),
        "leading_edge": leading.astype(np.float32),
        "trailing_edge": trailing.astype(np.float32),
        "chord": chord.astype(np.float32),
        "twist": twist.astype(np.float32),
        "normalized_camber": normalized_camber.astype(np.float32),
        "log_thickness_shape": log_thickness_shape.astype(np.float32),
        "raw_fields": raw_fields.astype(np.float32),
    }


class V7GeometryDecoder(nn.Module):
    """Differentiable V7 decoder with directly controlled LE and TE curves."""

    def __init__(self, codec: PropellerCamberThicknessV7Codec):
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
        trailing = take(2 * self.span_count).view(-1, self.span_count, 2)
        camber = take(self.span_count * (self.chord_count - 2)).view(
            -1, self.span_count, self.chord_count - 2
        )
        thickness = take(self.span_count * self.chord_count).view(
            -1, self.span_count, self.chord_count
        )
        if offset != controls.shape[1]:
            raise ValueError("Control vector has an unexpected length.")
        return leading, trailing, camber, thickness

    def _evaluate_edges(self, controls):
        leading_c, trailing_c, camber_c, thickness_c = self._unpack(controls)
        edge_basis = getattr(self, "edge_span_basis", self.span_basis)
        leading_xz = torch.einsum("sk,nkc->nsc", edge_basis, leading_c)
        trailing_xz = torch.einsum("sk,nkc->nsc", edge_basis, trailing_c)
        return leading_xz, trailing_xz, camber_c, thickness_c

    def forward(self, normalized_controls: torch.Tensor) -> dict[str, torch.Tensor]:
        controls = normalized_controls * self.control_std + self.control_mean
        leading_xz, trailing_xz, camber_c, thickness_c = self._evaluate_edges(controls)
        radial = self.radial_grid[None].expand(len(controls), -1)
        leading = torch.stack((leading_xz[..., 0], radial, leading_xz[..., 1]), dim=-1)
        trailing = torch.stack(
            (trailing_xz[..., 0], radial, trailing_xz[..., 1]), dim=-1
        )
        chord_vector = trailing - leading
        chord = torch.linalg.vector_norm(chord_vector[..., (0, 2)], dim=-1)
        chord = chord.clamp_min(1.0e-7)
        direction = chord_vector / chord[..., None]
        normal = torch.stack(
            (-direction[..., 2], torch.zeros_like(chord), direction[..., 0]),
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
        camber = leading[:, :, None] + chord[:, :, None, None] * (
            self.chordwise_grid[None, None, :, None] * direction[:, :, None]
            + normalized_camber[..., None] * normal[:, :, None]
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
        twist = torch.atan2(-direction[..., 2], direction[..., 0])
        return {
            "controls": normalized_controls,
            "fields": fields,
            "camber": camber,
            "half_thickness": half_thickness,
            "surface_normal": normal[:, :, None].expand_as(camber),
            "leading_edge": leading,
            "trailing_edge": trailing,
            "chord": chord,
            "twist": twist,
            "normalized_camber": normalized_camber,
            "log_thickness_shape": log_thickness_shape,
        }


@dataclass(frozen=True)
class PropellerCamberThicknessV7Codec(PropellerCamberThicknessV6Codec):
    """V6 codec using a smooth spline on a tip-clustered span parameter."""

    tip_concentration: float = 2.5
    span_parameterization_version: int = 1

    @property
    def span_controls(self) -> int:
        # Unlike V5/V6, every span column is a smooth B-spline control. There
        # is no final one-station residual.
        return self.span_basis.shape[1]

    def sampling_radial_grid(self, n_sections: int) -> np.ndarray:
        return tip_clustered_spacing(
            n_sections,
            concentration=self.tip_concentration,
            dtype=np.float32,
        )

    def sampling_span_basis(self, radial_grid: np.ndarray) -> np.ndarray:
        radial = np.asarray(radial_grid, dtype=np.float64)
        concentration = float(self.tip_concentration)
        if concentration == 0.0:
            parameter = radial
        else:
            parameter = (
                1.0 - np.log1p((1.0 - radial) * np.expm1(concentration)) / concentration
            )
        return _bspline_basis(np.clip(parameter, 0.0, 1.0), self.span_controls)

    def encode_controls(
        self, camber: np.ndarray, half_thickness: np.ndarray
    ) -> np.ndarray:
        camber, thickness, _radial = _resample_blades(
            camber,
            half_thickness,
            None,
            target_radial_grid=self.radial_grid,
        )
        controls = _extract_v7_controls(
            camber,
            thickness,
            self.span_basis,
            self.chord_basis,
            self.chordwise_grid,
            self.thickness_floor,
            self.chord_smoothing,
        )
        return ((controls - self.control_mean) / self.control_std).astype(np.float32)

    def decode_physical_controls(
        self,
        controls: np.ndarray,
        span_basis: np.ndarray,
        chord_basis: np.ndarray,
        radial_grid: np.ndarray,
        chordwise_grid: np.ndarray,
    ) -> dict[str, np.ndarray]:
        return _decode_v7_numpy_controls(
            controls,
            span_basis,
            chord_basis,
            radial_grid,
            chordwise_grid,
        )

    def fields_from_controls(self, normalized_controls: np.ndarray) -> np.ndarray:
        decoded = self.decode_physical_controls(
            self.physical_controls(normalized_controls),
            self.span_basis,
            self.chord_basis,
            self.radial_grid,
            self.chordwise_grid,
        )
        return ((decoded["raw_fields"] - self.field_mean) / self.field_std).astype(
            np.float32
        )

    def decode_controls(self, normalized_controls: np.ndarray) -> dict[str, np.ndarray]:
        result = self.decode_physical_controls(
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
    ) -> PropellerCamberThicknessV7Codec:
        target_radial = tip_clustered_spacing(
            camber.shape[1], concentration=tip_concentration, dtype=np.float32
        )
        camber, thickness, radial = _resample_blades(
            camber,
            half_thickness,
            radial_grid,
            target_radial_grid=target_radial,
        )
        chordwise = np.asarray(chordwise_grid, dtype=np.float32)
        if len(chordwise) != camber.shape[2]:
            raise ValueError("chordwise_grid length does not match camber.")
        parameter = np.linspace(0.0, 1.0, len(radial), dtype=np.float32)
        span_basis = _bspline_basis(parameter, span_controls)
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
            upper,
            lower,
            parameter,
            chordwise,
            exclude_tip=False,
        )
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
            6,
            *scales,
            2,
            float(tip_concentration),
            2,
        )

    def state_dict(self) -> dict[str, object]:
        state = super().state_dict()
        state["tip_concentration"] = torch.as_tensor(self.tip_concentration)
        state["span_parameterization_version"] = torch.as_tensor(
            self.span_parameterization_version
        )
        return state

    @classmethod
    def from_state_dict(
        cls, state: dict[str, object]
    ) -> PropellerCamberThicknessV7Codec:
        base = PropellerCamberThicknessV6Codec.from_state_dict(state)
        values = {
            field.name: getattr(base, field.name)
            for field in fields(PropellerCamberThicknessV6Codec)
        }
        return cls(
            **values,
            tip_concentration=float(state["tip_concentration"]),
            span_parameterization_version=int(
                state.get("span_parameterization_version", 1)
            ),
        )


class PropellerCamberThicknessGANV7(PropellerCamberThicknessGANV6):
    """V6 training objective with a resolved smooth spanwise tip."""

    model_type = "ctb_v7"
    version = 7

    def __init__(self, codec: PropellerCamberThicknessV7Codec, **kwargs):
        super().__init__(codec, **kwargs)
        self.geometry = V7GeometryDecoder(codec).to(self.device)
        self._surface_radial_spacing = 1.0 / (codec.n_sections - 1)
        self._exclude_tip_from_fairness = False
