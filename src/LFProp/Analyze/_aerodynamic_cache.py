"""Geometry-scoped airfoil preparation and NeuralFoil polar reuse."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import aerosandbox as asb
import aerosandbox.numpy as asnp
import neuralfoil as nf
import numpy as np
import numpy.typing as npt

from ._neuralfoil_corrections import apply_aero_corrections
from ._neuralfoil_torch import resolve_inference_device

if TYPE_CHECKING:
    from .section import NeuralFoilConfig, _CoefficientTable


class SectionAerodynamicCache:
    """Prepare one airfoil lazily and separate polar tables by model settings."""

    def __init__(self, coordinates: npt.ArrayLike, inference_device="cpu") -> None:
        self.inference_device = resolve_inference_device(inference_device)
        self.airfoil = asb.Airfoil(coordinates=np.array(coordinates, copy=True))
        self._prepared = None
        self._max_thickness = None
        # Eight full raw polars per section, released with the RPM-search cache.
        self._incompressible_cache = OrderedDict()
        self._tables: dict[
            NeuralFoilConfig, dict[tuple[float, float, str], _CoefficientTable]
        ] = {}

    def coefficient_tables(
        self, config: NeuralFoilConfig
    ) -> dict[tuple[float, float, str], _CoefficientTable]:
        return self._tables.setdefault(config, {})

    def query(
        self,
        *,
        alpha: float | np.ndarray,
        Re: float | np.ndarray,
        mach: float | np.ndarray,
        **kwargs: Any,
    ) -> Mapping[str, npt.ArrayLike]:
        """Preserve AeroSandbox's normalization and reference-moment correction."""
        airfoil, angle, scale, x_qc, y_qc = self._prepare()
        result = self._evaluate_prepared(
            airfoil, alpha=alpha + angle, Re=Re / scale, mach=mach, **kwargs
        )
        result["CM"] = result["CM"] + (-result["CL"] * x_qc + result["CD"] * y_qc)
        return result

    def _evaluate_prepared(self, airfoil, *, alpha, Re, mach, **kwargs):
        """Separate raw inference from the pinned AeroSandbox corrections."""
        supported = {"n_crit", "xtr_upper", "xtr_lower", "model_size"}
        if (
            asb.__version__ != "4.2.9"
            or set(kwargs) - supported
            or any(
                np.size(kwargs.get(name, default)) != 1
                for name, default in (
                    ("n_crit", 9.0),
                    ("xtr_upper", 1.0),
                    ("xtr_lower", 1.0),
                )
            )
        ):
            return airfoil.get_aero_from_neuralfoil(
                alpha=alpha, Re=Re, mach=mach, **kwargs
            )
        alpha = asnp.mod(alpha + 180, 360) - 180
        alpha, reynolds = np.broadcast_arrays(np.atleast_1d(alpha), np.atleast_1d(Re))
        if (
            alpha.ndim != 1
            or len(alpha) % 121
            or not np.all(reynolds.reshape(-1, 121) == reynolds.reshape(-1, 121)[:, :1])
        ):
            if self.inference_device != "cpu":
                raw = self._query_raw(airfoil, alpha=alpha, Re=reynolds, **kwargs)
                return self._correct(airfoil, alpha, reynolds, mach, raw)
            return airfoil.get_aero_from_neuralfoil(
                alpha=alpha, Re=Re, mach=mach, **kwargs
            )
        raw = self._incompressible_prediction(airfoil, alpha, reynolds, **kwargs)
        return self._correct(airfoil, alpha, reynolds, mach, raw)

    def _correct(self, airfoil, alpha, reynolds, mach, raw):
        """Apply corrections, measuring this section's own thickness only once."""
        thickness = None
        if self._prepared is not None and airfoil is self._prepared[0]:
            if self._max_thickness is None:
                self._max_thickness = airfoil.max_thickness()
            thickness = self._max_thickness
        return apply_aero_corrections(airfoil, alpha, reynolds, mach, raw, thickness)

    def _query_raw(self, airfoil, **kwargs):
        query = nf.get_aero_from_kulfan_parameters
        if self.inference_device != "cpu":
            from ._neuralfoil_torch import get_aero_from_kulfan_parameters

            query = get_aero_from_kulfan_parameters
            kwargs["device"] = self.inference_device
        return query(
            kulfan_parameters=dict(
                lower_weights=airfoil.lower_weights,
                upper_weights=airfoil.upper_weights,
                leading_edge_weight=airfoil.leading_edge_weight,
                TE_thickness=airfoil.TE_thickness,
            ),
            **kwargs,
        )

    def _incompressible_prediction(self, airfoil, alpha, reynolds, **kwargs):
        """Cache exact alpha/Re/config blocks; Mach is deliberately absent."""
        config = (
            kwargs.get("model_size", "large"),
            float(kwargs.get("n_crit", 9.0)),
            float(kwargs.get("xtr_upper", 1.0)),
            float(kwargs.get("xtr_lower", 1.0)),
        )
        keys, resolved, missing = [], {}, {}
        for offset in range(0, len(alpha), 121):
            key = (
                *config,
                float(reynolds[offset]),
                alpha[offset : offset + 121].tobytes(),
            )
            keys.append(key)
            if key in self._incompressible_cache:
                self._incompressible_cache.move_to_end(key)
                resolved[key] = self._incompressible_cache[key]
            elif key not in missing:
                missing[key] = offset
        if missing:
            offsets = list(missing.values())
            output = self._query_raw(
                airfoil,
                alpha=np.concatenate(
                    [alpha[offset : offset + 121] for offset in offsets]
                ),
                Re=np.concatenate(
                    [reynolds[offset : offset + 121] for offset in offsets]
                ),
                **kwargs,
            )
            # Own one copy per inference batch, not a dictionary/array copy
            # for each polar. Multiple exact keys can reference that batch.
            stored = {name: np.asarray(value).copy() for name, value in output.items()}
            for index, key in enumerate(missing):
                block = (stored, index * 121, (index + 1) * 121)
                resolved[key] = block
                self._incompressible_cache[key] = block

            # Views must not retain evicted batch data beyond the memory bound.
            def retained_cases():
                owners = {
                    id(value[0]): value[0]
                    for value in self._incompressible_cache.values()
                }
                return sum(len(next(iter(owner.values()))) for owner in owners.values())

            while len(self._incompressible_cache) > 8 or retained_cases() > 8 * 121:
                self._incompressible_cache.popitem(last=False)
            if len(missing) == len(keys) and len(set(keys)) == len(keys):
                return output
        return {
            name: np.concatenate(
                [
                    resolved[key][0][name][resolved[key][1] : resolved[key][2]]
                    for key in keys
                ]
            )
            for name in resolved[keys[0]][0]
        }

    def _prepare(self):
        if self._prepared is None:
            normalization = self.airfoil.normalize(return_dict=True)
            airfoil = normalization["airfoil"].to_kulfan_airfoil(
                n_weights_per_side=8, normalize_coordinates=False
            )
            angle = normalization["rotation_angle"]
            scale = normalization["scale_factor"]
            x_qc = (
                -normalization["x_translation"]
                + 0.25 * (1 / scale * asnp.cosd(angle))
                - 0.25
            )
            y_qc = -normalization["y_translation"] + 0.25 * (
                1 / scale * asnp.sind(-angle)
            )
            self._prepared = (airfoil, angle, scale, x_qc, y_qc)
        return self._prepared

    @staticmethod
    def query_batch(caches, *, alpha, Re, mach, **kwargs):
        """Evaluate distinct prepared geometries in one exact-state query.

        AeroSandbox's Kulfan evaluator supports arrays of CST coefficients;
        wave drag additionally needs each airfoil's own maximum thickness.
        All normalization and reference-moment corrections remain per case.
        """
        prepared = [cache._prepare() for cache in caches]
        airfoils = [value[0] for value in prepared]
        _, angles, scales, x_qc, y_qc = zip(*prepared, strict=True)
        airfoil = _BatchedKulfanAirfoil(airfoils)
        if any(
            cache.inference_device != caches[0].inference_device for cache in caches
        ):
            raise ValueError("Batched airfoils must use the same inference device.")
        if caches[0].inference_device != "cpu" and asb.__version__ == "4.2.9":
            alpha = asnp.mod(np.asarray(alpha) + angles + 180, 360) - 180
            reynolds = np.asarray(Re) / scales
            raw = caches[0]._query_raw(airfoil, alpha=alpha, Re=reynolds, **kwargs)
            result = apply_aero_corrections(
                airfoil, alpha, reynolds, np.asarray(mach), raw
            )
        else:
            result = airfoil.get_aero_from_neuralfoil(
                alpha=np.asarray(alpha) + angles,
                Re=np.asarray(Re) / scales,
                mach=np.asarray(mach),
                **kwargs,
            )
        result["CM"] = result["CM"] + (
            -result["CL"] * np.asarray(x_qc) + result["CD"] * np.asarray(y_qc)
        )
        return result

    def clear_tables(self) -> None:
        self._incompressible_cache.clear()
        for tables in self._tables.values():
            tables.clear()


class _BatchedKulfanAirfoil(asb.KulfanAirfoil):
    """Vector geometry for the public AeroSandbox NeuralFoil evaluator."""

    def __init__(self, airfoils):
        super().__init__(
            lower_weights=np.stack(
                [airfoil.lower_weights for airfoil in airfoils], axis=1
            ),
            upper_weights=np.stack(
                [airfoil.upper_weights for airfoil in airfoils], axis=1
            ),
            leading_edge_weight=np.array(
                [airfoil.leading_edge_weight for airfoil in airfoils]
            ),
            TE_thickness=np.array([airfoil.TE_thickness for airfoil in airfoils]),
        )
        self._thickness = np.array([airfoil.max_thickness() for airfoil in airfoils])

    def max_thickness(self):
        return self._thickness


class BEMTAerodynamicCache:
    """Reuse aerodynamic inputs between sequential solves of one geometry.

    A changed airfoil array invalidates both fits and tables. Concurrent RPM
    searches must use separate instances; each search owns its cache. The
    default device uses CUDA when supported, otherwise CPU; pass ``"cpu"``
    or a CUDA device to override it.
    """

    def __init__(self, inference_device="auto") -> None:
        self.inference_device = resolve_inference_device(inference_device)
        self._coordinates: np.ndarray | None = None
        self.sections: list[SectionAerodynamicCache] = []

    def prepare(self, coordinates: npt.ArrayLike) -> list[SectionAerodynamicCache]:
        coordinates = np.asarray(coordinates)
        if (
            self._coordinates is None
            or coordinates.dtype != self._coordinates.dtype
            or not np.array_equal(coordinates, self._coordinates)
        ):
            self._coordinates = np.array(coordinates, copy=True)
            self.sections = [
                SectionAerodynamicCache(section, self.inference_device)
                for section in coordinates
            ]
        return self.sections

    def clear_tables(self) -> None:
        """Release search tables, including dictionaries retained by final BEMTs."""
        for section in self.sections:
            section.clear_tables()
