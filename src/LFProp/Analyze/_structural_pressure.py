"""Shared frozen surface-pressure input for solid and enriched structures."""

from __future__ import annotations

import numpy as np


def _saved_boundary_layer(source, rpm, speed, station, state):
    getter = getattr(source, "boundary_layer_output", None)
    return None if getter is None else getter(rpm, speed, station, state)


def surface_pressure(
    calculator,
    bemt,
    operating_rpm,
    operating_speed,
    pressure=None,
    pressure_x=None,
    load="combined",
):
    """Return pressure [station,face,x], x/c and NeuralFoil confidence.

    Frozen input is returned without any aerodynamic solve. Otherwise honor
    the BEMT operating point and NeuralFoil transition/model configuration.
    """
    geom = calculator.geometry
    r = np.asarray(geom["r"], dtype=float)
    af = np.asarray(geom["airfoils"], dtype=float)
    if len(r) < 2 or np.any(np.diff(r) <= 0):
        raise ValueError("Solid stress requires increasing radial stations.")
    if (pressure is None) != (pressure_x is None):
        raise ValueError("Pass both pressure and pressure_x, or neither.")
    confidence = np.full(len(r), np.nan)
    if pressure is None:
        import aerosandbox as asb
        import neuralfoil as nf

        from .section import NeuralFoilConfig

        pressure_x = nf.bl_x_points
        pressure = np.zeros((len(r), 2, len(pressure_x)))
        if load != "centrifugal":
            states = bemt.solution_for(operating_rpm, operating_speed)
            config = getattr(bemt, "neuralfoil_config", NeuralFoilConfig())
            for i in np.flatnonzero(calculator.propeller.aerodynamic_section_mask):
                state = states.iloc[i]
                query = _saved_boundary_layer(
                    bemt, operating_rpm, operating_speed, i, state
                )
                if query is None:
                    query = asb.Airfoil(coordinates=af[i]).get_aero_from_neuralfoil(
                        alpha=float(state.angle_of_attack_deg),
                        Re=float(state.reynolds_number),
                        mach=float(state.mach_number),
                        model_size=config.model_size,
                        n_crit=config.n_crit,
                        xtr_upper=config.xtr_upper,
                        xtr_lower=config.xtr_lower,
                    )
                q = (
                    0.5
                    * calculator.propeller.environment.rho
                    * float(state.relative_velocity) ** 2
                )
                confidence[i] = float(np.asarray(query["analysis_confidence"]).item())
                for side, name in enumerate(("upper", "lower")):
                    ue = np.array(
                        [
                            float(np.asarray(query[f"{name}_bl_ue/vinf_{j}"]).item())
                            for j in range(len(pressure_x))
                        ]
                    )
                    pressure[i, side] = q * (1 - ue**2)
    pressure = np.asarray(pressure, dtype=float)
    pressure_x = np.asarray(pressure_x, dtype=float)
    if (
        pressure_x.ndim != 1
        or len(pressure_x) < 2
        or np.any(np.diff(pressure_x) <= 0)
        or pressure.shape != (len(r), 2, len(pressure_x))
        or not np.isfinite(pressure).all()
        or not np.isfinite(pressure_x).all()
    ):
        raise ValueError("Pressure must be finite [station, 2, x]; x must increase.")
    return pressure, pressure_x, confidence


def operating_cases(calculator, bemt, operating_points=None):
    """Resolve a multi-point BEMT or a sequence of scalar BEMTs in input order."""
    from collections.abc import Sequence

    if isinstance(bemt, Sequence):
        sources = list(bemt)
        if not sources:
            raise ValueError("At least one operating point is required.")
        if operating_points is None:
            points = [None] * len(sources)
        else:
            points = list(operating_points)
            if len(points) != len(sources):
                raise ValueError("Provide one operating point per BEMT.")
    else:
        if operating_points is None:
            points = list(getattr(bemt, "operating_points", [None]))
        else:
            points = list(operating_points)
        sources = [bemt] * len(points)
    if not sources:
        raise ValueError("At least one operating point is required.")
    cases = []
    for source, point in zip(sources, points, strict=True):
        propeller = getattr(source, "propeller", calculator.propeller)
        if propeller is not calculator.propeller:
            raise ValueError("All BEMTs must use this calculator's propeller.")
        rpm, speed = source.resolve_operating_point(
            None if point is None else point[0],
            None if point is None else point[1],
        )
        if not np.isfinite(rpm) or not np.isfinite(speed):
            raise ValueError("Operating RPM and speed must be finite.")
        cases.append((source, float(rpm), float(speed)))
    return cases


def surface_pressure_batch(calculator, cases, pressure=None, pressure_x=None):
    """Query each section/configuration once for all advance ratios.

    The NeuralFoil inputs remain distinct per load case. Only repeated
    references to the same BEMT operating point are deduplicated; results are
    restored to the requested order. Frozen pressure has a leading case axis.
    """
    if (pressure is None) != (pressure_x is None):
        raise ValueError("Pass both pressure and pressure_x, or neither.")
    geometry = calculator.geometry
    r = np.asarray(geometry["r"], dtype=float)
    count = len(cases)
    confidence = np.full((count, len(r)), np.nan)
    if pressure is None:
        import aerosandbox as asb
        import neuralfoil as nf

        from .section import NeuralFoilConfig

        pressure_x = nf.bl_x_points
        pressure = np.zeros((count, len(r), 2, len(pressure_x)))
        unique = {}
        inverse = []
        selected = []
        for source, rpm, speed in cases:
            key = (id(source), rpm, speed)
            if key not in unique:
                unique[key] = len(unique)
                selected.append((source, rpm, speed))
            inverse.append(unique[key])
        groups = {}
        states = []
        for i, (source, rpm, speed) in enumerate(selected):
            if bool(getattr(source, "collective_deg", 0.0)):
                raise ValueError(
                    "Structural pressure currently requires zero collective pitch."
                )
            config = getattr(source, "neuralfoil_config", NeuralFoilConfig())
            key = (config.model_size, config.n_crit, config.xtr_upper, config.xtr_lower)
            groups.setdefault(key, []).append(i)
            states.append(source.solution_for(rpm, speed))
        values = np.zeros((len(selected), len(r), 2, len(pressure_x)))
        conf = np.full((len(selected), len(r)), np.nan)
        airfoils = np.asarray(geometry["airfoils"], dtype=float)
        for config, ids in groups.items():
            for station in np.flatnonzero(
                calculator.propeller.aerodynamic_section_mask
            ):
                local = [states[i].iloc[station] for i in ids]
                cached = [
                    _saved_boundary_layer(
                        selected[i][0], selected[i][1], selected[i][2], station, state
                    )
                    for i, state in zip(ids, local, strict=True)
                ]
                missing = [i for i, query in enumerate(cached) if query is None]
                if missing:
                    missing_states = [local[i] for i in missing]
                    fresh = asb.Airfoil(
                        coordinates=airfoils[station]
                    ).get_aero_from_neuralfoil(
                        alpha=np.array(
                            [
                                float(state.angle_of_attack_deg)
                                for state in missing_states
                            ]
                        ),
                        Re=np.array(
                            [float(state.reynolds_number) for state in missing_states]
                        ),
                        mach=np.array(
                            [float(state.mach_number) for state in missing_states]
                        ),
                        model_size=config[0],
                        n_crit=config[1],
                        xtr_upper=config[2],
                        xtr_lower=config[3],
                    )
                    for offset, i in enumerate(missing):
                        cached[i] = {
                            name: np.asarray(value).reshape(-1)[offset : offset + 1]
                            for name, value in fresh.items()
                        }
                names = ["analysis_confidence"] + [
                    f"{side}_bl_ue/vinf_{j}"
                    for side in ("upper", "lower")
                    for j in range(len(pressure_x))
                ]
                query = {
                    name: np.array(
                        [float(np.asarray(value[name]).item()) for value in cached]
                    )
                    for name in names
                }
                q = (
                    0.5
                    * calculator.propeller.environment.rho
                    * np.array([float(state.relative_velocity) ** 2 for state in local])
                )
                conf[ids, station] = np.asarray(query["analysis_confidence"]).reshape(
                    -1
                )
                for side, name in enumerate(("upper", "lower")):
                    ue = np.column_stack(
                        [
                            np.asarray(query[f"{name}_bl_ue/vinf_{j}"]).reshape(-1)
                            for j in range(len(pressure_x))
                        ]
                    )
                    values[ids, station, side] = q[:, None] * (1 - ue**2)
        pressure = values[inverse]
        confidence = conf[inverse]
    pressure = np.asarray(pressure, dtype=float)
    pressure_x = np.asarray(pressure_x, dtype=float)
    if (
        pressure_x.ndim != 1
        or len(pressure_x) < 2
        or np.any(np.diff(pressure_x) <= 0)
        or not np.isfinite(pressure_x).all()
        or pressure.shape != (count, len(r), 2, len(pressure_x))
        or not np.isfinite(pressure).all()
    ):
        raise ValueError("Pressure must be finite [case,station,2,x]; x must increase.")
    return pressure, pressure_x, confidence
