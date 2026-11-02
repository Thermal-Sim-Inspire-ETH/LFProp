"""Resolve beam operating cases."""

import numpy as np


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
