"""Load current-schema propeller geometry files."""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

TRAILING_EDGE_THICKNESS_RATIO = 0.02

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def load_propeller_geometry(path: str | Path) -> dict[str, Any]:
    """Load one current-schema propeller geometry pickle."""
    return _load_pickle(_resolve_repo_path(path, add_pickle_suffix=True))


def load_propeller_geometries(
    directory: str | Path,
) -> list[tuple[str, dict[str, Any]]]:
    """Load all propeller geometry pickles in a directory."""
    path = _resolve_repo_path(directory)
    return [
        (pickle_path.stem, _load_pickle(pickle_path))
        for pickle_path in sorted(path.glob("*.pkl"))
    ]


def _resolve_repo_path(
    path: str | Path,
    *,
    add_pickle_suffix: bool = False,
) -> Path:
    resolved_path = Path(path).expanduser()
    if add_pickle_suffix and not resolved_path.suffix:
        resolved_path = resolved_path.with_suffix(".pkl")
    if resolved_path.is_absolute() or resolved_path.exists():
        return resolved_path

    # Preserve repository-relative example paths while allowing normal
    # caller-relative paths when LFProp is used from another working directory.
    return REPOSITORY_ROOT / resolved_path


def _load_pickle(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        return pickle.load(file)


def set_airfoil_trailing_edge_thickness(coordinates: np.ndarray) -> np.ndarray:
    """Set the TE gap to 2% chord, blending over the final 5% chord.

    Profiles run from the upper TE through the LE to the lower TE. Preserve
    x coordinates, the LE, and the TE midpoint. A profile already at the target
    gap is unchanged, so repeated geometry normalization is idempotent.
    """
    profile = np.asarray(coordinates, dtype=np.float64).copy()
    leading_index = int(np.argmin(profile[:, 0]))
    leading_x = profile[leading_index, 0]
    chord_length = max(profile[0, 0], profile[-1, 0]) - leading_x
    gap = profile[0, 1] - profile[-1, 1]
    correction = 0.5 * (TRAILING_EDGE_THICKNESS_RATIO * chord_length - gap)
    for indices, endpoint, sign in (
        (slice(None, leading_index + 1), 0, 1.0),
        (slice(leading_index, None), -1, -1.0),
    ):
        chord = profile[endpoint, 0] - leading_x
        if chord <= 0:
            raise ValueError(
                "Airfoil surfaces must run from trailing edge to leading edge."
            )
        x_over_c = (profile[indices, 0] - leading_x) / chord
        t = np.clip((x_over_c - 0.95) / 0.05, 0.0, 1.0)
        # Quintic smoothstep: zero first and second correction derivatives
        # at both ends, preserving the original surface tangent and curvature.
        weight = t**3 * (10.0 - 15.0 * t + 6.0 * t**2)
        profile[indices, 1] += sign * correction * weight
    return profile


def with_trailing_edge_thickness(geometry: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a blade and enforce the TE assumption outside its physical hub."""
    result = dict(geometry)
    profiles = np.asarray(geometry["airfoils"], dtype=np.float64).copy()
    for index, radius in enumerate(geometry["r"]):
        if radius > float(geometry["hub_radius"]):
            profiles[index] = set_airfoil_trailing_edge_thickness(profiles[index])
    result["airfoils"] = profiles
    return result


def normalize_propeller_geometry(
    geometry: Mapping[str, Any],
) -> dict[str, Any]:
    """Convert a current-schema geometry mapping to canonical NumPy arrays."""
    vectors = {
        name: np.asarray(geometry[name], dtype=np.float64).copy()
        for name in ("r", "chord", "twist", "sweep", "rake")
    }
    airfoils = np.asarray(geometry["airfoils"], dtype=np.float64)

    return {
        "r": vectors["r"],
        "dr": _radial_widths(vectors["r"]),
        "chord": vectors["chord"],
        "twist": vectors["twist"],
        "airfoils": [airfoil.copy() for airfoil in airfoils],
        "sweep": vectors["sweep"],
        "rake": vectors["rake"],
        "n_blades": int(geometry["n_blades"]),
        "tip_radius": float(geometry["tip_radius"]),
        "hub_radius": float(geometry["hub_radius"]),
    }


def _radial_widths(radial_positions: np.ndarray) -> np.ndarray:
    radial_edges = np.concatenate(
        (
            [radial_positions[0]],
            0.5 * (radial_positions[:-1] + radial_positions[1:]),
            [radial_positions[-1]],
        )
    )
    return np.diff(radial_edges)
