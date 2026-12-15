from __future__ import annotations

import operator
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .AirfoilUtils import resample_airfoil_cubic, signed_area_2d
from .RadialSpacing import exponential_radial_spacing
from .RootBlend import hermite_root_blend


class APCParser:
    """Standalone parser for APC PE0 propeller geometry files.

    Calling an instance with a PE0 filepath returns a dictionary with:
    ``r``, ``chord``, ``twist``, ``sweep``, ``rake``, ``n_blades``,
    ``airfoils``, ``hub_radius``, ``tip_radius``, and ``hub_geometry_key``.

    The dimensional table quantities are converted from inches to meters.
    The returned airfoil coordinates are normalized by chord and have shape
    ``(n_stations, n_airfoil_points, 2)``. If ``n_sections`` is provided,
    spanwise values are linearly resampled to that many radial sections.
    """

    INCH_TO_METER = 0.0254

    _float_pattern = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?")
    _airfoil_pattern = re.compile(
        r"^\s*AIRFOIL(?P<index>\d+):\s*"
        r"(?P<station>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?)\s*,\s*"
        r"(?P<name>[^\s,(]+)"
    )
    _blades_pattern = re.compile(r"^\s*BLADES:\s*(?P<n_blades>\d+)\b")
    _tip_radius_pattern = re.compile(
        r"^\s*RADIUS:\s*"
        r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?)\b"
    )
    _hub_radius_pattern = re.compile(
        r"^\s*HUBRAD:\s*"
        r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?)\b"
    )
    _inner_limit_pattern = re.compile(
        r"^\s*INNER LIMIT \(NORMALIZED(?: BY RADIUS)?\)\s*=\s*"
        r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?)\b"
    )

    def __init__(
        self,
        base_airfoil_dir: str | Path | None = None,
        n_airfoil_points: int = 200,
        n_sections: int | None = None,
    ) -> None:
        if n_airfoil_points < 3:
            raise ValueError("n_airfoil_points must be at least 3.")

        self.n_airfoil_points = n_airfoil_points
        self.n_sections = self._validate_n_sections(n_sections)
        self.base_airfoil_dir = (
            Path(base_airfoil_dir)
            if base_airfoil_dir is not None
            else self._default_base_airfoil_dir()
        )

    def __call__(
        self,
        filepath: str | Path,
        n_sections: int | None = None,
    ) -> dict[str, np.ndarray | float | int | str]:
        return self.parse(filepath, n_sections=n_sections)

    def parse(
        self,
        filepath: str | Path,
        n_sections: int | None = None,
    ) -> dict[str, np.ndarray | float | int | str]:
        filepath = Path(filepath)
        lines = filepath.read_text(encoding="utf-8", errors="ignore").splitlines()

        table = self._parse_station_table(lines)
        n_blades = self._parse_n_blades(lines)
        tip_radius = self._parse_dimension(lines, self._tip_radius_pattern, "RADIUS")
        hub_radius = self._parse_hub_radius(lines, tip_radius)
        self._validate_radii(hub_radius, tip_radius)
        airfoil_specs = self._parse_airfoil_specs(lines)
        airfoils = self._build_station_airfoils(table, airfoil_specs)

        blade = {
            "r": table[:, 0] * self.INCH_TO_METER,
            "chord": table[:, 1] * self.INCH_TO_METER,
            "twist": table[:, 8],
            "sweep": table[:, 5] * self.INCH_TO_METER,
            "rake": table[:, 6] * self.INCH_TO_METER,
            "n_blades": n_blades,
            "airfoils": airfoils,
            "hub_radius": hub_radius,
            "tip_radius": tip_radius,
            "hub_geometry_key": self._infer_hub_geometry_key(filepath),
        }

        section_count = (
            self.n_sections
            if n_sections is None
            else self._validate_n_sections(n_sections)
        )
        if section_count is not None:
            blade = self._resample_blade_dict(blade, section_count)

        return blade

    def _validate_n_sections(self, n_sections: int | None) -> int | None:
        if n_sections is None:
            return None

        if isinstance(n_sections, bool):
            raise TypeError("n_sections must be an integer or None.")
        try:
            n_sections = operator.index(n_sections)
        except TypeError as exc:
            raise TypeError("n_sections must be an integer or None.") from exc

        if n_sections < 2:
            raise ValueError("n_sections must be at least 2 when provided.")
        return n_sections

    def _infer_hub_geometry_key(self, filepath: Path) -> str:
        """Infer the APC hub family from the PE0 filename."""
        model_name = filepath.stem.upper()
        if model_name.endswith("-PERF"):
            model_name = model_name[:-5]

        for marker, hub_geometry_key in (
            ("WE", "WE-PERF"),
            ("SF", "SF-PERF"),
            ("MR", "MR-PERF"),
            ("EP", "EP-PERF"),
        ):
            if marker in model_name:
                return hub_geometry_key

        if re.search(r"X[0-9.-]+C(?:\(|$)", model_name):
            return "C-PERF"
        if re.search(r"[0-9]E(?:[-(]|$)", model_name):
            return "E-PERF"
        return "-PERF"

    def _default_base_airfoil_dir(self) -> Path:
        # Callers may supply another data directory explicitly.
        return Path(__file__).resolve().parents[5] / "Data" / "Base Airfoils"

    def _parse_station_table(self, lines: Iterable[str]) -> np.ndarray:
        rows: list[list[float]] = []

        for line in lines:
            values = [float(value) for value in self._float_pattern.findall(line)]
            if len(values) == 14:
                rows.append(values)

        if not rows:
            raise ValueError(
                "No 14-column APC station table was found in the PE0 file."
            )

        return np.asarray(rows, dtype=float)

    def _parse_n_blades(self, lines: Iterable[str]) -> int:
        for line in lines:
            match = self._blades_pattern.match(line)
            if match:
                return int(match.group("n_blades"))

        raise ValueError("Could not find a 'BLADES:' line in the PE0 file.")

    def _parse_dimension(
        self,
        lines: Iterable[str],
        pattern: re.Pattern[str],
        label: str,
    ) -> float:
        for line in lines:
            match = pattern.match(line)
            if match:
                return float(match.group("value")) * self.INCH_TO_METER

        raise ValueError(f"Could not find a '{label}:' line in the PE0 file.")

    def _validate_radii(self, hub_radius: float, tip_radius: float) -> None:
        if tip_radius <= 0:
            raise ValueError("RADIUS must be positive.")
        if hub_radius < 0 or hub_radius >= tip_radius:
            raise ValueError("HUBRAD must satisfy 0 <= HUBRAD < RADIUS.")

    def _parse_hub_radius(self, lines: Iterable[str], tip_radius: float) -> float:
        for line in lines:
            match = self._hub_radius_pattern.match(line)
            if match:
                return float(match.group("value")) * self.INCH_TO_METER

        for line in lines:
            match = self._inner_limit_pattern.match(line)
            if match:
                return float(match.group("value")) * tip_radius

        raise ValueError(
            "Could not find a 'HUBRAD:' or normalized 'INNER LIMIT' line "
            "in the PE0 file."
        )

    def _parse_airfoil_specs(self, lines: Iterable[str]) -> list[tuple[float, str]]:
        specs: list[tuple[int, float, str]] = []

        for line in lines:
            match = self._airfoil_pattern.match(line)
            if match:
                specs.append(
                    (
                        int(match.group("index")),
                        float(match.group("station")),
                        match.group("name"),
                    )
                )

        if len(specs) < 2:
            raise ValueError("Expected at least AIRFOIL1 and AIRFOIL2 lines.")

        specs.sort(key=lambda spec: spec[0])
        return [(station, name) for _, station, name in specs[:2]]

    def _build_station_airfoils(
        self,
        table: np.ndarray,
        airfoil_specs: list[tuple[float, str]],
    ) -> np.ndarray:
        stations = table[:, 0]
        root_chord = table[0, 1]
        root_max_thick = table[0, 9]

        if root_chord <= 0:
            raise ValueError(
                "Cannot compute root ellipse aspect ratio from zero chord."
            )

        ellipse_aspect_ratio = root_max_thick / root_chord
        root_ellipse = self._ellipse_airfoil(ellipse_aspect_ratio)

        start_station, first_airfoil_name = airfoil_specs[0]
        end_station, second_airfoil_name = airfoil_specs[1]
        if end_station <= start_station:
            raise ValueError(
                "AIRFOIL2 transition station must be greater than AIRFOIL1."
            )

        first_airfoil = self._load_resampled_airfoil(first_airfoil_name)
        second_airfoil = self._load_resampled_airfoil(second_airfoil_name)

        # Pointwise blending requires the same traversal direction, with the
        # trailing edge at index zero. Opposite windings produce a bow-tie
        # during the root transition, even when both endpoints are valid.
        for profile in (root_ellipse, second_airfoil):
            if signed_area_2d(profile) * signed_area_2d(first_airfoil) < 0.0:
                profile[1:] = profile[:0:-1].copy()

        station_airfoils = np.empty(
            (len(stations), self.n_airfoil_points, 2),
            dtype=float,
        )

        for index, station in enumerate(stations):
            if station < start_station:
                # The end slope matches the outboard blend toward AIRFOIL2.
                station_airfoils[index] = hermite_root_blend(
                    station,
                    start_station,
                    root_ellipse,
                    first_airfoil,
                    (second_airfoil - first_airfoil) / (end_station - start_station),
                )
            elif station < end_station:
                fraction = self._clamp_fraction(station, start_station, end_station)
                station_airfoils[index] = self._lerp(
                    first_airfoil,
                    second_airfoil,
                    fraction,
                )
            else:
                station_airfoils[index] = second_airfoil

        return station_airfoils

    def _load_resampled_airfoil(self, name: str) -> np.ndarray:
        path = self._resolve_airfoil_path(name)
        points = self._read_airfoil_points(path)
        return self._move_nose_to_chord_origin(self._resample_airfoil(points))

    def _move_nose_to_chord_origin(self, points: np.ndarray) -> np.ndarray:
        """Rescale about (1, 0) any profile whose nose extends past x/c = 0.

        Otherwise the two surfaces have different ordinates at x/c = 0, which
        leaves the leading edge open for consumers sampling the chord [0, 1].
        """
        nose = float(points[:, 0].min())
        if nose >= 0.0:
            return points
        return (points - (nose, 0.0)) / (1.0 - nose)

    def _resolve_airfoil_path(self, name: str) -> Path:
        search_dirs = (self.base_airfoil_dir,)
        normalized_name = self._normalize_airfoil_name(name)

        for search_dir in search_dirs:
            if not search_dir.exists():
                continue

            for candidate in search_dir.iterdir():
                if (
                    candidate.is_file()
                    and candidate.suffix.lower() in {".dat", ".csv", ".txt"}
                    and self._normalize_airfoil_name(candidate.stem) == normalized_name
                ):
                    return candidate

        raise FileNotFoundError(
            f"Could not find airfoil '{name}' in: "
            + ", ".join(str(path) for path in search_dirs)
        )

    def _resample_blade_dict(
        self,
        blade: dict[str, np.ndarray | float | int | str],
        n_sections: int,
    ) -> dict[str, np.ndarray | float | int | str]:
        source_r = np.asarray(blade["r"], dtype=float)
        if source_r.ndim != 1 or len(source_r) < 2:
            raise ValueError('APCParser output "r" must contain at least 2 stations.')
        if np.any(np.diff(source_r) <= 0):
            raise ValueError("APC radial stations must be strictly increasing.")

        target_r = source_r[0] + exponential_radial_spacing(n_sections) * (
            source_r[-1] - source_r[0]
        )
        resampled: dict[str, np.ndarray | float | int | str] = dict(blade)
        resampled["r"] = target_r

        for key, value in blade.items():
            if key in {"r", "airfoils"}:
                continue
            if not isinstance(value, np.ndarray):
                continue
            if value.ndim == 1 and len(value) == len(source_r):
                resampled[key] = np.interp(target_r, source_r, value)

        airfoils = np.asarray(blade["airfoils"], dtype=float)
        if (
            airfoils.ndim != 3
            or airfoils.shape[0] != len(source_r)
            or airfoils.shape[2] != 2
        ):
            raise ValueError(
                'APCParser output "airfoils" must have shape (n_stations, n_points, 2).'
            )

        flat_airfoils = airfoils.reshape(len(source_r), -1)
        target_flat = np.empty((n_sections, flat_airfoils.shape[1]), dtype=float)
        for column_index in range(flat_airfoils.shape[1]):
            target_flat[:, column_index] = np.interp(
                target_r,
                source_r,
                flat_airfoils[:, column_index],
            )
        resampled["airfoils"] = target_flat.reshape(
            n_sections,
            airfoils.shape[1],
            airfoils.shape[2],
        )

        return resampled

    def _read_airfoil_points(self, path: Path) -> np.ndarray:
        points: list[tuple[float, float]] = []

        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = re.split(r"[\s,]+", line.strip())
            if len(parts) < 2:
                continue

            try:
                x = float(parts[0])
                y = float(parts[1])
            except ValueError:
                continue

            points.append((x, y))

        if len(points) < 3:
            raise ValueError(f"Airfoil file has fewer than 3 coordinate rows: {path}")

        return np.asarray(points, dtype=float)

    def _normalize_airfoil_name(self, name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", name.lower())

    def _ellipse_airfoil(self, aspect_ratio: float) -> np.ndarray:
        theta = np.linspace(0.0, 2.0 * np.pi, self.n_airfoil_points * 4)
        points = np.column_stack(
            (
                0.5 * (1.0 + np.cos(theta)),
                0.5 * aspect_ratio * np.sin(theta),
            )
        )
        return self._resample_airfoil(points)

    def _resample_airfoil(self, points: np.ndarray) -> np.ndarray:
        return resample_airfoil_cubic(points, self.n_airfoil_points)

    def _clamp_fraction(self, value: float, start: float, end: float) -> float:
        if end <= start:
            return 1.0
        return float(np.clip((value - start) / (end - start), 0.0, 1.0))

    def _lerp(self, start: np.ndarray, end: np.ndarray, fraction: float) -> np.ndarray:
        return (1.0 - fraction) * start + fraction * end
