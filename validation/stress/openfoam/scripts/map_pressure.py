"""Map NeuralFoil pressure onto the Gmsh-to-OpenFOAM blade skin."""

from pathlib import Path

import numpy as np
from generate_case import RPM, neuralfoil_pressure

from LFProp import Propeller
from LFProp.Analyze import BEMT, Environment, Simulation
from LFProp.geometry import load_propeller_geometry

ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()
)
CASE = ROOT / "validation/stress/openfoam/cases/gmsh"
PRESSURE_BINS = 128


def read_foam_list(path: Path, converter):
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines[:-1]):
        if line.strip().isdigit() and lines[index + 1].strip() == "(":
            count = int(line)
            return [
                converter(value.strip())
                for value in lines[index + 2 : index + 2 + count]
            ]
    raise ValueError(f"Could not find list in {path}")


def write_foam_list(path: Path, cls: str, obj: str, values, formatter) -> None:
    text = f"""FoamFile
{{
    format ascii;
    class {cls};
    location "constant/polyMesh";
    object {obj};
}}
{len(values)}
(
"""
    text += "\n".join(formatter(value) for value in values)
    path.write_text(text + "\n)\n", encoding="utf-8")


def main(case: Path = CASE, loads: Path | None = None) -> None:
    global CASE
    CASE = case
    if loads is None:
        geometry = load_propeller_geometry(ROOT / "Data/10x7E.pkl")
        propeller = Propeller(
            geometry,
            Environment(),
            Simulation(revolutions=1, timesteps_per_revolution=100, device="cpu"),
        )
        bemt = BEMT(propeller, rpm=RPM, v_inf=0.0)
        station_pressure = neuralfoil_pressure(
            propeller, bemt, np.arange(len(geometry["r"])), np.arange(201)
        )
    else:
        with np.load(loads) as archive:
            geometry = dict(archive)
        station_pressure = np.empty(geometry["airfoils"].shape[:2])
        for i, af in enumerate(geometry["airfoils"]):
            le = int(np.argmin(af[:, 0]))
            for side, ids in enumerate((np.arange(le + 1), np.arange(le + 1, len(af)))):
                station_pressure[i, ids] = np.interp(
                    af[ids, 0], geometry["x_nf"], geometry["pressure"][i, side]
                )
    points = np.asarray(
        read_foam_list(
            CASE / "constant/polyMesh/points",
            lambda value: [float(item) for item in value.strip("()").split()],
        )
    )
    faces = read_foam_list(
        CASE / "constant/polyMesh/faces",
        lambda value: [int(item) for item in value[value.index("(") + 1 : -1].split()],
    )
    owners = read_foam_list(CASE / "constant/polyMesh/owner", lambda value: int(value))
    boundary_text = (CASE / "constant/polyMesh/boundary").read_text(encoding="utf-8")
    blade_block = boundary_text.split("bladeSkin", 1)[1].split("}", 1)[0]
    count = int(blade_block.split("nFaces", 1)[1].split(";", 1)[0])
    start = int(blade_block.split("startFace", 1)[1].split(";", 1)[0])
    radii = np.asarray(geometry["r"])
    surface_pressure = []
    total_force = np.zeros(3)
    for face in faces[start : start + count]:
        vertices = points[face]
        face_center = vertices.mean(axis=0)
        radius = face_center[1]
        upper_station = int(np.searchsorted(radii, radius, side="right"))
        upper_station = min(max(upper_station, 1), len(radii) - 1)
        lower_station = upper_station - 1
        radial_fraction = (radius - radii[lower_station]) / (
            radii[upper_station] - radii[lower_station]
        )
        values = {}
        for key in ("chord", "twist", "sweep", "rake"):
            values[key] = np.interp(radius, radii, geometry[key])
        theta = np.deg2rad(values["twist"])
        x_relative = face_center[0] + values["sweep"]
        z_relative = face_center[2] - values["rake"]
        x_over_c = (np.cos(theta) * x_relative - np.sin(theta) * z_relative) / values[
            "chord"
        ]
        area_vector = np.zeros(3)
        for index in range(len(vertices)):
            area_vector += np.cross(
                vertices[index], vertices[(index + 1) % len(vertices)]
            )
        area_vector /= 2
        normal_z_local = np.sin(theta) * area_vector[0] + np.cos(theta) * area_vector[2]
        if normal_z_local >= 0:
            side_indices = np.arange(0, 101)
        else:
            side_indices = np.arange(100, 201)
        radial_values = []
        for station in (lower_station, upper_station):
            x_coordinates = np.asarray(geometry["airfoils"][station])[side_indices, 0]
            pressures = station_pressure[station, side_indices]
            order = np.argsort(x_coordinates)
            radial_values.append(
                np.interp(x_over_c, x_coordinates[order], pressures[order])
            )
        pressure = (1 - radial_fraction) * radial_values[
            0
        ] + radial_fraction * radial_values[1]
        surface_pressure.append(pressure)
        total_force -= pressure * area_vector

    surface_pressure = np.asarray(surface_pressure)
    edges = np.linspace(
        surface_pressure.min(), surface_pressure.max(), PRESSURE_BINS + 1
    )
    bins = np.clip(np.digitize(surface_pressure, edges) - 1, 0, PRESSURE_BINS - 1)
    ordered_local = np.argsort(bins, kind="stable")
    faces[start : start + count] = [faces[start + index] for index in ordered_local]
    owners[start : start + count] = [owners[start + index] for index in ordered_local]
    write_foam_list(
        CASE / "constant/polyMesh/faces",
        "faceList",
        "faces",
        faces,
        lambda face: f"{len(face)}({' '.join(map(str, face))})",
    )
    write_foam_list(
        CASE / "constant/polyMesh/owner",
        "labelList",
        "owner",
        owners,
        lambda owner: str(owner),
    )

    patch_entries = []
    d_entries = []
    t_entries = []
    patch_start = start
    for bin_index in range(PRESSURE_BINS):
        selected = np.flatnonzero(bins == bin_index)
        if selected.size == 0:
            continue
        name = f"pressure{bin_index:03d}"
        mean_pressure = float(np.mean(surface_pressure[selected]))
        patch_entries.append(
            f"{name}\n{{\n type patch;\n nFaces {selected.size};\n"
            f" startFace {patch_start};\n}}"
        )
        d_entries.append(
            f"{name} {{ type tractionDisplacement; traction uniform (0 0 0); "
            f"pressure uniform {mean_pressure:.12g}; value uniform (0 0 0); }}"
        )
        t_entries.append(f"{name} {{ type calculated; value uniform 0; }}")
        patch_start += selected.size
    root_count = len(faces) - (start + count)
    patch_entries.append(
        f"fixedRoot\n{{\n type patch;\n nFaces {root_count};\n"
        f" startFace {start + count};\n}}"
    )
    boundary_output = f"""FoamFile
{{
    format ascii;
    class polyBoundaryMesh;
    location "constant/polyMesh";
    object boundary;
}}
{len(patch_entries)}
(
{"\n".join(patch_entries)}
)
"""
    (CASE / "constant/polyMesh/boundary").write_text(boundary_output, encoding="utf-8")

    d_text = f"""FoamFile
{{
    format ascii;
    class volVectorField;
    location \"0\";
    object D;
}}
dimensions [0 1 0 0 0 0 0];
internalField uniform (0 0 0);
boundaryField
{{
    fixedRoot {{ type fixedValue; value uniform (0 0 0); }}
    {"\n    ".join(d_entries)}
}}
"""
    (CASE / "0/D").write_text(d_text, encoding="utf-8")
    # The equilibrium-correction BC uses +pressure*n; physical pressure uses
    # -p*n. A separate Dcorr field must use that BC and the opposite sign.
    import re

    correction = d_text.replace("object D;", "object Dcorr;").replace(
        "type tractionDisplacement;", "type tractionDisplacementCorrection;"
    )
    correction = re.sub(
        r"pressure uniform ([-+\deE.]+)",
        lambda m: f"pressure uniform {-float(m.group(1)):.12g}",
        correction,
    )
    (CASE / "0/Dcorr").write_text(correction, encoding="utf-8")

    calculated_entries = "\n    ".join(t_entries)
    t_text = f"""FoamFile
{{
    format ascii;
    class volScalarField;
    location "0";
    object T;
}}
dimensions [0 0 0 1 0 0 0];
internalField uniform 0;
boundaryField
{{
    fixedRoot {{ type calculated; value uniform 0; }}
    {calculated_entries}
}}
"""
    (CASE / "0/T").write_text(t_text, encoding="utf-8")
    import json

    (CASE / "pressure_mapping.json").write_text(
        json.dumps(
            {
                "faces": count,
                "pressure_force_N": total_force.tolist(),
                "pressure_bins": PRESSURE_BINS,
            },
            indent=2,
        )
    )
    print(f"Mapped {count} face pressures; integrated force = {total_force} N")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=CASE)
    parser.add_argument("--loads", type=Path)
    args = parser.parse_args()
    main(args.case, args.loads)
