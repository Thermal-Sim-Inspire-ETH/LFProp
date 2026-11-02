"""Generate an OpenFOAM 13 solid stress case for APC 10x7E at 7000 RPM."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import aerosandbox as asb
import numpy as np

from LFProp import Propeller
from LFProp.Analyze import BEMT, Environment, Simulation
from LFProp.geometry import load_propeller_geometry

ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()
)
RPM = 7000.0
DENSITY = 1700.0
YOUNGS_MODULUS = 21.37e9
POISSON_RATIO = 0.35


def _header(cls: str, obj: str, location: str | None = None) -> str:
    location_line = f'    location    "{location}";\n' if location else ""
    return (
        "FoamFile\n{\n    format ascii;\n"
        f"    class {cls};\n{location_line}    object {obj};\n}}\n"
    )


def _physical_section(geometry: dict, index: int, boundary: np.ndarray) -> np.ndarray:
    airfoil = np.asarray(geometry["airfoils"][index])[boundary]
    chord = float(geometry["chord"][index])
    theta = np.deg2rad(float(geometry["twist"][index]))
    x = -geometry["sweep"][index] + chord * (
        np.cos(theta) * airfoil[:, 0] + np.sin(theta) * airfoil[:, 1]
    )
    z = geometry["rake"][index] + chord * (
        -np.sin(theta) * airfoil[:, 0] + np.cos(theta) * airfoil[:, 1]
    )
    return np.column_stack((x, np.full_like(x, geometry["r"][index]), z))


def _polygon_centroid(section: np.ndarray) -> np.ndarray:
    x, z = section[:, 0], section[:, 2]
    cross = x * np.roll(z, -1) - np.roll(x, -1) * z
    area6 = 3.0 * np.sum(cross)
    return np.array(
        (
            np.sum((x + np.roll(x, -1)) * cross) / area6,
            section[0, 1],
            np.sum((z + np.roll(z, -1)) * cross) / area6,
        )
    )


def neuralfoil_pressure(propeller: Propeller, bemt: BEMT, indices, boundary):
    """Gauge pressure from the converged NeuralFoil edge velocity distribution."""
    geometry = propeller.geometry
    solution = bemt.solution_for(RPM, 0.0)
    pressure = np.zeros((len(indices), len(boundary)))
    x_nf = (np.arange(32) + 0.5) / 32.0
    for row, station in enumerate(indices):
        if not propeller.aerodynamic_section_mask[station]:
            continue
        state = solution.iloc[station]
        output = asb.Airfoil(
            coordinates=geometry["airfoils"][station]
        ).get_aero_from_neuralfoil(
            alpha=float(state.angle_of_attack_deg),
            Re=float(state.reynolds_number),
            mach=float(state.mach_number),
            model_size="xxxlarge",
        )
        dynamic_pressure = (
            0.5 * propeller.environment.rho * float(state.relative_velocity) ** 2
        )
        side_cp = {}
        for side in ("upper", "lower"):
            velocity_ratio = np.array(
                [
                    float(np.asarray(output[f"{side}_bl_ue/vinf_{j}"]).item())
                    for j in range(32)
                ]
            )
            side_cp[side] = 1.0 - velocity_ratio**2
        for column, point in enumerate(boundary):
            side = "upper" if point <= 100 else "lower"
            x_over_c = geometry["airfoils"][station][point, 0]
            pressure[row, column] = dynamic_pressure * np.interp(
                x_over_c, x_nf, side_cp[side]
            )
    return pressure


def build_mesh(geometry, radial, boundary, pressure, layers):
    """Build triangular-prism and hexahedral cells from homothetic section rings."""
    point_sections = []
    for station in radial:
        skin = _physical_section(geometry, station, boundary)
        center = _polygon_centroid(skin)
        rings = [
            center + fraction * (skin - center)
            for fraction in np.linspace(1 / layers, 1, layers)
        ]
        point_sections.append(np.vstack((center, *rings)))
    points = np.vstack(point_sections)
    sectors = len(boundary)
    stride = 1 + layers * sectors

    def center(section):
        return section * stride

    def ring(section, layer, sector):
        return section * stride + 1 + layer * sectors + sector % sectors

    cells = []
    skin_cell_pressure = {}
    for span in range(len(radial) - 1):
        for sector in range(sectors):
            nxt = (sector + 1) % sectors
            cells.append(
                [
                    [center(span), ring(span, 0, nxt), ring(span, 0, sector)],
                    [
                        center(span + 1),
                        ring(span + 1, 0, sector),
                        ring(span + 1, 0, nxt),
                    ],
                    [
                        center(span),
                        center(span + 1),
                        ring(span + 1, 0, nxt),
                        ring(span, 0, nxt),
                    ],
                    [
                        ring(span, 0, sector),
                        ring(span + 1, 0, sector),
                        center(span + 1),
                        center(span),
                    ],
                    [
                        ring(span, 0, nxt),
                        ring(span + 1, 0, nxt),
                        ring(span + 1, 0, sector),
                        ring(span, 0, sector),
                    ],
                ]
            )
            for layer in range(layers - 1):
                cell_index = len(cells)
                a = ring(span, layer, sector)
                b = ring(span, layer, nxt)
                c = ring(span, layer + 1, nxt)
                d = ring(span, layer + 1, sector)
                aa = ring(span + 1, layer, sector)
                bb = ring(span + 1, layer, nxt)
                cc = ring(span + 1, layer + 1, nxt)
                dd = ring(span + 1, layer + 1, sector)
                cells.append(
                    [
                        [a, d, c, b],
                        [aa, bb, cc, dd],
                        [a, aa, dd, d],
                        [b, c, cc, bb],
                        [a, b, bb, aa],
                        [d, dd, cc, c],
                    ]
                )
                if layer == layers - 2:
                    skin_cell_pressure[cell_index] = 0.25 * (
                        pressure[span, sector]
                        + pressure[span, nxt]
                        + pressure[span + 1, sector]
                        + pressure[span + 1, nxt]
                    )

    face_records = {}
    for cell_index, cell_faces in enumerate(cells):
        cell_vertices = sorted({vertex for face in cell_faces for vertex in face})
        cell_center = points[cell_vertices].mean(axis=0)
        for face in cell_faces:
            face = list(face)
            face_points = points[face]
            normal = np.zeros(3)
            for j in range(len(face)):
                normal += np.cross(face_points[j], face_points[(j + 1) % len(face)])
            if np.dot(normal, face_points.mean(axis=0) - cell_center) < 0:
                face.reverse()
            key = tuple(sorted(face))
            if key in face_records:
                face_records[key]["neighbour"] = cell_index
            else:
                face_records[key] = {"vertices": face, "owner": cell_index}

    patches = defaultdict(list)
    internal = []
    for record in face_records.values():
        if "neighbour" in record:
            internal.append(record)
            continue
        y = points[record["vertices"], 1]
        if np.allclose(y, geometry["r"][radial[0]]):
            patch = "fixedRoot"
        elif np.allclose(y, geometry["r"][radial[-1]]):
            patch = "freeTip"
        else:
            patch = "bladeSkin"
            record["pressure"] = skin_cell_pressure[record["owner"]]
        patches[patch].append(record)
    return points, internal, patches, len(cells)


def write_list(path: Path, cls: str, obj: str, values, formatter):
    text = _header(cls, obj, "constant/polyMesh")
    text += f"{len(values)}\n(\n"
    text += "\n".join(formatter(value) for value in values)
    path.write_text(text + "\n)\n", encoding="utf-8")


def write_case(case: Path, points, internal, patches, cell_count):
    poly = case / "constant/polyMesh"
    zero = case / "0"
    system = case / "system"
    for directory in (poly, zero, system):
        directory.mkdir(parents=True, exist_ok=True)
    ordered = list(internal)
    patch_starts = {}
    for name in ("fixedRoot", "freeTip", "bladeSkin"):
        patch_starts[name] = (len(ordered), len(patches[name]))
        ordered.extend(patches[name])
    write_list(
        poly / "points",
        "vectorField",
        "points",
        points,
        lambda p: f"({p[0]:.16g} {p[1]:.16g} {p[2]:.16g})",
    )
    write_list(
        poly / "faces",
        "faceList",
        "faces",
        ordered,
        lambda f: f"{len(f['vertices'])}({' '.join(map(str, f['vertices']))})",
    )
    write_list(poly / "owner", "labelList", "owner", ordered, lambda f: str(f["owner"]))
    write_list(
        poly / "neighbour",
        "labelList",
        "neighbour",
        internal,
        lambda f: str(f["neighbour"]),
    )
    boundary_text = _header("polyBoundaryMesh", "boundary", "constant/polyMesh")
    boundary_text += "3\n(\n"
    for name in ("fixedRoot", "freeTip", "bladeSkin"):
        start, count = patch_starts[name]
        boundary_text += f"{name}\n{{\n    type patch;\n    nFaces {count};\n    startFace {start};\n}}\n"
    (poly / "boundary").write_text(boundary_text + ")\n", encoding="utf-8")

    skin_pressure = [face["pressure"] for face in patches["bladeSkin"]]
    pressure_values = "\n".join(f"{value:.12g}" for value in skin_pressure)
    d_text = (
        _header("volVectorField", "D", "0")
        + "dimensions [0 1 0 0 0 0 0];\ninternalField uniform (0 0 0);\nboundaryField\n{\n"
    )
    d_text += "fixedRoot { type fixedValue; value uniform (0 0 0); }\n"
    d_text += "freeTip { type tractionDisplacement; traction uniform (0 0 0); pressure uniform 0; value uniform (0 0 0); }\n"
    d_text += f"bladeSkin {{ type tractionDisplacement; traction uniform (0 0 0); pressure nonuniform List<scalar> {len(skin_pressure)}\n(\n{pressure_values}\n); value uniform (0 0 0); }}\n}}\n"
    (zero / "D").write_text(d_text, encoding="utf-8")
    t_text = (
        _header("volScalarField", "T", "0")
        + "dimensions [0 0 0 1 0 0 0];\ninternalField uniform 0;\nboundaryField\n{\nfixedRoot { type calculated; value uniform 0; }\nfreeTip { type calculated; value uniform 0; }\nbladeSkin { type calculated; value uniform 0; }\n}\n"
    )
    (zero / "T").write_text(t_text, encoding="utf-8")
    properties = (
        _header("dictionary", "physicalProperties", "constant")
        + f"rho {{ type uniform; value {DENSITY}; }}\nnu {{ type uniform; value {POISSON_RATIO}; }}\nE {{ type uniform; value {YOUNGS_MODULUS}; }}\nCv {{ type uniform; value 1000; }}\nkappa {{ type uniform; value 1; }}\nalphav {{ type uniform; value 0; }}\nplaneStress no;\nthermalStress no;\n"
    )
    (case / "constant/physicalProperties").write_text(properties, encoding="utf-8")
    omega = 2 * np.pi * RPM / 60
    models = (
        _header("dictionary", "fvModels", "constant")
        + f"centrifugal\n{{\n type sixDoFAcceleration;\n U D;\n acceleration constant (0 0 0);\n angularVelocity constant (0 0 {omega:.15g});\n angularAcceleration constant (0 0 0);\n}}\n"
    )
    (case / "constant/fvModels").write_text(models, encoding="utf-8")
    schemes = (
        _header("dictionary", "fvSchemes", "system")
        + "d2dt2Schemes { default steadyState; }\ngradSchemes { default leastSquares; }\ndivSchemes { default Gauss linear; }\nlaplacianSchemes { default Gauss linear corrected; }\ninterpolationSchemes { default linear; }\nsnGradSchemes { default corrected; }\n"
    )
    (system / "fvSchemes").write_text(schemes, encoding="utf-8")
    solution = (
        _header("dictionary", "fvSolution", "system")
        + "solvers\n{\n D { solver GAMG; smoother GaussSeidel; tolerance 1e-10; relTol 0; }\n}\nPIMPLE\n{\n compactNormalStress yes;\n accelerationFactor 1.0;\n nCorrectors 200;\n D 1e-8;\n}\n"
    )
    (system / "fvSolution").write_text(solution, encoding="utf-8")
    control = (
        _header("dictionary", "controlDict", "system")
        + "solver solidDisplacement;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime 1;\ndeltaT 1;\nwriteControl timeStep;\nwriteInterval 1;\nwriteFormat ascii;\nrunTimeModifiable false;\n"
    )
    (system / "controlDict").write_text(control, encoding="utf-8")
    print(
        f"Wrote {case}: {len(points)} points, {cell_count} cells, {len(ordered)} faces"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", type=Path, default=ROOT / "validation/stress/openfoam/cases/legacy"
    )
    parser.add_argument("--boundary-step", type=int, default=2)
    parser.add_argument("--section-layers", type=int, default=4)
    args = parser.parse_args()
    geometry = load_propeller_geometry(ROOT / "Data/10x7E.pkl")
    propeller = Propeller(
        geometry,
        Environment(),
        Simulation(revolutions=1, timesteps_per_revolution=100, device="cpu"),
    )
    bemt = BEMT(propeller, rpm=RPM, v_inf=0.0)
    radial = np.arange(len(geometry["r"]))
    boundary = np.arange(0, 200, args.boundary_step)
    pressure = neuralfoil_pressure(propeller, bemt, radial, boundary)
    points, internal, patches, cell_count = build_mesh(
        geometry, radial, boundary, pressure, args.section_layers
    )
    write_case(args.case, points, internal, patches, cell_count)


if __name__ == "__main__":
    main()
