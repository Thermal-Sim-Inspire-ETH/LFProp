"""Write a Gmsh OpenCASCADE loft of the APC 10x7E blade."""

from pathlib import Path

import numpy as np

from LFProp.geometry import load_propeller_geometry

ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()
)
OUTPUT = ROOT / "validation/stress/openfoam/cases/legacy/blade.geo"


def main() -> None:
    geometry = load_propeller_geometry(ROOT / "Data/10x7E.pkl")
    lines = [
        'SetFactory("OpenCASCADE");',
        "Geometry.OCCThruSectionsDegree = 3;",
        "Mesh.MeshSizeMin = 0.00015;",
        "Mesh.MeshSizeMax = 0.0025;",
        "Mesh.MeshSizeFromCurvature = 12;",
        "Mesh.Algorithm3D = 10;",
    ]
    loops = []
    point_tag = 1
    curve_tag = 10001
    loop_tag = 20001
    boundary = np.r_[np.arange(0, 101, 4), np.arange(104, 201, 4)]
    radial_indices = np.unique(
        np.r_[np.arange(0, len(geometry["r"]), 2), len(geometry["r"]) - 1]
    )
    for index in radial_indices:
        airfoil = np.asarray(geometry["airfoils"][index])[boundary]
        chord = float(geometry["chord"][index])
        theta = np.deg2rad(float(geometry["twist"][index]))
        x = -geometry["sweep"][index] + chord * (
            np.cos(theta) * airfoil[:, 0] + np.sin(theta) * airfoil[:, 1]
        )
        z = geometry["rake"][index] + chord * (
            -np.sin(theta) * airfoil[:, 0] + np.cos(theta) * airfoil[:, 1]
        )
        x[-1], z[-1] = x[0], z[0]
        tags = []
        for x_value, z_value in zip(x, z, strict=True):
            lines.append(
                f"Point({point_tag}) = {{{x_value:.16g}, "
                f"{geometry['r'][index]:.16g}, {z_value:.16g}, 0.001}};"
            )
            tags.append(point_tag)
            point_tag += 1
        leading_edge = int(np.flatnonzero(boundary == 100)[0])
        lines.append(
            f"Spline({curve_tag}) = {{{','.join(map(str, tags[: leading_edge + 1]))}}};"
        )
        lines.append(
            f"Spline({curve_tag + 1}) = {{{','.join(map(str, tags[leading_edge:]))}}};"
        )
        lines.append(f"Curve Loop({loop_tag}) = {{{curve_tag},{curve_tag + 1}}};")
        loops.append(loop_tag)
        curve_tag += 10
        loop_tag += 1
    lines.append(f"Ruled ThruSections(1) = {{{','.join(map(str, loops))}}};")
    lines.append('Physical Volume("blade") = {1};')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
