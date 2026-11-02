"""Write OpenCFD v2512 dictionaries for the APC structural case."""

import re
from pathlib import Path

ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()
)
CASE = ROOT / "validation/stress/openfoam/cases/gmsh"


def main() -> None:
    boundary = (CASE / "constant/polyMesh/boundary").read_text(encoding="utf-8")
    patches = re.findall(r"^\s*(pressure\d+|fixedRoot)\s*$", boundary, re.MULTILINE)
    calculated = "\n".join(
        f"    {patch} {{ type calculated; value uniform 0; }}" for patch in patches
    )
    pressure = f"""FoamFile
{{
    format ascii;
    class volScalarField;
    location "0";
    object p;
}}
dimensions [1 -1 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{{
{calculated}
}}
"""
    (CASE / "0/p").write_text(pressure, encoding="utf-8")
    mechanical = """FoamFile
{
    format ascii;
    class dictionary;
    location "constant";
    object mechanicalProperties;
}
rho { type uniform; value 1700; }
nu { type uniform; value 0.35; }
E { type uniform; value 2.137e10; }
planeStress no;
"""
    (CASE / "constant/mechanicalProperties").write_text(mechanical, encoding="utf-8")
    thermal = """FoamFile
{
    format ascii;
    class dictionary;
    location "constant";
    object thermalProperties;
}
C { type uniform; value 1000; }
k { type uniform; value 1; }
alpha { type uniform; value 0; }
thermalStress no;
"""
    (CASE / "constant/thermalProperties").write_text(thermal, encoding="utf-8")
    control = """FoamFile
{
    format ascii;
    class dictionary;
    location "system";
    object controlDict;
}
application apcSolidEquilibriumFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 2000;
deltaT 1;
writeControl timeStep;
writeInterval 200;
writeFormat ascii;
runTimeModifiable false;
"""
    (CASE / "system/controlDict").write_text(control, encoding="utf-8")
    solution = """FoamFile
{
    format ascii;
    class dictionary;
    location "system";
    object fvSolution;
}
solvers
{
    "(D|Dcorr)"
    {
        solver GAMG;
        tolerance 1e-8;
        relTol 0.1;
        smoother GaussSeidel;
        nCellsInCoarsestLevel 10;
    }
}
stressAnalysis
{
    nCorrectors 1;
    D 1e-9;
    accelerationFactor 0.1;
}
"""
    (CASE / "system/fvSolution").write_text(solution, encoding="utf-8")
    print(f"Prepared v2512 case with {len(patches)} boundary patches")


if __name__ == "__main__":
    main()
