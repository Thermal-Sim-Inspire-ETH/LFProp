"""Generate an independently refined, tagged Gmsh mesh (DOLFINx image)."""

import argparse
from pathlib import Path

import gmsh

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--geometry", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--scale", type=float, required=True)
a = p.parse_args()
gmsh.initialize()
gmsh.open(str(a.geometry))
gmsh.option.setNumber("Mesh.MeshSizeFactor", a.scale)
surfaces = gmsh.model.getEntities(2)
root = []
skin = []
for dim, tag in surfaces:
    box = gmsh.model.getBoundingBox(dim, tag)
    (root if abs(box[1]) < 1e-6 and abs(box[4]) < 1e-6 else skin).append(tag)
assert root and skin, "Missing fixed root or blade skin"
for name, tags, number in [("bladeSkin", skin, 2), ("fixedRoot", root, 3)]:
    gmsh.model.addPhysicalGroup(2, tags, number)
    gmsh.model.setPhysicalName(2, number, name)
gmsh.model.mesh.generate(3)
gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
gmsh.write(str(a.output))
gmsh.finalize()
