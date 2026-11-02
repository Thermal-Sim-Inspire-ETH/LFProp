# OpenFOAM structural comparison — incomplete

The existing OpenFOAM cases and custom equilibrium-displacement solver are
retained here as reproducibility material. They do **not** establish a
validated or mesh-independent stress reference.

- `cases/gmsh/`: original tagged Gmsh case and historical fields. Its retained
  `log.solidDisplacement` ends in a dynamic-code security error.
- `cases/hex/` and `cases/legacy/`: earlier mesh/case preparation experiments.
- `scripts/`: case generation, Gmsh geometry, pressure mapping and v2512 setup.
- `solver/`: original custom OpenFOAM v2512 equilibrium-displacement solver.
- `attempts/2026-10-26/`: stopped work on a mesh-study runner. The one attempted
  mesh passed `checkMesh`, but the solve diverged with an incorrect correction
  boundary condition. A proposed BC correction was not validated. These files
  are historical and must not be used as an accepted solver or result.

OpenFOAM work was stopped at the user's request. No OpenFOAM numbers appear
in the current model comparison or mesh-refinement figures. The independent
quadratic solid FEM reference in `../solid_fem/` is DOLFINx, not OpenFOAM.
