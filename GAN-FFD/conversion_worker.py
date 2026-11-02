"""Optional persistent bridge to PropGen's existing CAD-enabled environment.

The parent sends trusted in-process mesh requests; never use this as a server.
No conversion logic is duplicated here.
"""

import pickle
import sys
from pathlib import Path


def main():
    sys.path.insert(0, str(Path(sys.argv[1]) / "src"))
    import trimesh
    from PropGen.GeometryConverter import mesh_to_blade_dict

    source, destination = sys.stdin.buffer, sys.stdout.buffer
    while True:
        try:
            vertices, faces, options = pickle.load(source)
        except EOFError:
            return
        try:
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            result = mesh_to_blade_dict(mesh, **options)
        except Exception as error:
            result = error
        pickle.dump(result, destination, protocol=pickle.HIGHEST_PROTOCOL)
        destination.flush()


if __name__ == "__main__":
    main()
