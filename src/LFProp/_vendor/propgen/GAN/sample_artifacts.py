"""Shared checkpoint sample export for the 3-D propeller GAN families."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import trimesh

from LFProp._vendor.propgen.GAN.coordinate_frames import (
    COORDINATE_FRAME,
    COORDINATE_HANDEDNESS,
)
from LFProp._vendor.propgen.GAN.PropellerCamberThicknessRender import (
    render_propeller_grid,
)


def save_checkpoint_samples(
    directory: str | Path,
    step: int,
    count: int,
    *,
    sample: Callable[..., dict[str, np.ndarray]],
    mesh_for_sample: Callable[
        [dict[str, np.ndarray], int], tuple[np.ndarray, np.ndarray]
    ],
    seed: int | None = None,
    merge_digits: int | None = None,
    view_elevation: float = 12.0,
) -> None:
    """Write deterministic NPZ/STL samples and their LFProp-correct PNG grid."""
    if count <= 0:
        return
    output = sample(count, seed=step if seed is None else seed)
    output_directory = Path(directory)
    sample_directory = output_directory / f"samples_step_{step}"
    sample_directory.mkdir(parents=True, exist_ok=True)
    meshes: list[tuple[np.ndarray, np.ndarray]] = []
    for index in range(count):
        vertices, faces = mesh_for_sample(output, index)
        mesh = trimesh.Trimesh(
            vertices=vertices, faces=faces, process=merge_digits is None
        )
        if merge_digits is not None:
            mesh.merge_vertices(digits_vertex=merge_digits)
            mesh.remove_unreferenced_vertices()
        stem = sample_directory / f"sample_{index:03d}"
        np.savez_compressed(
            stem.with_suffix(".npz"),
            **{
                key: value[index]
                for key, value in output.items()
                if isinstance(value, np.ndarray)
            },
            vertices=np.asarray(mesh.vertices),
            faces=np.asarray(mesh.faces),
            coordinate_frame=np.asarray(COORDINATE_FRAME),
            coordinate_handedness=np.asarray(COORDINATE_HANDEDNESS),
        )
        mesh.export(stem.with_suffix(".stl"))
        meshes.append((np.asarray(mesh.vertices), np.asarray(mesh.faces)))
    render_propeller_grid(
        meshes,
        output_directory / f"samples_step_{step}.png",
        view_elevation=view_elevation,
    )
